//! `gb_engine::Backend` over the NemoChonk trunk ([`Forward`]) and its MTP drafter ([`DeviceMtp`]).
//!
//! The trait's methods cannot fail, so an error is logged, answered with NaN candidate rows (the engine's sampler refuses NaN)
//! and recorded for `Backend::take_error`, which the engine reads after every call. A call the forward refuses (a shape, a slot,
//! a position) is recoverable: it fails the sequences the call served. Fatal and latched, so that no later call touches the
//! device: a CUDA error, a panic of the drafter's device half, and whatever leaves the forward unable to go on (kernels of a call
//! that ran in part, a window whose commit failed).
//!
//! **Rows.** A prompt is fed in calls of at most [`MAX_ROWS`] rows (`prefill_slice` runs one call, so the engine can run a decode
//! round between two); the forward gives a row the same bits however the prompt is cut. A decode step whose requests are all one row
//! runs [`Forward::advance`]; a wider step (a speculative window, or a harness's window) runs [`Forward::verify`], which gives every
//! row the bits one-row decode gives it and moves no state until its commit.
//!
//! **Commits.** The engine sends a round's commits in one `commit_many`, but only for the streams that continue: a stream that
//! finished in the round is released, not committed. The forward's commit takes every sequence of the window at once. So the
//! backend keeps the window open, records each keep, and settles it in one [`Forward::commit`] when the round's commits are in, or
//! before any other call into the forward, with keep 0 for every stream that was not committed. A one-row step needs no commit (its
//! row is in the state); `commit(slot, 1)` on it is a no-op and a smaller keep is refused by name.
//!
//! **Candidates.** The `count` largest logits of a row, values descending and ties to the lowest id, from
//! `nemotron_glue::topk_f32` on the device for up to [`DEVICE_CANDIDATES`]; a wider ask (`top_k` 0 asks for the whole vocabulary) is
//! answered on the host with the kernel's own order ([`host_top`]), so a row's first candidates are the same bits whatever the count.
//!
//! **The drafter.** The MTP block's depth 1 at position `P` reads the trunk's hidden row at `P` and the committed token at `P + 1`
//! (`super::mtp`). A prompt call's rows are fed to the drafter on the device as the prompt is prefilled (only the block's cache
//! writes run, from the trunk's hidden rows in place; the last row, whose next token is not known yet, is read back). Other rows
//! are read back after every call and kept per slot until the drafter has used them: a window's kept rows when it is committed, and a
//! stream that drafts nothing for a while has its rows fed once [`PENDING_ROWS`] wait, so the host holds a few rows a stream and not
//! a prompt. `draft_batch` runs [`mtp::draft_round`] over the streams that ask; the drafts change which rows are verified, never a
//! committed token.
//!
//! **The prefix cache.** With [`NemoChonkBackend::with_prefix_cache`], `prefill_slice_cuts` ends a slice at each planned cut and copies
//! the slot's state into a [`SnapshotStore`] there (`super::prefix`); `prefix_restore` copies one back. The forward has one arithmetic
//! for every row count and cut, so every prompt length is one path and no cut grid applies. With the MTP drafter a snapshot also holds
//! the block's own pages of the prefix and the drafter's host state for the stream, so a restored stream drafts with the block as a
//! cold prompt's would. With [`NemoChonkBackend::with_pool_prefix_cache`] (`--prefix-cache pool`) the entries keep the attention pages of
//! the forward's own pool by reference and only the recurrent state is copied (`super::pool`).
//!
//! **CUDA graphs.** With [`NemoChonkBackend::with_graphs`] every decode step, verify window and commit is replayed from a graph
//! of `super::graph` (prompts run eagerly), every bit the eager calls'. A shape whose graph the runtime refuses to record runs
//! without.
//!
//! **Fused speculative steps** (graphs and the MTP drafter both on). A round's commit, the block's next drafts and the next verify
//! window run as one graph, [`Forward::spec_step`]. `commit_many` then only records the keeps when the window can be fused; the next
//! `draft_batch` runs the step when it asks for exactly the window's streams, in its order, each at the block's full depth, with
//! nothing waiting on the host for the block. The step's window is `[the sampled token ; the drafts]` for every stream, and `step`
//! serves it when the engine verifies those rows or a prefix of them (a window's rows are causal: a shorter window's rows are the
//! fused window's first rows, every bit). Anything else settles first: every other call starts by committing a recorded window as
//! before, and a fused window the engine does not verify (another set of streams, other drafts, or any other call in between) is
//! discarded by a commit of no rows, which moves nothing, and the drafter's books are put back as the commit alone leaves them. A
//! phase-one window is verified at the block's full depth when the engine trims a stream's drafts, so that the next round can
//! fuse; the engine sees only the rows it asked for. [`FusedStats`] counts the fused, served, discarded and phase-one rounds.
//!
//! **Images.** A prompt's image spans carry the tower's rows (`super::vision_serve`), which the forward reads in place of the `[IMG]`
//! tokens' embeddings, and the drafter in place of the next token's where that token is an image's cell. A span that does not fit the
//! prompt is refused before anything is touched. A slice that holds no cell is the text slice.

use super::forward::{Forward, ForwardError, Head, MAX_ROWS};
use super::graph::DecodeGraphs;
use super::mtp::{self, DraftJob, MtpCursor, StepRow};
use super::mtp_device::DeviceMtp;
use super::prefix::{DrafterSaved, Snapshot, SnapshotStore};
use super::step::{StepGraphs, StepJob};
use super::vision_serve::{self, ImagePart};
use crate::full_row::{read_row, HostRows, RowDtype, RowLayout};
use gb_cuda::nemotron_glue::{topk_f32_raw, topk_workspace_bytes};
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use gb_engine::score::{RowRecords, ScoreStep, RECORD_TOP};
use gb_engine::{
    Backend, BackendError, CutStep, FullRow, FullRows, ImageSpan, PrefillStep, PrefixCaps, Proposal, ProposeRequest, RowAt,
    RowOutput, RowRequest,
};
use gb_sched::prefix::{CacheBudget, Captured, PrefixHandle};
use std::cmp::Ordering;

/// The widest candidate list the device top-k returns (`nemotron_glue::topk_f32`); a wider ask is answered on the host.
pub const DEVICE_CANDIDATES: usize = 64;
/// Trunk rows a stream may hold for the drafter before they are fed to it without waiting for a draft round.
pub const PENDING_ROWS: usize = 32;

/// The `count` largest of `row` as the device top-k orders them: values descending, ties to the lowest id, `-0.0` equal to `+0.0`,
/// NaN below every number and NaNs by lowest id. The values are the row's own bits.
pub fn host_top(row: &[f32], count: usize) -> RowOutput {
    let order = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        match (a.1.is_nan(), b.1.is_nan()) {
            (true, true) => a.0.cmp(&b.0),
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => b.1.partial_cmp(&a.1).expect("numbers compare").then(a.0.cmp(&b.0)),
        }
    };
    let mut all: Vec<(u32, f32)> = row.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
    let count = count.min(all.len());
    if count > 0 && count < all.len() {
        all.select_nth_unstable_by(count - 1, order);
        all.truncate(count);
    }
    all.sort_by(order);
    RowOutput { ids: all.iter().map(|x| x.0).collect(), values: all.iter().map(|x| x.1).collect() }
}

fn nan_row(n: usize) -> RowOutput {
    RowOutput { ids: (0..n as u32).collect(), values: vec![f32::NAN; n] }
}

fn widen_bf16(x: &[u16]) -> Vec<f32> {
    x.iter().map(|&v| f32::from_bits((v as u32) << 16)).collect()
}

/// The device top-k's buffers, sized for [`MAX_ROWS`] rows of [`DEVICE_CANDIDATES`].
struct TopK {
    ws: DevBuf,
    ids: DevBuf,
    vals: DevBuf,
}

impl TopK {
    fn new(vocab: usize) -> Result<Self, CudaError> {
        // the workspace is not monotone in the row count (the block plan changes with it): size it for the largest
        let ws = (1..=MAX_ROWS).map(|r| topk_workspace_bytes(r, vocab, DEVICE_CANDIDATES)).max().unwrap_or(8);
        Ok(Self {
            ws: DevBuf::zeroed(ws.max(8))?,
            ids: DevBuf::zeroed(MAX_ROWS * DEVICE_CANDIDATES * 4)?,
            vals: DevBuf::zeroed(MAX_ROWS * DEVICE_CANDIDATES * 4)?,
        })
    }

    /// The bytes these buffers hold (for the memory plan).
    fn bytes(&self) -> usize {
        self.ws.bytes() + self.ids.bytes() + self.vals.bytes()
    }
}

/// The MTP drafter and what it has not seen yet, per slot.
pub struct Drafter<'w> {
    mtp: DeviceMtp<'w>,
    /// Width of a hidden row.
    dim: usize,
    cursors: Vec<MtpCursor>,
    /// Per slot: the trunk's hidden rows (`dim` f32 each) of positions `cursors[slot].done ..` the trunk has run, and the token
    /// at each of those positions. `pending[s].len() == tokens[s].len() * dim == (trunk position - cursor.done) * dim`.
    pending: Vec<Vec<f32>>,
    tokens: Vec<Vec<u32>>,
    /// The deepest round (`params.json` `mtp.depth`).
    depth: usize,
    /// Per slot: the stream was restored from the prefix cache, so the block has not seen its prefix; it drafts nothing for the
    /// stream (the engine asks the stream's own drafter) until the slot is begun again.
    off: Vec<bool>,
    stats: DrafterStats,
}

/// What the drafter did since the boot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrafterStats {
    /// Rounds of [`mtp::draft_round`], and the proposals they made.
    pub rounds: u64,
    pub proposals: u64,
    /// Asks it could not serve because the stream's sequence was not the one it was fed (the engine then asks the stream's own
    /// drafter). Never expected: a nonzero count is a bookkeeping fault, not a cost.
    pub unmatched: u64,
    /// Committed rows fed through depth 1 outside a round (prompt chunks, a stream's rows once [`PENDING_ROWS`] wait).
    pub fed_rows: u64,
    /// Streams restored from a snapshot without the block's state (the block drafts nothing for them), and with it.
    pub restored: u64,
    pub restored_with_block: u64,
}

impl<'w> Drafter<'w> {
    pub fn new(mtp: DeviceMtp<'w>, slots: usize, depth: usize) -> Self {
        Self {
            dim: mtp::MtpOps::dim(&mtp),
            mtp,
            cursors: vec![MtpCursor::default(); slots],
            pending: vec![Vec::new(); slots],
            tokens: vec![Vec::new(); slots],
            depth: depth.clamp(1, mtp::MAX_DEPTH),
            off: vec![false; slots],
            stats: DrafterStats::default(),
        }
    }

    pub fn stats(&self) -> DrafterStats {
        self.stats
    }

    fn begin(&mut self, slot: usize) {
        self.cursors[slot] = MtpCursor::default();
        self.pending[slot].clear();
        self.tokens[slot].clear();
        self.off[slot] = false;
    }

    /// `slot` was restored from a snapshot that holds no state of the block: nothing for it until it is begun again.
    fn restored(&mut self, slot: usize) {
        self.begin(slot);
        self.off[slot] = true;
        self.stats.restored += 1;
    }

    /// The host state of `slot` for a snapshot (`None` when the block has not seen the stream's prefix).
    fn save(&self, slot: usize) -> Option<DrafterSaved> {
        (!self.off[slot]).then(|| DrafterSaved {
            done: self.cursors[slot].done,
            pending: self.pending[slot].clone(),
            tokens: self.tokens[slot].clone(),
        })
    }

    /// `slot` was restored from a snapshot that holds the block's state (its pages are copied in): the stream drafts with the block
    /// as a cold prompt's would.
    fn load(&mut self, slot: usize, saved: DrafterSaved) {
        self.begin(slot);
        self.cursors[slot].done = saved.done;
        self.pending[slot] = saved.pending;
        self.tokens[slot] = saved.tokens;
        self.stats.restored_with_block += 1;
    }

    /// The trunk ran `tokens` of `slot` (in position order) and these are its hidden rows.
    fn push(&mut self, slot: usize, tokens: &[u32], hidden: &[f32]) {
        debug_assert_eq!(hidden.len(), tokens.len() * self.dim);
        if self.off[slot] {
            return;
        }
        self.tokens[slot].extend_from_slice(tokens);
        self.pending[slot].extend_from_slice(hidden);
    }

    /// Runs depth 1 over every waiting row of `slot` but the last (whose next token is not known yet), when `at_least` rows wait.
    fn feed(&mut self, slot: usize, at_least: usize) {
        let n = self.tokens[slot].len();
        if n < at_least.max(2) {
            return;
        }
        let done = self.cursors[slot].done;
        let dim = self.dim;
        let rows: Vec<StepRow> = (0..n - 1)
            .map(|i| StepRow {
                slot,
                position: done + i,
                token: self.tokens[slot][i + 1],
                h: self.pending[slot][i * dim..(i + 1) * dim].to_vec(),
                pick: false,
            })
            .collect();
        for part in rows.chunks(MAX_ROWS) {
            mtp::step(&mut self.mtp, part);
        }
        self.cursors[slot].done = done + n - 1;
        self.stats.fed_rows += (n - 1) as u64;
        self.tokens[slot].drain(..n - 1);
        self.pending[slot].drain(..(n - 1) * dim);
    }

    /// The trunk ran `tokens` of `slot` (one prompt call) and `hidden` holds their rows: depth 1 over every waiting row but the
    /// last, on the device ([`DeviceMtp::feed_rows`]: the cache bits [`Drafter::feed`] leaves), and the last row read back to
    /// wait for its next token. `input` (a call with images): the rows the call took in, for the embedding side. Returns `false`,
    /// having done nothing, when more than one row already waits on the host (the caller then pushes and feeds through the host path).
    fn feed_call(
        &mut self,
        st: &Stream,
        slot: usize,
        tokens: &[u32],
        hidden: &DevBuf,
        input: Option<&DevBuf>,
    ) -> Result<bool, ForwardError> {
        if self.off[slot] {
            return Ok(true);
        }
        let waiting = self.tokens[slot].len();
        let n = tokens.len();
        if waiting > 1 || n == 0 {
            return Ok(false);
        }
        // each fed row reads the token after it: the waiting row's, then the call's in order
        let next: Vec<u32> = self.tokens[slot].iter().chain(tokens).skip(1).copied().collect();
        let fed = waiting + n - 1;
        let first = (waiting == 1).then_some(&self.pending[slot][..]);
        let done = self.cursors[slot].done;
        debug_assert_eq!(next.len(), fed);
        self.mtp.feed_rows(st, slot, done, &next, first, hidden, input)?;
        let mut last = vec![0u16; self.dim];
        st.sync()?;
        hidden.download_range((n - 1) * self.dim * 2, &mut last)?;
        self.cursors[slot].done = done + fed;
        self.stats.fed_rows += fed as u64;
        self.tokens[slot] = vec![tokens[n - 1]];
        self.pending[slot] = widen_bf16(&last);
        Ok(true)
    }

    /// One round for the asking streams; `positions[i]` is the trunk position of `reqs[i]`'s slot. A stream whose sequence does not
    /// match what the drafter was fed (or that has nothing to draft from) gets `None` and keeps its rows.
    fn round(&mut self, reqs: &[ProposeRequest], positions: &[usize]) -> Vec<Option<Proposal>> {
        let mut out: Vec<Option<Proposal>> = vec![None; reqs.len()];
        let mut idx = Vec::new();
        let mut jobs = Vec::new();
        for (i, (r, &pos)) in reqs.iter().zip(positions).enumerate() {
            if r.slot < self.off.len() && self.off[r.slot] {
                continue;
            }
            let len = r.tokens.len();
            let waiting = self.tokens[r.slot].len();
            let fits = len >= 2 && pos + 1 == len && self.cursors[r.slot].done + waiting == pos;
            let depth = r.max.min(self.depth).min(self.mtp.max_depth(len));
            if !fits || waiting == 0 || jobs.iter().any(|j: &DraftJob| j.slot == r.slot) {
                self.stats.unmatched += 1;
                continue;
            }
            if depth == 0 {
                continue;
            }
            idx.push(i);
            jobs.push(DraftJob { slot: r.slot, tokens: r.tokens, hidden: &self.pending[r.slot], depth });
        }
        if jobs.is_empty() {
            return out;
        }
        let props = mtp::draft_round(&mut self.mtp, &mut self.cursors, &jobs);
        self.stats.rounds += 1;
        self.stats.proposals += props.iter().filter(|p| p.is_some()).count() as u64;
        let slots: Vec<usize> = jobs.iter().map(|j| j.slot).collect();
        drop(jobs);
        for s in slots {
            self.pending[s].clear();
            self.tokens[s].clear();
        }
        for (i, p) in idx.into_iter().zip(props) {
            out[i] = p;
        }
        out
    }
}

/// A verify window between its step and its commit.
struct Window {
    slots: Vec<usize>,
    lens: Vec<usize>,
    ids: Vec<u32>,
    keep: Vec<Option<usize>>,
    /// The window's hidden rows, read before anything else ran (empty without a drafter).
    hidden: Vec<f32>,
    /// The window ran from a graph: its commit is replayed from one too.
    graphed: bool,
}

/// A fused step's window ([`Forward::spec_step`] ran it): open in the forward until `step` serves it or it is discarded.
struct Fused {
    slots: Vec<usize>,
    depth: usize,
    /// `[sampled token ; drafts]` a stream, `depth + 1` rows each, in the window's order.
    ids: Vec<u32>,
    /// Per stream, the last row the step's commit kept (its token and hidden row): a discard hands it back to the drafter.
    last_kept: Vec<(u32, Vec<f32>)>,
}

/// What the fused steps did since the boot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusedStats {
    /// Drafting rounds run as one fused step, and those whose window `step` then served.
    pub rounds: u64,
    pub served: u64,
    /// Fused windows discarded (the engine verified something else, or another call came first).
    pub discarded: u64,
    /// Drafting rounds of the block that ran the phase-one way (settle, round), and phase-one windows widened to the full depth.
    pub phase_one: u64,
    pub widened: u64,
    /// Why the phase-one rounds did not fuse: no window was open (another call, a prompt slice or a release, settled it, or the
    /// round's commit could not wait); the round asked for other streams than the window's; the window's shape (not graphed, a
    /// stream with no kept row or another depth, or one whose next full window would pass the last position it may hold); the
    /// drafter's books (rows waiting on the host, a stream with the block off).
    pub settled: u64,
    pub other_streams: u64,
    pub shape: u64,
    pub books: u64,
}

/// Why a drafting round could not run as a fused step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unfused {
    Off,
    Settled,
    OtherStreams,
    Shape,
    Books,
}

pub struct NemoChonkBackend<'w> {
    f: Forward<'w>,
    st: Stream,
    drafter: Option<Drafter<'w>>,
    slots: usize,
    /// Rows a verify window may hold (all streams together); 0: windows are refused.
    verify_rows: usize,
    /// `Backend::set_prefill_row_limit`.
    row_limit: Option<usize>,
    window: Option<Window>,
    /// The slots of the last one-row step (run by `advance`: their rows are in the state).
    advanced: Vec<usize>,
    /// The logits rows of each request of the last step (first row, rows), until the next call.
    last: Vec<(usize, usize)>,
    /// The last prompt row of each watched slot (`Backend::watch_full_rows`).
    prompt_rows: HostRows,
    topk: TopK,
    /// The prefix cache: its key namespace, its budget and the store (`with_prefix_cache`).
    prefix: Option<(u64, CacheBudget, SnapshotStore)>,
    /// Decode and verify calls replayed from CUDA graphs (`with_graphs`), and the steps that ran eagerly while graphs were on.
    graphs: Option<DecodeGraphs>,
    eager_steps: u64,
    /// The fused steps' graphs (graphs and the drafter both on, `with_fused_steps`), the open fused window, and each slot's drafts of
    /// the last round (to widen a trimmed window).
    step_graphs: Option<StepGraphs>,
    fused: Option<Fused>,
    proposed: Vec<Option<Vec<u32>>>,
    fused_stats: FusedStats,
    /// Per slot, the `prompt_logprobs` readout being collected (`Backend::score_begin` .. `take_score_records`).
    records: Vec<Option<RowRecords>>,
    /// The host copy of a readout slice's logits, reused from slice to slice: a fresh allocation of up to 128 MiB a slice would be
    /// faulted in page by page by the driver's copy (seen at up to 1.3 s a copy on a GB10 in the drafter's host path).
    score_host: Vec<f32>,
    error: Option<BackendError>,
    fatal: Option<BackendError>,
    /// The page pool's rows nobody may write again, for its tests.
    #[cfg(test)]
    frozen: Option<watch::Frozen>,
    /// Every error recorded, also those a caller took: drafting errors cost a round its drafts and nothing else, so only the log has them.
    #[cfg(test)]
    recorded: Vec<String>,
}

impl<'w> NemoChonkBackend<'w> {
    /// A backend over `f` (every slot empty) and, when the profile drafts with the model's own block, `drafter`. Windows of up to
    /// `verify_rows` rows (all streams of a step together, at most [`MAX_ROWS`]) are enabled in the forward.
    pub fn new(mut f: Forward<'w>, drafter: Option<Drafter<'w>>, verify_rows: usize) -> Result<Self, ForwardError> {
        let verify_rows = verify_rows.min(MAX_ROWS);
        if verify_rows > 0 {
            f.enable_verify(verify_rows)?;
        }
        let slots = f.slots;
        let vocab = f.vocab();
        let topk = TopK::new(vocab)?;
        Ok(Self {
            st: Stream::new()?,
            drafter,
            slots,
            verify_rows,
            row_limit: None,
            window: None,
            advanced: Vec::new(),
            last: Vec::new(),
            prompt_rows: HostRows::new(slots, RowLayout { dtype: RowDtype::F32, stride: vocab, valid: vocab }),
            topk,
            prefix: None,
            graphs: None,
            eager_steps: 0,
            step_graphs: None,
            fused: None,
            proposed: vec![None; slots],
            fused_stats: FusedStats::default(),
            records: (0..slots).map(|_| None).collect(),
            score_host: Vec::new(),
            error: None,
            fatal: None,
            #[cfg(test)]
            frozen: None,
            #[cfg(test)]
            recorded: Vec::new(),
            f,
        })
    }

    /// Device bytes this backend allocates beside the forward and the drafter (the top-k buffers).
    pub fn own_bytes(&self) -> usize {
        self.topk.bytes()
    }

    /// The width of the model's rows.
    pub fn dim(&self) -> usize {
        self.f.share.geom.dim
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    /// The drafter's counters, when there is one.
    pub fn drafter_stats(&self) -> Option<DrafterStats> {
        self.drafter.as_ref().map(Drafter::stats)
    }

    pub fn verify_rows(&self) -> usize {
        self.verify_rows
    }

    /// Turns the prefix cache on with `snapshots` snapshot slots and `pages` pages of 256 positions (every sparse-attention layer's),
    /// allocated now. `namespace` binds the index's keys to what the snapshots depend on (`serve::prefix_namespace`).
    pub fn with_prefix_cache(mut self, namespace: u64, snapshots: usize, pages: usize) -> Result<Self, ForwardError> {
        let budget = CacheBudget {
            snapshot_slots: snapshots,
            page_blocks: pages,
            snapshot_bytes: SnapshotStore::snapshot_bytes(&self.f),
            page_bytes: SnapshotStore::page_bytes(&self.f, self.drafter.as_ref().map(|d| d.mtp.kv_rows())),
        };
        if snapshots == 0 || pages == 0 {
            return Err(Self::request(format!("a prefix cache of {snapshots} snapshots and {pages} pages")));
        }
        if self.f.pooled() {
            return Err(Self::request("a prefix cache with pages of its own over a page pool".into()));
        }
        let store = SnapshotStore::new(&self.f, snapshots, pages, self.drafter.as_ref().map(|d| d.mtp.kv_rows()))?;
        self.prefix = Some((namespace, budget, store));
        Ok(self)
    }

    /// Turns the pool-page prefix cache on (`--prefix-cache pool`, `super::pool`): `budget.snapshot_slots` snapshot slots, allocated now, and
    /// no pages of its own. The forward must have been built over a pool ([`Forward::with_pages`]).
    pub fn with_pool_prefix_cache(mut self, namespace: u64, budget: CacheBudget) -> Result<Self, ForwardError> {
        crate::kvtables::refuse_own_pages(&budget).map_err(|e| Self::request(e.to_string()))?;
        if budget.snapshot_slots == 0 {
            return Err(Self::request("a prefix cache of no snapshots".into()));
        }
        let store = SnapshotStore::pooled(&self.f, budget.snapshot_slots)?;
        self.prefix = Some((namespace, budget, store));
        Ok(self)
    }

    /// Runs every decode step and verify window, and its commit, from CUDA graphs (`super::graph`): a graph is captured at a call
    /// shape's first sighting and replayed after, every bit the eager calls' (prompts run eagerly).
    pub fn with_graphs(mut self) -> Result<Self, ForwardError> {
        self.graphs = Some(DecodeGraphs::new(&self.f)?);
        if self.drafter.is_some() {
            self.step_graphs = Some(StepGraphs::new()?);
        }
        Ok(self)
    }

    /// Turns the fused speculative steps off (`false`) or back on (with graphs and the drafter): the phase-one path alone, for
    /// comparisons.
    pub fn set_fused_steps(&mut self, on: bool) -> Result<(), ForwardError> {
        self.try_settle()?;
        self.step_graphs = if on && self.graphs.is_some() && self.drafter.is_some() { Some(StepGraphs::new()?) } else { None };
        Ok(())
    }

    /// The fused steps' counters.
    pub fn fused_stats(&self) -> FusedStats {
        self.fused_stats
    }

    /// Whether a window may be fused with the next round: graphs, the drafter and the fused steps on, and no probe.
    fn fusing(&self) -> bool {
        self.step_graphs.is_some() && self.graphs.is_some() && self.drafter.is_some() && !self.f.probing()
    }

    /// Device bytes the prefix cache's store holds (0 without one).
    pub fn prefix_bytes(&self) -> u64 {
        self.prefix.as_ref().map_or(0, |p| p.2.bytes())
    }

    /// A slice that ends at the first of `cuts` inside it, and a snapshot there.
    fn try_slice_cuts(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> Result<CutStep, ForwardError> {
        let (end, parts) = self.slice_plan(prompt, images, done, cuts)?;
        if done == 0 {
            self.begin(slot)?;
        } else {
            self.check_slot(slot)?;
        }
        if self.f.position(slot) != done {
            return Err(Self::request(format!("slot {slot} holds {} rows; the slice starts at {done}", self.f.position(slot))));
        }
        let want = (end == prompt.len()).then_some(candidates);
        let row = self.prompt_call(slot, &prompt[done..end], want, &parts)?;
        let mut captured = Vec::new();
        if cuts.contains(&end) {
            if let Some((_, _, store)) = self.prefix.as_mut() {
                if let Some(s) = self.f.snapshot(&self.st, slot, store)? {
                    if let Some((d, v)) = self.drafter.as_ref().and_then(|d| d.save(slot).map(|v| (d, v))) {
                        if let Err(e) = store.save_mtp(&self.st, &d.mtp, slot, &s, v) {
                            self.f.release_snapshot(store, &s).expect("taken from this store just now");
                            return Err(e);
                        }
                    }
                    captured.push(Captured { len: end, handle: PrefixHandle { snap: s.snap, pages: s.pages } });
                }
            }
            #[cfg(test)]
            captured.iter().for_each(|c| self.freeze(c));
        }
        Ok(CutStep { step: PrefillStep { done: end, row }, captured })
    }

    fn try_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), ForwardError> {
        self.begin(slot)?;
        let Some((_, _, store)) = self.prefix.as_ref() else {
            return Err(Self::request("this backend has no prefix cache".into()));
        };
        let s = Snapshot { snap: handle.snap, pages: handle.pages.clone() };
        let copies = self.f.restore(&self.st, slot, store, &s, len)?;
        if let Some(d) = self.drafter.as_mut() {
            match store.load_mtp(&self.st, &mut d.mtp, slot, &s, &copies)? {
                Some(saved) => d.load(slot, saved),
                None => d.restored(slot),
            }
        }
        Ok(())
    }

    fn dead(&self) -> bool {
        self.fatal.is_some()
    }

    fn record(&mut self, what: &str, e: &ForwardError) {
        let fatal = matches!(e, ForwardError::Cuda(_)) || self.f.poisoned;
        self.record_msg(format!("{what}: {e}"), fatal);
    }

    fn record_msg(&mut self, message: String, fatal: bool) {
        eprintln!("rexl3 level={} event=backend_error family=nemochonk {message}", if fatal { "fatal" } else { "error" });
        #[cfg(test)]
        self.recorded.push(message.clone());
        if fatal {
            self.fatal.get_or_insert(BackendError::fatal(message));
        } else if self.error.is_none() {
            self.error = Some(BackendError::retryable(message));
        }
    }

    fn request(why: String) -> ForwardError {
        ForwardError::Shape(why)
    }

    fn check_slot(&self, slot: usize) -> Result<(), ForwardError> {
        if slot >= self.slots {
            return Err(Self::request(format!("slot {slot} of {}", self.slots)));
        }
        Ok(())
    }

    /// Runs `f` and turns a panic (the drafter's device half reports a device failure by panicking) into a fatal error.
    fn guarded<T>(&mut self, what: &str, f: impl FnOnce(&mut Self) -> T) -> Option<T> {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(self))) {
            Ok(v) => Some(v),
            Err(p) => {
                let msg = p
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "a panic with no message".into());
                self.record_msg(format!("{what}: the drafter failed: {msg}"), true);
                None
            }
        }
    }

    /// The hidden rows `0..rows` of the last trunk call, as f32 (only when a drafter reads them).
    fn hidden_rows(&self, rows: usize) -> Result<Vec<f32>, ForwardError> {
        if self.drafter.is_none() {
            return Ok(Vec::new());
        }
        self.st.sync()?;
        let mut raw = vec![0u16; rows * self.f.share.geom.dim];
        self.f.hidden().download_range(0, &mut raw)?;
        Ok(widen_bf16(&raw))
    }

    /// [`NemoChonkBackend::try_settle`] for the call `what`; `false` when it failed. That is fatal whatever the error: the
    /// forward takes no other call before this commit, and the same commit would fail again.
    fn settle(&mut self, what: &str) -> bool {
        let done = self.try_settle();
        if let Err(e) = &done {
            self.record_msg(format!("{what}: settling the last window: {e}"), true);
        }
        done.is_ok()
    }

    /// Settles an open window: one commit for every sequence in it, keep 0 for a sequence the engine did not commit.
    fn try_settle(&mut self) -> Result<(), ForwardError> {
        if self.fused.is_some() {
            self.discard_fused()?;
        }
        let Some(w) = self.window.take() else { return Ok(()) };
        let keep: Vec<usize> = w.keep.iter().map(|k| k.unwrap_or(0)).collect();
        match self.graphs.as_mut() {
            Some(g) if w.graphed => self.f.commit_graphed(g, &self.st, &keep)?,
            _ => self.f.commit(&self.st, &keep)?,
        }
        if let Some(d) = self.drafter.as_mut() {
            let (mut base, dim) = (0, d.dim);
            for ((&slot, &n), &k) in w.slots.iter().zip(&w.lens).zip(&keep) {
                d.push(slot, &w.ids[base..base + k], &w.hidden[base * dim..(base + k) * dim]);
                base += n;
            }
        }
        if self.drafter.is_some() {
            let slots = w.slots.clone();
            self.guarded("feeding the drafter", |b| {
                let d = b.drafter.as_mut().expect("checked");
                for s in slots {
                    d.feed(s, PENDING_ROWS);
                }
            });
        }
        Ok(())
    }

    /// The keeps and the depth when the recorded window can be fused with this round's drafting (module doc): the window ran from a
    /// graph and every keep is in; the round asks for exactly its streams, in its order; each stream's window was the block's full
    /// depth and the block has seen every row before it, and the next window of that depth fits every stream's context window (a stream
    /// at its last rows is drafted by the phase-one path, as deep as fits); an `Err` leaves the round to the phase-one path.
    fn fuse_plan(&self, reqs: &[ProposeRequest]) -> Result<(Vec<usize>, usize), Unfused> {
        let d = match self.drafter.as_ref() {
            Some(d) if self.fusing() && !self.dead() => d,
            _ => return Err(Unfused::Off),
        };
        let w = self.window.as_ref().ok_or(Unfused::Settled)?;
        if reqs.len() != w.slots.len() || reqs.iter().zip(&w.slots).any(|(r, &slot)| r.slot != slot) {
            return Err(Unfused::OtherStreams);
        }
        let keep: Vec<usize> = w.keep.iter().copied().collect::<Option<_>>().ok_or(Unfused::Shape)?;
        let depth = w.lens[0].checked_sub(1).ok_or(Unfused::Shape)?;
        if !w.graphed || depth == 0 || w.lens.iter().any(|&n| n != depth + 1) {
            return Err(Unfused::Shape);
        }
        for ((r, &k), &slot) in reqs.iter().zip(&keep).zip(&w.slots) {
            let pos = self.f.position(slot);
            if k == 0 || r.max == 0 || r.tokens.len() != pos + k + 1 || d.depth.min(d.mtp.max_depth(r.tokens.len())) != depth {
                return Err(Unfused::Shape);
            }
            // the step verifies the last token and `depth` drafts after it, at positions `pos + k ..= pos + k + depth`
            if r.tokens.len() + depth > self.f.window {
                return Err(Unfused::Shape);
            }
            if d.off[slot] || !d.pending[slot].is_empty() || d.cursors[slot].done != pos {
                return Err(Unfused::Books);
            }
        }
        Ok((keep, depth))
    }

    /// One fused step ([`Forward::spec_step`]): the recorded window's commit, the block's drafts for `reqs` and the window over
    /// them, which stays open for `step`. The drafts, cut to what each stream asked for.
    fn fused_round(
        &mut self,
        reqs: &[ProposeRequest],
        keep: Vec<usize>,
        depth: usize,
    ) -> Result<Vec<Option<Proposal>>, ForwardError> {
        let w = self.window.take().expect("checked by fuse_plan");
        let mut last_kept = Vec::with_capacity(reqs.len());
        let (mut base, dim) = (0, self.f.share.geom.dim);
        for (&n, &k) in w.lens.iter().zip(&keep) {
            let r = base + k - 1;
            last_kept.push((w.ids[r], w.hidden[r * dim..(r + 1) * dim].to_vec()));
            base += n;
        }
        let jobs: Vec<StepJob> = reqs.iter().map(|r| StepJob { slot: r.slot, tokens: r.tokens, depth }).collect();
        let (g, sg, d) = (
            self.graphs.as_mut().expect("checked by fuse_plan"),
            self.step_graphs.as_mut().expect("checked by fuse_plan"),
            self.drafter.as_mut().expect("checked by fuse_plan"),
        );
        let shape = match self.f.spec_step(g, sg, &mut d.mtp, &mut d.cursors, &self.st, &keep, &jobs) {
            Ok(shape) => shape,
            Err(e) => {
                // a refusal reopens the window: it settles as recorded
                self.window = Some(w);
                return Err(e);
            }
        };
        self.st.sync()?;
        let props = d.mtp.proposals(&shape)?;
        let ids = d.mtp.window_tokens(&shape)?;
        d.stats.rounds += 1;
        d.stats.proposals += props.len() as u64;
        let mut out = Vec::with_capacity(reqs.len());
        for (r, mut p) in reqs.iter().zip(props) {
            self.proposed[r.slot] = Some(p.tokens.clone());
            p.tokens.truncate(r.max);
            p.margin.truncate(r.max);
            out.push(Some(p));
        }
        self.fused = Some(Fused { slots: w.slots, depth, ids, last_kept });
        self.fused_stats.rounds += 1;
        Ok(out)
    }

    /// Whether `step(reqs)` verifies the open fused window or a prefix of each stream's rows (module doc).
    fn fused_matches(&self, reqs: &[RowRequest]) -> bool {
        let Some(fz) = self.fused.as_ref() else { return false };
        reqs.len() == fz.slots.len()
            && reqs.iter().zip(&fz.slots).enumerate().all(|(j, (q, &slot))| {
                let (n, at) = (q.tokens.len(), j * (fz.depth + 1));
                q.slot == slot
                    && (1..=fz.depth + 1).contains(&n)
                    && q.first_position == self.f.position(slot) as u64
                    && q.tokens[..] == fz.ids[at..at + n]
            })
    }

    /// Serves the open fused window to `step(reqs)` (it matched): its rows' candidates, and the window kept for the commits.
    fn serve_fused(&mut self, reqs: &[RowRequest], candidates: usize) -> Result<Vec<Vec<RowOutput>>, ForwardError> {
        let fz = self.fused.take().expect("checked by fused_matches");
        self.last.clear();
        self.advanced.clear();
        let width = fz.depth + 1;
        let streams = fz.slots.len();
        let hidden = self.hidden_rows(streams * width)?;
        let mut out = Vec::with_capacity(reqs.len());
        for (j, q) in reqs.iter().enumerate() {
            let n = q.tokens.len();
            out.push(self.candidates(j * width, n, candidates)?);
            self.last.push((j * width, n));
        }
        self.window = Some(Window {
            slots: fz.slots,
            lens: vec![width; streams],
            ids: fz.ids,
            keep: vec![None; streams],
            hidden,
            graphed: true,
        });
        self.fused_stats.served += 1;
        Ok(out)
    }

    /// Discards the open fused window: a commit of no rows (nothing moves) and the drafter's books as the step's commit alone left
    /// them, the last kept row of each stream waiting on the host again and the block's cursor one row back, so that the next
    /// round drafts as the phase-one round does.
    fn discard_fused(&mut self) -> Result<(), ForwardError> {
        let Some(fz) = self.fused.take() else { return Ok(()) };
        let g = self.graphs.as_mut().expect("a fused window runs with graphs");
        self.f.commit_graphed(g, &self.st, &vec![0; fz.slots.len()])?;
        if let Some(d) = self.drafter.as_mut() {
            for (&slot, (token, hidden)) in fz.slots.iter().zip(&fz.last_kept) {
                d.cursors[slot].truncate(self.f.position(slot));
                d.pending[slot].clear();
                d.tokens[slot].clear();
                d.push(slot, &[*token], hidden);
            }
        }
        self.fused_stats.discarded += 1;
        Ok(())
    }

    /// The settle every call that is not a commit starts with; `false` when the call must not run (the backend has failed).
    fn enter(&mut self, what: &str) -> bool {
        self.last.clear();
        self.advanced.clear();
        // feeding the drafter a settled window's rows may end the backend too
        !self.dead() && self.settle(what) && !self.dead()
    }

    /// The candidates of logits rows `first..first + rows` of the last trunk call.
    fn candidates(&mut self, first: usize, rows: usize, count: usize) -> Result<Vec<RowOutput>, ForwardError> {
        let vocab = self.f.vocab();
        let count = count.min(vocab);
        if count == 0 {
            return Err(Self::request("a step that asks for no candidates".into()));
        }
        let logits = self.f.logits();
        if (first + rows) * vocab * 4 > logits.bytes() {
            return Err(Self::request(format!("rows {first}..{} of a logits buffer of {} bytes", first + rows, logits.bytes())));
        }
        if count > DEVICE_CANDIDATES {
            self.st.sync()?;
            let mut out = Vec::with_capacity(rows);
            let mut row = vec![0f32; vocab];
            for r in first..first + rows {
                logits.download_range(r * vocab * 4, &mut row)?;
                out.push(host_top(&row, count));
            }
            return Ok(out);
        }
        // SAFETY: rows `first..first + rows` lie inside the logits buffer (checked above); the workspace and the outputs were sized
        // for MAX_ROWS rows of DEVICE_CANDIDATES (the workspace for the largest of every row count), and `rows <= MAX_ROWS`.
        unsafe {
            topk_f32_raw(
                logits.ptr_at(first * vocab * 4) as *const _,
                rows,
                vocab,
                count,
                self.topk.ws.ptr(),
                self.topk.ws.bytes(),
                self.topk.ids.ptr(),
                self.topk.vals.ptr(),
                &self.st,
            )?;
        }
        self.st.sync()?;
        let mut ids = vec![0i32; rows * count];
        let mut vals = vec![0f32; rows * count];
        self.topk.ids.download_range(0, &mut ids)?;
        self.topk.vals.download_range(0, &mut vals)?;
        Ok((0..rows)
            .map(|r| RowOutput {
                ids: ids[r * count..(r + 1) * count].iter().map(|&x| x as u32).collect(),
                values: vals[r * count..(r + 1) * count].to_vec(),
            })
            .collect())
    }

    /// Empties `slot` for a prompt that starts at position 0.
    fn begin(&mut self, slot: usize) -> Result<(), ForwardError> {
        self.check_slot(slot)?;
        #[cfg(test)]
        self.thaw_slot(slot);
        self.f.reset_slot(&self.st, slot)?;
        if let Some(d) = self.drafter.as_mut() {
            d.begin(slot);
        }
        self.prompt_rows.forget(slot);
        Ok(())
    }

    /// One trunk call over `tokens` of `slot`'s prompt at the slot's position; the drafter takes the rows. Returns the candidates of
    /// the call's last row when `want` asks for them.
    fn prompt_call(
        &mut self,
        slot: usize,
        tokens: &[u32],
        want: Option<usize>,
        images: &[ImagePart<'_>],
    ) -> Result<Option<RowOutput>, ForwardError> {
        // the head on the last row only, and only when the call's row is asked for (its logits at row 0)
        let head = if want.is_some() { Head::Last } else { Head::Skip };
        self.f.advance_images(&self.st, tokens, &[tokens.len()], &[slot], head, images)?;
        let n = tokens.len();
        if !images.is_empty() && self.drafter.as_ref().is_some_and(|d| d.tokens[slot].len() > 1) {
            // the host path knows tokens only: the rows that wait there (text) are fed first, all but the last, so the image's rows
            // take the device path
            self.guarded("feeding the drafter", |b| b.drafter.as_mut().expect("checked").feed(slot, 2));
            if self.dead() {
                return Err(Self::request("the drafter failed".into()));
            }
        }
        if self.drafter.is_some() {
            let on_device = {
                let input = (!images.is_empty()).then(|| self.f.input_rows());
                let d = self.drafter.as_mut().expect("checked");
                d.feed_call(&self.st, slot, tokens, self.f.hidden(), input)?
            };
            if !on_device {
                let hidden = self.hidden_rows(n)?;
                self.drafter.as_mut().expect("checked").push(slot, tokens, &hidden);
                self.guarded("feeding the drafter", |b| b.drafter.as_mut().expect("checked").feed(slot, 2));
            }
            if self.dead() {
                return Err(Self::request("the drafter failed".into()));
            }
        }
        let Some(count) = want else { return Ok(None) };
        let row = self.candidates(0, 1, count)?.pop().expect("one row");
        let logits = self.f.logits();
        self.prompt_rows.keep(slot, 0, logits, 0, &self.st)?;
        Ok(Some(row))
    }

    /// Where the slice of `prompt` that starts at `done` ends, and the image rows it takes; every refusal of a slice's prompt or images.
    fn slice_plan<'a>(
        &self,
        prompt: &[u32],
        images: &'a [ImageSpan],
        done: usize,
        cuts: &[usize],
    ) -> Result<(usize, Vec<ImagePart<'a>>), ForwardError> {
        if done >= prompt.len() {
            return Err(Self::request(format!("a slice at {done} of a prompt of {} tokens", prompt.len())));
        }
        let end = vision_serve::slice_end(done, prompt.len(), self.slice_rows(), cuts);
        Ok((end, vision_serve::image_parts(prompt, images, self.dim(), done, end)?))
    }

    /// The image rows the slice of `prompt` at `done` takes, read back for the other ranks of a group.
    pub fn slice_images(
        &self,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        cuts: &[usize],
    ) -> Result<Vec<vision_serve::SliceImage>, ForwardError> {
        let (end, _) = self.slice_plan(prompt, images, done, cuts)?;
        vision_serve::slice_images(prompt, images, self.dim(), done, end)
    }

    /// Rows of one prefill call.
    fn slice_rows(&self) -> usize {
        let most = self.f.call_rows();
        self.row_limit.unwrap_or(most).clamp(1, most)
    }

    fn try_prefill(&mut self, slot: usize, start: usize, tokens: &[u32], candidates: usize) -> Result<RowOutput, ForwardError> {
        if tokens.is_empty() {
            return Err(Self::request("an empty prefill".into()));
        }
        if start == 0 {
            self.begin(slot)?;
        } else {
            self.check_slot(slot)?;
        }
        if self.f.position(slot) != start {
            return Err(Self::request(format!(
                "slot {slot} holds {} rows; the prefill starts at {start}",
                self.f.position(slot)
            )));
        }
        let rows = self.slice_rows();
        let mut last = None;
        for (i, part) in tokens.chunks(rows).enumerate() {
            let is_last = (i + 1) * rows >= tokens.len();
            last = self.prompt_call(slot, part, is_last.then_some(candidates), &[])?;
        }
        Ok(last.expect("the last call asked for its row"))
    }

    fn try_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> Result<PrefillStep, ForwardError> {
        let (end, parts) = self.slice_plan(prompt, images, done, &[])?;
        if done == 0 {
            self.begin(slot)?;
        } else {
            self.check_slot(slot)?;
        }
        if self.f.position(slot) != done {
            return Err(Self::request(format!("slot {slot} holds {} rows; the slice starts at {done}", self.f.position(slot))));
        }
        let want = (end == prompt.len()).then_some(candidates);
        let row = self.prompt_call(slot, &prompt[done..end], want, &parts)?;
        Ok(PrefillStep { done: end, row })
    }

    /// One slice of a `prompt_logprobs` readout: the trunk call a prompt slice makes (the drafter is not fed: the engine releases
    /// the slot after it), then every row's records; the last slice also returns the last row's logits.
    fn try_score_slice(&mut self, slot: usize, prompt: &[u32], done: usize) -> Result<ScoreStep, ForwardError> {
        if done >= prompt.len() {
            return Err(Self::request(format!("a readout slice at {done} of a prompt of {} tokens", prompt.len())));
        }
        if done == 0 {
            self.begin(slot)?;
        } else {
            self.check_slot(slot)?;
        }
        if self.f.position(slot) != done {
            return Err(Self::request(format!(
                "slot {slot} holds {} rows; the readout slice starts at {done}",
                self.f.position(slot)
            )));
        }
        // every row's logits: calls of at most MAX_ROWS rows
        let end = (done + self.slice_rows().min(MAX_ROWS)).min(prompt.len());
        self.f.advance(&self.st, &prompt[done..end], &[end - done], &[slot])?;
        self.st.sync()?;
        let (rows, vocab) = (end - done, self.f.vocab());
        let mut host = std::mem::take(&mut self.score_host);
        if host.len() < rows * vocab {
            host.resize(rows * vocab, 0.0);
        }
        let logits = &mut host[..rows * vocab];
        let read = self.f.logits().download_range(0, logits);
        let out = read.map_err(ForwardError::from).and_then(|_| {
            let chosen: Vec<Option<u32>> = (done..end).map(|i| prompt.get(i + 1).copied()).collect();
            let rec = self.records[slot].as_mut().ok_or_else(|| Self::request("no readout was begun in this slot".into()))?;
            push_row_records(rec, logits, vocab, &chosen);
            let row = (end == prompt.len()).then(|| logits[(rows - 1) * vocab..].to_vec());
            Ok(ScoreStep { done: end, row, captured: Vec::new() })
        });
        self.score_host = host;
        out
    }

    fn try_step(&mut self, reqs: &[RowRequest], candidates: usize) -> Result<Vec<Vec<RowOutput>>, ForwardError> {
        let mut ids = Vec::new();
        let mut lens = Vec::with_capacity(reqs.len());
        let mut slots = Vec::with_capacity(reqs.len());
        for (i, q) in reqs.iter().enumerate() {
            self.check_slot(q.slot)?;
            if q.tokens.is_empty() {
                return Err(Self::request(format!("request {i} has no rows")));
            }
            if slots.contains(&q.slot) {
                return Err(Self::request(format!("slot {} is named twice in one step", q.slot)));
            }
            if self.f.position(q.slot) as u64 != q.first_position {
                return Err(Self::request(format!(
                    "slot {} holds {} rows; the step starts at {}",
                    q.slot,
                    self.f.position(q.slot),
                    q.first_position
                )));
            }
            ids.extend_from_slice(&q.tokens);
            lens.push(q.tokens.len());
            slots.push(q.slot);
        }
        let rows = ids.len();
        if rows > MAX_ROWS {
            return Err(Self::request(format!("a step of {rows} rows; a call takes at most {MAX_ROWS}")));
        }
        let graphed = self.graphs.is_some() && !self.f.probing();
        if self.graphs.is_some() && !graphed {
            self.eager_steps += 1;
        }
        if lens.iter().all(|&n| n == 1) {
            match self.graphs.as_mut().filter(|_| graphed) {
                Some(g) => self.f.advance_graphed(g, &self.st, &ids, &lens, &slots)?,
                None => self.f.advance(&self.st, &ids, &lens, &slots)?,
            }
            if self.drafter.is_some() {
                let hidden = self.hidden_rows(rows)?;
                let d = self.drafter.as_mut().expect("checked");
                for (k, &s) in slots.iter().enumerate() {
                    d.push(s, &ids[k..k + 1], &hidden[k * d.dim..(k + 1) * d.dim]);
                }
                let fed = slots.clone();
                self.guarded("feeding the drafter", |b| {
                    let d = b.drafter.as_mut().expect("checked");
                    for s in fed {
                        d.feed(s, PENDING_ROWS);
                    }
                });
            }
            self.advanced = slots;
        } else {
            if rows > self.verify_rows {
                return Err(Self::request(format!("a window of {rows} rows; this backend verifies up to {}", self.verify_rows)));
            }
            // a stream whose drafts the engine trimmed is verified at the block's full depth when the fused steps are on, so that
            // the next round can fuse (the rows are causal: the engine's rows are the wider window's first rows, every bit)
            let mut fwd = (ids.clone(), lens.clone());
            if graphed && self.fusing() {
                let (mut wide, mut wlens) = (Vec::with_capacity(rows), Vec::with_capacity(lens.len()));
                for q in reqs {
                    let mut t = q.tokens.clone();
                    if let Some(p) = self.proposed[q.slot].as_ref() {
                        if t.len() <= p.len() && t[1..] == p[..t.len() - 1] {
                            t.extend_from_slice(&p[t.len() - 1..]);
                        }
                    }
                    wlens.push(t.len());
                    wide.extend(t);
                }
                if wide.len() > rows && wide.len() <= self.verify_rows {
                    self.fused_stats.widened += 1;
                    fwd = (wide, wlens);
                }
            }
            let (ids, wlens) = fwd;
            let graphs = self.graphs.as_mut().filter(|_| graphed);
            match graphs {
                Some(g) => self.f.verify_graphed(g, &self.st, &ids, &wlens, &slots)?,
                None => self.f.verify(&self.st, &ids, &wlens, &slots)?,
            }
            let hidden = self.hidden_rows(ids.len())?;
            let keep = vec![None; slots.len()];
            let mut out = Vec::with_capacity(reqs.len());
            let mut at = 0;
            for (&n, &wn) in lens.iter().zip(&wlens) {
                out.push(self.candidates(at, n, candidates)?);
                self.last.push((at, n));
                at += wn;
            }
            self.window = Some(Window { slots, lens: wlens, ids, keep, hidden, graphed });
            return Ok(out);
        }
        let all = self.candidates(0, rows, candidates)?;
        let mut out = Vec::with_capacity(reqs.len());
        let mut at = 0;
        for &n in &lens {
            self.last.push((at, n));
            out.push(all[at..at + n].to_vec());
            at += n;
        }
        Ok(out)
    }

    /// Records `keep` for `slot` of the last step; settles the window when every sequence of it has its keep.
    fn record_keep(&mut self, slot: usize, keep: usize) -> Result<(), ForwardError> {
        if let Some(w) = self.window.as_mut() {
            if let Some(i) = w.slots.iter().position(|&s| s == slot) {
                if keep > w.lens[i] {
                    return Err(Self::request(format!("slot {slot} keeps {keep} of its {} rows", w.lens[i])));
                }
                w.keep[i] = Some(keep);
                return Ok(());
            }
        }
        if self.advanced.contains(&slot) {
            return if keep == 1 {
                Ok(())
            } else {
                Err(Self::request(format!("slot {slot} keeps {keep} of a one-row step, whose row is already in the state")))
            };
        }
        Err(Self::request(format!("slot {slot} was not in the last step")))
    }

    fn window_complete(&self) -> bool {
        self.window.as_ref().is_some_and(|w| w.keep.iter().all(Option::is_some))
    }
}

impl Backend for NemoChonkBackend<'_> {
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> gb_engine::RowLimit {
        self.row_limit = rows;
        gb_engine::RowLimit::Applied
    }
    fn step_budget(&self) -> gb_engine::StepBudgetSource {
        gb_engine::StepBudgetSource::BORROWED_GB10_QWEN
    }
    fn quiesce(&mut self) -> Result<(), String> {
        if !self.dead() {
            self.try_settle().map_err(|e| e.to_string())?;
        }
        self.st.sync().map_err(|e| e.to_string())
    }
    /// The teacher-forced readout (`prompt_logprobs`): each slice is one trunk call, as a prompt slice is, and every row of it is
    /// reduced to its records on the host ([`push_row_records`], the engine's own reduction). Last-row scoring is not served.
    fn score_rows_supported(&self) -> bool {
        true
    }
    fn score_begin(&mut self, slot: usize, all_rows: bool) {
        let k = RECORD_TOP.min(self.f.vocab());
        if let Some(r) = self.records.get_mut(slot) {
            *r = all_rows.then(|| RowRecords::new(k));
        }
    }
    fn take_score_records(&mut self, slot: usize) -> Option<RowRecords> {
        self.records.get_mut(slot).and_then(Option::take)
    }
    fn score_slice(&mut self, slot: usize, prompt: &[u32], done: usize, _cuts: &[usize]) -> Result<ScoreStep, BackendError> {
        if !self.records.get(slot).is_some_and(Option::is_some) {
            return Err(gb_engine::score::unsupported_backend());
        }
        if !self.enter("prompt readout") {
            self.records[slot] = None;
            return Err(BackendError::retryable("nemochonk prompt readout: the backend has failed".to_string()));
        }
        self.try_score_slice(slot, prompt, done).map_err(|e| {
            // a failed readout fails this request alone: its records go, the engine releases the slot
            self.records[slot] = None;
            if matches!(e, ForwardError::Cuda(_)) {
                self.record(&format!("prompt readout of slot {slot}"), &e);
            }
            BackendError::retryable(format!("nemochonk prompt readout of slot {slot}: {e}"))
        })
    }
    fn vocab_size(&self) -> usize {
        self.f.vocab()
    }
    fn full_rows(&self) -> FullRows {
        FullRows::Readable
    }
    fn full_row(&mut self, at: RowAt) -> FullRow {
        let got = match at {
            RowAt::Step { req, row } => match self.last.get(req) {
                Some(&(first, n)) if row < n => {
                    let vocab = self.f.vocab();
                    self.st
                        .sync()
                        .and_then(|_| {
                            read_row(
                                self.f.logits(),
                                first + row,
                                RowLayout { dtype: RowDtype::F32, stride: vocab, valid: vocab },
                            )
                        })
                        .map_err(|e| e.to_string())
                }
                _ => Err(format!("row {row} of request {req} is not in the last step")),
            },
            RowAt::Prefill { slot } => self.prompt_rows.get(slot, 0),
        };
        crate::full_row::answer("nemochonk", "nemochonk: this row is not held", at, got)
    }
    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        self.prompt_rows.watch(slot, on);
    }
    fn take_error(&mut self) -> Option<BackendError> {
        self.fatal.clone().or_else(|| self.error.take())
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        if !self.enter("prefill") {
            return nan_row(candidates);
        }
        match self.try_prefill(slot, start as usize, tokens, candidates) {
            Ok(r) => r,
            Err(e) => {
                self.record(&format!("prefill of slot {slot}"), &e);
                nan_row(candidates)
            }
        }
    }
    /// Every row of cells ends with a token of its own.
    fn image_span_tokens(&self, merged: (usize, usize)) -> usize {
        vision_serve::span_tokens(merged)
    }
    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        if images.is_empty() {
            return self.prefill(slot, start, tokens, candidates);
        }
        if start != 0 {
            self.record_msg(format!("prefill of slot {slot}: a prompt with images is prefilled from its start"), false);
            return nan_row(candidates);
        }
        vision_serve::prefill_by_slices(|done| self.prefill_slice(slot, tokens, images, done, candidates))
    }
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        let failed = PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) };
        if !self.enter("prefill") {
            return failed;
        }
        match self.try_slice(slot, prompt, images, done, candidates) {
            Ok(s) => s,
            Err(e) => {
                self.record(&format!("prefill of slot {slot}"), &e);
                failed
            }
        }
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let nans = || reqs.iter().map(|q| q.tokens.iter().map(|_| nan_row(candidates)).collect()).collect();
        if candidates > 0 && !self.dead() && self.fused_matches(reqs) {
            let served = self.serve_fused(reqs, candidates);
            self.proposed.iter_mut().for_each(|p| *p = None);
            return match served {
                Ok(o) => o,
                Err(e) => {
                    self.last.clear();
                    self.record("step (a fused window)", &e);
                    nans()
                }
            };
        }
        if !self.enter("step") {
            return nans();
        }
        let stepped = self.try_step(reqs, candidates);
        self.proposed.iter_mut().for_each(|p| *p = None);
        match stepped {
            Ok(o) => o,
            Err(e) => {
                self.last.clear();
                self.advanced.clear();
                self.record("step", &e);
                nans()
            }
        }
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        if self.dead() {
            return;
        }
        if let Err(e) = self.record_keep(slot, keep) {
            self.record(&format!("commit of slot {slot}"), &e);
            return;
        }
        if self.window_complete() {
            self.settle(&format!("commit of slot {slot}"));
        }
    }
    fn commit_many(&mut self, commits: &[(usize, usize)]) -> Vec<Option<BackendError>> {
        let mut answers: Vec<Option<BackendError>> = Vec::with_capacity(commits.len());
        for &(slot, keep) in commits {
            if self.dead() {
                answers.push(None);
                continue;
            }
            answers
                .push(self.record_keep(slot, keep).err().map(|e| BackendError::retryable(format!("commit of slot {slot}: {e}"))));
        }
        // the round's commits are all here: the streams it does not name finished and are released next (keep 0). A window the
        // next round can fuse waits for it: every other call settles it first
        let defer = self.fusing() && self.window_complete() && self.window.as_ref().is_some_and(|w| w.graphed);
        if !self.dead() && !defer {
            self.settle("commit");
        }
        answers
    }
    fn release(&mut self, slot: usize) {
        let entered = self.enter("release");
        if !self.dead() {
            // over a page pool the slot's pages are the next request's, or an entry's alone
            #[cfg(test)]
            self.thaw_slot(slot);
            self.f.free_slot(slot);
        }
        if !entered {
            return;
        }
        if slot < self.slots {
            if let Some(d) = self.drafter.as_mut() {
                d.begin(slot);
            }
        }
        // the slot's next request says for itself whether it reads full rows
        self.prompt_rows.watch(slot, false);
    }
    fn draft_batch(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        self.proposed.iter_mut().for_each(|p| *p = None);
        if self.drafter.is_none() || reqs.is_empty() {
            return vec![None; reqs.len()];
        }
        let plan = self.fuse_plan(reqs);
        if let Ok((keep, depth)) = plan {
            self.last.clear();
            self.advanced.clear();
            return match self.fused_round(reqs, keep, depth) {
                Ok(p) => p,
                Err(e) => {
                    self.record("drafting (a fused step)", &e);
                    vec![None; reqs.len()]
                }
            };
        }
        if !self.enter("drafting") {
            return vec![None; reqs.len()];
        }
        let positions: Vec<usize> =
            reqs.iter().map(|r| if r.slot < self.slots { self.f.position(r.slot) } else { usize::MAX }).collect();
        // the round's rows run up to its depth past the trunk's position: over a page pool they need their pages first
        let depth = self.drafter.as_ref().map_or(0, |d| d.depth);
        let want: Vec<(usize, usize)> = reqs
            .iter()
            .zip(&positions)
            .filter(|(r, _)| r.slot < self.slots)
            .map(|(r, &p)| (r.slot, p + r.max.min(depth)))
            .collect();
        if let Err(e) = self.f.reserve(&self.st, &want) {
            self.record("drafting: the pages of the round", &e);
            return vec![None; reqs.len()];
        }
        let out = self
            .guarded("drafting", |b| b.drafter.as_mut().expect("checked").round(reqs, &positions))
            .unwrap_or_else(|| vec![None; reqs.len()]);
        let s = &mut self.fused_stats;
        match plan {
            Err(Unfused::Off) | Ok(_) => {}
            Err(why) => {
                s.phase_one += 1;
                *match why {
                    Unfused::Settled => &mut s.settled,
                    Unfused::OtherStreams => &mut s.other_streams,
                    Unfused::Shape => &mut s.shape,
                    _ => &mut s.books,
                } += 1;
            }
        }
        for (r, p) in reqs.iter().zip(&out) {
            if let (Some(p), true) = (p, r.slot < self.slots) {
                self.proposed[r.slot] = Some(p.tokens.clone());
            }
        }
        out
    }
    fn graph_counters(&self) -> gb_engine::GraphTelemetry {
        let Some(g) = self.graphs.as_ref().map(|g| &g.calls) else { return gb_engine::GraphTelemetry::NoGraphs };
        let mut c = gb_engine::GraphCounters {
            replays: g.replays as u64,
            captures: g.captures as u64,
            eager_windows: self.eager_steps + g.direct as u64,
            capture_failures: g.refused.len() as u64,
            evictions: g.evictions(),
            capture_ms: g.capture_time.as_secs_f64() * 1e3,
            // the block's rounds that ran the phase-one way
            draft_eager: self.fused_stats.phase_one,
            ..Default::default()
        };
        if let Some(steps) = self.step_graphs.as_ref().map(|sg| &sg.calls) {
            c.draft_replays = steps.replays as u64;
            c.draft_captures = steps.captures as u64;
            c.draft_eager += steps.direct as u64;
            c.capture_failures += steps.refused.len() as u64;
            c.evictions += steps.evictions();
        }
        gb_engine::GraphTelemetry::Counted(c)
    }
    fn prefix_store(&self) -> gb_engine::PrefixStore {
        gb_engine::PrefixStore::from_caps(
            self.prefix.as_ref().map(|&(namespace, budget, _)| PrefixCaps { namespace, budget }),
            "no prefix cache at this boot",
        )
    }
    /// One arithmetic for every prompt length: one path.
    fn prefix_path(&self, _total: usize) -> Option<u32> {
        self.prefix.as_ref().map(|_| 0)
    }
    fn prefix_free_snapshots(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.2.free_snapshots())
    }
    fn prefix_free_pages(&self) -> gb_engine::FreePages {
        let store = self.prefix.as_ref().map(|p| &p.2);
        if store.is_some_and(SnapshotStore::is_pooled) {
            // a capture shares its slot's pages, so it is never short of them: a count would evict entries for nothing
            return gb_engine::FreePages::from_count(None, "the entries keep the KV pool's pages");
        }
        gb_engine::FreePages::from_count(store.map(SnapshotStore::free_pages), "no prefix cache at this boot")
    }
    fn prefix_pool_room(&self) -> Option<gb_engine::PoolRoom> {
        self.prefix.as_ref().filter(|p| p.2.is_pooled()).and_then(|_| self.f.pool_room())
    }
    /// The slot starts over from the snapshot (its state copied in, position `len`). On an error the slot is left empty and the text
    /// returned: the engine drops the entry and prefills cold from 0.
    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        if !self.enter("prefix restore") {
            return Err("the backend has failed".into());
        }
        self.try_restore(slot, handle, len).map_err(|e| {
            if matches!(e, ForwardError::Cuda(_)) {
                self.record(&format!("restore of a snapshot into slot {slot}"), &e);
            } else if slot < self.slots {
                let _ = self.f.reset_slot(&self.st, slot);
            }
            e.to_string()
        })
    }
    fn prefix_release(&mut self, handle: PrefixHandle) {
        if self.dead() {
            return;
        }
        #[cfg(test)]
        self.thaw(&handle.pages);
        let Some((_, _, store)) = self.prefix.as_mut() else {
            self.record_msg("prefix release: this backend has no prefix cache".into(), false);
            return;
        };
        if let Err(e) = self.f.release_snapshot(store, &Snapshot { snap: handle.snap, pages: handle.pages }) {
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
        let failed =
            || CutStep { step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }, captured: Vec::new() };
        if !self.enter("prefill") {
            return failed();
        }
        match self.try_slice_cuts(slot, prompt, images, done, candidates, cuts) {
            Ok(s) => s,
            Err(e) => {
                self.record(&format!("prefill of slot {slot}"), &e);
                failed()
            }
        }
    }
}

/// Appends the records of `logits` (`[rows][vocab]`, row `r` predicting `chosen[r]`) to `rec`, with
/// [`RowRecords::from_rows`]'s arithmetic: the log-sum-exp in f64 (the max, then the shifted sum in column order), the chosen
/// column's logit (`-inf` when there is none), and the `rec.k` largest logits in its order (descending by `total_cmp`, ties to
/// the lower id), found by a selection instead of a full sort. Rows are reduced on several threads; each row's result is its own.
pub fn push_row_records(rec: &mut RowRecords, logits: &[f32], vocab: usize, chosen: &[Option<u32>]) {
    let rows = chosen.len();
    assert_eq!(logits.len(), rows * vocab, "logits for {rows} rows of {vocab}");
    let k = rec.k.min(vocab);
    let reduce = |row: &[f32], pick: Option<u32>| -> (f32, f32, Vec<u32>, Vec<f32>) {
        let peak = row.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v as f64));
        let lse = if peak.is_finite() { peak + row.iter().map(|&v| (v as f64 - peak).exp()).sum::<f64>().ln() } else { peak };
        let ch = pick.and_then(|t| row.get(t as usize)).copied().unwrap_or(f32::NEG_INFINITY);
        let order = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]).then(a.cmp(b));
        let mut ids: Vec<u32> = (0..row.len() as u32).collect();
        if k > 0 && k < ids.len() {
            ids.select_nth_unstable_by(k - 1, order);
        }
        ids.truncate(k);
        ids.sort_unstable_by(order);
        let vals = ids.iter().map(|&t| row[t as usize]).collect();
        (lse as f32, ch, ids, vals)
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 16).min(rows.max(1));
    let per = rows.div_ceil(threads).max(1);
    let mut out: Vec<(f32, f32, Vec<u32>, Vec<f32>)> = Vec::with_capacity(rows);
    std::thread::scope(|sc| {
        let reduce = &reduce;
        let parts: Vec<_> = (0..rows)
            .step_by(per)
            .map(|a| {
                let b = (a + per).min(rows);
                sc.spawn(move || (a..b).map(|r| reduce(&logits[r * vocab..(r + 1) * vocab], chosen[r])).collect::<Vec<_>>())
            })
            .collect();
        for p in parts {
            out.extend(p.join().expect("a readout thread"));
        }
    });
    for (lse, ch, ids, vals) in out {
        rec.lse.push(lse);
        rec.chosen.push(ch);
        rec.top_ids.extend(ids);
        rec.top_logits.extend(vals);
    }
}

#[cfg(test)]
#[path = "tests/backend.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/watch.rs"]
mod watch;
