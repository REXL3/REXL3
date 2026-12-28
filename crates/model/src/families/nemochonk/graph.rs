//! CUDA graphs of the NemoChonk trunk's decode calls: [`Forward::advance_graphed`], [`Forward::verify_graphed`] and
//! [`Forward::commit_graphed`] take the arguments of [`Forward::advance`], [`Forward::verify`] and [`Forward::commit`] and
//! give the same bits, with each call's kernels replayed from a graph captured the first time its key is seen.
//!
//! **What a replay may change, and what it may not.** A graph bakes in every launch argument that is not read from device
//! memory. The trunk's kernels read every row's sequence, slot and position from the device (the recurrence's
//! `seq_start` / `slot`, the attention's `slot` / `pos`, the commit's keep counts), so [`DecodeGraphs`] keeps those in fixed
//! device buffers and rewrites them in the stream's order before each call ([`HostStage`]: no wait, no allocation). The
//! embedding rows are copied eagerly on the same stream before the replay (the copy's source offset is the token). What is
//! left on the host is the key:
//!
//! | host value reaching a launcher | closed by |
//! |---|---|
//! | the call's row count (every kernel's grid, the linears' plans) | `rows` |
//! | the sequences in the call (the recurrence's grid) | `n_seq` |
//! | the window path (verify) or the advancing path; the commit | `kind` |
//! | the indexer's `n_max` (its grid, and whether it scores at all past 2,048 positions) | `n_max`, a bucket (below) |
//! | the forward's and the window state's buffers | the graphs belong to one forward and one `enable_verify` |
//!
//! **The `n_max` bucket.** The indexer sizes its grid by the largest `pos + 1` of the call's rows and masks every row at its
//! own position (a call mixing rows below and above 2,048 is how the eager path already runs). A replay takes the bucket's
//! `n_max`: 2,048 while every row is below it (no scoring, as eagerly), else the rows' `n_max` rounded up to the indexer's
//! tile of 4,096 positions (capped at the window's pages). One graph serves every call whose rows fall in one bucket; the
//! extra blocks find no position of theirs.
//!
//! **The bound.** The keys grow with the window (a bucket every 4,096 positions) and with the streams, and a graph holds memory
//! for as long as it lives, so the cache keeps [`DECODE_GRAPH_CAP`] graphs and drops the least recently used one, once the
//! stream is done, when a new key arrives. `memory::graph_cache_lines` prices the caches full.
//!
//! **A failure.** A capture the runtime refuses ran nothing and says nothing against the call (device memory may have run out for
//! the graph), so the call's kernels are queued without a graph, then and at every later call of its shape ([`GraphCalls::run`]).
//! A launch that failed may have run part of its kernels, so the forward then refuses every later call
//! ([`Forward::graph_failed`]).
//!
//! **The contract** (tests below): every call's logits, the rows after it and the recurrent state are the eager path's,
//! bit for bit, across the 2,048 boundary, page boundaries and bucket changes, for decode rows, verify windows, commits of
//! every keep and windows re-verified after a partial keep.

use super::forward::{shape, Forward, ForwardError, R};
use super::memory::DECODE_GRAPH_CAP;
use crate::graph_cache::GraphLru;
use gb_cuda::gdn::Batch;
use gb_cuda::graph::{is_sticky, CaptureError, Graph};
use gb_cuda::nck_dsa::{self, Rows};
use gb_cuda::rt::{CudaError, DevBuf, HostStage, Stream};
use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// A process-unique id for a forward or a window state (graphs record the buffers they were captured over).
pub(super) fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Advance,
    Verify,
    Commit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Key {
    kind: Kind,
    rows: usize,
    n_seq: usize,
    n_max: usize,
    /// The window state's id for verify and commit graphs (they read its records); 0 otherwise.
    spec: u64,
}

/// The indexer's `n_max` a replay takes for rows whose largest `pos + 1` is `n_max`, in a window of `cap` positions
/// (whole pages): see the module doc.
pub fn n_max_bucket(n_max: usize, cap: usize) -> usize {
    let b = if n_max <= nck_dsa::TOPK { nck_dsa::TOPK } else { n_max.div_ceil(TILE) * TILE };
    b.min(cap).max(n_max)
}

/// Positions a tile of the indexer's selection covers (`memory::SELECT_TILE`).
const TILE: usize = 4096;

/// What a forward's graphed calls read: the fixed row arrays, their host copies in flight, and the captured graphs.
pub struct DecodeGraphs {
    pub(super) forward: u64,
    /// These row arrays among the process's (a step graph captured over them replays only on them, `super::step`).
    pub(super) id: u64,
    pub(super) stage: HostStage,
    /// i32 `[MAX_ROWS + 1]` and `[MAX_ROWS]`: each sequence's first row and slot.
    pub(super) seq_start: DevBuf,
    pub(super) slot: DevBuf,
    /// Each row's slot and position (`n`, `n_max`, `max_slot` set for each call).
    pub(super) rows: Rows,
    /// The rows and sequences the arrays hold now.
    pub(super) shape: (usize, usize),
    pub(super) calls: GraphCalls<Key>,
}

impl DecodeGraphs {
    /// Empty graphs for `f`'s calls. Allocates the row arrays (about 1.5 KB); a graph is captured at a key's first call.
    pub fn new(f: &Forward) -> R<Self> {
        let max = super::forward::MAX_ROWS;
        Ok(Self {
            forward: f.id,
            id: next_id(),
            stage: HostStage::new(),
            seq_start: DevBuf::zeroed((max + 1) * 4)?,
            slot: DevBuf::zeroed(max * 4)?,
            rows: Rows::from_host(&vec![0; max], &vec![0; max])?,
            shape: (0, 0),
            calls: GraphCalls::new(DECODE_GRAPH_CAP),
        })
    }

    /// Writes the call's row arrays in the stream's order.
    pub(super) fn write(&mut self, st: &Stream, lens: &[usize], slots: &[usize], row_slot: &[i32], row_pos: &[i32]) -> R<()> {
        let mut start = vec![0i32; lens.len() + 1];
        for (i, &l) in lens.iter().enumerate() {
            start[i + 1] = start[i] + l as i32;
        }
        let slot: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        self.stage.upload(&mut self.seq_start, &start, st)?;
        self.stage.upload(&mut self.slot, &slot, st)?;
        self.stage.upload(&mut self.rows.slot, row_slot, st)?;
        self.stage.upload(&mut self.rows.pos, row_pos, st)?;
        self.rows.n = row_pos.len();
        self.rows.n_max = row_pos.iter().map(|&p| p as usize + 1).max().unwrap_or(1);
        self.rows.max_slot = row_slot.iter().map(|&s| s as usize).max().unwrap_or(0);
        self.shape = (row_pos.len(), lens.len());
        Ok(())
    }
}

impl<'w> Forward<'w> {
    /// [`Forward::advance`], every bit, with the call's kernels replayed from a graph of `g`.
    pub fn advance_graphed(&mut self, g: &mut DecodeGraphs, st: &Stream, ids: &[u32], lens: &[usize], slots: &[usize]) -> R<()> {
        self.run_graphed(g, st, ids, lens, slots, false)
    }

    /// [`Forward::verify`], every bit, with the window's kernels replayed from a graph of `g`; its commit is
    /// [`Forward::commit_graphed`].
    pub fn verify_graphed(&mut self, g: &mut DecodeGraphs, st: &Stream, ids: &[u32], lens: &[usize], slots: &[usize]) -> R<()> {
        let Some(sp) = self.spec.as_ref() else {
            return shape("verify before enable_verify".into());
        };
        if ids.len() > sp.max_rows() {
            return shape(format!("a verify window of {} rows; the forward was enabled for {}", ids.len(), sp.max_rows()));
        }
        self.run_graphed(g, st, ids, lens, slots, true)
    }

    /// [`Forward::commit`] of a window [`Forward::verify_graphed`] ran, every bit, with the commit's kernels replayed from a
    /// graph of `g`.
    pub fn commit_graphed(&mut self, g: &mut DecodeGraphs, st: &Stream, keep: &[usize]) -> R<()> {
        self.check_graphs(g)?;
        let Some(sp) = self.spec.as_ref() else {
            return shape("commit before enable_verify".into());
        };
        let (lens, slots, graphed) = sp.check_keep(keep)?;
        if !graphed {
            return shape("a window run eagerly is committed eagerly (commit)".into());
        }
        let spec = sp.id;
        // the arrays still hold the window's rows: no call is taken between a window and its commit
        let (rows, n_seq) = g.shape;
        debug_assert_eq!((rows, n_seq), (lens.iter().sum(), lens.len()));
        self.stage_keep(st, keep)?;
        let key = Key { kind: Kind::Commit, rows, n_seq, n_max: 0, spec };
        let batch = Batch { seq_start: &g.seq_start, slot: &g.slot, n_seq, rows, n_slots: self.slots };
        g.calls.run(st, key, || self.commit_kernels(st, &batch)).map_err(|f| self.graph_failed(f))?;
        self.close_window(&slots, keep);
        Ok(())
    }

    /// The error of a graphed call that did not run; a failed launch also stops the forward (`poisoned`).
    pub(super) fn graph_failed(&mut self, f: GraphFailure) -> ForwardError {
        self.poisoned |= f.launched;
        f.error
    }

    pub(super) fn check_graphs(&self, g: &DecodeGraphs) -> R<()> {
        self.check_sound()?;
        if g.forward != self.id {
            return shape("these graphs were captured over another forward's buffers".into());
        }
        if self.probing() {
            return shape("a graphed call with the probe on (the probe waits for the device inside the call)".into());
        }
        Ok(())
    }

    fn run_graphed(
        &mut self,
        g: &mut DecodeGraphs,
        st: &Stream,
        ids: &[u32],
        lens: &[usize],
        slots: &[usize],
        verify: bool,
    ) -> R<()> {
        self.check_graphs(g)?;
        let (row_slot, row_pos) = self.check_call(ids, lens, slots)?;
        self.reserve_rows(st, lens, slots)?;
        // a step boundary: the last call's kernels and copies are done before their host copies are reused (a decode loop
        // reads its logits here anyway)
        g.stage.sync(st)?;
        if let Some(sp) = self.spec.as_mut() {
            sp.stage.sync(st)?;
        }
        g.write(st, lens, slots, &row_slot, &row_pos)?;
        self.embed(st, ids)?;
        let (rows, n_seq) = g.shape;
        let cap = self.window.div_ceil(nck_dsa::PAGE) * nck_dsa::PAGE;
        g.rows.n_max = n_max_bucket(g.rows.n_max, cap);
        let spec = if verify { self.spec.as_ref().map_or(0, |sp| sp.id) } else { 0 };
        let kind = if verify { Kind::Verify } else { Kind::Advance };
        let key = Key { kind, rows, n_seq, n_max: g.rows.n_max, spec };
        if verify {
            self.spec.as_mut().expect("checked by verify_graphed").set_running(true);
        }
        let batch = Batch { seq_start: &g.seq_start, slot: &g.slot, n_seq, rows, n_slots: self.slots };
        let dsa_rows = if self.dsa.is_some() { Some(&g.rows) } else { None };
        let done = g.calls.run(st, key, || self.trunk(st, rows, &batch, dsa_rows)).map_err(|f| self.graph_failed(f));
        if verify {
            let sp = self.spec.as_mut().expect("checked by verify_graphed");
            sp.set_running(false);
            if done.is_ok() {
                sp.open_window(lens, slots, true);
            }
            return done;
        }
        done?;
        self.advance_positions(lens, slots);
        Ok(())
    }
}

/// Why [`GraphCalls::run`] did not run a call: with `launched` its kernels were being queued when one failed, so part of them may
/// have run; without it nothing ran.
#[derive(Debug)]
pub(super) struct GraphFailure {
    pub(super) error: ForwardError,
    pub(super) launched: bool,
}

/// The graphs of one kind of call, each under the key that closes its host values, and what was done with them: [`DecodeGraphs`]
/// and `super::step::StepGraphs` hold one each. Apart from the row arrays, so the captured closure may borrow those.
pub(super) struct GraphCalls<K> {
    pub(super) graphs: GraphLru<K, Graph>,
    /// The keys whose capture the runtime refused: their calls run without a graph for the life of this cache.
    pub(super) refused: HashSet<K>,
    /// Graphs captured, replays of a graph already held, calls run without a graph, and the time spent capturing.
    pub(super) captures: usize,
    pub(super) replays: usize,
    pub(super) direct: usize,
    pub(super) capture_time: Duration,
}

impl<K: Hash + Eq + Clone + Debug> GraphCalls<K> {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            graphs: GraphLru::new(cap),
            refused: HashSet::new(),
            captures: 0,
            replays: 0,
            direct: 0,
            capture_time: Duration::ZERO,
        }
    }

    /// Graphs dropped to stay at the cap.
    pub(super) fn evictions(&self) -> u64 {
        self.graphs.counters().evictions
    }

    /// Queues the call of `key` on `st`: a replay of its graph, captured first (`launches` queues the call's kernels) when it is
    /// not held. A full cache waits for `st`, which runs every graph it holds, before it drops one. When the runtime refuses the
    /// capture, `launches` queues the kernels themselves, this time and at every later call of the key: it then runs a second
    /// time, so it must change nothing on the host that its second run would see.
    pub(super) fn run(&mut self, st: &Stream, key: K, mut launches: impl FnMut() -> R<()>) -> Result<(), GraphFailure> {
        let nothing_ran = |error: ForwardError| GraphFailure { error, launched: false };
        if self.graphs.get(&key).is_some() {
            self.replays += 1;
        } else if !self.refused.contains(&key) {
            let t = Instant::now();
            let captured = capture(st, &mut launches);
            self.capture_time += t.elapsed();
            match captured {
                Ok(g) => {
                    self.graphs.make_room(|| st.sync()).map_err(|e| nothing_ran(e.into()))?;
                    self.graphs.insert(key.clone(), g);
                    self.captures += 1;
                }
                Err(e) => {
                    let why = runs_without(&key, e).map_err(nothing_ran)?;
                    eprintln!(
                        "rexl3 level=warn event=graph_capture_failed family=nemochonk {why} (calls of this shape run without a \
                         graph): {key:?}"
                    );
                    self.refused.insert(key.clone());
                }
            }
        }
        let graph = self.graphs.peek(&key);
        self.direct += usize::from(graph.is_none());
        let done = match graph {
            Some(g) => g.launch(st).map_err(ForwardError::from),
            None => launches(),
        };
        #[cfg(test)]
        let done = if fault::take(fault::Fault::Launch) { Err(fault::launch(graph.is_some())) } else { done };
        done.map_err(|error| GraphFailure { error, launched: true })
    }
}

fn capture(st: &Stream, launches: impl FnOnce() -> R<()>) -> Result<Graph, CaptureError<ForwardError>> {
    let captured = Graph::capture(st, launches);
    #[cfg(test)]
    {
        if fault::take(fault::Fault::Capture) {
            // as when the recorded kernels find no memory for their graph
            return Err(CaptureError::Refused(CudaError(2)));
        }
        if fault::take(fault::Fault::Argument) {
            return Err(CaptureError::Closure(CudaError(1).into()));
        }
    }
    captured
}

/// What a capture that gave no graph says of its call, of which nothing ran: `Ok` with the reason when the runtime refused to
/// record it, so the kernels can be queued without a graph; `Err` when they can not: a sticky device fault, or an error of the
/// call itself, which would stop it half way (a launcher returns `INVALID` or a bad launch configuration for arguments it does
/// not take).
fn runs_without<K: Debug>(key: &K, e: CaptureError<ForwardError>) -> Result<String, ForwardError> {
    match e {
        CaptureError::Refused(c) | CaptureError::Closure(ForwardError::Cuda(c)) if is_sticky(c.0) => Err(ForwardError::Cuda(c)),
        CaptureError::Closure(e @ ForwardError::Cuda(CudaError(1 | 9))) => shape(format!("{key:?}: {e}")),
        CaptureError::Closure(e @ ForwardError::Shape(_)) => Err(e),
        e => Ok(e.to_string()),
    }
}

/// Failures the tests put into the graphed calls of their thread.
#[cfg(test)]
pub(super) mod fault {
    use super::{CudaError, ForwardError};
    use std::cell::Cell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Fault {
        /// The runtime refuses the next capture, after its kernels were recorded.
        Capture,
        /// The runtime refuses every capture from now on.
        EveryCapture,
        /// A launcher refuses an argument of the next capture's call.
        Argument,
        /// The next launch reports an error after its kernels were queued.
        Launch,
    }

    thread_local!(static NEXT: Cell<Option<Fault>> = const { Cell::new(None) });

    pub fn set(f: Fault) {
        NEXT.with(|n| n.set(Some(f)));
    }

    pub fn clear() {
        NEXT.with(|n| n.set(None));
    }

    pub(super) fn take(f: Fault) -> bool {
        NEXT.with(|n| match n.get() {
            Some(Fault::EveryCapture) => f == Fault::Capture,
            next => next == Some(f) && n.replace(None).is_some(),
        })
    }

    /// The error of a failed launch: a graph's is the runtime's; a call's own kernels may stop at any of the forward's errors.
    pub(super) fn launch(graph: bool) -> ForwardError {
        if graph {
            CudaError(1).into()
        } else {
            ForwardError::Shape("a launch refused by the test".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::forward::tests::{assert_same, ids, run, small, Rng, VOCAB};
    use super::*;

    fn logits(f: &Forward, st: &Stream, rows: usize) -> Vec<u32> {
        st.sync().unwrap();
        f.logits().to_vec::<u32>().unwrap()[..rows * VOCAB].to_vec()
    }

    /// Every slot's recurrent state and convolution history, as bytes.
    fn gdp_state(f: &Forward, st: &Stream) -> Vec<u8> {
        st.sync().unwrap();
        let mut out = Vec::new();
        for b in &f.blocks {
            if let Some((s, c)) = &b.gdp_pools {
                out.extend(s.to_vec::<u8>().unwrap());
                out.extend(c.to_vec::<u8>().unwrap());
            }
        }
        out
    }

    #[test]
    fn the_bucket_covers_the_rows_and_keeps_the_scoring_branch() {
        // below the selection size: no scoring, as eagerly
        assert_eq!(n_max_bucket(1, 4096), 2048);
        assert_eq!(n_max_bucket(2048, 4096), 2048);
        assert_eq!(n_max_bucket(2049, 4096), 4096);
        assert_eq!(n_max_bucket(4097, 8192), 8192);
        // capped at the window's pages, never below the rows
        assert_eq!(n_max_bucket(100, 512), 512);
        assert_eq!(n_max_bucket(4097, 5120), 5120);
        assert_eq!(n_max_bucket(2300, 2304), 2304);
    }

    /// One-row decode, eager on one forward and graphed on another over the same weights: every row's logits and, at the
    /// end, every slot's state bytes are equal. The rows cross 2,048 (the indexer starts scoring: a new bucket), page
    /// boundaries inside one bucket (2,304, 2,560: one graph replayed across them), and with `window` 8,192 also 4,096.
    fn decode_case(window: usize, prompt_len: usize, steps: usize, want_captures: usize, seed: u64) {
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut eager = Forward::new(&cfg, &w, 2, window).unwrap();
        let mut graphed = Forward::new(&cfg, &w, 2, window).unwrap();
        let mut g = DecodeGraphs::new(&graphed).unwrap();
        let mut r = Rng(seed);
        let prompt = ids(&mut r, prompt_len);
        let tokens = ids(&mut r, steps);
        run(&mut eager, &st, &prompt, 0, &[128]);
        run(&mut graphed, &st, &prompt, 0, &[128]);
        for (i, &t) in tokens.iter().enumerate() {
            eager.advance(&st, &[t], &[1], &[0]).unwrap();
            let want = logits(&eager, &st, 1);
            graphed.advance_graphed(&mut g, &st, &[t], &[1], &[0]).unwrap();
            assert_same(&format!("decode row {} (window {window})", prompt_len + i), &logits(&graphed, &st, 1), &want);
        }
        assert_eq!(graphed.position(0), prompt_len + steps);
        assert!(gdp_state(&graphed, &st) == gdp_state(&eager, &st), "the recurrent state differs (window {window})");
        assert_eq!((g.calls.captures, g.calls.replays), (want_captures, steps - want_captures), "window {window}");
    }

    #[test]
    fn graphed_decode_equals_eager_decode_across_buckets_and_pages() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        // 2,040 .. 2,580: buckets 2,048 and 4,096; pages 2,048, 2,304, 2,560 crossed by replays
        decode_case(4096, 2040, 540, 2, 0x6772_6131);
        // 4,090 .. 4,102: buckets 4,096 and 8,192
        decode_case(8192, 4090, 12, 2, 0x6772_6132);
    }

    /// Speculative rounds over two sequences, eager on one forward and graphed on another: verify windows (a graph a
    /// width), commits of every keep, a window over positions a partial keep dropped, decode rows between, across 2,048.
    #[test]
    fn graphed_windows_and_commits_equal_eager() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let g = windows_case(DECODE_GRAPH_CAP);
        assert!(g.calls.replays > 0, "no graph was replayed");
        assert_eq!(g.calls.evictions(), 0);
    }

    /// The same rounds with two graphs held at once: the cap holds, and a graph dropped and captured again gives the same bits.
    #[test]
    fn capped_graphs_equal_eager() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let g = windows_case(2);
        assert_eq!(g.calls.graphs.len(), 2);
        assert!(g.calls.evictions() > 0);
        assert_eq!(g.calls.evictions() as usize + 2, g.calls.captures);
    }

    fn windows_case(cap: usize) -> DecodeGraphs {
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut eager = Forward::new(&cfg, &w, 2, 4096).unwrap();
        let mut graphed = Forward::new(&cfg, &w, 2, 4096).unwrap();
        eager.enable_verify(16).unwrap();
        graphed.enable_verify(16).unwrap();
        let mut g = DecodeGraphs::new(&graphed).unwrap();
        assert_eq!(g.calls.graphs.capacity(), DECODE_GRAPH_CAP);
        g.calls.graphs = GraphLru::new(cap);
        let mut r = Rng(0x6772_6133);
        let (pa, pb) = (ids(&mut r, 2030), ids(&mut r, 2041));
        for f in [&mut eager, &mut graphed] {
            run(f, &st, &pa, 0, &[128]);
            run(f, &st, &pb, 1, &[128]);
        }
        // (rows of sequence a, of sequence b, keep a, keep b); a sequence with 0 rows sits the round out
        let rounds: &[(usize, usize, usize, usize)] = &[
            (4, 4, 1, 4),
            (4, 4, 0, 2),
            (4, 4, 4, 4),
            (4, 0, 2, 0),
            (5, 3, 3, 0),
            (4, 4, 4, 1),
            (4, 4, 2, 3),
            (4, 4, 4, 4),
            (4, 4, 1, 1),
        ];
        for (i, &(na, nb, ka, kb)) in rounds.iter().enumerate() {
            let (wa, wb) = (ids(&mut r, na), ids(&mut r, nb));
            let mut lens = vec![na];
            let mut slots = vec![0];
            let mut keep = vec![ka];
            let mut win = wa.clone();
            if nb > 0 {
                lens.push(nb);
                slots.push(1);
                keep.push(kb);
                win.extend_from_slice(&wb);
            }
            eager.verify(&st, &win, &lens, &slots).unwrap();
            let want = logits(&eager, &st, win.len());
            graphed.verify_graphed(&mut g, &st, &win, &lens, &slots).unwrap();
            assert_same(&format!("round {i}: window"), &logits(&graphed, &st, win.len()), &want);
            eager.commit(&st, &keep).unwrap();
            graphed.commit_graphed(&mut g, &st, &keep).unwrap();
            for s in 0..2 {
                assert_eq!(graphed.position(s), eager.position(s), "round {i}: slot {s} position");
            }
            assert!(gdp_state(&graphed, &st) == gdp_state(&eager, &st), "round {i}: the recurrent state differs");
            // a decode row for both sequences every third round
            if i % 3 == 2 {
                let t = ids(&mut r, 2);
                eager.advance(&st, &t, &[1, 1], &[0, 1]).unwrap();
                let want = logits(&eager, &st, 2);
                graphed.advance_graphed(&mut g, &st, &t, &[1, 1], &[0, 1]).unwrap();
                assert_same(&format!("round {i}: decode"), &logits(&graphed, &st, 2), &want);
            }
        }
        assert!(eager.position(0) > 2048 && eager.position(1) > 2048);
        g
    }

    /// A decode step whose launch failed may have moved the state, whether a graph's or the call's own: its position does not
    /// move and the forward takes no more calls. A call a launcher refuses an argument of ran nothing: the forward goes on.
    #[test]
    fn a_failed_decode_launch_stops_the_forward() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        for direct in [false, true] {
            let mut f = Forward::new(&cfg, &w, 1, 4096).unwrap();
            let mut g = DecodeGraphs::new(&f).unwrap();
            fault::set(fault::Fault::Argument);
            assert!(matches!(f.advance_graphed(&mut g, &st, &[1], &[1], &[0]), Err(ForwardError::Shape(_))));
            assert!(f.position(0) == 0 && g.calls.refused.is_empty() && g.calls.direct == 0);
            if direct {
                fault::set(fault::Fault::Capture);
            }
            f.advance_graphed(&mut g, &st, &[1], &[1], &[0]).unwrap();
            assert_eq!((g.calls.captures, g.calls.direct), if direct { (0, 1) } else { (1, 0) });
            fault::set(fault::Fault::Launch);
            f.advance_graphed(&mut g, &st, &[2], &[1], &[0]).unwrap_err();
            assert_eq!(f.position(0), 1);
            for e in [f.advance_graphed(&mut g, &st, &[2], &[1], &[0]), f.advance(&st, &[2], &[1], &[0]), f.reset_slot(&st, 0)] {
                assert!(e.unwrap_err().to_string().contains("takes no more calls"));
            }
            st.sync().unwrap();
        }
    }

    /// A call whose capture the runtime refuses runs without a graph, at once and at every later call of its shape, with the
    /// eager call's bits: decode rows, windows and their commits, each refused at its first call. Other shapes keep their graphs.
    #[test]
    fn a_shape_whose_capture_is_refused_runs_without_a_graph() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut eager = Forward::new(&cfg, &w, 1, 4096).unwrap();
        let mut graphed = Forward::new(&cfg, &w, 1, 4096).unwrap();
        eager.enable_verify(16).unwrap();
        graphed.enable_verify(16).unwrap();
        let mut g = DecodeGraphs::new(&graphed).unwrap();
        let mut r = Rng(0x6772_6135);
        let prompt = ids(&mut r, 300);
        run(&mut eager, &st, &prompt, 0, &[128]);
        run(&mut graphed, &st, &prompt, 0, &[128]);
        for i in 0..4 {
            let row = ids(&mut r, 1);
            if i == 0 {
                fault::set(fault::Fault::Capture);
            }
            eager.advance(&st, &row, &[1], &[0]).unwrap();
            graphed.advance_graphed(&mut g, &st, &row, &[1], &[0]).unwrap();
            assert_same(&format!("decode row {i}"), &logits(&graphed, &st, 1), &logits(&eager, &st, 1));
            let window = ids(&mut r, 4);
            if i == 0 {
                fault::set(fault::Fault::Capture);
            }
            eager.verify(&st, &window, &[4], &[0]).unwrap();
            graphed.verify_graphed(&mut g, &st, &window, &[4], &[0]).unwrap();
            assert_same(&format!("window {i}"), &logits(&graphed, &st, 4), &logits(&eager, &st, 4));
            if i == 0 {
                fault::set(fault::Fault::Capture);
            }
            eager.commit(&st, &[i + 1]).unwrap();
            graphed.commit_graphed(&mut g, &st, &[i + 1]).unwrap();
            assert_eq!(graphed.position(0), eager.position(0));
            assert!(gdp_state(&graphed, &st) == gdp_state(&eager, &st), "round {i}: the recurrent state differs");
        }
        assert_eq!((g.calls.refused.len(), g.calls.direct, g.calls.captures, g.calls.replays), (3, 12, 0, 0));
        // a window of another width is another shape: it gets its graph
        for i in 0..2 {
            let window = ids(&mut r, 3);
            eager.verify(&st, &window, &[3], &[0]).unwrap();
            graphed.verify_graphed(&mut g, &st, &window, &[3], &[0]).unwrap();
            assert_same(&format!("window of three, {i}"), &logits(&graphed, &st, 3), &logits(&eager, &st, 3));
            eager.commit(&st, &[2]).unwrap();
            graphed.commit_graphed(&mut g, &st, &[2]).unwrap();
        }
        assert!(gdp_state(&graphed, &st) == gdp_state(&eager, &st));
        assert_eq!((g.calls.refused.len(), g.calls.direct, g.calls.captures, g.calls.replays), (3, 12, 2, 2));
    }

    /// Bytes of device-visible memory a verify window's graph and its commit's hold, on the small trunk and on it with parts taken
    /// off: the differences are what a part adds, and the real trunk (32 recurrent and 8 attention mixers, 28 MoE and 4 dense
    /// feed-forwards) is their sum. A measurement (`memory::WINDOW_GRAPH_BYTES`), run by name.
    #[test]
    #[ignore = "a measurement of free device memory: run it alone"]
    fn window_graph_bytes_on_the_small_trunk() {
        let st = Stream::new().unwrap();
        let free = || gb_cuda::rt::mem_info().unwrap().0 as f64;
        let n = 96;
        // every graph stays held: the driver keeps a dropped graph's memory, and the next capture would reuse it
        let mut all = Vec::new();
        // the whole trunk; without the MoE; without the attention too; without the second recurrent mixer too
        let mut window = Vec::new();
        for (blocks, moe) in [(3usize, true), (3, false), (2, false), (1, false)] {
            let (mut cfg, mut w) = small();
            if !moe {
                (cfg.blocks[2].ffn, w.blocks[2].ffn) = (None, None);
            }
            cfg.blocks.truncate(blocks);
            w.blocks.truncate(blocks);
            let mut f = Forward::new(&cfg, &w, 2, 4096).unwrap();
            f.enable_verify(16).unwrap();
            let (mut windows, mut commits) = (0.0, 0.0);
            for i in 0..n + 8 {
                let mut g = DecodeGraphs::new(&f).unwrap();
                let a = free();
                f.verify_graphed(&mut g, &st, &[1, 2, 3, 4, 5, 6, 7, 8], &[4, 4], &[0, 1]).unwrap();
                let b = free();
                f.commit_graphed(&mut g, &st, &[0, 0]).unwrap();
                if i >= 8 {
                    windows += a - b;
                    commits += b - free();
                }
                all.push(g);
            }
            st.sync().unwrap();
            eprintln!(
                "{blocks} blocks, moe {moe}: {:.0} B a window graph, {:.0} B a commit graph",
                windows / n as f64,
                commits / n as f64
            );
            window.push((windows + commits) / n as f64);
        }
        let (moe, dsa, gdp) = (window[0] - window[1], window[1] - window[2], window[2] - window[3]);
        // the first block (a recurrent mixer and the dense feed-forward) with the head, each dense feed-forward charged as all of it
        let real = 31.0 * gdp + 8.0 * dsa + 28.0 * moe + 4.0 * window[3];
        eprintln!("a part: gdp {gdp:.0} B, dsa {dsa:.0} B, moe {moe:.0} B; the real trunk's window and commit: {real:.0} B");
    }

    /// Decode speed, eager against graphed, on a pack when `NEMOCHONK_GRAPH_PACK` names it (`NEMOCHONK_GRAPH_STEPS`,
    /// default 256 timed rows a context). For each context (`NEMOCHONK_GRAPH_CONTEXTS`, default 512 and 3,000 positions):
    /// both forwards take the same prompt in 128-row calls, then one row a call, alternating eager and graphed, each call
    /// timed from its launch to the end of a stream sync (no logits read inside the timing); 8 warm-up rows first (the
    /// graphs are captured there, timed apart). Every row's logits are compared, bit for bit, outside the timing.
    #[test]
    fn graphed_decode_speed_on_a_pack_when_present() {
        let Some(dir) = std::env::var_os("NEMOCHONK_GRAPH_PACK") else {
            eprintln!("NEMOCHONK_GRAPH_PACK is not set: not run");
            return;
        };
        let steps: usize = std::env::var("NEMOCHONK_GRAPH_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        let contexts: Vec<usize> = std::env::var("NEMOCHONK_GRAPH_CONTEXTS")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![512, 3000]);
        let dir = std::path::PathBuf::from(dir);
        let cfg = super::super::config::NemoChonkConfig::from_dir(&dir).unwrap();
        let pack = crate::pack::Pack::open(&dir).unwrap();
        let mut ctx = crate::loadctx::LoadCtx::new(crate::loadctx::LoadMode::Pipeline);
        let w = super::super::weights::NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
        ctx.finish().unwrap();
        let window = 4096;
        let st = Stream::new().unwrap();
        let mut eager = Forward::new(&cfg, &w, 1, window).unwrap();
        let mut graphed = Forward::new(&cfg, &w, 1, window).unwrap();
        let mut g = DecodeGraphs::new(&graphed).unwrap();
        let vocab = eager.vocab();
        eprintln!(
            "graph speed: pack {} ({} blocks: {} GDP, {} DSA), vocab {vocab}, window {window}",
            dir.display(),
            cfg.blocks.len(),
            cfg.gdp_layers(),
            cfg.dsa_layers()
        );
        let mut r = Rng(0x6772_6134);
        for &context in &contexts {
            let prompt: Vec<u32> = (0..context).map(|_| (r.next() % vocab as u64) as u32).collect();
            let rows: Vec<u32> = (0..8 + steps).map(|_| (r.next() % vocab as u64) as u32).collect();
            for f in [&mut eager, &mut graphed] {
                f.reset_slot(&st, 0).unwrap();
                run(f, &st, &prompt, 0, &[128]);
            }
            let (captures0, capture_time0) = (g.calls.captures, g.calls.capture_time);
            let (mut te, mut tg) = (Duration::ZERO, Duration::ZERO);
            for (i, &t) in rows.iter().enumerate() {
                let t0 = Instant::now();
                eager.advance(&st, &[t], &[1], &[0]).unwrap();
                st.sync().unwrap();
                let de = t0.elapsed();
                let want: Vec<u32> = eager.logits().to_vec::<u32>().unwrap()[..vocab].to_vec();
                let t0 = Instant::now();
                graphed.advance_graphed(&mut g, &st, &[t], &[1], &[0]).unwrap();
                st.sync().unwrap();
                let dg = t0.elapsed();
                let got: Vec<u32> = graphed.logits().to_vec::<u32>().unwrap()[..vocab].to_vec();
                assert!(got == want, "context {context}: row {i} differs graphed against eager");
                if i >= 8 {
                    te += de;
                    tg += dg;
                }
            }
            let (e, gr) = (te.as_secs_f64() / steps as f64, tg.as_secs_f64() / steps as f64);
            eprintln!(
                "graph speed: context {context}..{}: eager {:.3} ms a row ({:.1} tok/s), graphed {:.3} ms a row ({:.1} tok/s), \
                 x{:.2}; {} rows bit-equal; {} graphs captured in {:.1} ms",
                context + 8 + steps,
                e * 1e3,
                1.0 / e,
                gr * 1e3,
                1.0 / gr,
                e / gr,
                rows.len(),
                g.calls.captures - captures0,
                (g.calls.capture_time - capture_time0).as_secs_f64() * 1e3
            );
        }
    }

    /// What the runtime would not record runs without its graph; an argument the call's own launcher refuses, and a device fault,
    /// do not.
    #[test]
    fn only_a_capture_the_runtime_refused_runs_without_its_graph() {
        let of = |e| runs_without(&"step", e);
        let launch = |code| CaptureError::Closure(ForwardError::Cuda(CudaError(code)));
        for code in [1, 2, 9, 801, 900, 901, 906, 910] {
            assert!(of(CaptureError::Refused(CudaError(code))).is_ok(), "{code} refused");
        }
        for code in [2, 801, 900, 901, 906, 910] {
            assert!(of(launch(code)).is_ok(), "{code} from a launch");
        }
        for code in [1, 9] {
            assert!(matches!(of(launch(code)), Err(ForwardError::Shape(why)) if why.contains("step")), "{code} from a launch");
        }
        for code in [700, 719] {
            for e in [CaptureError::Refused(CudaError(code)), launch(code)] {
                assert!(matches!(of(e), Err(ForwardError::Cuda(c)) if c.0 == code), "{code}");
            }
        }
        let own = CaptureError::Closure(ForwardError::Shape("a width".into()));
        assert!(matches!(of(own), Err(ForwardError::Shape(w)) if w == "a width"));
    }

    #[test]
    fn mixed_or_mismatched_calls_are_refused() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 1, 4096).unwrap();
        let other = Forward::new(&cfg, &w, 1, 4096).unwrap();
        let mut g = DecodeGraphs::new(&f).unwrap();
        let mut h = DecodeGraphs::new(&other).unwrap();
        let err = |e: R<()>| e.unwrap_err().to_string();
        assert!(err(f.advance_graphed(&mut h, &st, &[1], &[1], &[0])).contains("another forward"));
        assert!(err(f.verify_graphed(&mut g, &st, &[1], &[1], &[0])).contains("before enable_verify"));
        f.enable_verify(4).unwrap();
        f.verify_graphed(&mut g, &st, &[1, 2], &[2], &[0]).unwrap();
        assert!(err(f.commit(&st, &[1])).contains("committed by the graph"));
        assert!(err(f.advance_graphed(&mut g, &st, &[3], &[1], &[0])).contains("awaits its commit"));
        f.commit_graphed(&mut g, &st, &[1]).unwrap();
        f.verify(&st, &[2, 3], &[2], &[0]).unwrap();
        assert!(err(f.commit_graphed(&mut g, &st, &[1])).contains("committed eagerly"));
        f.commit(&st, &[2]).unwrap();
        assert_eq!(f.position(0), 3);
        f.probe(true);
        assert!(err(f.advance_graphed(&mut g, &st, &[3], &[1], &[0])).contains("probe"));
    }

    use crate::families::nemochonk::forward::tests::also_on_flash;
    also_on_flash! {
        graphed_decode_equals_eager_decode_across_buckets_and_pages,
        graphed_windows_and_commits_equal_eager,
    }
}
