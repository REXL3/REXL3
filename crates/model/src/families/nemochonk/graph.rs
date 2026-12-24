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
//! **A failure.** A capture that is refused ran nothing: the call can be made again. A launch that failed may have run part of
//! its kernels, so the forward then refuses every later call ([`Forward::graph_failed`]).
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
struct Key {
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
    graphs: GraphLru<Key, Graph>,
    /// Graphs captured, replays of a graph already held, and the time spent capturing.
    pub captures: usize,
    pub replays: usize,
    pub capture_time: Duration,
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
            graphs: GraphLru::new(DECODE_GRAPH_CAP),
            captures: 0,
            replays: 0,
            capture_time: Duration::ZERO,
        })
    }

    /// Graphs held.
    pub fn len(&self) -> usize {
        self.graphs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }

    /// Graphs dropped to stay at the cap.
    pub fn evictions(&self) -> u64 {
        self.graphs.counters().evictions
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
        let launches = || self.commit_kernels(st, &batch);
        run_split(&mut g.graphs, &mut g.captures, &mut g.replays, &mut g.capture_time, st, key, launches)
            .map_err(|f| self.graph_failed(f))?;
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
        let done = {
            let launches = || self.trunk(st, rows, &batch, dsa_rows);
            run_split(&mut g.graphs, &mut g.captures, &mut g.replays, &mut g.capture_time, st, key, launches)
        }
        .map_err(|f| self.graph_failed(f));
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

/// Why [`run_split`] did not run a call: with `launched` its graph was launched and the launch failed, so part of the kernels may
/// have run; without it nothing ran.
#[derive(Debug)]
pub(super) struct GraphFailure {
    pub(super) error: ForwardError,
    pub(super) launched: bool,
}

/// Replays the graph of `key`, capturing it first (`launches` queues the call's kernels) when it is not held. A full cache
/// waits for `st`, which runs every graph it holds, before it drops one. Takes the graphs and the counters alone, so the
/// capture's closure may borrow the row arrays.
pub(super) fn run_split<K: std::hash::Hash + Eq + Clone + std::fmt::Debug>(
    graphs: &mut GraphLru<K, Graph>,
    captures: &mut usize,
    replays: &mut usize,
    capture_time: &mut Duration,
    st: &Stream,
    key: K,
    launches: impl FnOnce() -> R<()>,
) -> Result<(), GraphFailure> {
    let nothing_ran = |error: ForwardError| GraphFailure { error, launched: false };
    if graphs.get(&key).is_some() {
        *replays += 1;
    } else {
        let t = Instant::now();
        let g = capture(st, &key, launches).map_err(nothing_ran)?;
        *capture_time += t.elapsed();
        graphs.make_room(|| st.sync()).map_err(|e| nothing_ran(e.into()))?;
        graphs.insert(key.clone(), g);
        *captures += 1;
    }
    let done = graphs.peek(&key).expect("held or captured just now").launch(st);
    #[cfg(test)]
    let done = if fault::take(fault::Fault::Launch) { Err(CudaError(1)) } else { done };
    done.map_err(|e| GraphFailure { error: e.into(), launched: true })
}

fn capture<K: std::fmt::Debug>(st: &Stream, key: &K, launches: impl FnOnce() -> R<()>) -> R<Graph> {
    #[cfg(test)]
    if fault::take(fault::Fault::Capture) {
        return shape(format!("{key:?}: a capture refused by the test"));
    }
    Graph::capture(st, launches).map_err(|e| capture_error(key, e))
}

/// The error of a capture that gave no graph. Nothing ran, so a CUDA code is fatal only when it is a sticky device fault: the
/// call that spoiled the capture returns its code through the closure as often as through the runtime's refusal.
fn capture_error<K: std::fmt::Debug>(key: &K, e: CaptureError<ForwardError>) -> ForwardError {
    match e {
        CaptureError::Refused(c) | CaptureError::Closure(ForwardError::Cuda(c)) if is_sticky(c.0) => ForwardError::Cuda(c),
        CaptureError::Closure(e @ ForwardError::Cuda(_)) => ForwardError::Shape(format!("{key:?}: the capture failed: {e}")),
        CaptureError::Closure(e) => e,
        e @ CaptureError::Refused(_) => ForwardError::Shape(format!("{key:?}: {e}")),
    }
}

/// Failures the tests put into the next graphed call of their thread.
#[cfg(test)]
pub(super) mod fault {
    use std::cell::Cell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Fault {
        /// The next capture is refused.
        Capture,
        /// The next launch reports an error after its kernels were queued.
        Launch,
    }

    thread_local!(static NEXT: Cell<Option<Fault>> = const { Cell::new(None) });

    pub fn set(f: Fault) {
        NEXT.with(|n| n.set(Some(f)));
    }

    pub(super) fn take(f: Fault) -> bool {
        NEXT.with(|n| n.get() == Some(f) && n.replace(None).is_some())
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
        assert_eq!((g.captures, g.replays), (want_captures, steps - want_captures), "window {window}");
    }

    #[test]
    fn graphed_decode_equals_eager_decode_across_buckets_and_pages() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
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
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let g = windows_case(DECODE_GRAPH_CAP);
        assert!(g.replays > 0, "no graph was replayed");
        assert_eq!(g.evictions(), 0);
    }

    /// The same rounds with two graphs held at once: the cap holds, and a graph dropped and captured again gives the same bits.
    #[test]
    fn capped_graphs_equal_eager() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let g = windows_case(2);
        assert_eq!(g.len(), 2);
        assert!(g.evictions() > 0);
        assert_eq!(g.evictions() as usize + 2, g.captures);
    }

    fn windows_case(cap: usize) -> DecodeGraphs {
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut eager = Forward::new(&cfg, &w, 2, 4096).unwrap();
        let mut graphed = Forward::new(&cfg, &w, 2, 4096).unwrap();
        eager.enable_verify(16).unwrap();
        graphed.enable_verify(16).unwrap();
        let mut g = DecodeGraphs::new(&graphed).unwrap();
        assert_eq!(g.graphs.capacity(), DECODE_GRAPH_CAP);
        g.graphs = GraphLru::new(cap);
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

    /// A decode step whose launch failed may have moved the state: its position does not move and the forward takes no more calls.
    #[test]
    fn a_failed_decode_launch_stops_the_forward() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 1, 4096).unwrap();
        let mut g = DecodeGraphs::new(&f).unwrap();
        // a refused capture ran nothing: the call is made again
        fault::set(fault::Fault::Capture);
        assert!(f.advance_graphed(&mut g, &st, &[1], &[1], &[0]).is_err());
        f.advance_graphed(&mut g, &st, &[1], &[1], &[0]).unwrap();
        fault::set(fault::Fault::Launch);
        assert!(matches!(f.advance_graphed(&mut g, &st, &[2], &[1], &[0]), Err(ForwardError::Cuda(_))));
        assert_eq!(f.position(0), 1);
        for e in [f.advance_graphed(&mut g, &st, &[2], &[1], &[0]), f.advance(&st, &[2], &[1], &[0]), f.reset_slot(&st, 0)] {
            assert!(e.unwrap_err().to_string().contains("takes no more calls"));
        }
        st.sync().unwrap();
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
            let (captures0, capture_time0) = (g.captures, g.capture_time);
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
                g.captures - captures0,
                (g.capture_time - capture_time0).as_secs_f64() * 1e3
            );
        }
    }

    #[test]
    fn a_spoiled_capture_is_fatal_only_on_a_sticky_fault() {
        let of = |e| capture_error(&"step", e);
        for code in [1, 9, 801, 900, 901, 906, 910] {
            assert!(matches!(of(CaptureError::Refused(CudaError(code))), ForwardError::Shape(_)), "{code} refused");
            assert!(matches!(of(CaptureError::Closure(ForwardError::Cuda(CudaError(code)))), ForwardError::Shape(_)), "{code}");
        }
        for code in [700, 719] {
            assert!(matches!(of(CaptureError::Refused(CudaError(code))), ForwardError::Cuda(c) if c.0 == code), "{code} refused");
            let closure = CaptureError::Closure(ForwardError::Cuda(CudaError(code)));
            assert!(matches!(of(closure), ForwardError::Cuda(c) if c.0 == code), "{code}");
        }
        let own = CaptureError::Closure(ForwardError::Shape("a width".into()));
        assert!(matches!(of(own), ForwardError::Shape(w) if w == "a width"));
    }

    #[test]
    fn mixed_or_mismatched_calls_are_refused() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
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
}
