//! The speculative decode step of NemoChonk as one CUDA graph: [`Forward::spec_step`] commits the open verify window,
//! drafts the next tokens with the MTP block from the kept rows (the trunk's hidden rows, read in place) and runs the next
//! verify window over them, with no host step and no wait inside: the host's part of a step is reading the window's logits
//! and the drafts, choosing the keep counts and the next first tokens, and writing them.
//!
//! ```text
//! host:   keep[j], first[j] (the trunk's own next token), the round's positions and tokens  -> stream-ordered writes
//! graph:  commit(keep) -> draft round (depth d, catch-up = the kept rows) -> embed [first ; drafts] -> verify window
//! host:   read the window's logits and drafts; accept
//! ```
//!
//! Every stream of a step drafts the same depth and its window is `1 + depth` rows: the window's row arrays then do not
//! change from one step to the next but for the positions, so the commit of the last window and the next window share
//! them. The key closes every host value: the streams, the depth, the catch-up rows (the sum of the keeps), each depth's
//! indexer bucket and the window's (`super::graph::n_max_bucket`), and the owners of the buffers the graph reads: the window
//! state, the drafter and the row arrays. The cache is bounded as the decode graphs' is (`super::graph`).
//!
//! The contract (tests below): the step's logits, drafts, margins, positions, recurrent state and both caches are those of
//! the eager calls in the same order (`commit`, `DeviceMtp::round`, `verify`), bit for bit.

use super::forward::{shape, Forward, R};
use super::graph::{n_max_bucket, DecodeGraphs, GraphCalls};
use super::memory::STEP_GRAPH_CAP;
use super::mtp::{MtpCursor, MAX_DEPTH};
use super::mtp_device::{DeviceJob, DeviceMtp, RoundShape};
use gb_cuda::gdn::Batch;
use gb_cuda::nck_dsa;
use gb_cuda::nck_mtp;
use gb_cuda::rt::{DevBuf, HostStage, Stream};
#[cfg(test)]
use gb_engine::Proposal;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct StepKey {
    streams: usize,
    depth: usize,
    catch_up: usize,
    round_n_max: [usize; MAX_DEPTH],
    window_n_max: usize,
    spec: u64,
    mtp: u64,
    /// The row arrays ([`DecodeGraphs`]) the graph reads.
    arrays: u64,
}

/// The step graphs of one forward and one drafter.
pub struct StepGraphs {
    pub(super) calls: GraphCalls<StepKey>,
    stage: HostStage,
}

impl StepGraphs {
    pub fn new() -> R<Self> {
        Ok(Self { calls: GraphCalls::new(STEP_GRAPH_CAP), stage: HostStage::new() })
    }
}

/// One stream of a step: its slot, its sequence after the keep (the window's kept tokens and the trunk's next token last),
/// and its depth.
pub struct StepJob<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub depth: usize,
}

impl<'w> Forward<'w> {
    /// Embeds the token rows `ids` (i32 on the device) into the call's input: the embedding rows, gathered on the device.
    pub(super) fn embed_device(&mut self, st: &Stream, ids: &DevBuf, rows: usize) -> R<()> {
        let dim = self.share.geom.dim;
        nck_mtp::gather(st, &self.w.embed, ids, dim, &mut self.work.x, rows)?;
        Ok(())
    }

    /// One speculative decode step (module doc): commits the open window (run by [`Forward::verify_graphed`] or by the last
    /// step) keeping `keep[j]` rows of stream `j`, drafts `depth` tokens a stream with `mtp` from the kept rows, and runs the
    /// next window `[jobs[j].tokens.last() ; drafts]`. Returns the round's shape: [`DeviceMtp::proposals`] and [`DeviceMtp::window_tokens`] read the
    /// drafts, [`Forward::logits`] the window's logits, once the stream is done. On an error before the launch nothing ran and the
    /// open window still awaits its commit; after a failed launch the forward refuses every call.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_step(
        &mut self,
        g: &mut DecodeGraphs,
        sg: &mut StepGraphs,
        mtp: &mut DeviceMtp,
        cursors: &mut [MtpCursor],
        st: &Stream,
        keep: &[usize],
        jobs: &[StepJob<'_>],
    ) -> R<RoundShape> {
        self.check_graphs(g)?;
        let Some(sp) = self.spec.as_ref() else {
            return shape("a step before enable_verify".into());
        };
        let (lens, slots, graphed) = sp.check_keep(keep)?;
        if !graphed {
            return shape("a step commits a window a graph ran".into());
        }
        let spec = sp.id;
        let depth = jobs.first().map_or(0, |j| j.depth);
        if jobs.len() != slots.len()
            || jobs.iter().zip(&slots).any(|(j, &s)| j.slot != s || j.depth != depth)
            || lens.iter().any(|&n| n != depth + 1)
        {
            return shape(format!(
                "a step drafts depth {depth} for the window's streams in its order, each window {} rows",
                depth + 1
            ));
        }
        // the window's rows: stream j's start at j * (depth + 1); its catch-up reads its kept rows there
        for (j, job) in jobs.iter().enumerate() {
            if job.tokens.len() != self.position(job.slot) + keep[j] + 1 {
                return shape(format!(
                    "slot {}: {} tokens after keeping {} of the window at position {}",
                    job.slot,
                    job.tokens.len(),
                    keep[j],
                    self.position(job.slot)
                ));
            }
        }
        // host state: the commit's counts and positions, the round's arrays, the next window's arrays and first rows (the
        // window is closed on the host first, so the next window's positions follow the keep; a refusal reopens it)
        self.close_window(&slots, keep);
        let prepared = self.prepare_step(g, sg, mtp, cursors, st, keep, jobs, &slots, &lens, depth);
        let (round, rows) = match prepared {
            Ok(v) => v,
            Err(e) => {
                self.reopen_window(&lens, &slots, keep);
                return Err(e);
            }
        };
        let key = StepKey {
            streams: jobs.len(),
            depth,
            catch_up: round.catch_up,
            round_n_max: round.n_max,
            window_n_max: g.rows.n_max,
            spec,
            mtp: mtp.id,
            arrays: g.id,
        };
        self.spec.as_mut().expect("checked above").set_running(true);
        let n_seq = jobs.len();
        let batch = Batch { seq_start: &g.seq_start, slot: &g.slot, n_seq, rows, n_slots: self.slots };
        let dsa_rows = if self.dsa.is_some() { Some(&g.rows) } else { None };
        let done = {
            let launches = || -> R<()> {
                self.commit_kernels(st, &batch)?;
                mtp.round_kernels(st, &round, &self.work.read_a)?;
                self.embed_device(st, mtp.window_ids(), rows)?;
                self.trunk(st, rows, &batch, dsa_rows)
            };
            sg.calls.run(st, key, launches)
        };
        self.spec.as_mut().expect("checked above").set_running(false);
        if let Err(f) = done {
            if !f.launched {
                // neither the commit nor the next window ran
                self.reopen_window(&lens, &slots, keep);
            }
            return Err(self.graph_failed(f));
        }
        self.spec.as_mut().expect("checked above").open_window(&lens, &slots, true);
        for j in jobs {
            cursors[j.slot].finish(j.tokens.len());
        }
        Ok(round)
    }

    /// The host writes of a step (all in `st`'s order) after its window is closed on the host: returns the round's shape
    /// (its indexer buckets set) and the next window's rows.
    #[allow(clippy::too_many_arguments)]
    fn prepare_step(
        &mut self,
        g: &mut DecodeGraphs,
        sg: &mut StepGraphs,
        mtp: &mut DeviceMtp,
        cursors: &[MtpCursor],
        st: &Stream,
        keep: &[usize],
        jobs: &[StepJob<'_>],
        slots: &[usize],
        lens: &[usize],
        depth: usize,
    ) -> R<(RoundShape, usize)> {
        let hidden_rows: Vec<Vec<usize>> =
            (0..jobs.len()).map(|j| (j * (depth + 1)..j * (depth + 1) + keep[j]).collect()).collect();
        let djobs: Vec<DeviceJob> = jobs
            .iter()
            .zip(&hidden_rows)
            .map(|(j, h)| DeviceJob { slot: j.slot, tokens: j.tokens, hidden_rows: h, depth })
            .collect();
        let mut round = mtp.round_inputs(st, cursors, &djobs, &self.work.read_a)?;
        let mcap = mtp.window().div_ceil(nck_dsa::PAGE) * nck_dsa::PAGE;
        for k in 0..depth {
            round.n_max[k] = n_max_bucket(round.n_max[k], mcap);
        }
        let firsts: Vec<u32> = jobs.iter().map(|j| *j.tokens.last().expect("a token")).collect();
        mtp.stage_window_starts(st, &firsts, depth)?;
        let rows = jobs.len() * (depth + 1);
        let ids_host: Vec<u32> = vec![0; rows];
        let (row_slot, row_pos) = self.check_call(&ids_host, lens, slots)?;
        // the window's rows run past every row the round's drafts write
        self.reserve_rows(st, lens, slots)?;
        g.stage.sync(st)?;
        sg.stage.sync(st)?;
        g.write(st, lens, slots, &row_slot, &row_pos)?;
        let cap = self.window.div_ceil(nck_dsa::PAGE) * nck_dsa::PAGE;
        g.rows.n_max = n_max_bucket(g.rows.n_max, cap);
        self.spec.as_mut().expect("checked by the caller").stage.sync(st)?;
        self.stage_keep(st, keep)?;
        Ok((round, rows))
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::super::forward::tests::{ids, Rng, VOCAB, WINDOW};
    use super::super::graph::fault::{self, Fault};
    use super::super::mtp_device::tests::{same_proposals, setup};
    use super::*;

    const DEPTH: usize = 3;

    struct Lane {
        toks: Vec<Vec<u32>>,
        cursors: Vec<MtpCursor>,
        proposals: Vec<Proposal>,
        logits: Vec<Vec<u32>>,
    }

    fn logits(f: &Forward, st: &Stream, rows: usize) -> Vec<u32> {
        st.sync().unwrap();
        f.logits().to_vec::<u32>().unwrap()[..rows * VOCAB].to_vec()
    }

    fn pick(bits: &[u32]) -> u32 {
        let r: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
        super::super::mtp_device::argmax_margin(&r).0
    }

    /// Two streams: a prefill, an eager drafter round from it and a first window, then `steps` steps each choosing every
    /// stream's keep at random (`keep_seed`) and its next token from the kept row. `graphed`: each step is
    /// [`Forward::spec_step`] (the first window by [`Forward::verify_graphed`]); else the eager calls in the same order:
    /// `commit`, `DeviceMtp::round`, `verify`.
    fn run(graphed: bool, prompts: &[&[u32]], steps: usize, keep_seed: u64) -> (Lane, Vec<u8>, Vec<u8>, (usize, usize)) {
        let (lane, kv, ik, sg) = run_with(graphed, prompts, steps, keep_seed, &Twist::default());
        (lane, kv, ik, (sg.calls.captures, sg.calls.replays))
    }

    /// What a graphed [`run_with`] does besides stepping.
    #[derive(Default)]
    struct Twist {
        /// The first step meets this fault; one that ran nothing is made again.
        first: Option<Fault>,
        /// Every step gets row arrays of its own (the old ones stay allocated).
        new_arrays: bool,
        /// The step graphs held at once.
        cap: Option<usize>,
    }

    fn run_with(
        graphed: bool,
        prompts: &[&[u32]],
        steps: usize,
        keep_seed: u64,
        twist: &Twist,
    ) -> (Lane, Vec<u8>, Vec<u8>, StepGraphs) {
        let (cfg, w, mw) = setup();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        f.enable_verify(16).unwrap();
        let mut m = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, 2, WINDOW).unwrap();
        let mut g = DecodeGraphs::new(&f).unwrap();
        let mut old = vec![];
        let mut sg = StepGraphs::new().unwrap();
        if let Some(cap) = twist.cap {
            sg.calls = GraphCalls::new(cap);
        }
        let slots = [1usize, 0];
        let n = prompts.len();
        let lens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        let flat: Vec<u32> = prompts.concat();
        f.advance(&st, &flat, &lens, &slots).unwrap();
        let l = logits(&f, &st, flat.len());
        let mut lane = Lane { toks: vec![], cursors: vec![MtpCursor::default(); 2], proposals: vec![], logits: vec![] };
        let mut at = 0;
        let mut hidden_rows = vec![];
        for p in prompts {
            let mut t = p.to_vec();
            t.push(pick(&l[(at + p.len() - 1) * VOCAB..(at + p.len()) * VOCAB]));
            lane.toks.push(t);
            hidden_rows.push((at..at + p.len()).collect::<Vec<usize>>());
            at += p.len();
        }
        let mut rk = Rng(keep_seed);
        let wl = vec![DEPTH + 1; n];
        for step in 0..=steps {
            if step == 0 {
                let jobs: Vec<DeviceJob> = (0..n)
                    .map(|j| DeviceJob { slot: slots[j], tokens: &lane.toks[j], hidden_rows: &hidden_rows[j], depth: DEPTH })
                    .collect();
                let shape = m.round(&st, &mut lane.cursors, &jobs, f.hidden()).unwrap();
                st.sync().unwrap();
                let props = m.proposals(&shape).unwrap();
                let mut win = vec![];
                for j in 0..n {
                    win.push(*lane.toks[j].last().unwrap());
                    win.extend_from_slice(&props[j].tokens);
                }
                lane.proposals.extend(props);
                if graphed {
                    f.verify_graphed(&mut g, &st, &win, &wl, &slots).unwrap();
                } else {
                    f.verify(&st, &win, &wl, &slots).unwrap();
                }
            } else {
                let l = lane.logits.last().unwrap().clone();
                let props = &lane.proposals[lane.proposals.len() - n..];
                let mut keep = vec![];
                for j in 0..n {
                    let k = 1 + (rk.next() % (DEPTH as u64 + 1)) as usize;
                    let row = j * (DEPTH + 1) + k - 1;
                    let next = pick(&l[row * VOCAB..(row + 1) * VOCAB]);
                    let drafted = props[j].tokens[..k - 1].to_vec();
                    lane.toks[j].extend_from_slice(&drafted);
                    lane.toks[j].push(next);
                    keep.push(k);
                }
                let props = if graphed {
                    let jobs: Vec<StepJob> =
                        (0..n).map(|j| StepJob { slot: slots[j], tokens: &lane.toks[j], depth: DEPTH }).collect();
                    if twist.new_arrays {
                        old.push(std::mem::replace(&mut g, DecodeGraphs::new(&f).unwrap()));
                    }
                    if let (Some(first), 1) = (twist.first, step) {
                        fault::set(first);
                        if first == Fault::Argument {
                            let before = f.pos.clone();
                            f.spec_step(&mut g, &mut sg, &mut m, &mut lane.cursors, &st, &keep, &jobs).unwrap_err();
                            assert_eq!(f.pos, before, "a refused step moved a position");
                            assert!(f.spec.as_ref().unwrap().awaiting(), "the window no longer awaits its commit");
                        }
                    }
                    let shape = f.spec_step(&mut g, &mut sg, &mut m, &mut lane.cursors, &st, &keep, &jobs).unwrap();
                    st.sync().unwrap();
                    let props = m.proposals(&shape).unwrap();
                    let win = m.window_tokens(&shape).unwrap();
                    for j in 0..n {
                        assert_eq!(win[j * (DEPTH + 1)], *lane.toks[j].last().unwrap(), "step {step}: first row");
                        assert_eq!(&win[j * (DEPTH + 1) + 1..(j + 1) * (DEPTH + 1)], &props[j].tokens[..], "step {step}");
                    }
                    props
                } else {
                    f.commit(&st, &keep).unwrap();
                    let h: Vec<Vec<usize>> = (0..n).map(|j| (j * (DEPTH + 1)..j * (DEPTH + 1) + keep[j]).collect()).collect();
                    let jobs: Vec<DeviceJob> = (0..n)
                        .map(|j| DeviceJob { slot: slots[j], tokens: &lane.toks[j], hidden_rows: &h[j], depth: DEPTH })
                        .collect();
                    let shape = m.round(&st, &mut lane.cursors, &jobs, f.hidden()).unwrap();
                    st.sync().unwrap();
                    let props = m.proposals(&shape).unwrap();
                    let mut win = vec![];
                    for j in 0..n {
                        win.push(*lane.toks[j].last().unwrap());
                        win.extend_from_slice(&props[j].tokens);
                    }
                    f.verify(&st, &win, &wl, &slots).unwrap();
                    props
                };
                lane.proposals.extend(props);
            }
            lane.logits.push(logits(&f, &st, n * (DEPTH + 1)));
        }
        st.sync().unwrap();
        let (kv, ik) = m.cache_bytes().unwrap();
        (lane, kv, ik, sg)
    }

    /// A twisted graphed run gives the eager run's sequences, logits, drafts and drafter cache; its step graphs.
    fn twisted_equals_eager(what: &str, steps: usize, twist: &Twist) -> StepGraphs {
        let mut r = Rng(0x7374_6571);
        let (pa, pb) = (ids(&mut r, 45), ids(&mut r, 30));
        let (e, ekv, eik, _) = run(false, &[&pa, &pb], steps, 0x6b33);
        let (g, gkv, gik, sg) = run_with(true, &[&pa, &pb], steps, 0x6b33, twist);
        assert_eq!(e.toks, g.toks, "{what}: sequences");
        assert!(e.logits == g.logits, "{what}: logits");
        same_proposals(what, &e.proposals, &g.proposals);
        assert!(ekv == gkv && eik == gik, "{what}: the drafter's cache differs");
        assert_eq!(sg.calls.captures + sg.calls.replays + sg.calls.direct, steps, "{what}");
        sg
    }

    /// A step that ran nothing leaves the window awaiting its commit at the positions before the step, and the same step made
    /// again gives the eager calls' bits.
    #[test]
    fn a_refused_step_leaves_the_window_open_and_can_be_made_again() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let sg = twisted_equals_eager("refused once", 6, &Twist { first: Some(Fault::Argument), ..Twist::default() });
        assert!(sg.calls.refused.is_empty() && sg.calls.direct == 0);
    }

    /// A step whose capture the runtime refuses runs its commit, its drafts and its window without a graph, and so does every
    /// later step of its key, with the eager calls' bits; steps of other keys keep their graphs.
    #[test]
    fn a_step_whose_capture_is_refused_runs_without_a_graph() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let sg =
            twisted_equals_eager("no graph for the first step", 14, &Twist { first: Some(Fault::Capture), ..Twist::default() });
        assert_eq!(sg.calls.refused.len(), 1);
        assert!(sg.calls.direct > 1 && sg.calls.captures > 0, "{} direct, {} captured", sg.calls.direct, sg.calls.captures);
    }

    /// A step graph replays only over the row arrays it was captured with: steps over new arrays capture their own graphs.
    #[test]
    fn a_step_graph_belongs_to_its_row_arrays() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let sg = twisted_equals_eager("new arrays every step", 14, &Twist { new_arrays: true, ..Twist::default() });
        assert_eq!((sg.calls.captures, sg.calls.replays), (14, 0));
    }

    /// The step graphs stay at their cap, and a step whose graph was dropped is captured again with the same bits.
    #[test]
    fn capped_step_graphs_equal_the_eager_calls() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        assert_eq!(StepGraphs::new().unwrap().calls.graphs.capacity(), STEP_GRAPH_CAP);
        let sg = twisted_equals_eager("two graphs", 14, &Twist { cap: Some(2), ..Twist::default() });
        assert_eq!(sg.calls.graphs.len(), 2);
        assert!(sg.calls.evictions() > 0);
        assert_eq!(sg.calls.evictions() as usize + 2, sg.calls.captures);
    }

    /// A step whose launch failed may have run in part: the forward refuses every later call, so no position without its state
    /// is ever read.
    #[test]
    fn a_failed_step_launch_stops_the_forward() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w, mw) = setup();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 1, WINDOW).unwrap();
        f.enable_verify(8).unwrap();
        let mut m = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, 1, WINDOW).unwrap();
        let (mut g, mut sg) = (DecodeGraphs::new(&f).unwrap(), StepGraphs::new().unwrap());
        let mut cursors = vec![MtpCursor::default()];
        f.verify_graphed(&mut g, &st, &[1, 2], &[2], &[0]).unwrap();
        fault::set(Fault::Launch);
        let job = |tokens| [StepJob { slot: 0, tokens, depth: 1 }];
        let e = f.spec_step(&mut g, &mut sg, &mut m, &mut cursors, &st, &[2], &job(&[1, 2, 3])).unwrap_err();
        assert!(matches!(e, super::super::forward::ForwardError::Cuda(_)), "{e}");
        let stopped = |what: &str, e: R<()>| {
            let e = e.expect_err(what).to_string();
            assert!(e.contains("takes no more calls"), "{what}: {e}");
        };
        stopped("advance", f.advance(&st, &[3], &[1], &[0]));
        stopped("advance_graphed", f.advance_graphed(&mut g, &st, &[3], &[1], &[0]));
        stopped("verify", f.verify(&st, &[3], &[1], &[0]));
        stopped("verify_graphed", f.verify_graphed(&mut g, &st, &[3], &[1], &[0]));
        stopped("commit", f.commit(&st, &[1]));
        stopped("commit_graphed", f.commit_graphed(&mut g, &st, &[1]));
        stopped("spec_step", f.spec_step(&mut g, &mut sg, &mut m, &mut cursors, &st, &[1], &job(&[1, 2, 3])).map(|_| ()));
        stopped("reset_slot", f.reset_slot(&st, 0));
        stopped("enable_verify", f.enable_verify(8));
        let mut store = super::super::prefix::SnapshotStore::new(&f, 1, 1, None).unwrap();
        stopped("snapshot", f.snapshot(&st, 0, &mut store).map(|_| ()));
        st.sync().unwrap();
    }

    /// Bytes of device-visible memory one fused step's graph holds on the small trunk (three blocks), two streams at depth 3:
    /// every step gets its own row arrays, so each captures a graph. A measurement (`memory::STEP_GRAPH_BYTES`), run by name.
    #[test]
    #[ignore = "a measurement of free device memory: run it alone"]
    fn step_graph_bytes_on_the_small_trunk() {
        let mut r = Rng(0x7374_6572);
        let (pa, pb) = (ids(&mut r, 45), ids(&mut r, 30));
        let steps = 60;
        // the first run's allocations stay with the driver, so the second run's growth is its graphs
        drop(run_with(true, &[&pa, &pb], 4, 1, &Twist { new_arrays: true, ..Twist::default() }));
        let before = gb_cuda::rt::mem_info().unwrap().0 as i64;
        let (_, _, _, sg) = run_with(true, &[&pa, &pb], steps, 1, &Twist { new_arrays: true, ..Twist::default() });
        assert_eq!(sg.calls.graphs.len(), steps);
        let held = before - gb_cuda::rt::mem_info().unwrap().0 as i64;
        eprintln!("step graphs: {steps} hold {held} B, {} B a graph", held / steps as i64);
    }

    /// A graphed speculative step (commit, drafter round, next window as one graph) is the eager calls in the same order,
    /// bit for bit: each window's logits, the drafts and their margins, the sequences, and the drafter's cache bytes; keeps
    /// of every length, across replays of one graph and captures of new catch-up shapes.
    #[test]
    fn a_graphed_step_equals_the_eager_calls() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let mut r = Rng(0x7374_6570);
        let (pa, pb) = (ids(&mut r, 45), ids(&mut r, 30));
        for seed in [0x6b31u64, 0x6b32] {
            let steps = 14;
            let (e, ekv, eik, _) = run(false, &[&pa, &pb], steps, seed);
            let (g, gkv, gik, (captures, replays)) = run(true, &[&pa, &pb], steps, seed);
            assert_eq!(e.toks, g.toks, "seed {seed:#x}: sequences");
            for (k, (a, b)) in e.logits.iter().zip(&g.logits).enumerate() {
                assert!(a == b, "seed {seed:#x}: window {k} logits");
            }
            same_proposals(&format!("seed {seed:#x}"), &e.proposals, &g.proposals);
            assert!(ekv == gkv && eik == gik, "seed {seed:#x}: the drafter's cache differs");
            assert_eq!(captures + replays, steps, "seed {seed:#x}");
            assert!(replays > 0, "seed {seed:#x}: no replay");
            eprintln!("graphed step, seed {seed:#x}: {steps} steps equal ({captures} captures, {replays} replays)");
        }
    }

    use crate::families::nemochonk::forward::tests::also_on_flash;
    also_on_flash! {
        a_graphed_step_equals_the_eager_calls,
    }

    use crate::families::nemochonk::forward::tests::also_on_bf16_rows;
    also_on_bf16_rows! {
        a_graphed_step_equals_the_eager_calls,
    }
}
