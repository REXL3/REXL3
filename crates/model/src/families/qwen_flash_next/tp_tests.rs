use super::*;
use crate::families::qwen_flash_next::backend::FlashNextBackend;
use crate::full_row::{HostRows, RowDtype, RowLayout};
use crate::lockstep::{FamilyCall, FollowerConfig};
use gb_engine::{Backend, FullRow, FullRows, ProposeRequest, RowAt, RowRequest};
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Log = Arc<Mutex<Vec<String>>>;

/// A recording runtime: every model call is logged; windows answer a candidate table that is a function of the batch (so a follower
/// answering another batch is caught by the digest); `skew` changes one answer (a rank that diverges).
struct Rec {
    log: Log,
    skew: bool,
    dflash: bool,
    /// The first token of the last window, and the prompt rows kept: a row of this runtime is its fed token in every column.
    window: Vec<i32>,
    kept: HostRows,
}

impl Rec {
    fn new(log: Log) -> Self {
        let kept = HostRows::new(4, RowLayout { dtype: RowDtype::Bf16, stride: 42, valid: 42 });
        Rec { log, skew: false, dflash: false, window: Vec::new(), kept }
    }
    fn note(&self, s: String) {
        self.log.lock().unwrap().push(s);
    }
    fn cands(&self, b: &RowBatch, count: usize) -> Candidates {
        let ids: Vec<i32> = (0..b.rows * count).map(|i| (b.ids[i / count] + i as i32 + i32::from(self.skew)) % 42).collect();
        Candidates { rows: b.rows, count, ids, vals: vec![1.0; b.rows * count] }
    }
}

impl FlashNextRuntime for Rec {
    fn vocab_size(&self) -> usize {
        42
    }
    fn has_mtp(&self) -> bool {
        false
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.note(format!("begin {slot}"));
        Ok(())
    }
    fn end_slot(&mut self, slot: usize) {
        self.note(format!("end {slot}"));
    }
    fn prefill_chunk(&mut self, b: &RowBatch, path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        self.note(format!("prefill {:?} {:?} {path:?} {want:?}", b.positions, b.ids));
        if want.is_some() {
            let row = vec![*b.ids.last().unwrap() as f32; 42];
            self.kept.keep_with(b.seq_slot[0] as usize, 0, || Ok::<_, ModelError>(row))?;
        }
        Ok(want.map(|w| {
            let last = RowBatch::from_requests(&[RowRequest {
                slot: b.seq_slot[0] as usize,
                tokens: vec![*b.ids.last().unwrap() as u32],
                first_position: 0,
            }]);
            self.cands(&last, w)
        }))
    }
    fn mtp_after_prefill(&mut self, _: usize, _: usize, _: &[u32], _: Option<u32>, _: PrefillPath) -> Result<(), ModelError> {
        panic!("no MTP head on a group")
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        self.note(format!("window {:?} {:?} {count}", b.positions, b.ids));
        self.window = b.ids.clone();
        Ok(self.cands(b, count))
    }
    fn window_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        Ok(vec![self.window[row] as f32; 42])
    }
    fn host_rows(&self) -> Option<&HostRows> {
        Some(&self.kept)
    }
    fn host_rows_mut(&mut self) -> Option<&mut HostRows> {
        Some(&mut self.kept)
    }
    fn window_candidates_dv(&mut self, b: &RowBatch, count: usize) -> Result<Option<Candidates>, ModelError> {
        self.note(format!("window_dv {:?} {:?} {count}", b.positions, b.ids));
        let c = self.cands(b, count);
        let ids = (0..c.rows).map(|r| c.ids[r * count]).collect();
        Ok(Some(Candidates { rows: c.rows, count: 1, ids, vals: vec![1.0; c.rows] }))
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.note(format!("commit {slot} {keep}"));
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        self.note("flush".into());
        Ok(())
    }
    fn mtp_propose(&mut self, _: usize, _: &[u32], _: usize) -> Result<Vec<u32>, ModelError> {
        panic!("no MTP head on a group")
    }
    fn has_dflash(&self) -> bool {
        self.dflash
    }
    fn set_dflash_from(&mut self, slot: usize, from: usize) {
        if self.dflash {
            self.note(format!("dflash_from {slot} {from}"));
        }
    }
    fn dflash_ready(&self, _: usize, _: usize) -> bool {
        self.dflash
    }
    fn dflash_draft(&mut self, asks: &[DflashAsk<'_>]) -> Result<Vec<Vec<u32>>, ModelError> {
        self.note(format!("dflash_draft {}", asks.len()));
        Ok(asks.iter().map(|a| vec![3; a.depth]).collect())
    }
}

fn t() -> TpTimeouts {
    TpTimeouts {
        connect: Duration::from_secs(5),
        ready: Duration::from_secs(5),
        peer: Duration::from_secs(5),
        write: Duration::from_secs(5),
        barrier: Duration::from_secs(5),
        hang_exit: None,
        ..TpTimeouts::default()
    }
}

/// A leader backend over a follower thread, both recording.
fn group(follower: Rec, leader: Rec) -> (FlashNextBackend<TpLeader<Rec>>, std::thread::JoinHandle<FollowerExit>) {
    let (a, b) = Link::pair(Duration::from_secs(30)).unwrap();
    let h = std::thread::spawn(move || run_follower(follower, b, FollowerConfig::new(t())).unwrap());
    (FlashNextBackend::with_runtime(lead(leader, vec![a], t()), 4, 0, true), h)
}

/// The engine calls of a short session: a prompt in slices (chunk 4), a second one in a piece, two windows (one greedy-gathered), their
/// commits, a draft round, the releases.
fn drive(be: &mut dyn Backend) -> Vec<String> {
    let mut out = Vec::new();
    let p: Vec<u32> = (10..19).collect();
    let mut done = 0;
    loop {
        let s = be.prefill_slice(0, &p, &[], done, 3);
        done = s.done;
        if let Some(r) = s.row {
            out.push(format!("{:?}", r.ids));
            break;
        }
    }
    out.push(format!("{:?}", be.prefill(1, 0, &[40, 41], 3).ids));
    let w = vec![
        RowRequest { slot: 0, tokens: vec![9, 8, 7], first_position: 9 },
        RowRequest { slot: 1, tokens: vec![5], first_position: 2 },
    ];
    out.extend(be.step(&w, 3).iter().flatten().map(|r| format!("{:?}", r.ids)));
    be.commit(0, 2);
    be.commit(1, 1);
    let g = gb_sampling::Sampling { temperature: 0.0, ..Default::default() };
    let toks: Vec<u32> = (0..12).collect();
    let props = be.propose_batch(&[ProposeRequest { slot: 0, tokens: &toks, sampling: &g, max: 4 }]);
    out.push(format!("{props:?}"));
    out.extend(
        be.step_verified(&[RowRequest { slot: 0, tokens: vec![5, 6], first_position: 11 }], 3, &[true])
            .iter()
            .flatten()
            .map(|r| format!("{:?}", r.ids)),
    );
    be.commit(0, 1);
    be.release(1);
    be.release(0);
    out
}

#[test]
fn the_follower_replays_rank_zeros_calls_exactly_and_they_are_the_single_node_backends_calls() {
    let (l0, l1, single): (Log, Log, Log) = (Log::default(), Log::default(), Log::default());
    let (mut be, h) = group(Rec::new(l1.clone()), Rec { dflash: true, ..Rec::new(l0.clone()) });
    let rows = drive(&mut be);
    assert!(be.take_error().is_none(), "{:?}", be.take_error());
    drop(be);
    assert!(matches!(h.join().unwrap(), FollowerExit::Shutdown(..) | FollowerExit::Stopped), "the follower ends cleanly");
    let mut one = FlashNextBackend::with_runtime(Rec { dflash: true, ..Rec::new(single.clone()) }, 4, 0, true);
    assert_eq!(drive(&mut one), rows, "the group answers what one node answers");
    let (l0, l1, single) = (l0.lock().unwrap().clone(), l1.lock().unwrap().clone(), single.lock().unwrap().clone());
    assert_eq!(l0, single, "rank 0 runs the single-node backend's model calls");
    // the follower: the same calls minus the draft's (rank 0's alone: its bookkeeping and its round)
    let model_calls: Vec<String> = single.iter().filter(|c| !c.starts_with("dflash")).cloned().collect();
    assert_eq!(l1, model_calls, "the follower replays every model call, and none of the draft's");
    assert!(single.iter().any(|c| c.starts_with("dflash_draft")), "the session drafted");
    assert!(l1.iter().any(|c| c.starts_with("window_dv")), "the gathered window reached the follower");
}

/// The leader of a group reads whole rows (sampling penalties, replies held to a format) from its own head: a watched slot's prompt row and
/// every row of the last step, without a call that the follower would have to make.
#[test]
fn rank_zero_reads_its_own_whole_rows() {
    let (follower, leader) = (Log::default(), Log::default());
    let (mut be, h) = group(Rec::new(follower.clone()), Rec::new(leader.clone()));
    assert!(matches!(be.full_rows(), FullRows::Readable));
    be.watch_full_rows(1, true);
    for (slot, last) in [(0, 40), (1, 41)] {
        be.prefill(slot, 0, &[7, last], 3);
    }
    be.step(&[(0, vec![3]), (1, vec![5, 6])].map(|(slot, tokens)| RowRequest { slot, tokens, first_position: 2 }), 3);
    let calls = leader.lock().unwrap().len();
    let mut row = |at| match be.full_row(at) {
        FullRow::Row(v) => Some((v.len(), v[0])),
        FullRow::Unsupported(_) => None,
    };
    assert_eq!(row(RowAt::Prefill { slot: 1 }), Some((42, 41.0)));
    assert_eq!([0, 1].map(|j| row(RowAt::Step { req: 1, row: j })), [Some((42, 5.0)), Some((42, 6.0))]);
    assert_eq!((row(RowAt::Prefill { slot: 0 }), row(RowAt::Step { req: 0, row: 0 })), (None, None), "slot 0 is not watched");
    assert_eq!(leader.lock().unwrap().len(), calls);
    drop(be);
    h.join().unwrap();
    assert_eq!(*follower.lock().unwrap(), *leader.lock().unwrap());
}

#[test]
fn a_rank_that_answers_differently_loses_the_group_naming_the_call() {
    let (mut be, h) = group(Rec { skew: true, ..Rec::new(Log::default()) }, Rec::new(Log::default()));
    let _ = be.step(&[RowRequest { slot: 0, tokens: vec![1], first_position: 0 }], 2);
    // the divergence is found when the follower's ack arrives (asynchronously): a later fallible call reports the lost group
    let mut e = None;
    for i in 0..100 {
        let _ = be.step(&[RowRequest { slot: 0, tokens: vec![2], first_position: 1 + i }], 2);
        e = be.take_error();
        if e.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let e = e.expect("the group is lost");
    assert!(e.fatal && e.message.contains("window_candidates"), "{e:?}");
    drop(be);
    let _ = h.join();
}

#[test]
fn every_call_round_trips_the_wire() {
    let b = RowBatch::from_requests(&[
        RowRequest { slot: 1, tokens: vec![3, 4], first_position: 7 },
        RowRequest { slot: 0, tokens: vec![9], first_position: 2 },
    ]);
    let calls = [
        FnCall::Prefill { batch: b.clone(), tiled: true, want: Some(4) },
        FnCall::Prefill { batch: b.clone(), tiled: false, want: None },
        FnCall::WindowDv { batch: b, count: 8 },
        FnCall::CachedSlice {
            slot: 1,
            prompt_len: 5000,
            span_at: 896,
            span: (0..1152).collect(),
            done: 1024,
            candidates: 4,
            cuts: vec![2048, 4096],
            chunk: 1024,
        },
        FnCall::Restore { slot: 0, snap: 3, pages: vec![7, 8, 9], len: 700 },
        FnCall::Release { snap: 3, pages: vec![7, 8, 9] },
        FnCall::EnableSnapshots { snapshot_slots: 4, page_blocks: 1100, snapshot_bytes: 158_000_000, page_bytes: 6_488_064 },
    ];
    let mut kinds = Vec::new();
    for c in calls {
        let mut e = Enc(Vec::new());
        c.encode(&mut e);
        let mut d = Dec::new(&e.0);
        let back = FnCall::decode(c.kind(), &mut d).unwrap().unwrap();
        assert_eq!(back, c);
        d.done(c.name()).unwrap();
        assert!((32..=127).contains(&c.kind()) && !lockstep::CORE_KINDS.contains(&c.kind()));
        kinds.push(c.kind());
    }
    kinds.dedup();
    assert_eq!(kinds, vec![K_PREFILL, K_WINDOW_DV, K_CACHED_SLICE, K_RESTORE, K_RELEASE, K_ENABLE_SNAPSHOTS]);
    assert!(FnCall::decode(99, &mut Dec::new(&[])).unwrap().is_none(), "another kind is not this family's");
}

#[test]
fn the_facts_round_trip_and_a_difference_is_refused_by_name() {
    let f = FnFacts {
        switches: vec![("REXL3_QSA".into(), true), ("REXL3_GRAPHS".into(), true)],
        graphs: true,
        spec: "auto".into(),
        cache_request: "Mib(28000)".into(),
        collective: "ring".into(),
    };
    let mut e = Enc(Vec::new());
    FnCall::encode_facts(&f, &mut e);
    let mut d = Dec::new(&e.0);
    assert_eq!(FnCall::decode_facts(&mut d).unwrap(), f);
    assert!(FnCall::check_facts(&f, &f, 1).is_empty());
    let other =
        FnFacts { switches: vec![("REXL3_QSA".into(), false), ("REXL3_GRAPHS".into(), true)], graphs: false, ..f.clone() };
    let why = FnCall::check_facts(&f, &other, 1).join("; ");
    assert!(why.contains("REXL3_QSA: rank 0 has true, rank 1 has Some(false)") && why.contains("window graphs"), "{why}");
    // a process's own facts name every switch the model reads
    let mine = FnFacts::of(&crate::serve::ServeOptions::new("/nonexistent".into()), false);
    let names: Vec<&str> = mine.switches.iter().map(|(k, _)| k.as_str()).collect();
    for k in ["REXL3_GRAPHS", "REXL3_QSA", "REXL3_FAST", "REXL3_PLE", "REXL3_MTP", "REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL"] {
        assert!(names.contains(&k), "{k} is not a fact");
    }
}

#[test]
fn a_slice_carries_the_tokens_it_reads_and_the_follower_rebuilds_them_in_place() {
    let prompt: Vec<u32> = (0..5000).map(|i| (i * 7 + 3) as u32).collect();
    for (done, end) in [(0usize, 1024usize), (1024, 2048), (4096, 5000), (100, 300)] {
        let span = slice_span(done, end);
        assert_eq!(span.start, done.saturating_sub(PLE_RING));
        let rebuilt = sparse_prompt(prompt.len(), span.start, &prompt[span.clone()]).unwrap();
        assert_eq!(rebuilt.len(), prompt.len());
        assert_eq!(rebuilt[span.clone()], prompt[span.clone()], "the PLE history and the slice are the prompt's");
        assert!(rebuilt[..span.start].iter().chain(&rebuilt[span.end..]).all(|&x| x == 0));
    }
    assert!(sparse_prompt(10, 8, &[1, 2, 3]).is_err(), "a span past the prompt is refused");
}

#[test]
fn a_slices_digest_names_its_end_its_candidates_and_its_snapshots() {
    use gb_engine::prefix::Captured;
    let c = Candidates { rows: 1, count: 2, ids: vec![4, 5], vals: vec![1.0, 0.5] };
    let base = SliceResult { end: 2048, row: Some(c.clone()), captured: vec![] };
    let snap = |snap: u32, pages: Vec<u32>| Captured { len: 2048, handle: PrefixHandle { snap, pages } };
    let d0 = slice_digest(&base);
    let with = |r: SliceResult| slice_digest(&r);
    assert_ne!(d0, with(SliceResult { end: 2047, ..SliceResult { end: 0, row: Some(c.clone()), captured: vec![] } }));
    assert_ne!(d0, with(SliceResult { end: 2048, row: None, captured: vec![] }));
    let a = with(SliceResult { end: 2048, row: Some(c.clone()), captured: vec![snap(0, vec![1, 2])] });
    let b = with(SliceResult { end: 2048, row: Some(c.clone()), captured: vec![snap(1, vec![1, 2])] });
    let p = with(SliceResult { end: 2048, row: Some(c), captured: vec![snap(0, vec![1, 3])] });
    assert!(a != d0 && a != b && a != p, "another arena slot or page is another answer");
}
