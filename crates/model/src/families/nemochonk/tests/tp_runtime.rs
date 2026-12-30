//! The lockstep over a backend of arithmetic: what reaches a follower, and what ends the group. Host only.

use super::super::vision_serve::{image_parts, slice_end, slice_images, span_ids, span_tokens, ImageFeatures, ImageRows};
use super::*;
use crate::lockstep::{run_follower, FollowerConfig, FollowerExit, HealthProbe, TpLeader, TpTimeouts};
use gb_engine::StepBudgetSource;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub(super) type Log = Arc<Mutex<Vec<String>>>;

/// A backend whose answers are functions of its calls, all of which it writes down.
pub(super) struct Mock {
    log: Log,
    error: Option<BackendError>,
    /// Added to every value: a rank that computes something else.
    skew: f32,
    watched: usize,
    /// The error of the device when the rows of an image are read back.
    unread: Option<i32>,
}

impl Mock {
    pub(super) fn new(log: &Log) -> Self {
        Mock { log: log.clone(), error: None, skew: 0.0, watched: 0, unread: None }
    }
    fn note(&self, s: String) {
        self.log.lock().unwrap().push(s);
    }
    fn row(&self, seed: u32, n: usize) -> RowOutput {
        RowOutput {
            ids: (0..n as u32).map(|i| seed.wrapping_mul(31) % 97 + i).collect(),
            values: (0..n).map(|i| seed as f32 - i as f32 + self.skew).collect(),
        }
    }
}

impl Backend for Mock {
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> RowLimit {
        self.note(format!("limit {rows:?}"));
        RowLimit::Applied
    }
    fn step_budget(&self) -> StepBudgetSource {
        StepBudgetSource::BORROWED_GB10_QWEN
    }
    fn quiesce(&mut self) -> Result<(), String> {
        self.note("quiesce".into());
        Ok(())
    }
    fn vocab_size(&self) -> usize {
        100
    }
    fn full_rows(&self) -> FullRows {
        FullRows::Readable
    }
    fn full_row(&mut self, _: RowAt) -> FullRow {
        FullRow::Row(vec![0.0; 100])
    }
    fn watch_full_rows(&mut self, _: usize, on: bool) {
        self.watched += on as usize;
    }
    fn take_error(&mut self) -> Option<BackendError> {
        self.error.take()
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], n: usize) -> RowOutput {
        self.note(format!("prefill {slot} {start} {tokens:?}"));
        if tokens.contains(&666) {
            self.error = Some(BackendError::fatal("the device is gone"));
        }
        if tokens.contains(&99) {
            self.error = Some(BackendError::retryable("token 99 is refused"));
        }
        self.row(tokens.iter().sum(), n)
    }
    fn image_span_tokens(&self, merged: (usize, usize)) -> usize {
        span_tokens(merged)
    }
    fn prefill_slice(&mut self, slot: usize, p: &[u32], images: &[ImageSpan], done: usize, n: usize) -> PrefillStep {
        self.prefill_slice_cuts(slot, p, images, done, n, &[]).step
    }
    fn prefill_slice_cuts(&mut self, slot: usize, p: &[u32], im: &[ImageSpan], done: usize, n: usize, cuts: &[usize]) -> CutStep {
        self.note(format!("slice {slot} {p:?} {done} {cuts:?}"));
        let end = slice_end(done, p.len(), 4, cuts);
        // the image rows the slice takes, each with the call's row it goes to
        for part in image_parts(p, im, DIM, done, end).unwrap() {
            let ImageRows::Host { first, rows } = part.features.rows() else { panic!("a mock has no device") };
            for r in &part.runs {
                for l in 0..r.lines {
                    let (at, from) = (r.at + l * (part.features.grid().1 + 1), r.from + l * part.features.grid().1 - first);
                    self.note(format!("rows at {at}: {:?}", &rows[from * DIM * 2..(from + r.width) * DIM * 2]));
                }
            }
        }
        let captured = if cuts.contains(&end) {
            vec![Captured { len: end, handle: PrefixHandle { snap: 5, pages: vec![1, end as u32] } }]
        } else {
            Vec::new()
        };
        CutStep { step: PrefillStep { done: end, row: (end == p.len()).then(|| self.row(p.iter().sum(), n)) }, captured }
    }
    fn step(&mut self, reqs: &[RowRequest], n: usize) -> Vec<Vec<RowOutput>> {
        self.note(format!("step {:?}", reqs.iter().map(|r| (r.slot, r.first_position, r.tokens.clone())).collect::<Vec<_>>()));
        reqs.iter().map(|r| r.tokens.iter().map(|&t| self.row(t, n)).collect()).collect()
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.note(format!("commit {slot} {keep}"));
    }
    fn commit_many(&mut self, c: &[(usize, usize)]) -> Vec<Option<BackendError>> {
        self.note(format!("commits {c:?}"));
        vec![None; c.len()]
    }
    fn release(&mut self, slot: usize) {
        self.note(format!("release {slot}"));
    }
    fn draft_batch(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        reqs.iter()
            .map(|r| {
                self.note(format!("draft {} {:?} {}", r.slot, r.tokens, r.max));
                Some(Proposal { tokens: vec![r.tokens.len() as u32; r.max], margin: vec![1.0; r.max], ..Proposal::default() })
            })
            .collect()
    }
    fn score_begin(&mut self, slot: usize, all: bool) {
        self.note(format!("score {slot} {all}"));
    }
    fn score_slice(&mut self, slot: usize, p: &[u32], done: usize, _: &[usize]) -> Result<ScoreStep, BackendError> {
        self.note(format!("score slice {slot} {p:?} {done}"));
        Ok(ScoreStep { done: p.len(), row: None, captured: Vec::new() })
    }
    fn take_score_records(&mut self, slot: usize) -> Option<RowRecords> {
        self.note(format!("records {slot}"));
        Some(RowRecords::new(2))
    }
    fn graph_counters(&self) -> GraphTelemetry {
        GraphTelemetry::NoGraphs
    }
    fn prefix_store(&self) -> PrefixStore {
        PrefixStore::from_caps(None, "none")
    }
    fn prefix_free_pages(&self) -> FreePages {
        FreePages::from_count(None, "none")
    }
    fn prefix_restore(&mut self, slot: usize, h: &PrefixHandle, len: usize) -> Result<(), String> {
        self.note(format!("restore {slot} {h:?} {len}"));
        Ok(())
    }
    fn prefix_release(&mut self, h: PrefixHandle) {
        self.note(format!("drop {h:?}"));
    }
}

impl RankBackend for Mock {
    fn drafts(&self) -> bool {
        true
    }
    fn slice_images(&self, p: &[u32], im: &[ImageSpan], done: usize, cuts: &[usize]) -> Result<Vec<SliceImage>, ForwardError> {
        if let Some(e) = self.unread {
            return Err(gb_cuda::rt::CudaError(e).into());
        }
        slice_images(p, im, DIM, done, slice_end(done, p.len(), 4, cuts))
    }
    fn dim(&self) -> usize {
        DIM
    }
}

/// The width of the mock's rows.
const DIM: usize = 3;

pub(super) fn timeouts() -> TpTimeouts {
    let s = Duration::from_secs(5);
    TpTimeouts { connect: s, ready: s, peer: s, write: s, barrier: s, hang_exit: None, ..TpTimeouts::default() }
}

type Follower = std::thread::JoinHandle<Result<FollowerExit, ModelError>>;

/// A group of two mocks over an in-process link: rank 0's log, rank 1's, the engine's backend, rank 1's thread.
fn group(skew: f32) -> (Log, Log, Group<Mock>, Follower) {
    let (l0, l1) = (Log::default(), Log::default());
    let (a, b) = Link::pair(Duration::from_secs(5)).unwrap();
    let follower = Mock { skew, ..Mock::new(&l1) };
    let h = std::thread::spawn(move || run_follower(Rank::new(follower), b, FollowerConfig::new(timeouts())));
    let g = Group::new(TpLeader::lead_group(Rank::new(Mock::new(&l0)), vec![a], timeouts()));
    (l0, l1, g, h)
}

fn row(slot: usize, first: u64, tokens: &[u32]) -> RowRequest {
    RowRequest { slot, tokens: tokens.to_vec(), first_position: first }
}

#[test]
fn a_follower_makes_rank_0s_calls_with_rank_0s_arguments() {
    let (l0, l1, mut g, h) = group(0.0);
    let prompt: Vec<u32> = (10..19).collect();
    let (mut done, mut captured) = (0, Vec::new());
    while done < prompt.len() {
        let s = g.prefill_slice_cuts(0, &prompt, &[], done, 3, &[6]);
        assert!(s.step.done > done);
        done = s.step.done;
        captured.extend(s.captured);
    }
    assert_eq!(captured.len(), 1);
    g.prefill(1, 0, &[40, 41], 3);
    let two = [row(0, 9, &[9, 8, 7]), row(1, 2, &[5])];
    let out = g.step(&two, 3);
    assert_eq!(out.iter().map(Vec::len).collect::<Vec<_>>(), [3, 1]);
    assert!(g.commit_many(&[(0, 2), (1, 1)]).iter().all(Option::is_none));
    // a drafting round over the prompt grown by two, then one whose last token changed
    let sampling = Sampling::default();
    for tail in [[9, 8], [9, 4]] {
        let text = [&prompt[..], &tail].concat();
        let p = g.draft_batch(&[ProposeRequest { slot: 0, tokens: &text, sampling: &sampling, max: 3 }]);
        assert_eq!(p[0].as_ref().unwrap().tokens, [11, 11, 11]);
    }
    g.set_prefill_row_limit(Some(64));
    g.score_begin(1, true);
    g.score_slice(1, &[1, 2, 3], 0, &[]).unwrap();
    assert!(g.take_score_records(1).is_some());
    let c = captured.pop().unwrap();
    g.prefix_restore(1, &c.handle, c.len).unwrap();
    g.prefix_release(c.handle);
    g.commit(1, 1);
    g.release(0);
    g.quiesce().unwrap();
    // rank 0's own reads are not sent
    g.watch_full_rows(0, true);
    assert!(matches!(g.full_row(RowAt::Prefill { slot: 0 }), FullRow::Row(_)));
    assert!(g.take_error().is_none());
    drop(g);
    assert!(matches!(h.join().unwrap(), Ok(FollowerExit::Shutdown(_))));
    let (l0, l1) = (l0.lock().unwrap(), l1.lock().unwrap());
    assert_eq!(*l0, *l1);
    assert!(l0.len() >= 17, "{l0:?}");
}

/// An image of `grid` cells at `start`, every byte of its rows another one.
fn picture(start: usize, grid: (usize, usize)) -> ImageSpan {
    let rows = (0..grid.0 * grid.1 * DIM * 2).map(|i| (i + 7 * start) as u8).collect();
    let features = ImageFeatures::new(grid, DIM, ImageRows::Host { first: 0, rows }).unwrap();
    ImageSpan { start, tokens: span_tokens(grid), merged: grid, features: Arc::new(features), key: 1 }
}

/// Every slice of an image prompt reaches the follower with the rows it takes: both ranks put the same rows at the same places, in
/// slices with cuts and without. An image a rank would refuse is refused by rank 0 before anything is sent.
#[test]
fn a_follower_takes_the_image_rows_of_rank_0s_slices() {
    let (l0, l1, mut g, h) = group(0.0);
    let mut prompt = vec![40, 41];
    let images = [picture(2, (3, 2)), picture(11, (2, 3))];
    for im in &images {
        prompt.resize(im.start, 42);
        prompt.extend(span_ids(im.merged));
    }
    prompt.extend([43, 44, 45]);
    assert_eq!(g.image_span_tokens((3, 2)), 9);
    for cuts in [vec![], vec![1], vec![6, 13], (1..prompt.len()).collect()] {
        let mut done = 0;
        while done < prompt.len() {
            done = g.prefill_slice_cuts(0, &prompt, &images, done, 3, &cuts).step.done;
        }
    }
    let row = g.prefill_mm(1, 0, &prompt, &images, 3);
    assert_eq!(row, g.prefill(1, 0, &prompt, 3));
    assert!(g.take_error().is_none());
    // each image row once a prompt, five prompts
    let bytes = |l: &Log| {
        let l = l.lock().unwrap();
        l.iter().filter(|s| s.starts_with("rows")).map(|s| s.matches(',').count() + 1).sum::<usize>()
    };
    assert_eq!(bytes(&l0), 5 * 12 * DIM * 2);
    g.quiesce().unwrap();
    let sent = l0.lock().unwrap().len();
    let mut bad = images.clone();
    bad[1].start = 12;
    for _ in 0..2 {
        assert!(g.prefill_slice(0, &prompt, &bad, 0, 3).row.unwrap().values[0].is_nan());
        assert!(g.take_error().is_some_and(|e| !e.fatal && e.message.contains("prefill of slot 0: ")));
    }
    assert!(g.prefill_mm(0, 3, &prompt, &images, 3).values[0].is_nan());
    assert!(g.take_error().is_some_and(|e| !e.fatal));
    assert_eq!(l0.lock().unwrap().len(), sent, "a refused image reaches no backend");
    g.quiesce().unwrap();
    assert!(g.take_error().is_none());
    drop(g);
    assert!(matches!(h.join().unwrap(), Ok(FollowerExit::Shutdown(_))));
    assert_eq!(*l0.lock().unwrap(), *l1.lock().unwrap());
}

/// What a follower answers for one slice whose image rows are `rows`.
fn answer(rows: Vec<u8>) -> u64 {
    let mut prompt = vec![40, 41];
    prompt.extend(span_ids((3, 2)));
    prompt.push(43);
    let call = Call::Slice {
        slot: 0,
        text: Edit { keep: 0, tail: prompt },
        done: 0,
        candidates: 2,
        cuts: None,
        images: vec![SliceImage { start: 2, grid: (3, 2), first: 0, rows }],
    };
    let reply = Rank::new(Mock::new(&Log::default())).apply_call(1, call).unwrap();
    reply.digest
}

/// A follower whose image rows are not the ones rank 0 sent answers another digest, which ends the group: the mock's results do not
/// depend on the rows, so only the rows' own hash tells.
#[test]
fn image_rows_that_changed_on_the_way_are_another_digest() {
    let rows: Vec<u8> = (0..6 * DIM * 2).map(|i| i as u8).collect();
    let sound = answer(rows.clone());
    assert_eq!(sound, answer(rows.clone()));
    for at in 0..rows.len() {
        let mut other = rows.clone();
        other[at] ^= 0x80;
        assert_ne!(sound, answer(other), "byte {at}");
    }
}

/// Every word of the rows counts, and so do two whose top bits both flip (the signs of BF16 values) in two pieces of the hash, two rows
/// that changed places, the place of the rows and their number. Each is told from the sound rows, which is what the ranks compare; two
/// different changes within one piece of 64 bytes may hash alike.
#[test]
fn the_hash_of_image_rows_sees_every_word_and_where_they_go() {
    let rows: Vec<u8> = (0..1000u32).map(|i| ((i * 37) >> 3) as u8).collect();
    let of = |rows: &[u8]| SliceImage { start: 5, grid: (9, 4), first: 3, rows: rows.to_vec() };
    let sound = images_hash(&[of(&rows)]).unwrap();
    assert!(images_hash(&[]).is_none());
    let mut seen = std::collections::HashSet::from([sound]);
    for at in 0..rows.len() {
        let mut one = rows.clone();
        one[at] ^= 0x80;
        assert_ne!(images_hash(&[of(&one)]).unwrap(), sound, "byte {at}");
        // the same bit one piece on, and four pieces on
        for next in [at + 64, at + 256] {
            if next < rows.len() {
                let mut two = one.clone();
                two[next] ^= 0x80;
                assert_ne!(images_hash(&[of(&two)]).unwrap(), sound, "bytes {at} and {next}");
            }
        }
    }
    let mut swapped = rows.clone();
    swapped[128..384].rotate_left(128);
    let im = of(&rows);
    for other in [
        of(&swapped),
        SliceImage { start: 6, ..im.clone() },
        SliceImage { grid: (4, 9), ..im.clone() },
        SliceImage { first: 4, ..im.clone() },
        SliceImage { rows: [&rows[..], &[0, 0]].concat(), ..im.clone() },
    ] {
        assert!(seen.insert(images_hash(&[other]).unwrap()));
    }
    assert!(seen.insert(images_hash(&[im.clone(), im]).unwrap()));
}

/// The time of [`images_hash`] over the rows of a 2,048-row and of the largest call of the 422B model, each time over bytes that are not
/// in a cache. A measurement: `cargo test --release ... -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement"]
fn bench_the_hash_of_image_rows() {
    for rows in [2048usize, 4096] {
        let bytes = rows * 5632 * 2;
        let slices: Vec<[SliceImage; 1]> = (0..32)
            .map(|s| [SliceImage { start: 0, grid: (64, 64), first: 0, rows: (0..bytes).map(|i| (i * 31 + s) as u8).collect() }])
            .collect();
        let mut ms: Vec<f64> = slices
            .iter()
            .map(|im| {
                let t = std::time::Instant::now();
                std::hint::black_box(images_hash(std::hint::black_box(im)));
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        eprintln!("{rows} rows, {bytes} bytes: median {:.3} ms, most {:.3} ms", ms[16], ms[31]);
    }
}

/// The largest slice of the largest model: every row an image's, and the whole window's text new to the follower.
#[test]
fn the_largest_image_slice_fits_a_frame() {
    let dim = super::super::config::tests::flash().geom.dim;
    let rows = super::super::forward::PREFILL_MAX_ROWS * dim * 2;
    let text = (1 << 20) * 4;
    assert!(rows + text + 4096 < crate::lockstep::MAX_FRAME, "{rows} + {text}");
}

#[test]
fn a_refused_request_is_reported_once_and_the_group_goes_on() {
    let (_, _, mut g, h) = group(0.0);
    g.prefill(0, 0, &[99], 2);
    let e = g.take_error().unwrap();
    assert!(!e.fatal, "{e:?}");
    assert!(g.take_error().is_none());
    g.prefill(0, 0, &[1], 2);
    g.quiesce().unwrap();
    assert!(g.take_error().is_none());
    drop(g);
    assert!(h.join().unwrap().is_ok());
}

/// Calls until the group reports a fatal error (a digest arrives after its call) and returns its text.
fn until_lost(g: &mut Group<Mock>) -> String {
    for _ in 0..400 {
        g.step(&[row(0, 0, &[3])], 2);
        if let Some(e) = g.take_error() {
            assert!(e.fatal, "{e:?}");
            return e.message;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("the group was not lost");
}

#[test]
fn a_rank_that_computes_other_bits_loses_the_group() {
    let (_, _, mut g, h) = group(0.5);
    let why = until_lost(&mut g);
    assert!(why.contains("step"), "{why}");
    // lost for good: a call answers without the backend, and the error stays
    assert!(g.step(&[row(0, 0, &[3])], 2)[0][0].values.iter().all(|v| v.is_nan()));
    assert!(g.take_error().is_some_and(|e| e.fatal));
    drop(g);
    let _ = h.join().unwrap();
}

#[test]
fn a_fatal_error_ends_the_group() {
    let (_, _, mut g, h) = group(0.0);
    g.prefill(0, 0, &[666], 2);
    assert!(g.take_error().is_some_and(|e| e.fatal && e.message.contains("the device is gone")));
    drop(g);
    let _ = h.join().unwrap();
}

/// An image's rows rank 0 could not read from its device: the device's error, so the group ends as it does for a call's own.
#[test]
fn image_rows_the_device_does_not_give_end_the_group() {
    let (l0, l1) = (Log::default(), Log::default());
    let (a, b) = Link::pair(Duration::from_secs(5)).unwrap();
    let follower = Rank::new(Mock::new(&l1));
    let h = std::thread::spawn(move || run_follower(follower, b, FollowerConfig::new(timeouts())));
    let broken = Mock { unread: Some(700), ..Mock::new(&l0) };
    let mut g = Group::new(TpLeader::lead_group(Rank::new(broken), vec![a], timeouts()));
    let image = [picture(1, (2, 2))];
    let mut prompt = vec![40];
    prompt.extend(span_ids((2, 2)));
    prompt.push(41);
    g.prefill(0, 0, &[1], 2);
    assert!(g.take_error().is_none());
    assert!(g.prefill_slice(0, &prompt, &image, 0, 2).row.unwrap().values.iter().all(|v| v.is_nan()));
    // lost for good, with the device's error and not a later one's
    for _ in 0..2 {
        let e = g.take_error().unwrap();
        assert!(e.fatal && e.message.contains("prefill of slot 0: nemochonk forward: CUDA error 700"), "{e:?}");
        assert!(g.prefill(0, 0, &[1], 2).values[0].is_nan());
        assert!(g.prefill_slice(0, &prompt, &image, 0, 2).row.unwrap().values[0].is_nan());
    }
    assert!(g.leader().failure().is_some_and(|why| why.contains("CUDA error 700")));
    assert_eq!(l0.lock().unwrap().len(), 1, "no call reached the backend after the error");
    // the follower learns it without a call: its link ends
    assert!(!matches!(h.join().unwrap(), Ok(FollowerExit::Shutdown(_))));
}

/// A call whose exchange failed answers nothing, on the rank that finds out: the backend's rows look like any others. The watchdogs poll
/// an hour from now, so the question behind the call finds it.
#[test]
fn a_failed_exchange_ends_the_group_before_the_calls_result_is_used() {
    use crate::families::nemotron_h_omni::tp::TpComm;
    use crate::families::nemotron_h_omni::tp_comm::LoopbackGroup;
    for at in [0, 1] {
        let comms = LoopbackGroup::pair_with_timeout(Duration::from_secs(5));
        let (fabric, other) = (Arc::new(comms.0), comms.1);
        let watch = |rank: usize| -> HealthProbe {
            let c = fabric.clone();
            Arc::new(move || if rank == at { c.async_error() } else { None })
        };
        let t = || TpTimeouts { health_poll: Duration::from_secs(3600), ..timeouts() };
        let (l0, l1) = (Log::default(), Log::default());
        let (a, b) = Link::pair(Duration::from_secs(5)).unwrap();
        let mut cfg = FollowerConfig::new(t());
        cfg.health = Some(watch(1));
        let follower = Rank::new(Mock::new(&l1));
        let h = std::thread::spawn(move || run_follower(follower, b, cfg));
        let leader = TpLeader::lead_group(Rank::new(Mock::new(&l0)), vec![a], t());
        leader.on_comm_health(watch(0));
        let mut g = Group::new(leader);
        let one = [row(0, 0, &[3])];
        assert!(g.step(&one, 2)[0][0].values.iter().all(|v| v.is_finite()));
        assert!(g.take_error().is_none(), "a healthy transport is no error");
        g.quiesce().unwrap();
        other.inject_async_error(gb_cuda::nccl::NCCL_ERROR_BASE + 6);
        if at == 0 {
            // the very call: its rows never reach the engine
            assert!(g.step(&one, 2)[0][0].values.iter().all(|v| v.is_nan()));
            let e = g.take_error().unwrap();
            assert!(e.fatal && e.message.contains("an exchange between the nodes failed: NCCL reports"), "{e:?}");
        } else {
            // the follower refuses the call and says so; rank 0 learns it with the acknowledgement
            let why = until_lost(&mut g);
            assert!(why.contains("an exchange between the nodes failed"), "{why}");
        }
        drop(g);
        let _ = h.join().unwrap();
    }
}

#[test]
fn a_text_that_differs_on_a_follower_is_refused() {
    let mut t = Texts::default();
    t.apply(2, &Edit { keep: 0, tail: vec![1, 2, 3] }).unwrap();
    assert_eq!(t.apply(2, &Edit { keep: 2, tail: vec![9] }).unwrap(), [1, 2, 9]);
    assert!(t.apply(2, &Edit { keep: 4, tail: vec![] }).unwrap_err().is_fatal());
}

#[test]
fn every_call_survives_the_wire() {
    let edit = || Edit { keep: 3, tail: vec![7, 8] };
    let calls = [
        Call::RowLimit(None),
        Call::RowLimit(Some(9)),
        Call::Quiesce,
        Call::Prefill { slot: 1, start: 1 << 33, tokens: vec![1, 2], candidates: 4 },
        Call::Slice { slot: 0, text: edit(), done: 3, candidates: 4, cuts: None, images: vec![] },
        Call::Slice {
            slot: 0,
            text: edit(),
            done: 3,
            candidates: 4,
            cuts: Some(vec![]),
            images: vec![
                SliceImage { start: 2, grid: (55, 54), first: 7, rows: (0..24).collect() },
                SliceImage { start: 3082, grid: (1, 1), first: 0, rows: vec![1, 2] },
            ],
        },
        Call::Step { rows: vec![StepRows { slot: 0, first: 5, tokens: vec![] }], candidates: 2 },
        Call::Commit { slot: 1, keep: 2 },
        Call::CommitMany(vec![(0, 1), (3, 0)]),
        Call::Release(2),
        Call::Draft(vec![DraftAsk { slot: 0, text: edit(), max: 3 }]),
        Call::ScoreBegin { slot: 1, all_rows: true },
        Call::ScoreSlice { slot: 1, text: edit(), done: 0 },
        Call::ScoreTake(1),
        Call::PrefixRestore { slot: 0, len: 256, snap: 1, pages: vec![4] },
        Call::PrefixRelease { snap: 1, pages: vec![4] },
    ];
    let mut names = std::collections::HashSet::new();
    for c in calls {
        let mut e = Enc::new();
        c.encode(&mut e);
        let mut d = Dec::new(&e.0);
        assert_eq!(Call::decode(c.kind(), &mut d).unwrap().unwrap(), c);
        assert!(d.take(1, "the end").is_err(), "{} leaves bytes", c.name());
        for cut in 0..e.0.len() {
            assert!(Call::decode(c.kind(), &mut Dec::new(&e.0[..cut])).is_err(), "{} cut at {cut}", c.name());
        }
        names.insert((c.kind(), c.name()));
    }
    assert_eq!(names.len(), 14);
}

#[test]
fn facts_that_differ_are_named() {
    let a = Facts { spec: "mtp".into(), graphs: "on".into(), transport: "auto".into(), cache: "auto".into(), slots: "2".into() };
    let mut e = Enc::new();
    Call::encode_facts(&a, &mut e);
    assert_eq!(Call::decode_facts(&mut Dec::new(&e.0)).unwrap(), a);
    assert!(Call::check_facts(&a, &a, 1).is_empty());
    let b = Facts { spec: "none".into(), graphs: "off".into(), transport: "nccl".into(), cache: "off".into(), slots: "1".into() };
    let said = Call::check_facts(&a, &b, 1);
    assert_eq!(said.len(), 5);
    assert!(said[2].contains("REXL3_TP_TRANSPORT"), "{said:?}");
}

#[test]
fn a_pack_is_known_by_its_headers_and_parameters() {
    let dir = std::env::temp_dir().join(format!("rexl3-nck-identity-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let shard = |name: &str, tensor: &str| {
        let header = format!(r#"{{"{tensor}":{{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}}}"#);
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(header.as_bytes());
        b.extend_from_slice(&[1, 2, 3, 4]);
        std::fs::write(dir.join(name), b).unwrap();
    };
    std::fs::write(dir.join("params.json"), "{}").unwrap();
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    assert!(pack_identity(&dir).unwrap_err().contains("no *.safetensors"));
    shard("a.safetensors", "x");
    let one = pack_identity(&dir).unwrap();
    assert_eq!(one, pack_identity(&dir).unwrap());
    shard("a.safetensors", "y");
    let two = pack_identity(&dir).unwrap();
    std::fs::write(dir.join("params.json"), "{ }").unwrap();
    let three = pack_identity(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(one != two && two != three && one != three);
}
