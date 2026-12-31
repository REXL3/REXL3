//! Concurrency in the engine's step loop, tested on the CPU mock.
//!
//! * Depth-scaled prefill slicing (`gb_engine::decode_row_cap`): while streams decode, the prompt rows a step adds shrink with how many they
//!   are and how much KV they hold, through `Backend::set_prefill_row_limit` and the step's row budget. With nothing decoding there is no cap,
//!   so a lone prompt keeps the backend's full chunk and the full budget.
//! * The batched seams of a round: `Backend::draft_batch` (one drafting call) and `Backend::commit_many` (one commit call). Their trait defaults
//!   are the per-stream calls the engine made before, so a backend that overrides neither keeps its behaviour, and a backend that overrides both
//!   must give the same replies.
//! * Bit-identity: every stream's reply is the serial reply of its own request, for 1, 2, 4 and 8 concurrent streams, through either seam.
//! * Per-request token constraints (`gb_engine::constraint`) under both: a constrained stream beside a sliced long prefill replies as its serial
//!   reply through either seam, every committed token obeys its rule, and a commit the rule refuses fails its stream alone.

use gb_engine::mock::{ChainDrafter, Fault, MockBackend, MockRule};
use gb_engine::{
    decode_row_cap, Backend, BackendError, Drafter, Engine, EngineConfig, ImageSpan, Output, PrefillPolicy, PrefillStep,
    Proposal, ProposeRequest, Request, RowOutput, RowRequest, StepBudget, StepError, TokenConstraint, Verdict,
    PREFILL_KV_STREAM_TOKENS, PREFILL_MIN_SLICE_MS, PREFILL_STEP_ROWS,
};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};
use std::cell::RefCell;
use std::rc::Rc;

const VOCAB: usize = 512;
/// The stop token of the constrained streams (`MockRule`'s stop).
const STOP: u32 = 1;
/// The mock's own prefill chunk: a full slice when no row limit is set.
const CHUNK: usize = 4096;
/// Prompt tokens of the streams that decode beside a long prompt.
const DECODER_PROMPT: usize = 16;

/// One call the backend saw, in order.
#[derive(Clone, Debug, PartialEq)]
enum Call {
    /// A verify round: one `step_verified` over `streams` streams.
    Verify { streams: usize },
    /// One prefill slice of `rows` prompt rows into `slot`.
    Slice { slot: usize, rows: usize },
    /// A row limit handed to the backend (`None`: lifted).
    Limit(Option<usize>),
    /// A drafting ask for `slot`, through the per-stream `propose`.
    Propose { slot: usize },
    /// One drafting call covering `asks` streams (`draft_batch`).
    DraftBatch { asks: usize },
    /// One commit of `keep` rows in `slot`, made by the backend.
    Commit { slot: usize, keep: usize },
    /// One commit call covering `commits` streams (`commit_many`).
    CommitMany { commits: usize },
}

type Log = Rc<RefCell<Vec<Call>>>;

/// Errors to inject: in verify round `round` (1-based), the commit of `slot` (any slot when `None`) reports an error, once.
#[derive(Default)]
struct Faults {
    round: usize,
    rule: Option<(usize, Option<usize>, bool)>,
    fired: bool,
    pending: Option<BackendError>,
}

impl Faults {
    fn on_commit(&mut self, slot: usize) {
        if let Some((round, at, fatal)) = self.rule {
            if !self.fired && round == self.round && at.is_none_or(|s| s == slot) {
                self.fired = true;
                self.pending = Some(if fatal {
                    BackendError::fatal("injected fatal commit")
                } else {
                    BackendError::retryable("injected commit error")
                });
            }
        }
    }
}

/// The forwarding both probes share: every call the engine makes is logged, and the mock does the work.
macro_rules! forward_to_mock {
    () => {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> gb_engine::RowLimit {
            self.log.borrow_mut().push(Call::Limit(rows));
            self.inner.set_prefill_row_limit(rows)
        }
        fn full_rows(&self) -> gb_engine::FullRows {
            self.inner.full_rows()
        }
        fn full_row(&mut self, at: gb_engine::RowAt) -> gb_engine::FullRow {
            self.inner.full_row(at)
        }
        fn watch_full_rows(&mut self, slot: usize, on: bool) {
            self.inner.watch_full_rows(slot, on)
        }
        fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
            self.inner.prefill(slot, start, tokens, candidates)
        }
        fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
            self.inner.step(reqs, candidates)
        }
        fn step_verified(&mut self, reqs: &[RowRequest], candidates: usize, greedy: &[bool]) -> Vec<Vec<RowOutput>> {
            self.faults.round += 1;
            self.log.borrow_mut().push(Call::Verify { streams: reqs.len() });
            self.inner.step_verified(reqs, candidates, greedy)
        }
        fn prefill_slice(
            &mut self,
            slot: usize,
            prompt: &[u32],
            images: &[ImageSpan],
            done: usize,
            candidates: usize,
        ) -> PrefillStep {
            let step = self.inner.prefill_slice(slot, prompt, images, done, candidates);
            self.log.borrow_mut().push(Call::Slice { slot, rows: step.done - done });
            step
        }
        fn propose(&mut self, slot: usize, tokens: &[u32], sampling: &Sampling, max: usize) -> Option<Vec<u32>> {
            self.log.borrow_mut().push(Call::Propose { slot });
            self.inner.propose(slot, tokens, sampling, max)
        }
        fn commit(&mut self, slot: usize, keep: usize) {
            self.log.borrow_mut().push(Call::Commit { slot, keep });
            self.inner.commit(slot, keep);
            self.faults.on_commit(slot);
        }
        fn release(&mut self, slot: usize) {
            self.inner.release(slot);
        }
        fn take_error(&mut self) -> Option<BackendError> {
            self.faults.pending.take().or_else(|| self.inner.take_error())
        }
    };
}

/// A probe that overrides neither batched seam: the trait defaults answer `draft_batch` (through `propose_batch_scored`) and `commit_many`
/// (through `commit` and `take_error`), as the engine's per-stream loop did before the seams existed.
struct Plain {
    inner: MockBackend,
    log: Log,
    faults: Faults,
}

impl Plain {
    fn new(inner: MockBackend, log: &Log) -> Self {
        Self { inner, log: log.clone(), faults: Faults::default() }
    }
    fn faulty(mut self, round: usize, slot: Option<usize>, fatal: bool) -> Self {
        self.faults.rule = Some((round, slot, fatal));
        self
    }
}

impl Backend for Plain {
    gb_engine::plain_hooks!(step_budget, graph_counters, prefix_store, prefix_free_pages);
    forward_to_mock!();
}

/// A probe that overrides both seams: one `draft_batch` and one `commit_many` per round. It works through the streams in the reverse of the
/// order it answers in, which is its own to choose, because the streams' rows are independent. With faults injected it works in order, so
/// that a fatal error stops the batch where the per-stream loop stops.
struct Batched {
    inner: MockBackend,
    log: Log,
    faults: Faults,
}

impl Batched {
    fn new(inner: MockBackend, log: &Log) -> Self {
        Self { inner, log: log.clone(), faults: Faults::default() }
    }
    fn faulty(mut self, round: usize, slot: Option<usize>, fatal: bool) -> Self {
        self.faults.rule = Some((round, slot, fatal));
        self
    }
}

impl Backend for Batched {
    gb_engine::plain_hooks!(step_budget, graph_counters, prefix_store, prefix_free_pages);
    forward_to_mock!();

    fn draft_batch(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        self.log.borrow_mut().push(Call::DraftBatch { asks: reqs.len() });
        let mut out = vec![None; reqs.len()];
        for (i, r) in reqs.iter().enumerate().rev() {
            out[i] =
                self.inner.propose(r.slot, r.tokens, r.sampling, r.max).map(|tokens| Proposal { tokens, ..Default::default() });
        }
        out
    }

    fn commit_many(&mut self, commits: &[(usize, usize)]) -> Vec<Option<BackendError>> {
        self.log.borrow_mut().push(Call::CommitMany { commits: commits.len() });
        let order: Vec<usize> =
            if self.faults.rule.is_some() { (0..commits.len()).collect() } else { (0..commits.len()).rev().collect() };
        let mut out = vec![None; commits.len()];
        for i in order {
            let (slot, keep) = commits[i];
            self.log.borrow_mut().push(Call::Commit { slot, keep });
            self.inner.commit(slot, keep);
            self.faults.on_commit(slot);
            out[i] = self.faults.pending.take().or_else(|| self.inner.take_error());
            if out[i].as_ref().is_some_and(|e| e.fatal) {
                break;
            }
        }
        out
    }
}

fn admission(slots: usize) -> Admission {
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 65536,
        state_bytes_per_slot: 150 << 20,
        activation_reserve: 1 << 30,
    };
    Admission::new(100 << 30, 6 << 30, mm, slots).unwrap()
}

/// An engine whose cost table is flat (more rows never cost more), so every stream's drafts ride whatever the others do: a stream's
/// drafts and acceptance then depend on the stream alone.
fn engine<B: Backend>(backend: B, slots: usize, policy: PrefillPolicy, drafting: bool) -> Engine<B> {
    let cfg = EngineConfig { max_rows: 1024, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (1024, 1.0)]), drafting };
    let make = Box::new(|| Box::new(ChainDrafter { vocab: VOCAB, corrupt_every: 5 }) as Box<dyn Drafter>);
    Engine::new(backend, admission(slots), cfg, make).with_prefill_policy(policy)
}

fn request(i: usize, prompt_len: usize, max_new: usize) -> Request {
    Request {
        prompt: (0..prompt_len).map(|j| ((i * 97 + j * 13 + 5) % VOCAB) as u32).collect(),
        sampling: Sampling {
            seed: 900 + i as u64,
            temperature: if i % 2 == 0 { 0.0 } else { 0.8 },
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        },
        max_new,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: true,
    }
}

/// The reply of `req` served alone without drafts: the serial reference every concurrent reply must equal.
fn serial_reply(req: Request) -> Vec<u32> {
    let mut e = engine(MockBackend::new(VOCAB, 1, Fault::None), 1, PrefillPolicy::Serial, false);
    let id = e.submit_deferred(Request { draft: false, ..req }).unwrap();
    e.run().unwrap();
    e.take_outputs().into_iter().find(|o| o.id == id).expect("the request finished").tokens
}

/// Submits `reqs` together, runs them to the end and returns their outputs in submission order.
fn drive<B: Backend>(e: &mut Engine<B>, reqs: &[Request]) -> Vec<Output> {
    let ids: Vec<u64> = reqs.iter().map(|r| e.submit_deferred(r.clone()).unwrap()).collect();
    e.run().unwrap();
    let outs = e.take_outputs();
    assert_eq!(outs.iter().map(|o| o.id).collect::<Vec<_>>(), ids, "every stream finished, in submission order");
    outs
}

/// Runs `reqs` at once on a probe of one seam set, with drafts from the mock's own head. Returns the outputs and the calls the probe saw.
fn concurrent(batched: bool, reqs: &[Request], policy: PrefillPolicy) -> (Vec<Output>, Vec<Call>) {
    let slots = reqs.len() + 2;
    let log: Log = Rc::default();
    let mock = MockBackend::new(VOCAB, slots, Fault::None).with_native_draft();
    if batched {
        let mut e = engine(Batched::new(mock, &log), slots, policy, true);
        let outs = drive(&mut e, reqs);
        (outs, log.borrow().to_vec())
    } else {
        let mut e = engine(Plain::new(mock, &log), slots, policy, true);
        let outs = drive(&mut e, reqs);
        (outs, log.borrow().to_vec())
    }
}

fn count(calls: &[Call], pred: impl Fn(&Call) -> bool) -> usize {
    calls.iter().filter(|c| pred(c)).count()
}

/// The rows of every prefill slice, in call order.
fn slices(calls: &[Call]) -> Vec<usize> {
    calls.iter().filter_map(|c| if let Call::Slice { rows, .. } = c { Some(*rows) } else { None }).collect()
}

/// The prompt rows the backend ran between two verify rounds, and the row limit in force then: the prefill that one decode round is followed by.
struct Window {
    rows: usize,
    limit: Option<usize>,
}

/// Splits the calls at their verify rounds. Checks slice by slice that every slice ran within the row limit in force when it ran, or within the
/// full chunk when none was set.
fn windows(calls: &[Call]) -> Vec<Window> {
    let mut out = vec![Window { rows: 0, limit: None }];
    let mut limit = None;
    for c in calls {
        match *c {
            Call::Limit(l) => limit = l,
            Call::Verify { .. } => out.push(Window { rows: 0, limit }),
            Call::Slice { rows, .. } => {
                let cap = limit.unwrap_or(CHUNK);
                assert!(rows <= cap, "a slice of {rows} rows ran under the row limit {limit:?}");
                out.last_mut().expect("a window").rows += rows;
            }
            _ => {}
        }
    }
    out
}

/// The fewest rows a slice runs while streams decode: the rows of the least time a slice is given ([`PREFILL_MIN_SLICE_MS`]).
fn min_rows() -> usize {
    StepBudget::GB10_QWEN.rows_within(PREFILL_MIN_SLICE_MS)
}

#[test]
fn the_cap_is_no_limit_for_a_lone_prompt_and_shrinks_smoothly_with_load() {
    let b = StepBudget::GB10_QWEN;
    // nothing decoding: no cap, whatever the KV
    assert_eq!(decode_row_cap(&b, 0, 0), None);
    assert_eq!(decode_row_cap(&b, 0, 1 << 30), None);
    // the rows whose slice fits in the time one decode round leaves in the step, at one, four and eight streams with no depth
    assert_eq!(decode_row_cap(&b, 1, 0), Some(864));
    assert_eq!(decode_row_cap(&b, 4, 0), Some(850));
    assert_eq!(decode_row_cap(&b, 8, 0), Some(831));
    // the depth of PREFILL_KV_STREAM_TOKENS weighs as much as one more stream
    assert_eq!(decode_row_cap(&b, 1, PREFILL_KV_STREAM_TOKENS), decode_row_cap(&b, 2, 0));
    // a deep KV at eight streams cuts the cap further; past the step budget it is held at the least slice, never below it
    assert_eq!(decode_row_cap(&b, 8, 8 * 131_072), Some(678));
    assert_eq!(decode_row_cap(&b, 1000, u64::MAX / 2), Some(min_rows()));
    // smooth: more streams, or deeper streams, never raise the cap; it stays inside [the least slice, a full step]
    for per_stream in [16u64, 256, 4096, 65_536] {
        let mut last = usize::MAX;
        for n in 1..=16usize {
            let c = decode_row_cap(&b, n, n as u64 * per_stream).unwrap();
            assert!((min_rows()..=PREFILL_STEP_ROWS).contains(&c), "{c}");
            assert!(c <= last, "the cap grew from {last} to {c} at {n} streams of {per_stream} tokens");
            last = c;
        }
    }
}

/// The 16-slot case X218 #529 measured (am423's review): one 200,000-token prompt beside 15 decoding streams of about 129 tokens each.
/// Its slices come from the step's time budget, so the decoders' gap stays inside the budget, and the prompt's total stays within 1.4x its
/// solo time. The raw 256-row floor the cap used to hold to keeps the gap but fails the second bound.
#[test]
fn a_16_slot_200k_prefill_is_sized_within_the_decode_gap_and_1_4x_its_solo_time() {
    let b = StepBudget::GB10_QWEN;
    let decoders = 15;
    let kv = (decoders * 129) as u64;
    let rows = decode_row_cap(&b, decoders, kv).unwrap();
    assert!((640..=819).contains(&rows), "a 16-slot slice of {rows} rows");
    let gap = b.decode_round_ms(decoders, kv) + b.prefill_ms(rows);
    assert!(gap <= 1000.0, "the decode gap is {gap:.0} ms");
    let long = 200_000usize;
    // beside the decoders: one decode round and one slice per step, so the prompt's time is steps times both
    let beside = |r: usize| long.div_ceil(r) as f64 * (b.decode_round_ms(decoders, kv) + b.prefill_ms(r));
    // solo: the prompt alone takes full chunks and no decode round
    let solo = long.div_ceil(PREFILL_STEP_ROWS) as f64 * b.prefill_ms(PREFILL_STEP_ROWS);
    assert!(beside(rows) <= 1.4 * solo, "200K beside decoders {:.0} s, solo {:.0} s", beside(rows) / 1e3, solo / 1e3);
    // the old 256-row floor keeps the gap (about 435 ms) but runs the prompt in 256-row slices, nearly twice its solo time
    assert!(beside(256) > 1.4 * solo, "the 256-row floor takes {:.0} s", beside(256) / 1e3);
}

#[test]
fn a_lone_prompt_takes_the_backends_full_chunks_and_no_row_limit() {
    for policy in [PrefillPolicy::Serial, PrefillPolicy::BATCHED_SHORT] {
        let log: Log = Rc::default();
        let mock = MockBackend::new(VOCAB, 2, Fault::None).with_prefill_slice(CHUNK);
        let mut e = engine(Plain::new(mock, &log), 2, policy, true);
        e.submit_deferred(request(0, 12_000, 6)).unwrap();
        e.run().unwrap();
        let calls = log.borrow().to_vec();
        assert_eq!(slices(&calls), vec![CHUNK, CHUNK, 12_000 - 2 * CHUNK], "{policy:?}: full chunks");
        assert!(!calls.iter().any(|c| matches!(c, Call::Limit(_))), "{policy:?}: a lone prompt is never limited");
    }
}

/// What one run of a long prompt beside decoding streams saw, from the moment the long prompt was submitted.
struct Beside {
    calls: Vec<Call>,
    /// Steps from the submission to the long prompt's first token.
    steps_to_first: usize,
    /// The replies: the long prompt's, then the decoders' (submission order).
    outs: Vec<Output>,
}

fn beside(decoders: usize, long: usize) -> Beside {
    let slots = decoders + 2;
    let log: Log = Rc::default();
    let mock = MockBackend::new(VOCAB, slots, Fault::None).with_prefill_slice(CHUNK);
    let mut e = engine(Plain::new(mock, &log), slots, PrefillPolicy::Serial, true);
    for i in 0..decoders {
        e.submit_deferred(request(i, DECODER_PROMPT, 400)).unwrap();
    }
    while e.active() < decoders {
        e.step().unwrap();
    }
    let mark = log.borrow().len();
    let long_id = e.submit_deferred(request(90, long, 8)).unwrap();
    let mut steps = 0;
    loop {
        steps += 1;
        assert!(steps < 10_000, "the long prompt never got its first token");
        e.step().unwrap();
        if e.take_events().iter().any(|ev| ev.id == long_id && !ev.tokens.is_empty()) {
            break;
        }
    }
    let calls = log.borrow()[mark..].to_vec();
    e.run().unwrap();
    Beside { calls, steps_to_first: steps, outs: e.take_outputs() }
}

#[test]
fn a_long_prefill_beside_decoding_streams_is_cut_to_their_load_and_keeps_its_reply() {
    let long = 12_000;
    let alone = beside(0, long);
    assert_eq!(slices(&alone.calls), vec![CHUNK, CHUNK, long - 2 * CHUNK]);
    assert!(!alone.calls.iter().any(|c| matches!(c, Call::Limit(_))));
    assert_eq!(alone.outs[0].tokens, serial_reply(request(90, long, 8)), "the lone reply is the serial reply");
    for decoders in [1usize, 2, 4, 8] {
        let run = beside(decoders, long);
        let bound = decode_row_cap(&StepBudget::GB10_QWEN, decoders, (decoders * DECODER_PROMPT) as u64).unwrap();
        // the decoders' depth only grows: every row limit lies inside [floor, the cap at the shallowest depth], and never grows
        let limits: Vec<usize> =
            run.calls.iter().filter_map(|c| if let Call::Limit(Some(l)) = c { Some(*l) } else { None }).collect();
        assert!(!limits.is_empty(), "{decoders} decoders: the prefill was limited");
        assert!(limits.windows(2).all(|w| w[1] <= w[0]), "{decoders} decoders: the cap grew: {limits:?}");
        assert!(limits.iter().all(|&l| (min_rows()..=bound).contains(&l)), "{decoders} decoders: {limits:?} vs {bound}");
        // every decode round's prefill stays within the cap in force for it, so the decoders' gap between two tokens is bounded
        let ws = windows(&run.calls);
        for w in ws.iter().filter(|w| w.rows > 0) {
            assert!(w.limit.is_some(), "prompt rows ran beside decoders with no limit");
            assert!(w.rows <= bound, "{decoders} decoders: {} prompt rows in one decode gap, cap {bound}", w.rows);
        }
        assert_eq!(slices(&run.calls).iter().sum::<usize>(), long, "the whole prompt was prefilled before its first token");
        assert!(run.steps_to_first > alone.steps_to_first, "{decoders} decoders: smaller slices take more steps");
        // the replies are the serial replies whatever the slicing
        // replies come back in id order: the decoders were submitted first, so the long prompt is last
        assert_eq!(run.outs.len(), decoders + 1);
        assert_eq!(run.outs[decoders].tokens, serial_reply(request(90, long, 8)), "{decoders} decoders: the long reply");
        for (i, out) in run.outs[..decoders].iter().enumerate() {
            assert_eq!(out.tokens, serial_reply(request(i, DECODER_PROMPT, 400)), "{decoders} decoders: decoder {i}");
        }
    }
}

#[test]
fn a_burst_of_short_prompts_beside_decoders_stays_within_the_step_budget() {
    let decoders = 4;
    let slots = decoders + 14;
    let log: Log = Rc::default();
    let mock = MockBackend::new(VOCAB, slots, Fault::None).with_prefill_slice(CHUNK);
    let mut e = engine(Plain::new(mock, &log), slots, PrefillPolicy::BATCHED_SHORT, true);
    for i in 0..decoders {
        e.submit_deferred(request(i, DECODER_PROMPT, 400)).unwrap();
    }
    while e.active() < decoders {
        e.step().unwrap();
    }
    let mark = log.borrow().len();
    for i in 0..12 {
        e.submit_deferred(request(100 + i, 300, 4)).unwrap();
    }
    // the burst is served while the decoders run on (the cap is read each step from them)
    let mut steps = 0;
    while e.prefilling() > 0 {
        steps += 1;
        assert!(steps < 1000);
        e.step().unwrap();
    }
    let calls = log.borrow()[mark..].to_vec();
    let bound = decode_row_cap(&StepBudget::GB10_QWEN, decoders, (decoders * DECODER_PROMPT) as u64).unwrap();
    let ws = windows(&calls);
    assert_eq!(slices(&calls).iter().sum::<usize>(), 12 * 300, "all twelve prompts were prefilled");
    for w in ws.iter().filter(|w| w.rows > 0) {
        assert!(w.rows <= bound, "{} prompt rows in one decode gap, cap {bound}", w.rows);
    }
    // the burst does share a step (two 300-row prompts fit under the cap), so the cap is what keeps a step to a few of them
    assert!(ws.iter().any(|w| w.rows >= 600), "two prompts shared a step beside decoders");
}

#[test]
fn with_nothing_decoding_the_same_burst_fills_far_more_than_the_decode_cap_allows() {
    let log: Log = Rc::default();
    let slots = 16;
    let mock = MockBackend::new(VOCAB, slots, Fault::None).with_prefill_slice(CHUNK);
    let mut e = engine(Plain::new(mock, &log), slots, PrefillPolicy::BATCHED_SHORT, true);
    for i in 0..12 {
        e.submit_deferred(request(100 + i, 300, 4)).unwrap();
    }
    // the steps that begin with no stream decoding: nothing to protect, so no limit and the whole budget
    let mut busiest_idle = 0;
    while e.busy() {
        let idle = e.active() == 0;
        let before = log.borrow().len();
        e.step().unwrap();
        let calls = log.borrow().to_vec();
        if idle {
            assert!(!calls[before..].iter().any(|c| matches!(c, Call::Limit(Some(_)))), "an idle step is never limited");
            busiest_idle = busiest_idle.max(slices(&calls[before..]).iter().sum::<usize>());
        }
    }
    let under_decoders = decode_row_cap(&StepBudget::GB10_QWEN, 4, 64).unwrap();
    assert!(
        busiest_idle > under_decoders,
        "an idle step runs {busiest_idle} prompt rows, past the {under_decoders} a decode cap allows"
    );
}

#[test]
fn draft_batch_defaults_to_the_per_stream_proposals() {
    let log: Log = Rc::default();
    let mut b = Plain::new(MockBackend::new(VOCAB, 3, Fault::None).with_native_draft(), &log);
    let toks = [vec![5u32, 9, 3], vec![7u32, 1], vec![2u32, 8, 8, 4]];
    let sampling = Sampling { seed: 1, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 };
    let reqs: Vec<ProposeRequest> =
        toks.iter().enumerate().map(|(slot, t)| ProposeRequest { slot, tokens: t, sampling: &sampling, max: 4 }).collect();
    let batch = b.draft_batch(&reqs);
    assert_eq!(batch, b.propose_batch_scored(&reqs), "the default is the per-stream drafting");
    assert!(batch.iter().all(|p| p.as_ref().is_some_and(|p| p.tokens.len() == 4)), "every stream was drafted for");
}

#[test]
fn commit_many_defaults_to_the_per_stream_commits_and_a_fatal_error_stops_them() {
    for (fatal, reached) in [(false, 3usize), (true, 2)] {
        let log: Log = Rc::default();
        let mut b = Plain::new(MockBackend::new(VOCAB, 3, Fault::None), &log).faulty(1, Some(1), fatal);
        let rows: Vec<RowRequest> =
            (0..3).map(|slot| RowRequest { slot, tokens: vec![3 + slot as u32, 4], first_position: 0 }).collect();
        b.step_verified(&rows, 1, &[true; 3]);
        let answers = b.commit_many(&[(0, 1), (1, 1), (2, 1)]);
        assert_eq!(answers.len(), 3);
        assert!(answers[0].is_none());
        assert_eq!(answers[1].as_ref().map(|e| e.fatal), Some(fatal), "the error sits on its own commit");
        assert!(answers[2].is_none(), "the next commit reports nothing either way");
        let made: Vec<Call> = log.borrow().iter().filter(|c| matches!(c, Call::Commit { .. })).cloned().collect();
        assert_eq!(made.len(), reached, "fatal={fatal}: the commits the per-stream loop makes, in order: {made:?}");
        assert_eq!(made[0], Call::Commit { slot: 0, keep: 1 });
    }
}

#[test]
fn b_concurrent_streams_reply_as_their_serial_replies_through_either_seam() {
    for policy in [PrefillPolicy::Serial, PrefillPolicy::BATCHED_SHORT] {
        // one stream per request, each alone with drafts: the drafts and acceptance a stream makes without company
        let alone: Vec<Output> = (0..8).map(|i| concurrent(false, &[request(i, 40 + 7 * i, 24)], policy).0.remove(0)).collect();
        for b in [1usize, 2, 4, 8] {
            let reqs: Vec<Request> = (0..b).map(|i| request(i, 40 + 7 * i, 24)).collect();
            let (plain, plain_calls) = concurrent(false, &reqs, policy);
            let (batched, batched_calls) = concurrent(true, &reqs, policy);
            assert_eq!(plain, batched, "{policy:?} B={b}: the batched seams change no reply, draft or acceptance");
            for (i, out) in plain.iter().enumerate() {
                assert_eq!(out.tokens, serial_reply(reqs[i].clone()), "{policy:?} B={b} stream {i}: the serial reply");
                let a = &alone[i];
                assert_eq!(
                    (out.rounds, out.drafted, out.accepted),
                    (a.rounds, a.drafted, a.accepted),
                    "{policy:?} B={b} stream {i}: its drafts and acceptance are its own"
                );
            }
            // the seams: one drafting call and one commit call per round, whatever B is; the per-stream calls appear only without them
            let verifies = count(&batched_calls, |c| matches!(c, Call::Verify { .. }));
            assert_eq!(verifies, count(&plain_calls, |c| matches!(c, Call::Verify { .. })), "the same rounds either way");
            assert_eq!(count(&batched_calls, |c| matches!(c, Call::DraftBatch { .. })), verifies, "one draft call a round");
            assert_eq!(count(&batched_calls, |c| matches!(c, Call::Propose { .. })), 0);
            assert_eq!(count(&plain_calls, |c| matches!(c, Call::DraftBatch { .. })), 0);
            assert_eq!(count(&plain_calls, |c| matches!(c, Call::CommitMany { .. })), 0);
            assert!(batched_calls.iter().all(|c| !matches!(c, Call::CommitMany { commits: 0 })), "no empty commit call");
            let commits_made = count(&plain_calls, |c| matches!(c, Call::Commit { .. }));
            assert!(commits_made > 0);
            let commit_calls: usize =
                batched_calls.iter().map(|c| if let Call::CommitMany { commits } = c { *commits } else { 0 }).sum();
            assert_eq!(commit_calls, commits_made, "the batch carries every commit of the per-stream loop");
            assert_eq!(count(&batched_calls, |c| matches!(c, Call::Commit { .. })), commits_made, "every commit made once");
            // a single verify covers every stream of the round, so the rounds are fewer than the stream-rounds for B > 1
            let stream_rounds: usize = plain.iter().map(|o| o.rounds as usize).sum();
            if b > 1 {
                assert!(verifies < stream_rounds, "B={b}: {verifies} verify rounds for {stream_rounds} stream-rounds");
            }
            let _ = windows(&batched_calls);
        }
    }
}

#[test]
fn a_recoverable_commit_error_fails_its_stream_and_no_other_through_either_seam() {
    let reqs: Vec<Request> = (0..4).map(|i| request(i, 30 + i, 20)).collect();
    let refs: Vec<Vec<u32>> = reqs.iter().map(|r| serial_reply(r.clone())).collect();
    for batched in [false, true] {
        let log: Log = Rc::default();
        let mock = MockBackend::new(VOCAB, 6, Fault::None).with_native_draft();
        let (failed, outs) = if batched {
            let mut e = engine(Batched::new(mock, &log).faulty(3, None, false), 6, PrefillPolicy::Serial, true);
            run_with_failures(&mut e, &reqs)
        } else {
            let mut e = engine(Plain::new(mock, &log).faulty(3, None, false), 6, PrefillPolicy::Serial, true);
            run_with_failures(&mut e, &reqs)
        };
        assert_eq!(failed.len(), 1, "batched={batched}: exactly one stream failed: {failed:?}");
        assert!(failed[0].1.contains("injected commit error"), "{failed:?}");
        let gone = failed[0].0;
        for out in &outs {
            assert_ne!(out.id, gone, "the failed stream has no reply");
            let i = out.id as usize; // a fresh engine numbers its streams from 0, in submission order
            assert_eq!(out.tokens, refs[i], "batched={batched}: stream {i} is untouched by the failure");
        }
        assert_eq!(outs.len(), reqs.len() - 1);
    }
}

/// Runs `reqs` on `e` to the end, and returns the failed streams (id, reason) and the replies of the rest.
fn run_with_failures<B: Backend>(e: &mut Engine<B>, reqs: &[Request]) -> (Vec<(u64, String)>, Vec<Output>) {
    let ids: Vec<u64> = reqs.iter().map(|r| e.submit_deferred(r.clone()).unwrap()).collect();
    let mut failed = Vec::new();
    while e.busy() {
        e.step().unwrap();
        failed.extend(e.take_failed());
    }
    let outs = e.take_outputs();
    assert_eq!(outs.len() + failed.len(), ids.len(), "every stream either finished or failed, once");
    (failed, outs)
}

#[test]
fn a_fatal_commit_error_stops_the_round_where_the_per_stream_loop_did() {
    for batched in [false, true] {
        let reqs: Vec<Request> = (0..3).map(|i| request(i, 20, 50)).collect();
        let log: Log = Rc::default();
        let mock = MockBackend::new(VOCAB, 4, Fault::None).with_native_draft();
        let err = if batched {
            let mut e = engine(Batched::new(mock, &log).faulty(2, None, true), 4, PrefillPolicy::Serial, true);
            stop_at_fatal(&mut e, &reqs)
        } else {
            let mut e = engine(Plain::new(mock, &log).faulty(2, None, true), 4, PrefillPolicy::Serial, true);
            stop_at_fatal(&mut e, &reqs)
        };
        assert!(matches!(err, StepError::Fatal(ref m) if m == "injected fatal commit"), "batched={batched}: {err:?}");
        // in the failing round the first commit was made and the fatal one stopped the rest of the round
        let calls = log.borrow().to_vec();
        let last_verify = calls.iter().rposition(|c| matches!(c, Call::Verify { .. })).unwrap();
        let made = count(&calls[last_verify..], |c| matches!(c, Call::Commit { .. }));
        assert_eq!(made, 1, "batched={batched}: the commits after the fatal one were not made");
    }
}

fn stop_at_fatal<B: Backend>(e: &mut Engine<B>, reqs: &[Request]) -> StepError {
    for r in reqs {
        e.submit_deferred(r.clone()).unwrap();
    }
    loop {
        match e.step() {
            Ok(true) => continue,
            Ok(false) => panic!("the fatal error never came"),
            Err(err) => return err,
        }
    }
}

#[test]
fn the_events_of_a_round_come_in_stream_order_with_finishes_interleaved() {
    let caps = [3usize, 40, 3, 40, 2, 40, 5];
    let slots = caps.len() + 1;
    let log: Log = Rc::default();
    let mock = MockBackend::new(VOCAB, slots, Fault::None).with_native_draft();
    let mut e = engine(Batched::new(mock, &log), slots, PrefillPolicy::Serial, true);
    for (i, &max) in caps.iter().enumerate() {
        e.submit_deferred(request(i, 10 + i, max)).unwrap();
    }
    let mut finished = 0;
    while e.busy() {
        e.step().unwrap();
        let events = e.take_events();
        let order: Vec<u64> = events.iter().map(|ev| ev.id).collect();
        assert!(order.windows(2).all(|w| w[0] < w[1]), "one event per stream a round, in stream order: {order:?}");
        finished += events.iter().filter(|ev| ev.finish.is_some()).count();
    }
    assert_eq!(finished, caps.len());
}

// ---- per-request token constraints under the sliced prefill and the batched seams ----

/// The rule a stream is under: none, a `MockRule`, or a rule that samples freely and refuses the commit of its `at`-th token (so the stream
/// fails in the commit, not in sampling).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ruled {
    No,
    Mock,
    RefusesCommit(usize),
}

/// The rule's counters its rows are judged by (`MockRule::calls`: forced, read in full, judged on their candidates).
type Judged = std::sync::Arc<std::sync::Mutex<[u64; 3]>>;

/// Samples freely, and refuses the commit of its `at`-th token.
struct RefusesCommit {
    at: usize,
    committed: usize,
}

impl TokenConstraint for RefusesCommit {
    fn verdict(&mut self, _: &[u32], _: &[u32]) -> Result<Verdict, String> {
        Ok(Verdict::Free)
    }
    fn commit(&mut self, _: u32) -> Result<(), String> {
        self.committed += 1;
        if self.committed == self.at {
            Err("commit refused".into())
        } else {
            Ok(())
        }
    }
}

/// Stream `i`'s rule: stops at `stop_at`, and every third `i` opens in a free block that token 9 closes (as `tests/constrained.rs` does).
fn mock_rule(i: usize, stop_at: usize) -> MockRule {
    MockRule::new(VOCAB, STOP, stop_at, (i % 3 == 2).then_some(9))
}

/// Replays `tokens` through a fresh copy of the rule: every token must commit.
fn obeys(mut rule: MockRule, tokens: &[u32]) -> Result<(), String> {
    tokens.iter().try_for_each(|&t| rule.commit(t))
}

/// One stream of a combined run: its index (the request's seed), its request, when it stops and how it is constrained.
struct Stream {
    i: usize,
    req: Request,
    stop_at: usize,
    ruled: Ruled,
}

/// The streams in submission order: `decoders` streams that decode (every third one unconstrained, the others under a `MockRule` that stops
/// well past the long prompt's prefill, stream 0 refusing a commit when `refuse_first` is set), then the long prompt, under a rule that
/// stops at its sixth token.
fn streams(decoders: usize, refuse_first: Option<usize>) -> Vec<Stream> {
    let mut v: Vec<Stream> = (0..decoders)
        .map(|i| Stream {
            i,
            req: Request { stop: vec![STOP], ..request(i, DECODER_PROMPT, 400) },
            stop_at: 300 + (i % 4) * 29,
            ruled: if i % 3 == 1 { Ruled::No } else { Ruled::Mock },
        })
        .collect();
    if let (Some(at), Some(first)) = (refuse_first, v.first_mut()) {
        first.ruled = Ruled::RefusesCommit(at);
    }
    v.push(Stream { i: 90, req: Request { stop: vec![STOP], ..request(90, 12_000, 8) }, stop_at: 6, ruled: Ruled::Mock });
    v
}

/// The stream's request, its constraint for the engine, and the counters of its rule when it has one.
fn boxed(s: &Stream) -> (Request, Option<Box<dyn TokenConstraint>>, Option<Judged>) {
    match s.ruled {
        Ruled::No => (s.req.clone(), None, None),
        Ruled::Mock => {
            let rule = mock_rule(s.i, s.stop_at);
            let judged = rule.calls.clone();
            (s.req.clone(), Some(Box::new(rule) as Box<dyn TokenConstraint>), Some(judged))
        }
        Ruled::RefusesCommit(at) => {
            (s.req.clone(), Some(Box::new(RefusesCommit { at, committed: 0 }) as Box<dyn TokenConstraint>), None)
        }
    }
}

/// The reply of the stream alone on a serial engine without drafts: the reference its concurrent reply must equal.
fn serial_constrained(s: &Stream) -> Vec<u32> {
    let (req, rule, _) = boxed(s);
    let mut e = engine(MockBackend::new(VOCAB, 1, Fault::None).with_full_rows(), 1, PrefillPolicy::Serial, false);
    let id = e.submit_deferred_constrained(Request { draft: false, ..req }, None, rule).unwrap();
    e.run().unwrap();
    assert!(e.take_failed().is_empty(), "stream {}: the serial reference failed", s.i);
    let reply = e.take_outputs().into_iter().find(|o| o.id == id).expect("the serial request finished").tokens;
    if s.ruled == Ruled::Mock {
        assert_eq!(reply, mock_rule(s.i, s.stop_at).reference(&s.req), "stream {}: serial != the whole vocabulary", s.i);
    }
    reply
}

/// What one combined run saw: the replies of the streams that finished (submission order), the streams that failed, the calls the probe saw
/// from the moment the long prompt was submitted, and the rules' counters.
struct Combined {
    outs: Vec<Output>,
    failed: Vec<(u64, String)>,
    calls: Vec<Call>,
    judged: Vec<Judged>,
}

/// Submits the decoders together and, once they all decode, the long prompt (the last stream), then runs everything to the end.
fn combined<B: Backend>(e: &mut Engine<B>, log: &Log, specs: &[Stream]) -> Combined {
    let (long, decoders) = specs.split_last().expect("a long prompt");
    let mut ids = Vec::new();
    let mut judged = Vec::new();
    for s in decoders {
        let (req, rule, j) = boxed(s);
        ids.push(e.submit_deferred_constrained(req, None, rule).unwrap());
        judged.extend(j);
    }
    let mut failed = Vec::new();
    let mut steps = 0;
    while e.active() + failed.len() < decoders.len() {
        steps += 1;
        assert!(steps < 1000, "the decoders never all decoded");
        e.step().unwrap();
        failed.extend(e.take_failed());
    }
    let mark = log.borrow().len();
    let (req, rule, j) = boxed(long);
    ids.push(e.submit_deferred_constrained(req, None, rule).unwrap());
    judged.extend(j);
    e.run().unwrap();
    failed.extend(e.take_failed());
    let calls = log.borrow()[mark..].to_vec();
    let mut outs = e.take_outputs();
    outs.sort_by_key(|o| ids.iter().position(|&i| i == o.id).expect("an id this run submitted"));
    Combined { outs, failed, calls, judged }
}

/// A probe of one seam set over `MockBackend` with sliced prefill: the plain one (per-stream drafts and commits, the trait defaults) or the one
/// that overrides both batched seams.
fn combined_on(batched: bool, specs: &[Stream]) -> Combined {
    let slots = specs.len() + 1;
    let log: Log = Rc::default();
    let mock = MockBackend::new(VOCAB, slots, Fault::None).with_prefill_slice(CHUNK).with_native_draft().with_full_rows();
    if batched {
        let mut e = engine(Batched::new(mock, &log), slots, PrefillPolicy::Serial, true);
        combined(&mut e, &log, specs)
    } else {
        let mut e = engine(Plain::new(mock, &log), slots, PrefillPolicy::Serial, true);
        combined(&mut e, &log, specs)
    }
}

/// The combined test of `#595`'s per-request constraints and `#529`'s depth-scaled prefill slicing and batched speculative seam: a constrained
/// stream that decodes while a 12,000-row prompt is sliced beside it replies as its serial reply (`drafted == serial`), through the plain
/// probe and through the batched one, every committed token obeys its rule, the slices are cut to the decoders' load, and the rules were
/// consulted and drafts accepted, so the test is not vacuous.
#[test]
fn per_request_token_constraints_reply_as_their_serial_replies_beside_sliced_prefill_and_through_either_seam() {
    for decoders in [1usize, 2, 4] {
        let refs: Vec<Vec<u32>> = streams(decoders, None).iter().map(serial_constrained).collect();
        let bound = decode_row_cap(&StepBudget::GB10_QWEN, decoders, (decoders * DECODER_PROMPT) as u64).unwrap();
        for batched in [false, true] {
            let label = format!("{decoders} decoders, batched={batched}");
            let specs = streams(decoders, None);
            let run = combined_on(batched, &specs);
            assert!(run.failed.is_empty(), "{label}: a stream failed: {:?}", run.failed);
            assert_eq!(run.outs.len(), decoders + 1, "{label}: every stream finished");
            for (k, out) in run.outs.iter().enumerate() {
                assert_eq!(out.tokens, refs[k], "{label}: stream {k}: drafted != serial");
            }
            for (k, s) in specs.iter().enumerate() {
                if s.ruled == Ruled::Mock {
                    obeys(mock_rule(s.i, s.stop_at), &run.outs[k].tokens).unwrap_or_else(|e| panic!("{label}: stream {k}: {e}"));
                }
            }
            // the rules forced tokens, judged rows and read some in full, and drafts were accepted under them
            let judged = run.judged.iter().fold([0u64; 3], |a, c| {
                let c = c.lock().unwrap();
                [a[0] + c[0], a[1] + c[1], a[2] + c[2]]
            });
            assert!(judged.iter().all(|&n| n > 0), "{label}: rows forced / read in full / judged {judged:?}");
            let (drafted, accepted) = run.outs.iter().fold((0u64, 0u64), |a, o| (a.0 + o.drafted, a.1 + o.accepted));
            assert!(
                drafted > 0 && accepted > 0,
                "{label}: drafted {drafted}, accepted {accepted}: the drafts were not exercised"
            );
            // the prompt was sliced beside the decoders, each decode gap within the cap at the decoders' starting depth
            let calls = &run.calls;
            assert_eq!(slices(calls).iter().sum::<usize>(), 12_000, "{label}: the whole prompt was prefilled");
            let limits: Vec<usize> =
                calls.iter().filter_map(|c| if let Call::Limit(Some(l)) = c { Some(*l) } else { None }).collect();
            assert!(!limits.is_empty(), "{label}: the prompt was not sliced");
            assert!(limits.iter().all(|&l| (min_rows()..=bound).contains(&l)), "{label}: {limits:?} vs {bound}");
            for w in windows(calls).iter().filter(|w| w.rows > 0) {
                assert!(w.limit.is_some(), "{label}: prompt rows ran beside decoders with no limit");
                assert!(w.rows <= bound, "{label}: {} prompt rows in one decode gap, cap {bound}", w.rows);
            }
            // the seam under test made its calls: one drafting and one commit call a round, or the per-stream calls
            if batched {
                assert!(count(calls, |c| matches!(c, Call::DraftBatch { .. })) > 0, "{label}: no batched draft call");
                assert!(count(calls, |c| matches!(c, Call::CommitMany { .. })) > 0, "{label}: no batched commit call");
                assert_eq!(count(calls, |c| matches!(c, Call::Propose { .. })), 0, "{label}: per-stream drafts beside the seam");
            } else {
                assert!(count(calls, |c| matches!(c, Call::Propose { .. })) > 0, "{label}: no per-stream draft call");
                assert_eq!(
                    count(calls, |c| matches!(c, Call::CommitMany { .. })),
                    0,
                    "{label}: a batched commit on the plain probe"
                );
            }
        }
    }
}

/// `#595`'s commit-time failure under `#529`'s bookkeeping: the rule refuses one stream's commit mid-decode, beside a sliced prefill. That
/// stream fails alone (its reason says the rule refused the commit), and every other stream still replies as its serial reply, through either seam.
#[test]
fn a_commit_the_rule_refuses_fails_its_stream_alone_beside_sliced_prefill_through_either_seam() {
    for decoders in [2usize, 4] {
        let refs: Vec<Vec<u32>> = streams(decoders, None).iter().map(serial_constrained).collect();
        for batched in [false, true] {
            let label = format!("{decoders} decoders, batched={batched}");
            let run = combined_on(batched, &streams(decoders, Some(20)));
            assert_eq!(run.failed.len(), 1, "{label}: {:?}", run.failed);
            assert_eq!(run.failed[0].0, 0, "{label}: the refusing stream is the first one submitted");
            assert!(run.failed[0].1.contains("commit refused"), "{label}: {}", run.failed[0].1);
            assert_eq!(run.outs.len(), decoders, "{label}: every other stream finished");
            let survivors = refs.iter().enumerate().filter(|(k, _)| *k != 0).map(|(_, r)| r);
            for (k, (out, r)) in run.outs.iter().zip(survivors).enumerate() {
                assert_eq!(&out.tokens, r, "{label}: survivor {k} != its serial reply");
            }
            assert_eq!(slices(&run.calls).iter().sum::<usize>(), 12_000, "{label}: the long prompt was prefilled");
        }
    }
}
