//! Sampling penalties through the engine on the CPU mock (`gb_engine::penalty`), every test with the penalties ON: drafted == serial,
//! batched == solo, chunked == whole and cached == cold; the reply equals an independent full-vocabulary decoder (so the cut certificate
//! and the full-row fallback are exact, and the fallback is taken); neutral penalties take today's path byte for byte (a golden recorded
//! on the engine before penalties existed); refusals name their field. Tree rounds are covered in `tree_rounds.rs`.
//!
//! The mock's vocabulary (512) is far wider than the 64 candidates a penalised row gets, so the cut is real.

use gb_engine::mock::{mock_logits, ChainDrafter, Fault, MockBackend, PrefixFault};
use gb_engine::{
    Backend, BackendError, CacheBudget, CutPolicy, Drafter, Engine, EngineConfig, Output, Penalties, PrefillStep, PrefixConfig,
    Request, RowAt, RowOutput, RowRequest, SubmitError, TokenConstraint, Verdict,
};
use gb_sampling::penalty::penalised;
use gb_sampling::{top_candidates, try_choose, Sampling};
use gb_sched::{Admission, CostModel, ModelMemory};
use std::cell::RefCell;
use std::rc::Rc;

const VOCAB: usize = 512;
const SLOTS: usize = 16;

fn admission() -> Admission {
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 65536,
        state_bytes_per_slot: 150 << 20,
        activation_reserve: 1 << 30,
    };
    Admission::new(64 << 30, 6 << 30, mm, SLOTS).unwrap()
}

fn config(drafting: bool) -> EngineConfig {
    EngineConfig {
        max_rows: 64,
        max_drafts: 7,
        cost: CostModel::from_table(vec![(1, 70.0), (16, 74.0), (32, 110.0), (64, 190.0)]),
        drafting,
    }
}

fn drafter() -> Box<dyn Fn() -> Box<dyn Drafter>> {
    Box::new(|| Box::new(ChainDrafter { vocab: VOCAB, corrupt_every: 5 }) as Box<dyn Drafter>)
}

fn engine_on<B: Backend>(b: B, drafting: bool) -> Engine<B> {
    Engine::new(b, admission(), config(drafting), drafter())
}

/// The mock with the full-row readback the penalties' fallback needs; `deep`: logits that also depend on a recurrent state.
fn mock(deep: bool) -> MockBackend {
    let b = MockBackend::new(VOCAB, SLOTS, Fault::None).with_full_rows();
    if deep {
        b.with_deep_state()
    } else {
        b
    }
}

fn requests(n: usize, seed: u64) -> Vec<Request> {
    let temps = [0.0, 0.7, 1.0];
    (0..n)
        .map(|i| {
            // a short motif repeated: the mock copies earlier bigrams, so replies loop and the penalties have history to act on
            let motif: Vec<u32> =
                (0..(3 + i % 4)).map(|j| ((i as u64 * 131 + j as u64 * 17 + seed) % VOCAB as u64) as u32).collect();
            let prompt: Vec<u32> = motif.iter().cycle().take(12 + i * 5).copied().collect();
            Request {
                prompt,
                sampling: Sampling { seed: seed + i as u64, temperature: temps[i % 3], top_k: 20, top_p: 0.95, min_p: 0.0 },
                max_new: 40 + (i % 4) * 9,
                stop: vec![],
                draft: true,
                images: vec![],
                cache: true,
            }
        })
        .collect()
}

fn pen(presence: f32, frequency: f32, repetition: f32) -> Penalties {
    Penalties::new(presence, frequency, repetition, vec![]).unwrap()
}

/// Every id below 480 pushed down by 100: most of a row's 64 candidates are, so the certificate fails and the fallback must find the
/// answer among the 32 ids above, outside the cut.
fn heavy_bias() -> Penalties {
    Penalties::new(0.0, 0.0, 1.0, (0..480).map(|t| (t, -100.0)).collect()).unwrap()
}

/// The configurations every exactness test runs: the MiniCPM5 card's non-thinking and thinking settings, a mix, the maxima, the forced
/// fallback, and three that raise tokens (negative presence and frequency, a repetition penalty below 1, positive biases).
fn configs() -> Vec<(&'static str, Penalties)> {
    vec![
        ("presence 1.5", pen(1.5, 0.0, 1.0)),
        ("repetition 1.05", pen(0.0, 0.0, 1.05)),
        ("mixed", Penalties::new(0.5, 0.3, 1.2, vec![(3, -2.0), (7, -0.5)]).unwrap()),
        ("maxima", pen(2.0, 2.0, 2.0)),
        ("heavy bias", heavy_bias()),
        // raising values: every row reads its full row (the cut certificate cannot hold)
        ("negative presence", Penalties::new(-1.5, -0.5, 1.0, vec![]).unwrap()),
        ("repetition below 1", pen(0.0, 0.0, 0.7)),
        ("positive bias", Penalties::new(0.0, 0.0, 1.0, (490..512).map(|t| (t, 20.0)).chain([(4, 100.0)]).collect()).unwrap()),
    ]
}

/// Run `reqs` together on `e`, each with its penalties (or none); outputs in request order.
fn run<B: Backend>(e: &mut Engine<B>, reqs: &[(Request, Option<Penalties>)]) -> Vec<Output> {
    let ids: Vec<u64> =
        reqs.iter().map(|(r, p)| e.submit_deferred_with_penalties(r.clone(), None, None, p.clone()).unwrap()).collect();
    e.run().unwrap();
    let failed = e.take_failed();
    assert!(failed.is_empty(), "a sequence failed: {failed:?}");
    let mut outs = e.take_outputs();
    assert_eq!(outs.len(), reqs.len());
    outs.sort_by_key(|o| ids.iter().position(|&i| i == o.id).unwrap());
    outs
}

fn alone<B: Backend>(e: &mut Engine<B>, r: &Request, p: &Penalties) -> Output {
    run(e, &[(r.clone(), Some(p.clone()))]).remove(0)
}

/// A drafter that knows the serial replies (by prompt) and proposes their continuation, every 7th draft wrong: most drafts are accepted,
/// so most committed tokens are verified on rows whose history holds earlier drafts of the same window, which is where a rule that
/// ignored the path would go wrong.
struct Replay {
    replies: Rc<Vec<(Vec<u32>, Vec<u32>)>>,
    n: u64,
}

impl Drafter for Replay {
    fn propose(&mut self, tokens: &[u32], _: &Sampling, max: usize) -> Vec<u32> {
        let Some((p, r)) = self
            .replies
            .iter()
            .filter(|(p, r)| tokens.starts_with(p) && r.starts_with(&tokens[p.len()..]))
            .max_by_key(|(p, _)| p.len())
        else {
            return Vec::new();
        };
        let g = tokens.len() - p.len();
        let mut out = Vec::new();
        for &t in r[g.min(r.len())..].iter().take(max) {
            self.n += 1;
            out.push(if self.n % 7 == 0 { (t + 1) % VOCAB as u32 } else { t });
        }
        out
    }
}

#[test]
fn penalised_drafted_replies_equal_serial_replies() {
    let reqs = requests(9, 11);
    let (mut accepted, mut changed) = (0, 0);
    for (name, p) in configs() {
        let mut serial_engine = engine_on(mock(true), false);
        let serial: Vec<Output> = reqs.iter().map(|r| alone(&mut serial_engine, r, &p)).collect();
        let replies = Rc::new(reqs.iter().zip(&serial).map(|(r, o)| (r.prompt.clone(), o.tokens.clone())).collect::<Vec<_>>());
        // all of them together on a drafting engine, beside unpenalised neighbours: with the mock's own draft, and with one that
        // proposes the serial reply
        let replay: Box<dyn Fn() -> Box<dyn Drafter>> =
            Box::new(move || Box::new(Replay { replies: replies.clone(), n: 0 }) as Box<dyn Drafter>);
        for (which, make) in [("chain draft", drafter()), ("replay draft", replay)] {
            let mut mixed: Vec<(Request, Option<Penalties>)> = reqs.iter().map(|r| (r.clone(), Some(p.clone()))).collect();
            mixed.extend(requests(3, 500).into_iter().map(|r| (r, None)));
            let mut e = Engine::new(mock(true), admission(), config(true), make);
            let drafted = run(&mut e, &mixed);
            let mut here = 0;
            for (i, (s, d)) in serial.iter().zip(&drafted).enumerate() {
                assert_eq!(s.tokens, d.tokens, "{name}, {which}, request {i}: drafted != serial");
                assert_eq!(s.finish, d.finish, "{name}, {which}, request {i}");
                here += d.accepted;
            }
            // the neighbours are what they are alone, unpenalised
            for (k, r) in requests(3, 500).iter().enumerate() {
                let solo = run(&mut engine_on(mock(true), false), &[(r.clone(), None)]).remove(0);
                assert_eq!(solo.tokens, drafted[reqs.len() + k].tokens, "{name}, {which}: unpenalised neighbour {k}");
            }
            if name == "heavy bias" {
                assert!(e.penalty_stats().fallbacks > 0, "{which}: the heavy bias never took the fallback (drafted)");
            }
            if which == "replay draft" {
                let generated: usize = serial.iter().map(|o| o.tokens.len()).sum();
                assert!(here as usize * 2 > generated, "{name}: the replay draft landed only {here} of {generated} tokens");
            }
            accepted += here;
            assert!(e.penalty_stats().rows > 0);
        }
        let plain = run(&mut engine_on(mock(true), false), &reqs.iter().map(|r| (r.clone(), None)).collect::<Vec<_>>());
        changed += plain.iter().zip(&serial).filter(|(a, b)| a.tokens != b.tokens).count();
        if name == "heavy bias" {
            assert!(serial_engine.penalty_stats().fallbacks > 0, "the heavy bias never took the fallback (serial)");
        }
    }
    assert!(accepted > 0, "no draft was accepted under penalties: the test would be vacuous");
    assert!(changed > 0, "the penalties never changed a reply: the test would be vacuous");
}

#[test]
fn penalised_batched_replies_equal_solo_replies() {
    let reqs = requests(10, 23);
    for (name, p) in configs() {
        let together =
            run(&mut engine_on(mock(true), false), &reqs.iter().map(|r| (r.clone(), Some(p.clone()))).collect::<Vec<_>>());
        for (i, r) in reqs.iter().enumerate() {
            let solo = alone(&mut engine_on(mock(true), false), r, &p);
            assert_eq!(solo.tokens, together[i].tokens, "{name}, request {i}: batched != solo");
        }
    }
}

#[test]
fn penalised_chunked_prefills_equal_whole_prefills() {
    let mut reqs = requests(6, 37);
    for r in &mut reqs {
        r.prompt = r.prompt.iter().cycle().take(90).copied().collect(); // longer than several slices
    }
    for (name, p) in configs() {
        for (i, r) in reqs.iter().enumerate() {
            let whole = alone(&mut engine_on(mock(true), true), r, &p);
            let chunked = alone(&mut engine_on(mock(true).with_prefill_slice(7), true), r, &p);
            assert_eq!(whole.tokens, chunked.tokens, "{name}, request {i}: chunked != whole");
        }
    }
}

fn cached_engine() -> Engine<MockBackend> {
    let budget = CacheBudget { snapshot_slots: 8, page_blocks: 64, snapshot_bytes: 1 << 20, page_bytes: 1 << 16 };
    let b = MockBackend::new(VOCAB, SLOTS, Fault::None)
        .with_path_dependent_state()
        .with_native_draft()
        .with_prefix_cache(budget, PrefixFault::None)
        .with_full_rows();
    engine_on(b, true).with_prefix_cache(PrefixConfig {
        policy: CutPolicy { min_cut: 64, tail: 8, ghost_min_gain: 256, min_gap: 0 },
        ghost_blocks: 1 << 12,
        ..Default::default()
    })
}

#[test]
fn penalised_cached_replies_equal_cold_replies() {
    let shared: Vec<u32> = (0..300u32).map(|i| (i * 37 + 5) % VOCAB as u32).collect();
    let mut hits = 0;
    for (name, p) in configs() {
        let mut e = cached_engine();
        for (k, tail) in [vec![9u32, 4, 2], vec![9, 4, 2, 77, 31], vec![100, 200]].into_iter().enumerate() {
            let mut prompt = shared.clone();
            prompt.extend(tail);
            let r = Request {
                prompt,
                sampling: Sampling { seed: 3 + k as u64, temperature: [0.0, 0.8][k % 2], top_k: 20, top_p: 0.95, min_p: 0.0 },
                max_new: 48,
                stop: vec![],
                draft: true,
                images: vec![],
                cache: true,
            };
            let got = alone(&mut e, &r, &p);
            // the reference: no cache at all, on the same arithmetic path (paged KV, the same draft)
            let cold_backend = MockBackend::new(VOCAB, SLOTS, Fault::None)
                .with_path_dependent_state()
                .with_native_draft()
                .with_paged_kv(SLOTS * 64)
                .with_full_rows();
            let cold = alone(&mut engine_on(cold_backend, true), &Request { cache: false, ..r.clone() }, &p);
            assert_eq!(got.tokens, cold.tokens, "{name}, prompt {k}: cached != cold");
            hits += usize::from(got.cached_tokens > 0);
        }
    }
    assert!(hits > 0, "no request hit the cache: the test would be vacuous");
}

/// A `--prefix-cache pool` engine with the full-row readback penalties need (the mock refuses a full row of an unwatched slot and the release
/// of a watched one, so a watch taken or dropped at the wrong moment fails here at once).
fn pooled_cached_engine() -> (Engine<MockBackend>, std::sync::Arc<std::sync::atomic::AtomicU64>) {
    let b = MockBackend::new(VOCAB, SLOTS, Fault::None)
        .with_path_dependent_state()
        .with_native_draft()
        .with_pool_prefix_cache(8, SLOTS * 64, PrefixFault::None)
        .with_full_rows();
    let watches = b.full_row_watches();
    let e = engine_on(b, true).with_prefix_cache(PrefixConfig {
        policy: CutPolicy { min_cut: 64, tail: 8, ghost_min_gain: 256, min_gap: 0 },
        ghost_blocks: 1 << 12,
        ..Default::default()
    });
    (e, watches)
}

/// A watched (penalised) slot restored from the pool's idle pages (`--prefix-cache pool`): the restore seeds the slot's rows from an entry the
/// pool kept, and the penalised row still reads its full row and replies exactly as a cold, unwatched request does. The watch is taken once,
/// before the restore, and dropped with the slot.
#[test]
fn a_penalised_slot_restored_from_the_pool_replies_as_cold() {
    use std::sync::atomic::Ordering;
    let shared: Vec<u32> = (0..300u32).map(|i| (i * 37 + 5) % VOCAB as u32).collect();
    let mut hits = 0;
    for (name, p) in configs() {
        let (mut e, watches) = pooled_cached_engine();
        for (k, tail) in [vec![9u32, 4, 2], vec![9, 4, 2, 77, 31], vec![100, 200]].into_iter().enumerate() {
            let mut prompt = shared.clone();
            prompt.extend(tail);
            let r = Request {
                prompt,
                sampling: Sampling { seed: 3 + k as u64, temperature: [0.0, 0.8][k % 2], top_k: 20, top_p: 0.95, min_p: 0.0 },
                max_new: 48,
                stop: vec![],
                draft: true,
                images: vec![],
                cache: true,
            };
            let got = alone(&mut e, &r, &p);
            // the reference: the same arithmetic path with no cache at all (paged KV, the same draft), and no watch
            let cold_backend = MockBackend::new(VOCAB, SLOTS, Fault::None)
                .with_path_dependent_state()
                .with_native_draft()
                .with_paged_kv(SLOTS * 64)
                .with_full_rows();
            let cold = alone(&mut engine_on(cold_backend, true), &Request { cache: false, ..r.clone() }, &p);
            assert_eq!(got.tokens, cold.tokens, "{name}, prompt {k}: pool-restored != cold");
            hits += usize::from(got.cached_tokens > 0);
        }
        assert_eq!(watches.load(Ordering::Relaxed), 3, "{name}: a penalised request did not watch its slot exactly once");
    }
    assert!(hits > 0, "no request restored from the pool: the test would be vacuous");
}

/// An independent decoder over the whole vocabulary: the mock's logits after the context, the penalties applied to every id, then the
/// keyed sampler. What the engine must reproduce exactly, with or without drafts.
fn oracle(r: &Request, p: &Penalties) -> Vec<u32> {
    let mut ctx = r.prompt.clone();
    let mut gen: Vec<u32> = Vec::new();
    while gen.len() < r.max_new {
        let mut l = mock_logits(&ctx, VOCAB);
        for (t, v) in l.iter_mut().enumerate() {
            let t = t as u32;
            let c = gen.iter().filter(|&&g| g == t).count() as u32;
            *v = penalised(*v, p, p.bias(t), c > 0 || r.prompt.contains(&t), c);
        }
        let (ids, vals) = top_candidates(&l, 64);
        let t = try_choose(&vals, &ids, ctx.len() as u64, &r.sampling).unwrap();
        gen.push(t);
        ctx.push(t);
        if r.stop.contains(&t) {
            break;
        }
    }
    gen
}

/// The approximation the engine must NOT take: penalise only the 64 raw candidates and re-rank them.
fn reranked(r: &Request, p: &Penalties) -> Vec<u32> {
    let mut ctx = r.prompt.clone();
    let mut gen: Vec<u32> = Vec::new();
    while gen.len() < r.max_new {
        let (ids, raw) = top_candidates(&mock_logits(&ctx, VOCAB), 64);
        let vals: Vec<f32> = ids
            .iter()
            .zip(&raw)
            .map(|(&t, &v)| {
                let c = gen.iter().filter(|&&g| g == t).count() as u32;
                penalised(v, p, p.bias(t), c > 0 || r.prompt.contains(&t), c)
            })
            .collect();
        let t = try_choose(&vals, &ids, ctx.len() as u64, &r.sampling).unwrap();
        gen.push(t);
        ctx.push(t);
    }
    gen
}

#[test]
fn the_engine_samples_what_the_full_vocabulary_samples() {
    let reqs = requests(9, 71);
    let mut reranking_differs = 0;
    for (name, p) in configs() {
        let mut serial = engine_on(mock(false), false);
        let mut drafted = engine_on(mock(false), true);
        let together = run(&mut drafted, &reqs.iter().map(|r| (r.clone(), Some(p.clone()))).collect::<Vec<_>>());
        for (i, r) in reqs.iter().enumerate() {
            let want = oracle(r, &p);
            assert_eq!(alone(&mut serial, r, &p).tokens, want, "{name}, request {i}: serial != full-vocabulary oracle");
            assert_eq!(together[i].tokens, want, "{name}, request {i}: drafted != full-vocabulary oracle");
            reranking_differs += usize::from(reranked(r, &p) != want);
        }
        let stats = serial.penalty_stats();
        assert!(stats.rows > 0);
        if name == "heavy bias" {
            assert!(stats.fallbacks > 0 && stats.fallbacks < stats.rows, "both certificate branches must run: {stats:?}");
        }
    }
    assert!(reranking_differs > 0, "re-ranking the cut never differed from the oracle: the fallback would be untested by need");
}

/// A backend that remembers what the engine asked of it: the candidate count and the greedy flags of every verify step.
struct Spy {
    inner: MockBackend,
    asks: Rc<RefCell<Vec<(usize, Vec<bool>)>>>,
}

impl Backend for Spy {
    gb_engine::plain_hooks!(set_prefill_row_limit, step_budget, graph_counters, prefix_store, prefix_free_pages);
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn full_rows(&self) -> gb_engine::FullRows {
        self.inner.full_rows()
    }
    fn full_row(&mut self, at: RowAt) -> gb_engine::FullRow {
        self.inner.full_row(at)
    }
    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        self.inner.watch_full_rows(slot, on)
    }
    fn take_error(&mut self) -> Option<BackendError> {
        self.inner.take_error()
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.inner.prefill(slot, start, tokens, candidates)
    }
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[gb_engine::ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        self.inner.prefill_slice(slot, prompt, images, done, candidates)
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.inner.step(reqs, candidates)
    }
    fn step_verified(&mut self, reqs: &[RowRequest], candidates: usize, greedy: &[bool]) -> Vec<Vec<RowOutput>> {
        self.asks.borrow_mut().push((candidates, greedy.to_vec()));
        self.inner.step(reqs, candidates)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.inner.commit(slot, keep)
    }
    fn release(&mut self, slot: usize) {
        self.inner.release(slot)
    }
}

fn spy() -> (Spy, Rc<RefCell<Vec<(usize, Vec<bool>)>>>) {
    let asks = Rc::new(RefCell::new(Vec::new()));
    (Spy { inner: mock(true), asks: asks.clone() }, asks)
}

/// The engine before penalties existed answered these requests with exactly these replies (recorded on the merge base, with the same
/// mock, drafter and requests): FNV-1a over every reply's tokens, finish reason and speculation counters.
const NEUTRAL_GOLDEN: u64 = 0x4953_d3f0_2873_b029;

fn fingerprint(outs: &[Output]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut put = |x: u64| {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    for o in outs {
        put(o.tokens.len() as u64);
        o.tokens.iter().for_each(|&t| put(t as u64));
        put(o.drafted);
        put(o.accepted);
        put(o.rounds);
        put(u64::from(o.stopped));
        put(o.finish.map_or(9, |f| f as u64));
    }
    h
}

/// The golden's run: nine requests together on a drafting engine, without penalties, through `submit` alone.
fn golden_run() -> Vec<Output> {
    let mut e = engine_on(MockBackend::new(VOCAB, SLOTS, Fault::None).with_deep_state(), true);
    let reqs = requests(9, 5);
    let ids: Vec<u64> = reqs.iter().map(|r| e.submit_deferred(r.clone()).unwrap()).collect();
    e.run().unwrap();
    let mut outs = e.take_outputs();
    outs.sort_by_key(|o| ids.iter().position(|&i| i == o.id).unwrap());
    outs
}

#[test]
fn neutral_penalties_take_todays_path_byte_for_byte() {
    let today = golden_run();
    assert_eq!(fingerprint(&today), NEUTRAL_GOLDEN, "the unpenalised replies changed from the recorded engine");
    let reqs = requests(9, 5);
    for neutral in [None, Some(Penalties::default()), Some(Penalties::new(0.0, 0.0, 1.0, vec![(5, 0.0), (9, -0.0)]).unwrap())] {
        // through the penalties' entry point, on a backend WITHOUT the full-row readback (neutral penalties need none)
        let mut e = engine_on(MockBackend::new(VOCAB, SLOTS, Fault::None).with_deep_state(), true);
        let outs = run(&mut e, &reqs.iter().map(|r| (r.clone(), neutral.clone())).collect::<Vec<_>>());
        assert_eq!(outs, today, "{neutral:?}: a neutral request left today's path");
        assert_eq!(e.penalty_stats().rows, 0, "{neutral:?}: a neutral request ran the penalty stage");
    }
    // and what the backend was asked is the same: candidate counts and greedy flags, step by step
    let ask = |p: Option<Penalties>| {
        let (b, asks) = spy();
        let mut e = engine_on(b, true);
        run(&mut e, &reqs.iter().map(|r| (r.clone(), p.clone())).collect::<Vec<_>>());
        let v = asks.borrow().clone();
        v
    };
    assert_eq!(ask(None), ask(Some(Penalties::default())));
}

#[test]
fn a_penalised_stream_asks_for_the_widest_cut_and_is_never_flagged_greedy() {
    let greedy = Request {
        prompt: vec![4, 5, 6, 4, 5, 6, 4, 5],
        sampling: Sampling { seed: 1, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 },
        max_new: 12,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: true,
    };
    let (b, asks) = spy();
    let mut e = engine_on(b, true);
    run(&mut e, &[(greedy.clone(), None)]);
    assert!(asks.borrow().iter().all(|(c, g)| *c == 28 && g == &[true]), "unpenalised greedy: {:?}", asks.borrow());
    let (b, asks) = spy();
    let mut e = engine_on(b, true);
    run(&mut e, &[(greedy, Some(pen(1.5, 0.0, 1.0)))]);
    let asks = asks.borrow();
    assert!(!asks.is_empty() && asks.iter().all(|(c, g)| *c == 64 && g == &[false]), "penalised greedy: {asks:?}");
}

#[test]
fn penalties_are_refused_by_field_and_never_reach_a_backend_without_the_readback() {
    let e = engine_on(mock(false), false);
    let field = |r: Result<(), SubmitError>| match r {
        Err(SubmitError::Invalid(m)) => m,
        other => panic!("expected a refusal, got {other:?}"),
    };
    // built field by field so that `Penalties::new` does not refuse them first
    for (p, name) in [
        (Penalties { presence: -2.5, ..Default::default() }, "presence_penalty"),
        (Penalties { frequency: 2.5, ..Default::default() }, "frequency_penalty"),
        (Penalties { repetition: 0.0, ..Default::default() }, "repetition_penalty"),
        (Penalties { repetition: 2.1, ..Default::default() }, "repetition_penalty"),
        (Penalties { logit_bias: vec![(3, 100.5)], ..Default::default() }, "logit_bias"),
        (Penalties { logit_bias: vec![(VOCAB as u32 + 7, -1.0)], ..Default::default() }, "logit_bias"),
    ] {
        let m = field(e.validate_penalties(&p));
        assert!(m.contains(name), "{p:?}: {m}");
    }
    let r = requests(1, 1).remove(0);
    // a backend that cannot read a full row back refuses any penalty, naming it, and takes neutral ones
    let mut e = engine_on(MockBackend::new(VOCAB, SLOTS, Fault::None), false);
    for (p, name) in
        [(pen(1.5, 0.0, 1.0), "presence_penalty"), (pen(0.0, 0.0, 1.05), "repetition_penalty"), (heavy_bias(), "logit_bias")]
    {
        let m = field(e.validate_penalties(&p));
        assert!(m.contains(name) && m.contains("not supported by this runtime"), "{m}");
        assert!(e.submit_deferred_with_penalties(r.clone(), None, None, Some(p)).is_err());
    }
    assert!(e.validate_penalties(&Penalties::default()).is_ok());
    assert!(e.submit_deferred_with_penalties(r, None, None, Some(Penalties::default())).is_ok());
}

/// A backend whose readback returns another row: the penalties' fallback and the token constraint refuse it and fail their sequences alone
/// (they never answer from the cut), as failures of the backend, not of the request.
#[test]
fn a_wrong_full_row_fails_the_sequence_alone() {
    struct Wrong(MockBackend);
    impl Backend for Wrong {
        gb_engine::plain_hooks!(set_prefill_row_limit, step_budget, graph_counters, prefix_store, prefix_free_pages);
        fn vocab_size(&self) -> usize {
            self.0.vocab_size()
        }
        fn full_rows(&self) -> gb_engine::FullRows {
            gb_engine::FullRows::Readable
        }
        fn full_row(&mut self, at: RowAt) -> gb_engine::FullRow {
            match self.0.full_row(at) {
                gb_engine::FullRow::Row(mut l) => {
                    l.iter_mut().for_each(|v| *v += 1.0);
                    gb_engine::FullRow::Row(l)
                }
                other => other,
            }
        }
        fn watch_full_rows(&mut self, slot: usize, on: bool) {
            self.0.watch_full_rows(slot, on)
        }
        fn take_error(&mut self) -> Option<BackendError> {
            self.0.take_error()
        }
        fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
            self.0.prefill(slot, start, tokens, candidates)
        }
        fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
            self.0.step(reqs, candidates)
        }
        fn commit(&mut self, slot: usize, keep: usize) {
            self.0.commit(slot, keep)
        }
        fn release(&mut self, slot: usize) {
            self.0.release(slot)
        }
    }
    let mut e = engine_on(Wrong(mock(false)), true);
    let reqs = requests(3, 9);
    let bad = e.submit_deferred_with_penalties(reqs[0].clone(), None, None, Some(heavy_bias())).unwrap();
    let good = e.submit_deferred(reqs[1].clone()).unwrap();
    // one token is allowed, and never one of the candidates
    let held = e.submit_deferred_constrained(reqs[2].clone(), None, Some(Box::new(Rare))).unwrap();
    e.run().unwrap();
    let mut failed = e.take_failed();
    failed.sort();
    assert_eq!(failed.iter().map(|f| f.0).collect::<Vec<_>>(), [bad, held], "{failed:?}");
    assert!(failed[0].1.starts_with("sampling penalties: ") && failed[0].1.contains("disagrees"), "{}", failed[0].1);
    assert!(failed[1].1.starts_with("constraint: ") && failed[1].1.contains("disagrees"), "{}", failed[1].1);
    let outs = e.take_outputs();
    assert!(outs.iter().any(|o| o.id == good), "the unpenalised neighbour finished");
}

/// Admits one token, and says it is not among the candidates (so every row is read in full).
struct Rare;

impl TokenConstraint for Rare {
    fn verdict(&mut self, _: &[u32], ids: &[u32]) -> Result<Verdict, String> {
        Ok(Verdict::Allowed { keep: vec![false; ids.len()], more: true })
    }
    fn each_allowed(&mut self, _: &[u32], _: usize, each: &mut dyn FnMut(u32)) -> Result<(), String> {
        each(VOCAB as u32 - 1);
        Ok(())
    }
    fn commit(&mut self, _: u32) -> Result<(), String> {
        Ok(())
    }
}

/// The full row is read inside its window ([`gb_engine::RowAt`]): before the next call into the backend, drafting included. The mock
/// with its own drafter (`with_native_draft`, drafts from `draft_batch`) drops every held row at each call, as a family whose MTP or NextN
/// head writes into the trunk's logits buffer does; with the forced fallback most rows read their full row, so a read after
/// `draft_batch` would fail the sequence. The drafted replies equal the serial ones.
#[test]
fn every_full_row_is_read_before_the_backend_drafts_again() {
    let reqs = requests(6, 23);
    let p = heavy_bias();
    let serial: Vec<Output> = {
        let mut e = engine_on(mock(false).with_native_draft(), false);
        run(&mut e, &reqs.iter().map(|r| (r.clone(), Some(p.clone()))).collect::<Vec<_>>())
    };
    let mut e = engine_on(mock(false).with_native_draft(), true);
    let drafted = run(&mut e, &reqs.iter().map(|r| (r.clone(), Some(p.clone()))).collect::<Vec<_>>());
    let stats = e.penalty_stats();
    assert!(stats.fallbacks * 2 > stats.rows, "most rows should take the full row: {stats:?}");
    for (a, b) in serial.iter().zip(&drafted) {
        assert_eq!(a.tokens, b.tokens);
    }
}

/// Admits only even ids, whatever the path.
struct Even;

impl TokenConstraint for Even {
    fn verdict(&mut self, _: &[u32], ids: &[u32]) -> Result<Verdict, String> {
        Ok(Verdict::Allowed { keep: ids.iter().map(|&i| i % 2 == 0).collect(), more: true })
    }
    fn commit(&mut self, _: u32) -> Result<(), String> {
        Ok(())
    }
}

/// [`oracle`] under [`Even`]: the even tokens of the whole PENALISED row, the 64 most likely of them, then the keyed sampler.
fn oracle_even(r: &Request, p: &Penalties) -> Vec<u32> {
    let mut ctx = r.prompt.clone();
    let mut gen: Vec<u32> = Vec::new();
    while gen.len() < r.max_new {
        let mut l = mock_logits(&ctx, VOCAB);
        for (t, v) in l.iter_mut().enumerate() {
            let t = t as u32;
            let c = gen.iter().filter(|&&g| g == t).count() as u32;
            *v = penalised(*v, p, p.bias(t), c > 0 || r.prompt.contains(&t), c);
        }
        let even: Vec<f32> = l.into_iter().step_by(2).collect();
        let (ids, vals) = top_candidates(&even, 64);
        let ids: Vec<u32> = ids.into_iter().map(|i| i * 2).collect();
        let t = try_choose(&vals, &ids, ctx.len() as u64, &r.sampling).unwrap();
        gen.push(t);
        ctx.push(t);
        if r.stop.contains(&t) {
            break;
        }
    }
    gen
}

fn run_constrained<B: Backend>(e: &mut Engine<B>, reqs: &[Request], p: &Penalties) -> Vec<Output> {
    let ids: Vec<u64> = reqs
        .iter()
        .map(|r| e.submit_deferred_with_penalties(r.clone(), None, Some(Box::new(Even)), Some(p.clone())).unwrap())
        .collect();
    e.run().unwrap();
    let failed = e.take_failed();
    assert!(failed.is_empty(), "a sequence failed: {failed:?}");
    let mut outs = e.take_outputs();
    outs.sort_by_key(|o| ids.iter().position(|&i| i == o.id).unwrap());
    outs
}

/// Penalties together with a token constraint: the reply equals the full-vocabulary decoder's under the same rule, drafted or not, whether the
/// candidates answered a row or it was read in full. The rows the candidates prove are never read.
#[test]
fn penalties_and_a_constraint_together_equal_the_full_vocabulary_decoder() {
    let reqs = requests(6, 37);
    let mut rows = (0, 0);
    for (name, p) in configs() {
        let mut serial = engine_on(mock(false), false);
        let mut drafted = engine_on(mock(false), true);
        let a = run_constrained(&mut serial, &reqs, &p);
        let b = run_constrained(&mut drafted, &reqs, &p);
        let stats = serial.penalty_stats();
        rows = (rows.0 + stats.rows, rows.1 + stats.fallbacks);
        for ((r, x), y) in reqs.iter().zip(&a).zip(&b) {
            let want = oracle_even(r, &p);
            assert_eq!(x.tokens, want, "{name}: serial");
            assert_eq!(y.tokens, want, "{name}: drafted");
            assert!(x.tokens.iter().all(|t| t % 2 == 0), "{name}: an odd token was committed");
        }
    }
    assert!(rows.1 > 0 && rows.1 < rows.0 * 2 / 3, "of {} rows {} were read in full", rows.0, rows.1);
}

/// Values that raise tokens never take the cut: every row is recomputed from the full row, so the reply is the full-vocabulary decoder's
/// even when the raised token lies far outside the 64 candidates.
#[test]
fn raising_values_read_every_row_in_full_and_equal_the_full_vocabulary_decoder() {
    let reqs = requests(6, 53);
    // the ids the bias lifts are the mock's least likely, so a cut-only sampler could never pick them
    let p = Penalties::new(0.0, 0.0, 1.0, (500..512).map(|t| (t, 100.0)).collect()).unwrap();
    let mut e = engine_on(mock(false), true);
    let outs = run(&mut e, &reqs.iter().map(|r| (r.clone(), Some(p.clone()))).collect::<Vec<_>>());
    let stats = e.penalty_stats();
    assert_eq!(stats.fallbacks, stats.rows, "a raising row took the cut: {stats:?}");
    for (r, o) in reqs.iter().zip(&outs) {
        assert_eq!(o.tokens, oracle(r, &p));
        assert!(o.tokens.iter().all(|&t| t >= 500), "the lifted ids should win every row: {:?}", o.tokens);
    }
}

/// A request without penalties never asks the backend to watch its slot (`Backend::watch_full_rows`), so it takes exactly the path it
/// took before penalties existed; a penalised one in the same batch is watched once, and every slot is unwatched before its release
/// (the mock refuses a full row of an unwatched slot and a release of a watched one).
#[test]
fn only_penalised_requests_watch_their_slot() {
    use std::sync::atomic::Ordering;
    let reqs = requests(6, 61);
    for drafting in [false, true] {
        // neutral alone: explicit neutral penalties included
        let m = mock(false);
        let watches = m.full_row_watches();
        let mut e = engine_on(m, drafting);
        let neutral: Vec<_> = reqs.iter().enumerate().map(|(i, r)| (r.clone(), (i % 2 == 0).then(Penalties::default))).collect();
        run(&mut e, &neutral);
        assert_eq!(watches.load(Ordering::Relaxed), 0, "a neutral request watched its slot (drafting={drafting})");
        // mixed: one watch per penalised request
        let m = mock(false);
        let watches = m.full_row_watches();
        let mut e = engine_on(m, drafting);
        let mixed: Vec<_> = reqs.iter().enumerate().map(|(i, r)| (r.clone(), (i % 3 == 0).then(|| pen(1.5, 0.5, 1.2)))).collect();
        let outs = run(&mut e, &mixed);
        assert_eq!(watches.load(Ordering::Relaxed), 2, "drafting={drafting}");
        for ((r, p), o) in mixed.iter().zip(&outs) {
            if let Some(p) = p {
                assert_eq!(o.tokens, oracle(r, p));
            }
        }
        assert!(e.penalty_stats().rows > 0);
    }
}
