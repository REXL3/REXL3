//! Sampling with no `top_k` cutoff (`Engine::submit_deferred_with_rules` with `uncapped`, `gb_sampling::uncapped`) through the engine on
//! the CPU mock: the reply equals an independent full-vocabulary decoder; drafted == serial (chain windows here, trees in
//! `tree_rounds.rs`), batched == solo, cached == cold; the certificate's branches (inside the capped cut, widened inside the 64
//! candidates, full row) all run and are counted; a request without the flag, or with it where it cannot change a token, never watches
//! its slot and takes exactly the path it took before; a backend without full rows refuses it.
//!
//! The mock's vocabulary (512) is far wider than the 64 candidates, and its rows are one peak at 6.0, a second at 4.5 and the rest
//! uniform in [-2, 2): at temperature 1, min_p 0.0114 puts the floor near the 57th to 64th candidate, so all three branches occur.

use gb_engine::mock::{mock_logits, ChainDrafter, Fault, MockBackend, PrefixFault};
use gb_engine::{
    Backend, CacheBudget, CutPolicy, Drafter, Engine, EngineConfig, Output, Penalties, PrefixConfig, Request, SubmitError,
    TokenConstraint, Verdict,
};
use gb_sampling::penalty::penalised;
use gb_sampling::uncapped::reference;
use gb_sampling::{top_candidates, try_choose, Sampling};
use gb_sched::{Admission, CostModel, ModelMemory};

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

fn mock() -> MockBackend {
    MockBackend::new(VOCAB, SLOTS, Fault::None).with_full_rows()
}

/// The sampling shapes: (name, temperature, top_p, min_p). Temperature 0 and "top_p on, min_p off" are inert (the flag is dropped).
fn shapes() -> Vec<(&'static str, f64, f64, f64)> {
    vec![
        ("pure", 1.0, 1.0, 0.0),
        ("pure top_p 0", 0.8, 0.0, 0.0),
        ("min_p in cap", 0.8, 1.0, 0.05),
        ("min_p mixed", 1.0, 1.0, 0.0114),
        ("min_p mostly full", 1.3, 1.0, 1e-4),
        ("top_p and min_p", 1.0, 0.9, 0.0114),
        ("greedy (inert)", 0.0, 1.0, 0.0),
        ("top_p only (inert)", 1.0, 0.95, 0.0),
    ]
}

fn requests(n: usize, seed: u64, temperature: f64, top_p: f64, min_p: f64) -> Vec<Request> {
    (0..n)
        .map(|i| {
            let motif: Vec<u32> =
                (0..(3 + i % 4)).map(|j| ((i as u64 * 131 + j as u64 * 17 + seed) % VOCAB as u64) as u32).collect();
            let prompt: Vec<u32> = motif.iter().cycle().take(12 + i * 5).copied().collect();
            Request {
                prompt,
                // top_k is the capped form the server sends with the flag (TOP_K_CAP)
                sampling: Sampling { seed: seed + i as u64, temperature, top_k: 56, top_p, min_p },
                max_new: 40 + (i % 4) * 9,
                stop: vec![],
                draft: true,
                images: vec![],
                cache: true,
            }
        })
        .collect()
}

fn run<B: Backend>(e: &mut Engine<B>, reqs: &[Request], pen: Option<&Penalties>, uncapped: bool) -> Vec<Output> {
    let ids: Vec<u64> =
        reqs.iter().map(|r| e.submit_deferred_with_rules(r.clone(), None, None, pen.cloned(), uncapped).unwrap()).collect();
    e.run().unwrap();
    let failed = e.take_failed();
    assert!(failed.is_empty(), "a sequence failed: {failed:?}");
    let mut outs = e.take_outputs();
    assert_eq!(outs.len(), reqs.len());
    outs.sort_by_key(|o| ids.iter().position(|&i| i == o.id).unwrap());
    outs
}

/// An independent decoder: the mock's whole row (penalised over every id when `pen`), then the uncapped rule written from its
/// definition: temperature 0 and "top_p on, min_p off" take the capped sampler; with top_p on and min_p on, a row whose min_p floor
/// keeps fewer than 64 tokens takes the capped sampler (the candidates prove the kept set, the cumulative cut is not served uncapped),
/// any other row the whole-vocabulary reference.
fn oracle(r: &Request, pen: Option<&Penalties>) -> Vec<u32> {
    let s = r.sampling;
    let top_p_on = s.top_p > 0.0 && s.top_p < 1.0;
    let mut ctx = r.prompt.clone();
    let mut gen: Vec<u32> = Vec::new();
    while gen.len() < r.max_new {
        let mut l = mock_logits(&ctx, VOCAB);
        if let Some(p) = pen {
            for (t, v) in l.iter_mut().enumerate() {
                let t = t as u32;
                let c = gen.iter().filter(|&&g| g == t).count() as u32;
                *v = penalised(*v, p, p.bias(t), c > 0 || r.prompt.contains(&t), c);
            }
        }
        let pos = ctx.len() as u64;
        let capped = || {
            let (ids, vals) = top_candidates(&l, 64);
            try_choose(&vals, &ids, pos, &s).unwrap()
        };
        let t = if s.temperature == 0.0 || (top_p_on && s.min_p == 0.0) {
            capped()
        } else if let (true, Some(p)) = (top_p_on, pen) {
            // penalised: the candidates prove the kept set when the penalties only lower, the penalised maximum is above the raw
            // 64th value (so it is inside the cut) and that 64th value is below the floor; such a row keeps the capped penalised
            // sampler (the penalised whole row's top 64, the request's top_k)
            let raw = mock_logits(&ctx, VOCAB);
            let (_, cut) = top_candidates(&raw, 64);
            let m = cut[63];
            let t = s.temperature.max(1e-6);
            let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if p.lowers_only() && mx > m && (m as f64 / t) < mx as f64 / t + s.min_p.ln() {
                capped()
            } else {
                reference(&l, pos, &s).unwrap()
            }
        } else if top_p_on {
            let t = s.temperature.max(1e-6);
            let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64 / t;
            let kept = l.iter().filter(|&&v| v as f64 / t >= mx + s.min_p.ln()).count();
            if kept < 64 {
                capped()
            } else {
                reference(&l, pos, &s).unwrap()
            }
        } else {
            reference(&l, pos, &s).unwrap()
        };
        gen.push(t);
        ctx.push(t);
        if r.stop.contains(&t) {
            break;
        }
    }
    gen
}

/// What the request gives without the flag: the 64-candidate decoder (today's path).
fn capped_oracle(r: &Request) -> Vec<u32> {
    let mut ctx = r.prompt.clone();
    let mut gen = Vec::new();
    while gen.len() < r.max_new {
        let (ids, vals) = top_candidates(&mock_logits(&ctx, VOCAB), 64);
        let t = try_choose(&vals, &ids, ctx.len() as u64, &r.sampling).unwrap();
        gen.push(t);
        ctx.push(t);
    }
    gen
}

#[test]
fn uncapped_replies_equal_the_full_vocabulary_decoder_drafted_serial_batched_and_solo() {
    let mut differs = 0;
    let mut accepted = 0;
    for (name, temperature, top_p, min_p) in shapes() {
        let reqs = requests(8, 71, temperature, top_p, min_p);
        let mut serial = engine_on(mock(), false);
        let mut drafted = engine_on(mock(), true);
        let together = run(&mut drafted, &reqs, None, true);
        for (i, r) in reqs.iter().enumerate() {
            let want = oracle(r, None);
            let solo = run(&mut serial, std::slice::from_ref(r), None, true).remove(0);
            assert_eq!(solo.tokens, want, "{name}, request {i}: serial solo != full-vocabulary oracle");
            assert_eq!(together[i].tokens, want, "{name}, request {i}: drafted batched != full-vocabulary oracle");
            differs += usize::from(capped_oracle(r) != want);
            accepted += together[i].accepted;
        }
        let st = serial.penalty_stats();
        assert_eq!((st.rows, st.fallbacks), (0, 0), "{name}: no penalties ran");
        match name {
            "pure" | "pure top_p 0" => assert_eq!(st.uncapped_full_reads, st.uncapped_rows, "{name}: {st:?}"),
            "min_p in cap" => assert_eq!((st.uncapped_full_reads, st.uncapped_widened), (0, 0), "{name}: {st:?}"),
            "min_p mixed" => {
                // the three branches: inside the capped cut, widened inside the 64, and the full row
                let in_cap = st.uncapped_rows - st.uncapped_widened - st.uncapped_full_reads;
                assert!(in_cap > 0 && st.uncapped_widened > 0 && st.uncapped_full_reads > 0, "{name}: {st:?}");
            }
            "min_p mostly full" => assert!(st.uncapped_full_reads > st.uncapped_rows / 2, "{name}: {st:?}"),
            "top_p and min_p" => {
                assert!(st.uncapped_full_reads > 0 && st.uncapped_full_reads < st.uncapped_rows, "{name}: {st:?}")
            }
            _ => {
                assert_eq!(st.uncapped_rows, 0, "{name}: an inert flag ran the uncapped sampler");
                assert_eq!(drafted.penalty_stats().uncapped_rows, 0);
            }
        }
    }
    assert!(differs > 0, "the uncapped replies never differed from the capped ones: the test would be vacuous");
    assert!(accepted > 0, "no chain window landed a draft");
}

/// With penalties too: the penalised whole row, uncapped. Lowering penalties certify from the candidates when they can; raising ones
/// always read the row.
#[test]
fn uncapped_with_penalties_equals_the_penalised_full_vocabulary_decoder() {
    for p in [
        Penalties::new(1.5, 0.0, 1.0, vec![]).unwrap(),
        Penalties::new(0.0, 0.0, 1.05, vec![]).unwrap(),
        Penalties::new(0.0, 0.0, 1.0, (0..480).map(|t| (t, -100.0)).collect()).unwrap(),
        Penalties::new(-1.0, 0.0, 0.8, vec![(5, 4.0)]).unwrap(),
    ] {
        for (temperature, top_p, min_p) in [(1.0, 1.0, 0.0), (1.0, 1.0, 0.0114), (0.8, 1.0, 0.05), (1.0, 0.9, 0.0114)] {
            let reqs = requests(6, 13, temperature, top_p, min_p);
            let mut serial = engine_on(mock(), false);
            let mut drafted = engine_on(mock(), true);
            let together = run(&mut drafted, &reqs, Some(&p), true);
            for (i, r) in reqs.iter().enumerate() {
                let want = oracle(r, Some(&p));
                assert_eq!(run(&mut serial, std::slice::from_ref(r), Some(&p), true).remove(0).tokens, want, "{p:?} {min_p} {i}");
                assert_eq!(together[i].tokens, want, "{p:?} {min_p} {i}: drafted");
            }
            let st = serial.penalty_stats();
            assert_eq!(st.rows, st.uncapped_rows, "every uncapped row was a penalised row: {st:?}");
            if top_p >= 1.0 {
                // with top_p on, a capped row may still take the penalties' own fallback
                assert_eq!(st.fallbacks, st.uncapped_full_reads, "{st:?}");
            }
            if !p.lowers_only() {
                assert_eq!(st.uncapped_full_reads, st.uncapped_rows, "a raising row took the candidates: {st:?}");
            }
        }
    }
}

/// A request without the flag, or with it where it cannot change a token (temperature 0, top_p on with min_p off, a token
/// constraint), never asks the backend to watch its slot and replies exactly as today's 64-candidate path; a flagged one in the same
/// batch is watched once.
#[test]
fn only_effective_uncapped_requests_watch_their_slot() {
    use std::sync::atomic::Ordering;
    for drafting in [false, true] {
        for (name, temperature, top_p, min_p) in
            [("greedy", 0.0, 1.0, 0.0), ("top_p only", 1.0, 0.95, 0.0), ("pure", 1.0, 1.0, 0.0)]
        {
            let reqs = requests(6, 61, temperature, top_p, min_p);
            // unflagged: never watched, today's replies
            let m = mock();
            let watches = m.full_row_watches();
            let mut e = engine_on(m, drafting);
            let outs = run(&mut e, &reqs, None, false);
            assert_eq!(watches.load(Ordering::Relaxed), 0, "{name}: an unflagged request watched its slot");
            for (r, o) in reqs.iter().zip(&outs) {
                assert_eq!(o.tokens, capped_oracle(r), "{name}: an unflagged reply changed");
            }
            assert_eq!(e.penalty_stats().uncapped_rows, 0);
            // flagged: watched only where the flag is effective, and inert flags reply as today
            let m = mock();
            let watches = m.full_row_watches();
            let mut e = engine_on(m, drafting);
            let flagged = run(&mut e, &reqs, None, true);
            let effective = name == "pure";
            assert_eq!(watches.load(Ordering::Relaxed), if effective { reqs.len() as u64 } else { 0 }, "{name}");
            if !effective {
                assert_eq!(
                    flagged.iter().map(|o| &o.tokens).collect::<Vec<_>>(),
                    outs.iter().map(|o| &o.tokens).collect::<Vec<_>>()
                );
            }
        }
    }
}

/// A constraint that allows everything: the flag is dropped with a token constraint (not served uncapped yet), so the reply is the capped
/// one. The slot is watched for the constraint alone, once.
struct Free;
impl TokenConstraint for Free {
    fn verdict(&mut self, _path: &[u32], _ids: &[u32]) -> Result<Verdict, String> {
        Ok(Verdict::Free)
    }
    fn commit(&mut self, _token: u32) -> Result<(), String> {
        Ok(())
    }
}

#[test]
fn a_constrained_request_drops_the_flag() {
    use std::sync::atomic::Ordering;
    let reqs = requests(3, 5, 1.0, 1.0, 0.0);
    let m = mock();
    let watches = m.full_row_watches();
    let mut e = engine_on(m, true);
    for r in &reqs {
        e.submit_deferred_with_rules(r.clone(), None, Some(Box::new(Free)), None, true).unwrap();
    }
    e.run().unwrap();
    assert!(e.take_failed().is_empty());
    let mut outs = e.take_outputs();
    outs.sort_by_key(|o| o.id);
    assert_eq!(outs.iter().map(|o| o.tokens.clone()).collect::<Vec<_>>(), reqs.iter().map(capped_oracle).collect::<Vec<_>>());
    assert_eq!(watches.load(Ordering::Relaxed), reqs.len() as u64);
    assert_eq!(e.penalty_stats().uncapped_rows, 0);
}

/// A backend that cannot read a full row back refuses an effective flag by name, before admitting anything, and serves an inert one.
#[test]
fn a_backend_without_full_rows_refuses_an_effective_flag() {
    let mut e = engine_on(MockBackend::new(VOCAB, SLOTS, Fault::None), false);
    let r = requests(1, 3, 1.0, 1.0, 0.05).remove(0);
    match e.submit_deferred_with_rules(r.clone(), None, None, None, true) {
        Err(SubmitError::Invalid(m)) => assert!(m.contains("uncapped_top_k"), "{m}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert!(e.validate_uncapped().is_err());
    let greedy = Request { sampling: Sampling { temperature: 0.0, ..r.sampling }, ..r };
    let out = run(&mut e, std::slice::from_ref(&greedy), None, true).remove(0);
    assert_eq!(out.tokens, capped_oracle(&greedy));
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

/// A prompt restored from the prefix cache samples its first row (the prefill row, read back in full when needed) and every later one
/// exactly as a cold prompt does.
#[test]
fn uncapped_cached_replies_equal_cold_replies() {
    let shared: Vec<u32> = (0..300u32).map(|i| (i * 37 + 5) % VOCAB as u32).collect();
    let mut hits = 0;
    for (temperature, top_p, min_p) in [(1.0, 1.0, 0.0), (1.0, 1.0, 0.0114), (1.0, 0.9, 0.0114)] {
        let mut e = cached_engine();
        for (k, tail) in [vec![9u32, 4, 2], vec![9, 4, 2, 77, 31], vec![100, 200]].into_iter().enumerate() {
            let mut prompt = shared.clone();
            prompt.extend(tail);
            let r = Request {
                prompt,
                sampling: Sampling { seed: 3 + k as u64, temperature, top_k: 56, top_p, min_p },
                max_new: 48,
                stop: vec![],
                draft: true,
                images: vec![],
                cache: true,
            };
            let got = run(&mut e, std::slice::from_ref(&r), None, true).remove(0);
            let cold_backend = MockBackend::new(VOCAB, SLOTS, Fault::None)
                .with_path_dependent_state()
                .with_native_draft()
                .with_paged_kv(SLOTS * 64)
                .with_full_rows();
            let cold = run(&mut engine_on(cold_backend, true), &[Request { cache: false, ..r.clone() }], None, true).remove(0);
            assert_eq!(got.tokens, cold.tokens, "min_p {min_p} top_p {top_p}, prompt {k}: cached != cold");
            hits += usize::from(got.cached_tokens > 0);
        }
        assert!(e.penalty_stats().uncapped_full_reads > 0);
    }
    assert!(hits > 0, "no request hit the cache: the test would be vacuous");
}
