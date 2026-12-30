//! Constrained sampling through the engine on the CPU mock (`gb_engine::constraint`): with a token rule on, a drafted reply is byte for
//! byte the serial reply, and both are the reply of a decoder that takes the allowed tokens from the whole vocabulary first
//! (`MockRule::reference`), the rule's forced tokens are committed as such, a reasoning stand-in leaves the reply free until its close token,
//! and a rule that fails ends only its own sequence.
//! Tree rounds are covered in `tree_rounds.rs` and the prefix cache in `prefix_cache.rs`.

use gb_engine::mock::{ChainDrafter, Fault, MockBackend, MockRule};
use gb_engine::{Drafter, Engine, EngineConfig, FinishReason, Output, Request, SubmitError, TokenConstraint, Verdict};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};

const VOCAB: usize = 512;
const SLOTS: usize = 16;
const STOP: u32 = 1;

fn admission() -> Admission {
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 65536,
        state_bytes_per_slot: 150 << 20,
        activation_reserve: 1 << 30,
    };
    Admission::new(64 << 30, 6 << 30, mm, SLOTS).unwrap()
}

fn engine(drafting: bool) -> Engine<MockBackend> {
    let make: Box<dyn Fn() -> Box<dyn Drafter>> =
        Box::new(|| Box::new(ChainDrafter { vocab: VOCAB, corrupt_every: 5 }) as Box<dyn Drafter>);
    let cost = CostModel::from_table(vec![(1, 70.0), (16, 74.0), (32, 110.0), (64, 190.0)]);
    Engine::new(mock(), admission(), EngineConfig { max_rows: 64, max_drafts: 7, cost, drafting }, make)
}

fn mock() -> MockBackend {
    MockBackend::new(VOCAB, SLOTS, Fault::None).with_full_rows()
}

fn requests(n: usize) -> Vec<Request> {
    let temps = [0.0, 0.6, 1.0];
    (0..n)
        .map(|i| Request {
            prompt: (0..(5 + i * 3)).map(|j| ((i * 131 + j * 17 + 3) % VOCAB) as u32).collect(),
            sampling: Sampling { seed: 99 + i as u64, temperature: temps[i % 3], top_k: 20, top_p: 0.95, min_p: 0.0 },
            max_new: 60 + (i % 4) * 13,
            stop: vec![STOP],
            draft: true,
            images: vec![],
            cache: true,
        })
        .collect()
}

/// Request `i`'s rule: stops at a varying index (some past `max_new`), and every third request starts in a free block closed by token 9.
fn rule(i: usize) -> MockRule {
    MockRule::new(VOCAB, STOP, 30 + (i % 5) * 17, (i % 3 == 2).then_some(9))
}

/// Run `reqs` together on one engine, each under `rules[i]` (or none); outputs in request order.
fn run(e: &mut Engine<MockBackend>, reqs: &[Request], rules: &[Option<MockRule>]) -> Vec<Output> {
    let ids: Vec<u64> = reqs
        .iter()
        .zip(rules)
        .map(|(r, c)| {
            e.submit_deferred_constrained(r.clone(), None, c.clone().map(|c| Box::new(c) as Box<dyn TokenConstraint>)).unwrap()
        })
        .collect();
    e.run().unwrap();
    assert!(e.take_failed().is_empty(), "a sequence failed");
    let mut outs = e.take_outputs();
    assert_eq!(outs.len(), reqs.len());
    outs.sort_by_key(|o| ids.iter().position(|&i| i == o.id).unwrap());
    outs
}

/// Replay `tokens` (a reply) through a fresh copy of `rule`: every token must commit.
fn obeys(mut rule: MockRule, tokens: &[u32]) -> Result<(), String> {
    tokens.iter().try_for_each(|&t| rule.commit(t))
}

#[test]
fn constrained_replies_drafted_or_serial_are_the_whole_vocabularys() {
    let reqs = requests(12);
    let rules: Vec<Option<MockRule>> = (0..reqs.len()).map(|i| Some(rule(i))).collect();
    // the reference: each request alone on a serial engine
    let serial: Vec<Output> = reqs
        .iter()
        .zip(&rules)
        .map(|(r, c)| run(&mut engine(false), std::slice::from_ref(r), std::slice::from_ref(c)).remove(0))
        .collect();
    // all of them together on a drafting engine, half of them alongside unconstrained neighbours
    let mut mixed = reqs.clone();
    let mut mixed_rules = rules.clone();
    mixed.extend(requests(4));
    mixed_rules.extend((0..4).map(|_| None));
    let drafted = run(&mut engine(true), &mixed, &mixed_rules);
    let (mut accepted, mut stops) = (0, 0);
    for (i, (s, d)) in serial.iter().zip(&drafted).enumerate() {
        assert_eq!(s.tokens, rule(i).reference(&reqs[i]), "request {i}: serial != the whole vocabulary under the rule");
        assert_eq!(s.tokens, d.tokens, "request {i}: drafted != serial");
        assert_eq!(s.finish, d.finish, "request {i}");
        obeys(rule(i), &d.tokens).unwrap_or_else(|e| panic!("request {i}: {e}"));
        accepted += d.accepted;
        stops += (d.finish == Some(FinishReason::Stop)) as u32;
    }
    assert!(accepted > 0, "no draft was accepted under the rule: the test would be vacuous");
    assert!(stops > 0, "no rule forced a stop");
    // the unconstrained neighbours are what they are alone
    for (k, r) in requests(4).iter().enumerate() {
        let alone = run(&mut engine(false), std::slice::from_ref(r), &[None]).remove(0);
        assert_eq!(alone.tokens, drafted[12 + k].tokens, "unconstrained neighbour {k}");
    }
}

#[test]
fn every_verdict_kind_is_exercised_and_the_free_block_is_left_alone() {
    let reqs = requests(6);
    let rules: Vec<Option<MockRule>> = (0..reqs.len()).map(|i| Some(rule(i))).collect();
    let calls: Vec<_> = rules.iter().map(|r| r.as_ref().unwrap().calls.clone()).collect();
    let outs = run(&mut engine(true), &reqs, &rules);
    let total = calls.iter().fold([0u64; 3], |a, c| {
        let c = c.lock().unwrap();
        [a[0] + c[0], a[1] + c[1], a[2] + c[2]]
    });
    assert!(total.iter().all(|&n| n > 0), "rows forced / read in full / judged: {total:?}");
    // request 2 starts free: up to its close token 9 the reply is what the unconstrained engine gives
    let free = run(&mut engine(false), &reqs[2..3], &[None]).remove(0);
    let close = free.tokens.iter().position(|&t| t == 9);
    let upto = close.map_or(outs[2].tokens.len().min(free.tokens.len()), |c| c + 1);
    assert!(upto > 0);
    assert_eq!(outs[2].tokens[..upto], free.tokens[..upto], "the free block was constrained");
}

#[test]
fn a_rule_that_refuses_every_token_fails_its_sequence_alone() {
    struct Nothing(bool);
    impl TokenConstraint for Nothing {
        fn verdict(&mut self, path: &[u32], ids: &[u32]) -> Result<Verdict, String> {
            // the first token is free, nothing may follow it
            self.0 |= !path.is_empty();
            Ok(if self.0 { Verdict::Allowed { keep: vec![false; ids.len()], more: true } } else { Verdict::Free })
        }
        fn commit(&mut self, _: u32) -> Result<(), String> {
            self.0 = true;
            Ok(())
        }
    }
    let reqs = requests(3);
    let mut e = engine(true);
    let bad = e.submit_deferred_constrained(reqs[0].clone(), None, Some(Box::new(Nothing(false)))).unwrap();
    let ok: Vec<u64> = reqs[1..].iter().map(|r| e.submit_deferred(r.clone()).unwrap()).collect();
    e.run().unwrap();
    let failed = e.take_failed();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].0, bad);
    assert!(failed[0].1.contains("constraint leaves no token"), "{}", failed[0].1);
    let outs = e.take_outputs();
    for (id, r) in ok.iter().zip(&reqs[1..]) {
        let o = outs.iter().find(|o| o.id == *id).unwrap();
        assert_eq!(o.tokens, run(&mut engine(false), std::slice::from_ref(r), &[None]).remove(0).tokens);
    }
}

/// A row whose candidates hold too few allowed tokens is read in full, so a runtime that cannot read one refuses a constrained request by name
/// before it reserves anything, and serves every other request.
#[test]
fn a_backend_without_full_rows_refuses_a_constraint() {
    let make: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(|| Box::new(gb_engine::NoDrafts) as Box<dyn Drafter>);
    let cost = CostModel::from_table(vec![(1, 70.0), (16, 74.0)]);
    let cfg = EngineConfig { max_rows: 16, max_drafts: 0, cost, drafting: false };
    let mut e = Engine::new(MockBackend::new(VOCAB, SLOTS, Fault::None), admission(), cfg, make);
    let r = requests(1).remove(0);
    for refused in [e.validate_constraint(), e.submit_deferred_constrained(r.clone(), None, Some(Box::new(rule(0)))).map(drop)] {
        match refused {
            Err(SubmitError::Invalid(m)) => assert!(m.contains("response_format") && m.contains("full logits row"), "{m}"),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }
    assert!(!gb_engine::ServeEngine::busy(&e), "the refused request left something behind");
    let free = run(&mut e, std::slice::from_ref(&r), &[None]).remove(0);
    assert_eq!(free.tokens, run(&mut engine(false), &[r], &[None]).remove(0).tokens);
}

#[test]
fn an_engine_that_cannot_constrain_refuses_the_rule() {
    // the trait's default (an engine that does not implement it) fails closed
    struct Plain;
    impl gb_engine::ServeEngine for Plain {
        fn validate(&self, _: &Request) -> Result<(), gb_engine::SubmitError> {
            Ok(())
        }
        fn would_admit(&self, _: &Request) -> Result<(), gb_sched::AdmitError> {
            Ok(())
        }
        fn submit_deferred(&mut self, _: Request) -> Result<u64, gb_engine::SubmitError> {
            Ok(0)
        }
        fn busy(&self) -> bool {
            false
        }
        fn step(&mut self) -> Result<bool, gb_engine::StepError> {
            Ok(false)
        }
        fn cancel(&mut self, _: u64) -> bool {
            false
        }
        fn abort_all(&mut self) -> usize {
            0
        }
        fn fail_active(&mut self, _: &str) -> usize {
            0
        }
        fn active(&self) -> usize {
            0
        }
        fn prefilling(&self) -> usize {
            0
        }
        fn take_events(&mut self) -> Vec<gb_engine::Event> {
            vec![]
        }
        fn take_failed(&mut self) -> Vec<(u64, String)> {
            vec![]
        }
        fn take_outputs(&mut self) -> Vec<Output> {
            vec![]
        }
        fn spec_stats(&self) -> gb_spec::stats::SpecStats {
            Default::default()
        }
    }
    let r = requests(1).remove(0);
    let e = gb_engine::ServeEngine::submit_deferred_constrained(&mut Plain, r, None, Some(Box::new(rule(0)))).unwrap_err();
    assert!(e.to_string().contains("token constraint"), "{e}");
    assert_eq!(gb_engine::ServeEngine::validate_constraint(&Plain), Err(e));
}

/// A drafter that proposes the serial reply itself (the stop token included): every draft is right, so a verify window runs through the
/// end of the reply, which is what a real drafter does on `}` and the end of turn.
struct Oracle(Vec<Vec<u32>>);

impl Drafter for Oracle {
    fn propose(&mut self, tokens: &[u32], _: &Sampling, max: usize) -> Vec<u32> {
        self.0
            .iter()
            .find(|full| full.len() > tokens.len() && full.starts_with(tokens))
            .map_or(Vec::new(), |full| full[tokens.len()..].iter().take(max).copied().collect())
    }
}

#[test]
fn drafts_that_run_through_the_stop_token_keep_the_constrained_reply_exact() {
    let mut reqs = requests(6);
    for r in &mut reqs {
        r.max_new = 200; // every rule's stop index falls inside the budget
    }
    // no free block: every rule is active from the first token, so it reaches its stop
    let rules: Vec<Option<MockRule>> =
        (0..reqs.len()).map(|i| Some(MockRule::new(VOCAB, STOP, 30 + (i % 5) * 17, None))).collect();
    let serial: Vec<Output> = reqs
        .iter()
        .zip(&rules)
        .map(|(r, c)| run(&mut engine(false), std::slice::from_ref(r), std::slice::from_ref(c)).remove(0))
        .collect();
    let full: Vec<Vec<u32>> = reqs.iter().zip(&serial).map(|(r, o)| [r.prompt.clone(), o.tokens.clone()].concat()).collect();
    assert!(serial.iter().all(|o| o.finish == Some(FinishReason::Stop)), "every serial reply must end on its stop");
    let cost = CostModel::from_table(vec![(1, 70.0), (16, 74.0), (32, 110.0), (64, 190.0)]);
    let make: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(move || Box::new(Oracle(full.clone())) as Box<dyn Drafter>);
    let mut e = Engine::new(mock(), admission(), EngineConfig { max_rows: 64, max_drafts: 7, cost, drafting: true }, make);
    let drafted = run(&mut e, &reqs, &rules);
    for (i, (s, d)) in serial.iter().zip(&drafted).enumerate() {
        assert_eq!(s.tokens, d.tokens, "request {i}: drafted != serial");
        assert_eq!(d.finish, Some(FinishReason::Stop), "request {i}");
        assert!(d.stopped_in_draft, "request {i}: the stop was not reached inside a drafted run");
    }
}
