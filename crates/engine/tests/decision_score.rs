use gb_engine::mock::{mock_logits, Fault, MockBackend};
use gb_engine::score::{DecisionAttention, DecisionScore, ScoreRequest};
use gb_engine::{Engine, EngineConfig, NoDrafts, Request};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};

fn engine(chunk: usize) -> Engine<MockBackend> {
    Engine::new(
        MockBackend::new(256, 2, Fault::None).with_prefill_slice(chunk),
        Admission::new(
            4096,
            0,
            ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1, state_bytes_per_slot: 0, activation_reserve: 0 },
            2,
        )
        .unwrap()
        .with_max_context(256),
        EngineConfig { max_rows: 64, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (64, 2.0)]), drafting: true },
        Box::new(|| Box::new(NoDrafts)),
    )
}

fn chat() -> Request {
    Request {
        prompt: vec![2, 3, 5, 7],
        sampling: Sampling::default(),
        max_new: 8,
        stop: vec![],
        draft: false,
        images: vec![],
        cache: false,
    }
}

/// A decision read is prompt-only like a score, but carries its explicit attention geometry and returns exactly the
/// requested readout rows in readout-position order. The mock's row oracle makes the positions unambiguous: row `i` is
/// the logits after prompt tokens `0..=i`.
#[test]
fn a_packed_decision_score_returns_the_mask_rows_in_order() {
    let p: Vec<u32> = (0..7u32).map(|i| (i * 19 + 3) % 256).collect();
    let decision =
        DecisionScore { attention: DecisionAttention::Packed { layout: vec![3, 2, 2] }, readout_positions: vec![4, 6] };
    decision.validate(p.len()).unwrap();
    // The prompt fits in one prefill slice: a decision read is admitted only within `decision_max_rows`.
    let mut e = engine(p.len());
    let id = e.decision_score_submit(ScoreRequest { prompt: p.clone(), cache: false, all_rows: false }, decision).unwrap();
    let before = e.spec_stats().clone();
    while e.busy() {
        e.step().unwrap();
    }
    let rows = e.take_scores();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].0, id);
    let s = &rows[0].1;
    assert_eq!(s.decision_rows.len(), 2);
    assert_eq!(s.decision_rows[0], mock_logits(&p[..=4], 256));
    assert_eq!(s.decision_rows[1], mock_logits(&p[..=6], 256));
    assert!(s.logits_rows.is_empty(), "a decision read is compact, not the teacher-forced all_rows readout");
    assert_eq!(&before, e.spec_stats(), "a decision read must not alter speculation counters");
    assert!(e.take_events().is_empty() && e.take_outputs().is_empty());
}

/// Decision geometry is validated before admission or backend state: the packed layout must cover the whole prompt,
/// every question tail must end in exactly one readout row, and `all_rows` cannot be combined with the compact readout.
#[test]
fn malformed_decision_scores_are_refused_before_reservation() {
    let mut e = engine(3);
    let before = e.admission().available();
    let req = || ScoreRequest { prompt: vec![1; 7], cache: false, all_rows: false };
    let bad_layout =
        DecisionScore { attention: DecisionAttention::Packed { layout: vec![3, 2, 1] }, readout_positions: vec![4, 6] };
    let err = e.decision_score_submit(req(), bad_layout).unwrap_err();
    assert!(format!("{err}").contains("packed decision layout"), "{err}");
    let bad_positions =
        DecisionScore { attention: DecisionAttention::Packed { layout: vec![3, 2, 2] }, readout_positions: vec![3, 6] };
    let err = e.decision_score_submit(req(), bad_positions).unwrap_err();
    assert!(format!("{err}").contains("end row of every question tail"), "{err}");
    let valid = DecisionScore { attention: DecisionAttention::FullBidirectional, readout_positions: vec![6] };
    let mut all_rows = req();
    all_rows.all_rows = true;
    let err = e.decision_score_submit(all_rows, valid).unwrap_err();
    assert!(format!("{err}").contains("not all_rows"), "{err}");
    assert_eq!(e.admission().available(), before, "every malformed decision refusal reserves nothing");
}

/// A bidirectional decision read must not restore or commit causal prefix-cache state.
#[test]
fn a_decision_score_refuses_cache_true_before_reservation() {
    let mut e = engine(3);
    let before = e.admission().available();
    let decision = DecisionScore { attention: DecisionAttention::FullBidirectional, readout_positions: vec![6] };
    let err = e.decision_score_submit(ScoreRequest { prompt: vec![1; 7], cache: true, all_rows: false }, decision).unwrap_err();
    assert!(format!("{err:?}").contains("prefix cache"), "{err:?}");
    assert_eq!(e.admission().available(), before, "the cache refusal reserves nothing");
}

/// A backend that serves only the causal last-row score does not silently approximate a bidirectional decision read.
#[test]
fn decision_scoring_is_a_separate_backend_capability() {
    let mut e = engine(4);
    e.backend = e.backend.with_last_row_scores_only();
    let before = e.admission().available();
    let decision = DecisionScore { attention: DecisionAttention::FullBidirectional, readout_positions: vec![15] };
    let err = e.decision_score_submit(ScoreRequest { prompt: vec![1; 16], cache: false, all_rows: false }, decision).unwrap_err();
    assert!(format!("{err:?}").contains("decisions scoring"), "{err:?}");
    assert_eq!(e.admission().available(), before, "the refusal reserves nothing");
}

/// A chunked backend names its single-call cap through `decision_max_rows`. A longer decision read is refused
/// before any slot or KV is reserved, instead of being admitted and then cut.
#[test]
fn an_oversized_decision_read_is_refused_before_reservation() {
    let mut e = engine(64);
    let before = e.admission().available();
    let prompt = vec![1u32; 65];
    let decision = DecisionScore { attention: DecisionAttention::FullBidirectional, readout_positions: vec![64] };
    let err = e.decision_score_submit(ScoreRequest { prompt, cache: false, all_rows: false }, decision).unwrap_err();
    assert!(format!("{err}").contains("exceeds this backend's single-call prefill of 64 rows"), "{err}");
    assert_eq!(e.admission().available(), before, "an oversized decision read reserves nothing");
    assert!(!e.busy(), "the refusal queues nothing");
}

/// A decision read beside an active generation is served as one uncapped slice: both requests complete, and each
/// matches its solo run. The generation prompt is longer than the mock's prefill slice, so that prefill is chunked;
/// the decision prompt fits in one call, which is what `decision_max_rows` admits. The mock refuses a sliced decision
/// read, so a row-capped step would fail this test.
#[test]
fn a_decision_read_beside_an_active_generation_succeeds() {
    let chunk = 200;
    let prompt: Vec<u32> = (0..chunk as u32).map(|i| (i * 37 + 11) % 256).collect();
    let decision = DecisionScore { attention: DecisionAttention::FullBidirectional, readout_positions: vec![chunk - 1] };
    let score = || ScoreRequest { prompt: prompt.clone(), cache: false, all_rows: false };
    // Longer than `chunk`, and with `max_new` still inside the engine's context limit, so the generation is sliced.
    let generation = || Request { prompt: vec![2; chunk + 20], ..chat() };

    let solo_rows = {
        let mut e = engine(chunk);
        e.decision_score_submit(score(), decision.clone()).unwrap();
        while e.busy() {
            e.step().unwrap();
        }
        e.take_scores().remove(0).1.decision_rows
    };
    let solo_reply = {
        let mut e = engine(chunk);
        let id = e.submit_deferred(generation()).unwrap();
        while e.busy() {
            e.step().unwrap();
        }
        let mut outs = e.take_outputs();
        assert_eq!((outs.len(), outs[0].id), (1, id));
        outs.remove(0)
    };

    let mut e = engine(chunk);
    let gen = e.submit_deferred(generation()).unwrap();
    let mut decoding = false;
    let mut steps = 0;
    while !decoding {
        e.step().unwrap();
        steps += 1;
        assert!(steps < 8, "the sliced generation never started decoding");
        decoding = e.take_events().iter().any(|ev| ev.id == gen && !ev.tokens.is_empty());
    }
    assert!(steps >= 2, "the generation prefill was not sliced across calls");
    let readout = e.decision_score_submit(score(), decision).unwrap();
    while e.busy() {
        e.step().unwrap();
    }
    assert!(e.take_failed().is_empty(), "neither request failed");
    let scored = e.take_scores();
    assert_eq!(scored.len(), 1);
    assert_eq!(scored[0].0, readout);
    assert_eq!(scored[0].1.decision_rows, solo_rows, "the decision read beside a generation equals its solo rows");
    let reply = e.take_outputs();
    assert_eq!(reply.len(), 1);
    assert_eq!(reply[0].id, gen);
    assert_eq!(
        (&reply[0].tokens, reply[0].finish),
        (&solo_reply.tokens, solo_reply.finish),
        "the generation equals its solo reply"
    );
}

/// Cancelling a decision read releases the slot, including its bidirectional geometry, so a later generation or
/// score on that slot matches a solo run.
#[test]
fn a_cancelled_decision_read_does_not_leak_geometry_into_the_reused_slot() {
    let prompt: Vec<u32> = (0..7u32).map(|i| (i * 19 + 3) % 256).collect();
    let decision = DecisionScore { attention: DecisionAttention::FullBidirectional, readout_positions: vec![6] };

    let solo_reply = {
        let mut e = engine(prompt.len());
        e.submit_deferred(chat()).unwrap();
        while e.busy() {
            e.step().unwrap();
        }
        e.take_outputs().remove(0)
    };
    let solo_score = {
        let mut e = engine(prompt.len());
        e.score_submit(ScoreRequest { prompt: prompt.clone(), cache: false, all_rows: false }).unwrap();
        while e.busy() {
            e.step().unwrap();
        }
        e.take_scores().remove(0).1.logits_row
    };

    let mut e = engine(prompt.len());
    let id = e.decision_score_submit(ScoreRequest { prompt: prompt.clone(), cache: false, all_rows: false }, decision).unwrap();
    assert!(e.cancel(id), "the decision read is still prefilling");
    assert!(!e.busy());
    e.submit_deferred(chat()).unwrap();
    while e.busy() {
        e.step().unwrap();
    }
    let reply = e.take_outputs().remove(0);
    assert_eq!((&reply.tokens, reply.finish), (&solo_reply.tokens, solo_reply.finish));

    e.score_submit(ScoreRequest { prompt, cache: false, all_rows: false }).unwrap();
    while e.busy() {
        e.step().unwrap();
    }
    assert_eq!(e.take_scores().remove(0).1.logits_row, solo_score);
}

/// The engine refuses a decision readout whose row count or values do not match the request.
#[test]
fn invalid_decision_rows_fail_the_request() {
    let prompt = vec![1; 7];
    let decision = DecisionScore { attention: DecisionAttention::FullBidirectional, readout_positions: vec![6] };
    let req = || ScoreRequest { prompt: prompt.clone(), cache: false, all_rows: false };

    let mut short = engine(8);
    short.backend = short.backend.with_short_decision_rows();
    let id = short.decision_score_submit(req(), decision.clone()).unwrap();
    while short.busy() {
        short.step().unwrap();
    }
    assert!(short.take_scores().is_empty(), "a short readout is not answered");
    let failed = short.take_failed();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].0, id);
    assert!(failed[0].1.contains("invalid decision readout rows"), "{}", failed[0].1);

    let mut nan = engine(8);
    nan.backend = nan.backend.with_nan_decision_rows();
    let id = nan.decision_score_submit(req(), decision).unwrap();
    while nan.busy() {
        nan.step().unwrap();
    }
    assert!(nan.take_scores().is_empty(), "a non-finite readout is not answered");
    let failed = nan.take_failed();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].0, id);
    assert!(failed[0].1.contains("invalid decision readout rows"), "{}", failed[0].1);
}
