use gb_engine::mock::{mock_logits, Fault, MockBackend};
use gb_engine::score::ScoreRequest;
use gb_engine::{Engine, EngineConfig, NoDrafts, PrefillPolicy, Request};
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
#[test]
fn score_is_full_row_prompt_only_and_no_generation() {
    let mut e = engine(3);
    let before = e.spec_stats().clone();
    let p = vec![1; 256];
    let id = e.score_submit(ScoreRequest { prompt: p.clone(), cache: false, all_rows: false }).unwrap();
    while e.busy() {
        e.step().unwrap();
    }
    let rows = e.take_scores();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].0, id);
    assert_eq!(rows[0].1.logits_row, mock_logits(&p, 256));
    assert_eq!(&before, e.spec_stats(), "score must not alter any speculation counters");
    assert!(e.take_events().is_empty());
    assert!(e.take_outputs().is_empty());
}
/// `all_rows`: one logits row per prompt token, row `i` the logits after tokens `0..=i` (the prediction of token `i + 1`), the
/// last one the request's own row; the same rows whether the prompt is fed whole or in slices; and a request without
/// `all_rows` gets none.
#[test]
fn all_rows_returns_the_row_after_each_prompt_token() {
    let p: Vec<u32> = (0..23u32).map(|i| (i * 37 + 11) % 256).collect();
    let run = |chunk: usize, all_rows: bool| {
        let mut e = engine(chunk);
        e.score_submit(ScoreRequest { prompt: p.clone(), cache: false, all_rows }).unwrap();
        while e.busy() {
            e.step().unwrap();
        }
        e.take_scores().remove(0).1
    };
    let whole = run(64, true);
    assert_eq!(whole.logits_rows.len(), p.len(), "one row per prompt token");
    for (i, row) in whole.logits_rows.iter().enumerate() {
        assert_eq!(row, &mock_logits(&p[..=i], 256), "row {i} follows tokens 0..={i}");
    }
    assert_eq!(whole.logits_rows.last(), Some(&whole.logits_row));
    assert_eq!(run(5, true).logits_rows, whole.logits_rows, "slicing the prefill does not change the rows");
    assert!(run(64, false).logits_rows.is_empty());
}
#[test]
fn chunking_bits_and_cancel_reclaim() {
    let p = vec![3; 31];
    let mut whole = engine(64);
    let mut cut = engine(2);
    whole.score_submit(ScoreRequest { prompt: p.clone(), cache: false, all_rows: false }).unwrap();
    let id = cut.score_submit(ScoreRequest { prompt: p.clone(), cache: false, all_rows: false }).unwrap();
    cut.step().unwrap();
    assert!(cut.cancel(id));
    assert!(!cut.busy());
    assert!(cut.take_events().is_empty());
    assert!(cut.take_outputs().is_empty());
    cut.score_submit(ScoreRequest { prompt: p, cache: false, all_rows: false }).unwrap();
    while whole.busy() {
        whole.step().unwrap();
    }
    while cut.busy() {
        cut.step().unwrap();
    }
    assert_eq!(whole.take_scores()[0].1.logits_row, cut.take_scores()[0].1.logits_row);
}
#[test]
fn unsupported_fails_before_reservation_or_backend_calls() {
    use gb_engine::Backend;
    let mut e = engine(3);
    e.backend = e.backend.with_glm_shape();
    let before = e.admission().available();
    assert!(!e.score_supported());
    assert!(e
        .score_submit(ScoreRequest { prompt: vec![1; 200], cache: true, all_rows: false })
        .unwrap_err()
        .to_string()
        .contains("does not support decisions scoring"));
    assert_eq!(e.admission().available(), before);
    assert!(!e.busy());
    assert!(e.backend.score_slice(0, &[1, 2], 0, &[]).is_err());
}
#[test]
fn score_validation_and_admission_are_prompt_only() {
    let mut e = engine(2);
    let before = e.admission().available();
    for p in [vec![], vec![256], vec![1; 257]] {
        assert!(e.score_submit(ScoreRequest { prompt: p, cache: true, all_rows: false }).is_err());
        assert_eq!(e.admission().available(), before);
    }
    let r = Request {
        prompt: vec![1; 256],
        sampling: Sampling::default(),
        max_new: 1,
        stop: vec![],
        draft: false,
        images: vec![],
        cache: false,
    };
    assert!(e.validate(&r).is_err());
    let id = e.score_submit(ScoreRequest { prompt: vec![1; 256], cache: false, all_rows: false }).unwrap();
    assert_eq!(before - e.admission().available(), 256);
    assert!(e.cancel(id));
    assert_eq!(e.admission().available(), before);
}
#[test]
fn cached_row_bits_tail_identity_and_cancel_storm_books() {
    use gb_engine::mock::PrefixFault;
    use gb_engine::{CacheBudget, CutPolicy, PrefixConfig};
    let mut e = engine(17);
    e.backend = e.backend.with_path_dependent_state().with_prefix_cache(
        CacheBudget { snapshot_slots: 4, page_blocks: 32, snapshot_bytes: 128, page_bytes: 16 },
        PrefixFault::None,
    );
    let mut e = e.with_prefix_cache(PrefixConfig {
        policy: CutPolicy { min_cut: 64, tail: 8, ghost_min_gain: 256, min_gap: 0 },
        ghost_blocks: 4096,
        ..Default::default()
    });
    let p: Vec<u32> = (0..240).map(|i| 1 + ((i * 17) % 254) as u32).collect();
    let run = |e: &mut Engine<MockBackend>, p: Vec<u32>, cache: bool| {
        e.score_submit(ScoreRequest { prompt: p, cache, all_rows: false }).unwrap();
        while e.busy() {
            e.step().unwrap();
        }
        e.take_scores().remove(0).1
    };
    let cold = run(&mut e, p.clone(), false);
    let _ = run(&mut e, p.clone(), true);
    let hit = run(&mut e, p.clone(), true);
    assert_eq!(cold.logits_row, hit.logits_row);
    assert!(hit.cached_tokens > 0);
    let mut changed = p.clone();
    changed[239] = 77;
    let changed_cold = run(&mut e, changed.clone(), false);
    assert_eq!(run(&mut e, changed.clone(), true).logits_row, changed_cold.logits_row);
    e.backend = e.backend.with_prefill_slice(1);
    let available = e.admission().available();
    for i in 0..64 {
        let id = e.score_submit(ScoreRequest { prompt: p.clone(), cache: true, all_rows: false }).unwrap();
        if i % 2 == 0 {
            e.step().unwrap();
        }
        assert!(e.cancel(id));
        assert_eq!(e.admission().available(), available);
        assert!(!e.busy());
    }
    assert!(e.take_events().is_empty());
    assert!(e.take_outputs().is_empty());
    assert!(e.take_scores().is_empty());
    assert_eq!(run(&mut e, p.clone(), true).logits_row, cold.logits_row);
}
#[test]
fn score_and_generate_share_slice_turns() {
    let mut e = engine(2).with_prefill_policy(PrefillPolicy::Serial);
    e.score_submit(ScoreRequest { prompt: vec![1; 80], cache: false, all_rows: false }).unwrap();
    let chat = e
        .submit_deferred(Request {
            prompt: vec![2; 2],
            sampling: Sampling::default(),
            max_new: 8,
            stop: vec![],
            draft: false,
            images: vec![],
            cache: false,
        })
        .unwrap();
    e.step().unwrap();
    e.step().unwrap();
    assert!(e.take_events().iter().any(|ev| ev.id == chat && !ev.tokens.is_empty()));
    e.step().unwrap();
    assert!(e.take_events().iter().any(|ev| ev.id == chat && !ev.tokens.is_empty()));
}

fn burst_engine() -> Engine<MockBackend> {
    Engine::new(
        MockBackend::new(256, 6, Fault::None).with_prefill_slice(128),
        Admission::new(
            4096,
            0,
            ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1, state_bytes_per_slot: 0, activation_reserve: 0 },
            6,
        )
        .unwrap()
        .with_max_context(256),
        EngineConfig { max_rows: 64, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (64, 2.0)]), drafting: true },
        Box::new(|| Box::new(NoDrafts)),
    )
    .with_prefill_policy(PrefillPolicy::Burst { div: 2, cap: 16 })
}
#[test]
fn scored_burst_yields_after_one_head_while_chat_decodes() {
    let mut e = burst_engine();
    let chat = e
        .submit_deferred(Request {
            prompt: vec![2; 2],
            sampling: Sampling::default(),
            max_new: 8,
            stop: vec![],
            draft: false,
            images: vec![],
            cache: false,
        })
        .unwrap();
    e.step().unwrap();
    e.take_events();
    for token in [1, 3, 4] {
        e.score_submit(ScoreRequest { prompt: vec![token; 80], cache: false, all_rows: false }).unwrap();
    }
    e.step().unwrap();
    assert!(e.take_events().iter().any(|event| event.id == chat && !event.tokens.is_empty()));
    let rows = e.take_scores();
    assert_eq!(rows.len(), 1, "multiple full-vocabulary heads must not delay the next decode turn");
    let mut all = rows;
    while e.busy() {
        e.step().unwrap();
        all.extend(e.take_scores());
    }
    assert_eq!(all.len(), 3);
    for (_, scored) in all {
        assert!(scored.logits_row.iter().all(|value| value.is_finite()));
    }
    assert_eq!(e.take_outputs().len(), 1);
}
#[test]
fn score_only_burst_retains_original_batch_budget() {
    let mut e = burst_engine();
    for token in [1, 3, 4] {
        e.score_submit(ScoreRequest { prompt: vec![token; 80], cache: false, all_rows: false }).unwrap();
    }
    e.step().unwrap();
    assert_eq!(e.take_scores().len(), 2, "do not serialize score-only batches without a generation contender");
}

#[test]
fn queued_short_generation_is_not_held_behind_scored_burst() {
    let mut e = burst_engine();
    for token in [1, 3, 4] {
        e.score_submit(ScoreRequest { prompt: vec![token; 80], cache: false, all_rows: false }).unwrap();
    }
    let chat = e
        .submit_deferred(Request {
            prompt: vec![2; 2],
            sampling: Sampling::default(),
            max_new: 8,
            stop: vec![],
            draft: false,
            images: vec![],
            cache: false,
        })
        .unwrap();
    e.step().unwrap();
    assert!(e.take_events().iter().any(|event| event.id == chat && !event.tokens.is_empty()));
    assert!(e.take_scores().is_empty(), "short generation gets its first turn before the full heads");
}
#[test]
fn generation_only_burst_retains_original_batch_budget() {
    let mut e = burst_engine();
    for token in [1, 3, 4] {
        e.submit_deferred(Request {
            prompt: vec![token; 80],
            sampling: Sampling::default(),
            max_new: 1,
            stop: vec![],
            draft: false,
            images: vec![],
            cache: false,
        })
        .unwrap();
    }
    e.step().unwrap();
    assert_eq!(e.take_outputs().len(), 2, "ordinary generation keeps its original burst budget");
}

#[test]
fn scored_prefill_rows_are_bounded_when_generation_competes_and_limit_resets() {
    let mut e = burst_engine();
    e.backend = e.backend.with_prefill_slice(4096);
    let chat = e
        .submit_deferred(Request {
            prompt: vec![2; 2],
            sampling: Sampling::default(),
            max_new: 8,
            stop: vec![],
            draft: false,
            images: vec![],
            cache: false,
        })
        .unwrap();
    e.step().unwrap();
    e.take_events();
    let p = vec![1; 240];
    e.score_submit(ScoreRequest { prompt: p.clone(), cache: false, all_rows: false }).unwrap();
    e.step().unwrap();
    assert!(e.take_scores().is_empty(), "a competing score must not run its entire240-row prefill in one decode turn");
    assert!(e.take_events().iter().any(|event| event.id == chat && !event.tokens.is_empty()));
    assert!(e.cancel(chat));
    e.run().unwrap();
    assert_eq!(e.take_scores()[0].1.logits_row, mock_logits(&p, 256));
    e.score_submit(ScoreRequest { prompt: p.clone(), cache: false, all_rows: false }).unwrap();
    e.step().unwrap();
    assert_eq!(e.take_scores().len(), 1, "the temporary row limit must reset for score-only work");
}
/// A `prompt_logprobs` readout (`all_rows`) is refused by name, before any state is reserved, by a backend that reads out only
/// the prompt's last row; it used to score the whole prompt and answer with no rows (a 500 from the server). The same backend
/// still scores a last-row request, and a backend with the readout still serves both.
#[test]
fn an_all_rows_score_is_refused_by_a_backend_that_reads_out_only_the_last_row() {
    let mut e = engine(4);
    e.backend = e.backend.with_last_row_scores_only();
    let before = e.admission().available();
    let err = e.score_submit(ScoreRequest { prompt: vec![1; 16], cache: false, all_rows: true }).unwrap_err();
    assert!(format!("{err:?}").contains("prompt_logprobs"), "{err:?}");
    assert!(matches!(err, gb_engine::SubmitError::Invalid(_)), "a client error (400), not a backend failure: {err:?}");
    assert_eq!(e.admission().available(), before, "the refusal reserves nothing");
    let id = e.score_submit(ScoreRequest { prompt: vec![1; 16], cache: false, all_rows: false }).unwrap();
    while e.busy() {
        e.step().unwrap();
    }
    assert!(e.take_scores().iter().any(|(i, _)| *i == id), "a last-row score still runs");
    let mut full = engine(4);
    let id = full.score_submit(ScoreRequest { prompt: vec![1; 16], cache: false, all_rows: true }).unwrap();
    while full.busy() {
        full.step().unwrap();
    }
    let scores = full.take_scores();
    let (_, s) = scores.iter().find(|(i, _)| *i == id).unwrap();
    assert_eq!(s.logits_rows.len(), 16, "one row per prompt token");
}
/// A two-node-style readout (`Backend::take_score_rows` from one backend-wide vector that `release` drops) keeps its rows:
/// `Engine::complete_prefill` takes the slot's records, then releases the slot, then takes the rows, and only the take
/// before the release keeps them. Take the rows first, or stop the take from removing the entry, and this loses them.
#[test]
fn a_two_node_readout_keeps_its_rows_through_the_completion_release() {
    let p: Vec<u32> = (0..23u32).map(|i| (i * 29 + 7) % 256).collect();
    let run = |chunk: usize| {
        let mut e = engine(chunk);
        e.backend = e.backend.with_tp_score_rows();
        e.score_submit(ScoreRequest { prompt: p.clone(), cache: false, all_rows: true }).unwrap();
        while e.busy() {
            e.step().unwrap();
        }
        e.take_scores().remove(0).1
    };
    let whole = run(64);
    assert!(whole.records.is_none(), "a two-node readout answers with full rows, not compact records");
    assert_eq!(whole.logits_rows.len(), p.len(), "one row per prompt token, kept across the release");
    for (i, row) in whole.logits_rows.iter().enumerate() {
        assert_eq!(row, &mock_logits(&p[..=i], 256), "row {i} follows tokens 0..={i}");
    }
    assert_eq!(whole.logits_rows.last(), Some(&whole.logits_row));
    assert_eq!(run(5).logits_rows, whole.logits_rows, "slicing the prefill does not change the rows");
}

/// The compact form of the readout: a backend that reduces each row itself answers with `RowRecords` instead of full rows.
/// They are the host reduction of the same rows, do not depend on how the prefill was sliced, and belong to the slot: a
/// last-row score submitted while the readout is in flight neither loses nor receives them.
#[test]
fn a_compact_readout_carries_one_record_per_row_and_stays_with_its_slot() {
    use gb_engine::score::RowRecords;
    let p: Vec<u32> = (0..23).map(|i| (i * 37 + 5) % 256).collect();
    let run = |chunk: usize, with_other: bool| {
        let mut e = engine(chunk);
        e.backend = e.backend.with_compact_score_rows();
        let id = e.score_submit(ScoreRequest { prompt: p.clone(), cache: false, all_rows: true }).unwrap();
        let other =
            with_other.then(|| e.score_submit(ScoreRequest { prompt: vec![9; 40], cache: false, all_rows: false }).unwrap());
        while e.busy() {
            e.step().unwrap();
        }
        let mut scores = e.take_scores();
        if let Some(o) = other {
            let (_, s) = scores.iter().find(|(i, _)| *i == o).unwrap();
            assert!(s.records.is_none() && s.logits_rows.is_empty(), "a last-row score has no readout");
        }
        scores.remove(scores.iter().position(|(i, _)| *i == id).unwrap()).1
    };
    let whole = run(64, false);
    assert!(whole.logits_rows.is_empty(), "the compact form replaces the full rows");
    let rec = whole.records.clone().expect("records");
    let rows: Vec<Vec<f32>> = (1..=p.len()).map(|n| mock_logits(&p[..n], 256)).collect();
    assert_eq!(rec, RowRecords::from_rows(&rows, &p));
    assert_eq!((rec.rows(), rec.k, rec.top_ids.len()), (p.len(), 20, p.len() * 20));
    for i in 0..p.len() - 1 {
        assert_eq!(rec.chosen[i], rows[i][p[i + 1] as usize], "row {i} carries the logit of token {}", i + 1);
        let top = &rec.top_logits[i * 20..(i + 1) * 20];
        assert!(top.windows(2).all(|w| w[0] >= w[1]) && top[0] == rows[i].iter().copied().fold(f32::MIN, f32::max));
    }
    assert_eq!(rec.chosen[p.len() - 1], f32::NEG_INFINITY, "the last row has no next token");
    assert_eq!(run(5, false), whole, "slicing the prefill does not change the records");
    assert_eq!(run(5, true), whole, "nor does a last-row score beside it");
}
/// The readout and last-row scoring are separate capabilities: a backend with the readout only serves `all_rows` and
/// refuses a last-row score by name before reserving anything.
#[test]
fn a_readout_only_backend_serves_the_readout_and_refuses_a_last_row_score() {
    let mut e = engine(8);
    e.backend = e.backend.with_compact_score_rows().with_readout_only();
    assert!(!e.score_supported() && e.score_rows_supported());
    let before = e.admission().available();
    let err = e.score_submit(ScoreRequest { prompt: vec![1; 16], cache: false, all_rows: false }).unwrap_err();
    assert!(format!("{err:?}").contains("decisions scoring"), "{err:?}");
    assert_eq!(e.admission().available(), before, "the refusal reserves nothing");
    let id = e.score_submit(ScoreRequest { prompt: vec![1; 16], cache: false, all_rows: true }).unwrap();
    while e.busy() {
        e.step().unwrap();
    }
    let scores = e.take_scores();
    assert_eq!(scores.iter().find(|(i, _)| *i == id).unwrap().1.records.as_ref().map(|r| r.rows()), Some(16));
}

/// A generation in another slot runs beside an all-rows readout that is sliced over several steps. The readout's rows and the
/// generation's reply equal their solo runs, and the generation emits tokens while the readout is still in flight, so the two
/// really interleave (a readout that ran entirely before or after the generation proves neither).
#[test]
fn a_generation_beside_an_all_rows_readout_equals_its_solo_run() {
    let prompt: Vec<u32> = (0..200u32).map(|i| (i * 37 + 11) % 256).collect();
    let score = || ScoreRequest { prompt: prompt.clone(), cache: false, all_rows: true };
    let chat = || Request {
        prompt: vec![2, 3, 5, 7],
        sampling: Sampling::default(),
        max_new: 8,
        stop: vec![],
        draft: false,
        images: vec![],
        cache: false,
    };

    let solo_rows = {
        let mut e = engine(64);
        e.score_submit(score()).unwrap();
        while e.busy() {
            e.step().unwrap();
        }
        e.take_scores().remove(0).1
    };
    let solo_reply = {
        let mut e = engine(64);
        let id = e.submit_deferred(chat()).unwrap();
        while e.busy() {
            e.step().unwrap();
        }
        let mut outs = e.take_outputs();
        assert_eq!((outs.len(), outs[0].id), (1, id));
        outs.remove(0)
    };

    let mut e = engine(64);
    let readout = e.score_submit(score()).unwrap();
    let id = e.submit_deferred(chat()).unwrap();
    let (mut beside, mut reply, mut rows) = (false, Vec::new(), None);
    while e.busy() {
        e.step().unwrap();
        let events = e.take_events();
        let scored = e.take_scores();
        if scored.is_empty() && events.iter().any(|ev| ev.id == id && !ev.tokens.is_empty()) {
            beside = true;
        }
        for (rid, r) in scored {
            assert_eq!(rid, readout);
            rows = Some(r);
        }
        reply.extend(e.take_outputs());
    }
    assert!(beside, "the generation must emit while the readout is still in flight");
    let rows = rows.expect("the readout completed");
    assert_eq!(rows.logits_rows, solo_rows.logits_rows, "the readout beside a generation equals its solo rows");
    assert_eq!(rows.logits_row, solo_rows.logits_row);
    assert_eq!(reply.len(), 1, "one generation reply");
    assert_eq!(reply[0].id, id);
    assert_eq!(
        (&reply[0].tokens, reply[0].finish),
        (&solo_reply.tokens, solo_reply.finish),
        "the generation equals its solo reply"
    );
}

/// One row at a time gives the records a full sort of every row gives: the top entries by logit, ties by the lower token id, also with
/// `-inf` entries, a row shorter than the record, and a next token that is missing or outside the row.
#[test]
fn a_row_pushed_alone_is_ranked_like_a_full_sort() {
    use gb_engine::score::{RowRecords, RECORD_TOP};
    let mut x = 9u64;
    let mut next = || {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (x >> 40) as u32
    };
    for len in [1usize, 5, RECORD_TOP, RECORD_TOP + 1, 300] {
        // few distinct values, so most of them tie
        let mut row: Vec<f32> = (0..len).map(|_| (next() % 7) as f32 * 0.5 - 1.0).collect();
        if len > 3 {
            row[2] = f32::NEG_INFINITY;
        }
        let k = len.min(RECORD_TOP);
        let mut want: Vec<u32> = (0..len as u32).collect();
        want.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
        want.truncate(k);
        for token in [Some(0u32), Some(len as u32 - 1), Some(len as u32), None] {
            let mut rec = RowRecords::new(k);
            rec.push_row(&row, token);
            assert_eq!(rec.top_ids, want, "len {len}");
            assert_eq!(rec.top_logits, want.iter().map(|&t| row[t as usize]).collect::<Vec<_>>(), "len {len}");
            let own = token.and_then(|t| row.get(t as usize)).copied().unwrap_or(f32::NEG_INFINITY);
            assert_eq!(rec.chosen, [own], "len {len} token {token:?}");
            let sum: f64 = row.iter().map(|&v| (v as f64).exp()).sum();
            assert!((rec.lse[0] as f64 - sum.ln()).abs() < 1e-6, "len {len}: {} against {}", rec.lse[0], sum.ln());
        }
    }
    let mut nan = RowRecords::new(2);
    nan.push_row(&[0.0, f32::NAN, 1.0], Some(0));
    assert!(!nan.lse[0].is_finite(), "a row with a NaN has no finite normaliser, so the server refuses it");
}
