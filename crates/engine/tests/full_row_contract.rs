//! `Backend::full_row` on the mock: a row read back is the row the candidates were cut from, and the window closes at the next call into the
//! backend of any kind, drafting included (MTP and NextN heads write into the trunk's logits buffer).

use gb_engine::mock::{Fault, MockBackend};
use gb_engine::{Backend, FullRow, FullRows, RowAt, RowRequest};

/// A mock with full rows whose slots 0 and 1 are watched, as the engine watches a penalised request's slot at admission.
fn backend() -> MockBackend {
    let mut b = MockBackend::new(64, 4, Fault::None).with_full_rows();
    b.watch_full_rows(0, true);
    b.watch_full_rows(1, true);
    b
}

fn row(r: FullRow) -> Vec<f32> {
    match r {
        FullRow::Row(v) => v,
        FullRow::Unsupported(why) => panic!("no row: {why}"),
    }
}

fn candidates_agree(full: &[f32], ids: &[u32], values: &[f32]) {
    assert!(!ids.is_empty());
    for (&id, &v) in ids.iter().zip(values) {
        assert_eq!(full[id as usize].to_bits(), v.to_bits(), "candidate {id} is not the row's value");
    }
    // nothing outside the candidates beats the last one
    let last = *values.last().unwrap();
    for (i, &v) in full.iter().enumerate() {
        if !ids.contains(&(i as u32)) {
            assert!(v <= last, "token {i} ({v}) is above the cut ({last})");
        }
    }
}

#[test]
fn a_prefill_row_and_a_step_row_are_the_rows_their_candidates_came_from() {
    let mut b = backend();
    assert_eq!(b.full_rows(), FullRows::Readable);
    let r = b.prefill(0, 0, &[3, 5, 7], 8);
    let full = row(b.full_row(RowAt::Prefill { slot: 0 }));
    assert_eq!(full.len(), b.vocab_size());
    candidates_agree(&full, &r.ids, &r.values);
    let out = b.step(&[RowRequest { slot: 0, tokens: vec![r.ids[0], 9, 11], first_position: 3 }], 8);
    for (j, o) in out[0].iter().enumerate() {
        let full = row(b.full_row(RowAt::Step { req: 0, row: j }));
        candidates_agree(&full, &o.ids, &o.values);
    }
}

#[test]
fn the_window_closes_at_the_next_call_drafting_included() {
    let mut b = backend();
    let r = b.prefill(0, 0, &[3, 5, 7], 8);
    let _ = b.step(&[RowRequest { slot: 0, tokens: vec![r.ids[0]], first_position: 3 }], 8);
    assert!(matches!(b.full_row(RowAt::Step { req: 0, row: 0 }), FullRow::Row(_)));
    let s = gb_sampling::Sampling::default();
    let _ = b.draft_batch(&[gb_engine::ProposeRequest { slot: 0, tokens: &[3, 5, 7, r.ids[0]], sampling: &s, max: 2 }]);
    assert!(matches!(b.full_row(RowAt::Step { req: 0, row: 0 }), FullRow::Unsupported(_)), "a step row outlived draft_batch");
    let _ = b.prefill(1, 0, &[1, 2], 8);
    b.commit(0, 1);
    assert!(matches!(b.full_row(RowAt::Prefill { slot: 1 }), FullRow::Unsupported(_)), "a prompt row outlived commit");
}

#[test]
fn a_mock_without_full_rows_says_so_by_name() {
    let mut b = MockBackend::new(64, 4, Fault::None);
    let _ = b.prefill(0, 0, &[3, 5, 7], 8);
    assert!(matches!(b.full_rows(), FullRows::Unsupported(w) if w.contains("full_rows")));
    assert!(matches!(b.full_row(RowAt::Prefill { slot: 0 }), FullRow::Unsupported(_)));
}

#[test]
fn a_slot_not_watched_reads_no_row() {
    let mut b = backend();
    let r = b.prefill(2, 0, &[3, 5, 7], 8);
    assert!(matches!(b.full_row(RowAt::Prefill { slot: 2 }), FullRow::Unsupported(w) if w.contains("watch")));
    let _ = b.step(&[RowRequest { slot: 2, tokens: vec![r.ids[0]], first_position: 3 }], 8);
    assert!(matches!(b.full_row(RowAt::Step { req: 0, row: 0 }), FullRow::Unsupported(w) if w.contains("watch")));
    // unwatched again, slot 0 reads nothing either
    let r = b.prefill(0, 0, &[3, 5, 7], 8);
    b.watch_full_rows(0, false);
    assert!(matches!(b.full_row(RowAt::Prefill { slot: 0 }), FullRow::Unsupported(_)));
    let _ = r;
}
