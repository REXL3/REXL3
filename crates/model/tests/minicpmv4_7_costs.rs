//! The MiniCPM-V-4.7 speculative cost tables per device. The default tables (GB10, and any device that is not sm_87) are the
//! GB10 tables. The Jetson AGX Orin (sm_87) tables replace only the one-stream verify column and the one-stream draft entry;
//! every other entry keeps its GB10 value. Pure host logic: the tables are built without a device.

use gb_model::families::minicpmv4_7::engine::{
    draft_round_ms_for, round_cost, round_cost_for, step_grid_for, DRAFT_ROUND_MS, SM87_DRAFT_ONE_STREAM_MS, SM87_ONE_STREAM_MS,
    STEP_GRID,
};
use gb_sched::{RoundShape, StepCost};

const GB10: Option<(i32, i32)> = Some((12, 1));
const SM87: Option<(i32, i32)> = Some((8, 7));

#[test]
fn the_default_tables_are_the_gb10_tables_for_unknown_and_non_sm87_devices() {
    assert_eq!(step_grid_for(None), STEP_GRID.to_vec());
    assert_eq!(step_grid_for(GB10), STEP_GRID.to_vec());
    assert_eq!(step_grid_for(Some((8, 6))), STEP_GRID.to_vec());
    assert_eq!(step_grid_for(Some((9, 0))), STEP_GRID.to_vec());
    assert_eq!(draft_round_ms_for(None), DRAFT_ROUND_MS.to_vec());
    assert_eq!(draft_round_ms_for(GB10), DRAFT_ROUND_MS.to_vec());
    assert_eq!(DRAFT_ROUND_MS[0], (1, 3.84));
}

#[test]
fn the_gb10_round_cost_is_unchanged() {
    let c = round_cost();
    let d = c.draft.as_ref().unwrap();
    assert!((d.ms(1, 15) - 3.84).abs() < 0.01, "{}", d.ms(1, 15));
    let one = RoundShape { streams: 1, rows: 16, drafting: 1, head_rows: 15, kv_tokens: 0 };
    assert!((c.ms(&one, false) - (33.51 + 3.84)).abs() < 0.02, "{}", c.ms(&one, false));
}

#[test]
fn the_sm87_grid_replaces_only_the_one_stream_column() {
    let sm87 = step_grid_for(SM87);
    assert_eq!(sm87.len(), STEP_GRID.len());
    for (got, reference) in sm87.iter().zip(STEP_GRID.iter()) {
        assert_eq!((got.0, got.1), (reference.0, reference.1));
        if got.0 == 1 {
            match SM87_ONE_STREAM_MS.iter().find(|(rows, _)| *rows == got.1) {
                Some(&(_, ms)) => assert_eq!(got.2, ms, "one stream, {} rows", got.1),
                None => assert_eq!(got.2, reference.2, "one stream, {} rows (not measured on sm_87)", got.1),
            }
        } else {
            assert_eq!(got.2, reference.2, "{} streams, {} rows", got.0, got.1);
        }
    }
}

#[test]
fn the_sm87_one_stream_column_is_the_measured_one() {
    assert_eq!(SM87_ONE_STREAM_MS.first(), Some(&(1, 23.65)));
    assert_eq!(SM87_ONE_STREAM_MS.last(), Some(&(16, 61.90)));
    let step = StepCost::from_grid(step_grid_for(SM87));
    assert!((step.ms(1, 1) - 23.65).abs() < 1e-9, "{}", step.ms(1, 1));
    assert!((step.ms(16, 1) - 61.90).abs() < 1e-9, "{}", step.ms(16, 1));
}

#[test]
fn the_sm87_grid_is_a_valid_monotone_model() {
    assert!(StepCost::try_from_grid(step_grid_for(SM87)).is_ok());
}

#[test]
fn the_sm87_draft_replaces_only_the_one_stream_entry() {
    let table = draft_round_ms_for(SM87);
    assert_eq!(table.len(), DRAFT_ROUND_MS.len());
    for (got, reference) in table.iter().zip(DRAFT_ROUND_MS.iter()) {
        assert_eq!(got.0, reference.0);
        if got.0 == 1 {
            assert_eq!(got.1, SM87_DRAFT_ONE_STREAM_MS);
        } else {
            // not measured on sm_87: raised to at least the one-stream measurement, otherwise unchanged
            assert_eq!(got.1, reference.1.max(SM87_DRAFT_ONE_STREAM_MS), "{} streams", got.0);
        }
    }
}

#[test]
fn the_sm87_round_prices_one_stream_draft_at_the_measured_round() {
    let c = round_cost_for(SM87);
    let d = c.draft.as_ref().unwrap();
    // the draft cost adds a 0.001 ms per-stream term on top of the table entry
    assert!((d.ms(1, 15) - SM87_DRAFT_ONE_STREAM_MS).abs() < 0.01, "{}", d.ms(1, 15));
    // the table is non-decreasing in streams: more streams never cost less
    assert!(d.ms(4, 60) >= d.ms(2, 30) && d.ms(2, 30) >= d.ms(1, 15) - 0.01);
    assert_eq!(d.ms(0, 0), 0.0);
}
