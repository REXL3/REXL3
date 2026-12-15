//! The DeepSeek-V4.1 image encoder's serving hygiene, checked without a device: the stream is drained on every path of
//! the tower pass, a non-finite feature is refused by name, and the bring-up dump hook is off the serving path. The
//! tower's numerics need a GPU (`crates/cuda/tests/dsv4_vision.rs`); none of these checks does.

use gb_model::error::ModelError;
use gb_model::families::deepseek_v41::vision::OUT_HIDDEN;
use gb_model::families::deepseek_v41::vision_serve::{ensure_finite, run_then_drain};
use std::cell::{Cell, RefCell};

/// The serving path's source, read at compile time: the checks on it are about what the encoder does, not about a run.
const SERVE_SRC: &str = include_str!("../src/families/deepseek_v41/vision_serve.rs");

#[test]
fn finite_feature_rows_pass_the_guard() {
    assert!(ensure_finite(&[]).is_ok());
    assert!(ensure_finite(&[0.0, -1.5, f32::MAX, f32::MIN_POSITIVE, -0.0]).is_ok());
}

#[test]
fn a_nan_or_an_infinity_is_refused_with_its_row_and_column() {
    for (bad, row, col) in [(f32::NAN, 1, 7), (f32::INFINITY, 2, OUT_HIDDEN - 1), (f32::NEG_INFINITY, 0, 0)] {
        let mut rows = vec![0.5f32; 3 * OUT_HIDDEN];
        rows[row * OUT_HIDDEN + col] = bad;
        match ensure_finite(&rows) {
            Err(ModelError::Request(m)) => assert!(m.contains(&format!("row {row}, column {col}")), "{m}"),
            other => panic!("a non-finite feature must be refused as a request error, got {other:?}"),
        }
    }
}

#[test]
fn the_stream_is_drained_after_a_failed_pass_and_the_pass_error_is_the_one_reported() {
    let drained = Cell::new(false);
    let r: Result<(), ModelError> = run_then_drain(
        || Err(ModelError::Request("the pass".into())),
        || {
            drained.set(true);
            Ok(())
        },
    );
    assert!(drained.get(), "a failed pass must still drain the stream");
    match r {
        Err(ModelError::Request(m)) => assert_eq!(m, "the pass"),
        other => panic!("the pass's error must be the one reported, got {other:?}"),
    }
}

#[test]
fn the_pass_runs_before_the_drain_and_a_successful_pass_returns_its_value() {
    let order = RefCell::new(Vec::new());
    let v = run_then_drain(
        || {
            order.borrow_mut().push("pass");
            Ok(7u32)
        },
        || {
            order.borrow_mut().push("drain");
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(v, 7);
    assert_eq!(*order.borrow(), ["pass", "drain"]);
}

#[test]
fn a_drain_error_surfaces_after_a_good_pass_and_never_hides_the_pass_error() {
    match run_then_drain(|| Ok(()), || Err(ModelError::Request("the drain".into()))) {
        Err(ModelError::Request(m)) => assert_eq!(m, "the drain"),
        other => panic!("a drain error after a good pass must surface, got {other:?}"),
    }
    match run_then_drain::<()>(|| Err(ModelError::Request("the pass".into())), || Err(ModelError::Request("the drain".into()))) {
        Err(ModelError::Request(m)) => assert_eq!(m, "the pass"),
        other => panic!("the pass's error must win over the drain's, got {other:?}"),
    }
}

#[test]
fn the_bring_up_dump_hook_is_off_the_serving_path() {
    // REXL3_DSV41_DUMP_FEATS wrote every image's patches and features to disk from inside encode()
    assert!(!SERVE_SRC.contains("REXL3_DSV41_DUMP_FEATS"), "the dump hook is back in vision_serve.rs");
    assert!(!SERVE_SRC.contains("dump-{n}"), "the dump files are back in vision_serve.rs");
}

#[test]
fn the_encode_pass_is_drained_through_the_helper_and_its_features_are_checked() {
    assert!(SERVE_SRC.contains("run_then_drain(|| tower.encode("), "the tower pass must go through run_then_drain");
    assert!(SERVE_SRC.contains("ensure_finite(&rows)?;"), "the features must pass the finiteness guard");
    assert!(!SERVE_SRC.contains("self.st.sync()?;"), "a bare sync, which skips the drain on error, must not come back");
}
