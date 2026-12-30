//! `rexl3-quant encode`: the options for experts with few calibration rows and for the encoder's two tuned values, through the
//! program itself. CPU only: every case ends before a device is opened.

use std::process::{Command, Output};

/// `encode` with everything it needs, naming a model folder that does not exist, and `more`.
fn encode(more: &[&str]) -> Output {
    let base =
        ["encode", "--model", "/nonexistent-model", "--inventory", "i", "--allocation", "a", "--capture", "c", "--out", "o"];
    Command::new(env!("CARGO_BIN_EXE_rexl3-quant")).args(base).args(more).output().expect("run rexl3-quant")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn a_wrong_value_is_a_usage_error_that_names_the_option() {
    for (more, says) in [
        (&["--cold", "warm"][..], "--cold is refuse, pooled or shrink"),
        (&["--cold"], "--cold is refuse, pooled or shrink"),
        (&["--sigma-reg", "-0.1"], "--sigma-reg needs a finite, non-negative number"),
        (&["--sigma-reg", "nan"], "--sigma-reg needs a finite, non-negative number"),
        (&["--sigma-reg", "inf"], "--sigma-reg needs a finite, non-negative number"),
        (&["--sigma-reg"], "--sigma-reg needs a finite, non-negative number"),
        (&["--refit-guard", "yes"], "unknown argument yes"),
    ] {
        let out = encode(more);
        assert_eq!(out.status.code(), Some(2), "{more:?}: {}", stderr(&out));
        assert!(stderr(&out).contains(says), "{more:?}: {}", stderr(&out));
    }
}

#[test]
fn every_accepted_value_gets_as_far_as_the_model() {
    for more in [
        &[][..],
        &["--cold", "refuse"],
        &["--cold", "pooled"],
        &["--cold", "shrink"],
        &["--sigma-reg", "0"],
        &["--cold", "shrink", "--sigma-reg", "0.125", "--refit-guard"],
    ] {
        let out = encode(more);
        assert_eq!(out.status.code(), Some(1), "{more:?}: {}", stderr(&out));
        assert!(stderr(&out).contains("/nonexistent-model"), "{more:?}: {}", stderr(&out));
    }
}

#[test]
fn the_usage_text_lists_the_options() {
    let out = Command::new(env!("CARGO_BIN_EXE_rexl3-quant")).arg("--help").output().expect("run rexl3-quant");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    for option in ["shrink", "--sigma-reg", "--refit-guard"] {
        assert!(text.contains(option), "{option} is missing in: {text}");
    }
}
