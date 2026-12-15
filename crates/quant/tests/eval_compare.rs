//! `rexl3-quant eval --compare`: the margins are the named role's own metrics, a name the role does not report is refused by
//! name, and the thresholds are part of the stage's recorded inputs (a changed threshold is a refusal, not "already done").

use gb_quant::advanced::npy;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rexl3-quant"))
        .env("REXL3_SAGE", "/nonexistent/rexl3-sage")
        .args(args)
        .output()
        .expect("run rexl3-quant")
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Two anchors of depth 3. The source accepts 3 and 2 (mean 2.5), the pack 2 and 2 (mean 2.0), so the paired difference
/// is -0.5.
fn drafter_fixture(d: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let (src, pack, tgt) = (d.join("src"), d.join("pack"), d.join("tgt"));
    for p in [&src, &pack, &tgt] {
        std::fs::create_dir_all(p).unwrap();
    }
    npy::write(&src.join("a.npy"), &[2, 3], &[1.0, 2.0, 3.0, 1.0, 2.0, 9.0], npy::Dtype::I8).unwrap();
    npy::write(&pack.join("a.npy"), &[2, 3], &[1.0, 2.0, 9.0, 1.0, 2.0, 9.0], npy::Dtype::I8).unwrap();
    npy::write(&tgt.join("a.npy"), &[2, 3], &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0], npy::Dtype::I8).unwrap();
    (src, pack, tgt)
}

#[test]
fn compare_reads_the_drafter_s_own_metrics_and_is_recorded_as_an_input() {
    let d = std::env::temp_dir().join(format!("eval-compare-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let (src, pack, tgt) = drafter_fixture(&d);
    let out = d.join("out");
    let o = run(&[
        "eval",
        "--role",
        "drafter",
        "--anchors",
        "a",
        "--source-draft",
        s(&src),
        "--pack-draft",
        s(&pack),
        "--target",
        s(&tgt),
        "--out",
        s(&out),
        "--compare",
        "accepted=2,difference=0",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    // the pack's accepted tokens per round, higher is better: margin = value - threshold
    assert_eq!(v["compare"]["accepted"]["value"], 2.0, "{v}");
    assert_eq!(v["compare"]["accepted"]["margin"], 0.0, "{v}");
    // the paired difference (pack minus source), higher is better
    assert_eq!(v["compare"]["difference"]["value"], -0.5, "{v}");
    assert_eq!(v["compare"]["difference"]["margin"], -0.5, "{v}");

    // the thresholds are inputs: another threshold on the same folder is a refusal naming them
    let o = run(&[
        "eval",
        "--role",
        "drafter",
        "--anchors",
        "a",
        "--source-draft",
        s(&src),
        "--pack-draft",
        s(&pack),
        "--target",
        s(&tgt),
        "--out",
        s(&out),
        "--compare",
        "accepted=1",
    ]);
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(!o.status.success(), "a changed threshold must not read as already done");
    assert!(e.contains("input `compare` changed"), "{e}");

    // a name the drafter does not report is refused by name, not left null
    let out2 = d.join("out2");
    let o = run(&[
        "eval",
        "--role",
        "drafter",
        "--anchors",
        "a",
        "--source-draft",
        s(&src),
        "--pack-draft",
        s(&pack),
        "--target",
        s(&tgt),
        "--out",
        s(&out2),
        "--compare",
        "kl=1",
    ]);
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(!o.status.success());
    assert!(e.contains("not a metric of role drafter"), "{e}");
    std::fs::remove_dir_all(&d).ok();
}
