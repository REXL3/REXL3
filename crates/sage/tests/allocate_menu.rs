//! `rexl3-sage allocate` against the family's menu. A recipe the capability description does not serve is refused by name
//! before anything is priced or written; a role the family does not have cannot keep its linears silently; an import
//! cannot label itself measured.

use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const UNITS: &str = r#"{"model_type": "toy", "units": [
  {"kind": "routed_mlp", "name": "m", "input": "latent", "experts": [
    [{"key": "m.0.gate", "inputs": 256, "outputs": 256, "role": "expert"}, {"key": "m.0.up", "inputs": 256, "outputs": 256, "role": "expert"}, {"key": "m.0.down", "inputs": 256, "outputs": 256, "role": "expert"}],
    [{"key": "m.1.gate", "inputs": 256, "outputs": 256, "role": "expert"}, {"key": "m.1.up", "inputs": 256, "outputs": 256, "role": "expert"}, {"key": "m.1.down", "inputs": 256, "outputs": 256, "role": "expert"}]]},
  {"kind": "linear_group", "name": "a", "input": "h", "linears": [{"key": "a.q", "inputs": 256, "outputs": 256, "role": "attention"}]}]}"#;

/// Experts serve 2.5, 3 and 4 bits and cannot stay in their source precision; attention serves 6 and may stay.
const CAPS: &str = r#"{"schema": "rexl3.capabilities.v1", "servable": true, "capture": {"route": "rust", "teacher": "toy"},
  "family": "toy", "block": 128, "roles": {"expert": {"widths": [4, 2.5, 3]}, "attention": {"widths": [6], "keep_precision": true}}}"#;

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rexl3-sage")).args(args).output().expect("run rexl3-sage")
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// A scratch folder with the units and the menu written in it.
fn setup(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sage-menu-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("units.json"), UNITS).unwrap();
    std::fs::write(d.join("caps.json"), CAPS).unwrap();
    d
}

#[test]
fn a_width_the_family_does_not_serve_is_refused_by_name_and_nothing_is_written() {
    let d = setup("width");
    let out = d.join("o");
    // 9 bits is off the expert menu (2.5, 3, 4)
    let o = run(&[
        "allocate",
        "--out",
        s(&out),
        "--units",
        s(&d.join("units.json")),
        "--capabilities",
        s(&d.join("caps.json")),
        "--uniform",
        "x=expert:9,attention:6",
    ]);
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(4), "{e}");
    assert!(e.contains("9 bits is not served for role `expert`"), "{e}");
    assert!(!out.join("recipes").join("x.json").exists(), "a refused recipe is not written");
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn a_role_typo_or_a_fractional_width_is_refused_not_kept_silently() {
    let d = setup("typo");
    let out = d.join("typo");
    // `experts` is not a role of the family: refused, not every expert linear kept
    let o = run(&[
        "allocate",
        "--out",
        s(&out),
        "--units",
        s(&d.join("units.json")),
        "--capabilities",
        s(&d.join("caps.json")),
        "--uniform",
        "x=experts:4,attention:6",
    ]);
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(4), "{e}");
    assert!(e.contains("has no role `experts`"), "{e}");
    // 4.3 is not a width the format stores
    let out = d.join("fraction");
    let o = run(&[
        "allocate",
        "--out",
        s(&out),
        "--units",
        s(&d.join("units.json")),
        "--capabilities",
        s(&d.join("caps.json")),
        "--uniform",
        "x=expert:4.3,attention:6",
    ]);
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(4), "{e}");
    assert!(e.contains("4.3 bits is not served for role `expert`"), "{e}");
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn a_priced_recipe_needs_a_menu_and_a_valid_one_reaches_pricing() {
    let d = setup("menu");
    let out = d.join("nomenu");
    // no menu for this family: nothing to choose from, so the recipe is not priced
    let o = run(&["allocate", "--out", s(&out), "--units", s(&d.join("units.json")), "--uniform", "x=expert:4,attention:6"]);
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(!o.status.success() && e.contains("needs --capabilities FILE"), "{e}");
    let out = d.join("menu");
    // a recipe the menu serves passes validation and reaches pricing, which then needs a serving point
    let o = run(&[
        "allocate",
        "--out",
        s(&out),
        "--units",
        s(&d.join("units.json")),
        "--capabilities",
        s(&d.join("caps.json")),
        "--uniform",
        "x=expert:4,attention:6",
    ]);
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(e.contains("pricing rows needs --serving"), "{e}");
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn an_imported_quality_cannot_label_itself_measured() {
    let d = setup("quality");
    let out = d.join("o");
    std::fs::write(d.join("q.json"), json!({"kl": 0.1, "top1": 0.9, "label": "measured", "method": "typed by hand"}).to_string())
        .unwrap();
    let o = run(&[
        "allocate",
        "--out",
        s(&out),
        "--units",
        s(&d.join("units.json")),
        "--capabilities",
        s(&d.join("caps.json")),
        "--uniform",
        "x=expert:4,attention:6",
        "--quality",
        &format!("x={}", s(&d.join("q.json"))),
    ]);
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(!o.status.success() && e.contains("measured figures come from rexl3-quant eval"), "{e}");
    std::fs::remove_dir_all(&d).ok();
}
