//! `rexl3-sage` plans a recipe for a unit list within a budget and checks a recipe against a family.

use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_rexl3-sage")).args(args).output().expect("run rexl3-sage")
}

const CAPS: &str = r#"{"schema": "rexl3.capabilities.v1", "servable": true, "capture": {"route": "rust", "teacher": "toy"}, "family": "toy", "block": 128, "roles": {"mlp": {"widths": [3, 4]}}}"#;
const UNITS: &str = r#"{"model_type": "toy", "units": [{"kind": "gated_mlp", "name": "m", "input": "h",
  "gate": {"key": "m.gate", "inputs": 128, "outputs": 256, "role": "mlp"},
  "up": {"key": "m.up", "inputs": 128, "outputs": 256, "role": "mlp"},
  "down": {"key": "m.down", "inputs": 256, "outputs": 128, "role": "mlp"}}]}"#;

#[test]
fn plan_then_check_round_trips_and_refusals_are_named() {
    let d = std::env::temp_dir().join(format!("gb-sage-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let p = |n: &str| d.join(n).to_str().unwrap().to_string();
    std::fs::write(p("caps.json"), CAPS).unwrap();
    std::fs::write(p("units.json"), UNITS).unwrap();
    let params = 3 * 128 * 256u64;

    assert!(String::from_utf8_lossy(&run(&["info"]).stdout).contains(gb_sage::PACK_SUFFIX));
    assert_eq!(run(&["nope"]).status.code(), Some(2));

    let out = run(&[
        "plan",
        "--units",
        &p("units.json"),
        "--capabilities",
        &p("caps.json"),
        "--budget-bytes",
        &(params / 2).to_string(),
        "--out",
        &p("recipe.json"),
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!((v["quantized_bytes"].as_u64(), v["linears"].as_u64()), (Some(params / 2), Some(3)));

    let out = run(&["check", "--units", &p("units.json"), "--capabilities", &p("caps.json"), "--recipe", &p("recipe.json")]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), format!("ok {}", v["recipe_sha256"].as_str().unwrap()));

    // a family that does not serve the recipe's width
    std::fs::write(p("narrow.json"), CAPS.replace("[3, 4]", "[3]")).unwrap();
    let out = run(&["check", "--units", &p("units.json"), "--capabilities", &p("narrow.json"), "--recipe", &p("recipe.json")]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("4 bits is not served for role `mlp`"));

    // a budget below the smallest width, and a policy this build does not have
    let out = run(&["plan", "--units", &p("units.json"), "--capabilities", &p("caps.json"), "--budget-bytes", "100"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("the budget is 100"));
    let out = run(&[
        "plan",
        "--units",
        &p("units.json"),
        "--capabilities",
        &p("caps.json"),
        "--budget-bytes",
        "100",
        "--policy",
        "magic",
    ]);
    assert_eq!(out.status.code(), Some(2));
    let _ = std::fs::remove_dir_all(&d);
}
