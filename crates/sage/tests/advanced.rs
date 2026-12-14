//! The advanced tier's commands of `rexl3-sage`: the measured frontier, the plan table with companions, recipe files in
//! the YAML layout, preset regeneration and the optional stages' answer, on synthetic inputs.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rexl3-sage")).args(args).output().expect("run rexl3-sage")
}

fn tmp(n: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sage-adv-{n}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn read(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

const UNITS: &str = r#"{"model_type": "toy", "units": [
  {"kind": "routed_mlp", "name": "m", "input": "latent", "experts": [
    [{"key": "m.0.gate", "inputs": 256, "outputs": 256, "role": "expert"}, {"key": "m.0.up", "inputs": 256, "outputs": 256, "role": "expert"}, {"key": "m.0.down", "inputs": 256, "outputs": 256, "role": "expert"}],
    [{"key": "m.1.gate", "inputs": 256, "outputs": 256, "role": "expert"}, {"key": "m.1.up", "inputs": 256, "outputs": 256, "role": "expert"}, {"key": "m.1.down", "inputs": 256, "outputs": 256, "role": "expert"}]]},
  {"kind": "linear_group", "name": "a", "input": "h", "linears": [{"key": "a.q", "inputs": 256, "outputs": 256, "role": "attention"}]}]}"#;

/// The toy family's menu for these rows: experts at 4 and 8 bits, attention at 8 bits and kept in its source precision.
const MENU: &str = r#"{"schema": "rexl3.capabilities.v1", "servable": true, "capture": {"route": "rust", "teacher": "toy"}, "family": "toy", "block": 128, "roles": {"expert": {"widths": [4, 8]}, "attention": {"widths": [8], "keep_precision": true}}}"#;

fn serving(d: &Path) -> PathBuf {
    let i = |v: f64| json!({"value": v, "label": "estimated", "method": "test"});
    let v = json!({"family": "toy", "tp": 2, "bandwidth_bytes_s": i(1e9), "experts": 2, "experts_per_token": 1,
        "placement": [{"match": "role:expert", "place": "split"}],
        "spec": {"depth": 1, "accepted_per_round": i(0.8), "distinct_fraction": {}, "draft_bytes_per_round": i(0.0)},
        "kv_read_fixed_bytes": i(0.0), "kv_read_bytes_per_depth_token": i(0.0), "depth": 0, "kv_bytes_per_token": i(0.0), "kv_fixed_bytes_per_slot": i(0.0),
        "window": 0, "slots": 1, "collectives_per_step": 0, "collective_latency_s": i(0.0), "drafter_resident_bytes": i(0.0),
        "node_available_gib": i(1.0), "engine_floor_gib": i(0.5)});
    let p = d.join("serving.json");
    std::fs::write(&p, v.to_string()).unwrap();
    p
}

#[test]
fn allocate_prices_rows_finds_room_for_companions_and_resumes() {
    let d = tmp("alloc");
    std::fs::write(d.join("units.json"), UNITS).unwrap();
    std::fs::write(
        d.join("r.yaml"),
        "schema: x\ntensors:\n  m.0.gate: 4\n  m.0.up: 4\n  m.0.down: 4\n  m.1.gate: 4\n  m.1.up: 4\n  m.1.down: 4\n",
    )
    .unwrap();
    std::fs::write(d.join("q.json"), json!({"kl": 0.03, "top1": 0.97, "label": "imported", "method": "a card"}).to_string())
        .unwrap();
    let c = json!([{"name": "tiny companion", "profile": "1 slot", "resident_gib": {"value": 0.3, "label": "measured", "method": "test"}},
                   {"name": "big companion", "profile": "1 slot", "resident_gib": {"value": 0.45, "label": "measured", "method": "test"}, "on_main": false}]);
    std::fs::write(d.join("c.json"), c.to_string()).unwrap();
    std::fs::write(d.join("caps.json"), MENU).unwrap();
    let caps = d.join("caps.json");
    let out = d.join("out");
    let (units, serv, comp) = (d.join("units.json"), serving(&d), d.join("c.json"));
    let args = [
        "allocate",
        "--out",
        s(&out),
        "--units",
        s(&units),
        "--serving",
        s(&serv),
        "--companions",
        s(&comp),
        "--capabilities",
        s(&caps),
        "--row",
        &format!("listed={}", s(&d.join("r.yaml"))),
        "--quality",
        &format!("listed={}", s(&d.join("q.json"))),
        "--uniform",
        "wide=expert:8,attention:8",
    ];
    let o = run(&args);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let t = read(&out.join("plan.json"));
    let rows = t["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["quality"]["label"], "imported");
    assert_eq!(rows[0]["room_for_smallest_companion"], "every node");
    assert_eq!(t["recommendation"]["row"], "listed");
    assert!(t["method"].as_str().unwrap().contains("TP2"));
    assert!(std::fs::read_to_string(out.join("plan.md")).unwrap().contains("once the family is on main"));
    let receipt = read(&out.join("receipt.json"));
    assert!(receipt["figures"].as_array().unwrap().iter().any(|f| f["label"] == "imported"));
    let again = run(&args);
    assert!(String::from_utf8_lossy(&again.stdout).contains("is done with these inputs"));
    // a recipe naming a linear the model does not have is refused by name
    std::fs::write(d.join("bad.yaml"), "tensors:\n  ghost: 4\n").unwrap();
    let o = run(&[
        "allocate",
        "--out",
        s(&d.join("o2")),
        "--units",
        s(&d.join("units.json")),
        "--serving",
        s(&d.join("serving.json")),
        "--row",
        &format!("bad={}", s(&d.join("bad.yaml"))),
    ]);
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("`ghost` is not a linear"));
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn a_measured_spec_gives_a_frontier_and_presets_regenerate_byte_for_byte() {
    let d = tmp("frontier");
    let rep = json!({"results": {
        "experts": {"per_kind": {"a": {"damage": 0.04}}}, "E0": {"per_kind": {"a": {"damage": 0.03}}}, "E1": {"per_kind": {"a": {"damage": 0.01}}}}});
    std::fs::write(d.join("rep.json"), rep.to_string()).unwrap();
    let spec = json!({"kinds": ["a"], "floor": {"a": 0.01}, "curves": {"e": {"3": 1.0, "5": 0.4}},
        "classes": [{"name": "experts", "fork": "experts", "curve": "e"}],
        "decisions": [{"name": "E0", "class": "experts", "block_fork": "E0", "widths": [2, 3, 4, 5], "decode_params": 1e9, "pack_params": 1e9},
                      {"name": "E1", "class": "experts", "block_fork": "E1", "widths": [2, 3, 4, 5], "decode_params": 1e9, "pack_params": 1e9}],
        "mu": {"lo": 1e-12, "hi": 1e-6, "points": 100}});
    std::fs::write(d.join("spec.json"), spec.to_string()).unwrap();
    let out = d.join("out");
    let o = run(&["allocate", "--out", s(&out), "--spec", s(&d.join("spec.json")), "--scan", s(&d.join("rep.json"))]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let f = read(&out.join("frontier.json"));
    assert!(f["frontier"].as_array().unwrap().len() >= 3 && f["label"] == "estimated from measured forks");
    let p = |n: &str| {
        let o = run(&[
            "presets",
            "regenerate",
            "--family",
            "toy",
            "--run",
            s(&out),
            "--levels",
            "small=5,quality=2",
            "--out",
            s(&d.join(n)),
        ]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        std::fs::read(d.join(n)).unwrap()
    };
    assert_eq!(p("a.json"), p("b.json"));
    // a spec without a floor for a kind is refused, naming the kind
    let mut no_floor = spec.clone();
    no_floor["floor"] = json!({});
    std::fs::write(d.join("nf.json"), no_floor.to_string()).unwrap();
    let o = run(&["allocate", "--out", s(&d.join("o3")), "--spec", s(&d.join("nf.json")), "--scan", s(&d.join("rep.json"))]);
    assert_eq!(o.status.code(), Some(4));
    assert!(String::from_utf8_lossy(&o.stderr).contains("no floor for kind `a`"));
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn recipes_import_export_and_the_optional_stages_say_how_to_build() {
    let d = tmp("recipe");
    std::fs::write(d.join("units.json"), UNITS).unwrap();
    std::fs::write(d.join("caps.json"), r#"{"schema": "rexl3.capabilities.v1", "servable": true, "capture": {"route": "rust", "teacher": "toy"}, "family": "toy", "block": 128, "roles": {"expert": {"widths": [4]}, "attention": {"widths": [6], "keep_precision": true}}}"#).unwrap();
    std::fs::write(
        d.join("r.yaml"),
        "schema: x\ntensors:\n  m.0.gate: 4\n  m.0.up: 4\n  m.0.down: 4\n  m.1.gate: 4\n  m.1.up: 4\n  m.1.down: 4\n",
    )
    .unwrap();
    let o = run(&[
        "recipe",
        "import",
        "--from",
        s(&d.join("r.yaml")),
        "--units",
        s(&d.join("units.json")),
        "--capabilities",
        s(&d.join("caps.json")),
        "--out",
        s(&d.join("r.json")),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["quantized_linears"], 6);
    let o = run(&["recipe", "export", "--recipe", s(&d.join("r.json")), "--out", s(&d.join("back.yaml"))]);
    assert!(o.status.success());
    assert!(std::fs::read_to_string(d.join("back.yaml")).unwrap().contains("  m.1.down: 4\n"));
    std::fs::write(d.join("w.yaml"), "tensors:\n  m.0.gate: 3\n").unwrap();
    let o = run(&[
        "recipe",
        "check",
        "--recipe",
        s(&d.join("w.yaml")),
        "--units",
        s(&d.join("units.json")),
        "--capabilities",
        s(&d.join("caps.json")),
    ]);
    assert_eq!(o.status.code(), Some(4), "3 bits is not on the expert menu, and the other experts may not stay kept");
    let o = run(&["refine", "--stage", "head-refit"]);
    let e = String::from_utf8_lossy(&o.stderr);
    if cfg!(feature = "stages") {
        assert_eq!(o.status.code(), Some(2), "{e}");
        assert!(e.contains("--record DIR and --source DIR are required"), "{e}");
    } else {
        assert_eq!(o.status.code(), Some(4), "{e}");
        assert!(e.contains("--features stages"), "{e}");
    }
    std::fs::remove_dir_all(&d).ok();
}
