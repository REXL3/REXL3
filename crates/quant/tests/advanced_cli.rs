//! The advanced tier's commands end to end on synthetic inputs: help, dry runs, resume, refusals and exit codes, and the
//! scan against the shared tool (`tools/quant_attribution/scan.py`) on the tool's synthetic family when Python with numpy
//! is available.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_rexl3-quant"));
    c.env("REXL3_SAGE", "/nonexistent/rexl3-sage");
    c
}

fn run(args: &[&str]) -> Output {
    bin().args(args).output().expect("run rexl3-quant")
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("adv-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn rows(d: &Path) -> PathBuf {
    let rows: Vec<Value> = (0..8)
        .map(|i| {
            json!({"id": format!("r{i}"), "kind": if i % 2 == 0 { "books" } else { "code" },
            "tokens": (0..20).map(|t| (t * 5 + i * 3) % 32).collect::<Vec<_>>(), "stride": 1})
        })
        .collect();
    let p = d.join("rows.json");
    std::fs::write(&p, Value::Array(rows).to_string()).unwrap();
    p
}

fn configs(d: &Path) -> PathBuf {
    let p = d.join("configs.json");
    std::fs::write(&p, json!({"CTRL": [], "experts": ["routed_experts"], "linears": ["linears"], "all": ["routed_experts", "linears"], "deep": ["routed_experts@2-3"]}).to_string()).unwrap();
    p
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn every_advanced_command_answers_help() {
    for c in ["check", "stats", "floor", "scan", "eval"] {
        let o = run(&[c, "--help"]);
        assert!(o.status.success(), "{c}");
        assert!(String::from_utf8_lossy(&o.stdout).contains(&format!("rexl3-quant {c}")), "{c}");
    }
    let o = run(&["scan", "--bogus"]);
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn advanced_module_commands_say_how_to_build_the_module() {
    for c in ["allocate", "plan", "recipe", "presets", "refine"] {
        let o = run(&[c, "--help"]);
        assert_eq!(o.status.code(), Some(4), "{c}");
        assert!(String::from_utf8_lossy(&o.stderr).contains("cargo build --release -p gb-sage"), "{c}");
    }
}

#[test]
fn scan_tiny_runs_resumes_and_refuses_changed_inputs() {
    let d = tmp("scan-tiny");
    let (r, c, out) = (rows(&d), configs(&d), d.join("out"));
    let dry = run(&["scan", "--rows", s(&r), "--configs", s(&c), "--out", s(&out), "--backend", "tiny", "--dry-run"]);
    assert!(dry.status.success() && !out.join("report.json").exists());
    assert!(String::from_utf8_lossy(&dry.stdout).contains("\"dry_run\": true"));
    let o = run(&["scan", "--rows", s(&r), "--configs", s(&c), "--out", s(&out), "--backend", "tiny"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let rep: Value = serde_json::from_str(&std::fs::read_to_string(out.join("report.json")).unwrap()).unwrap();
    assert_eq!(rep["control_ok"], true);
    assert!(rep["results"]["experts"]["damage"]["est"].as_f64().unwrap() > 0.0);
    let receipt: Value = serde_json::from_str(&std::fs::read_to_string(out.join("receipt.json")).unwrap()).unwrap();
    assert!(receipt["figures"]
        .as_array()
        .unwrap()
        .iter()
        .all(|f| f["method"].as_str().is_some_and(|m| !m.is_empty()) && f["label"] == "measured"));
    let again = run(&["scan", "--rows", s(&r), "--configs", s(&c), "--out", s(&out), "--backend", "tiny"]);
    assert!(again.status.success() && String::from_utf8_lossy(&again.stdout).contains("is done with these inputs"));
    std::fs::write(&c, json!({"CTRL": [], "experts": ["routed_experts"]}).to_string()).unwrap();
    let changed = run(&["scan", "--rows", s(&r), "--configs", s(&c), "--out", s(&out), "--backend", "tiny"]);
    assert_eq!(changed.status.code(), Some(4));
    assert!(String::from_utf8_lossy(&changed.stderr).contains("input `configs` changed"));
    std::fs::write(&c, json!({"experts": ["routed_experts"]}).to_string()).unwrap();
    let no_ctrl = run(&["scan", "--rows", s(&r), "--configs", s(&c), "--out", s(&d.join("o2")), "--backend", "tiny"]);
    assert_eq!(no_ctrl.status.code(), Some(4));
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn scan_host_backend_refuses_by_name() {
    let d = tmp("scan-host");
    let cfg = d.join("config.json");
    let mut c: Value = serde_json::from_str(include_str!("../testdata/hy_v4_flash/config_excerpt.json")).unwrap();
    c["text_config"]["num_experts_per_tok"] = 16.into();
    std::fs::write(&cfg, c.to_string()).unwrap();
    std::fs::write(d.join("configs.json"), json!({"CTRL": [], "deep": ["routed_experts@30-41"]}).to_string()).unwrap();
    std::fs::create_dir_all(d.join("ref")).unwrap();
    let o = run(&[
        "scan",
        "--rows",
        s(&rows(&d)),
        "--configs",
        s(&d.join("configs.json")),
        "--out",
        s(&d.join("out")),
        "--model",
        s(&d),
        "--backend",
        "host",
        "--reference",
        s(&d.join("ref")),
    ]);
    assert_eq!(o.status.code(), Some(4), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("no host reference forward for `hy_v4_flash`"));
    std::fs::remove_dir_all(&d).ok();
}

fn python_numpy() -> bool {
    Command::new("python3").args(["-c", "import numpy"]).output().is_ok_and(|o| o.status.success())
}

/// The engine command and the shared tool score the same logits to the same point estimates.
#[test]
fn scan_matches_the_shared_tool_on_its_synthetic_family() {
    if !python_numpy() {
        eprintln!("skipped: python3 with numpy is not available");
        return;
    }
    let d = tmp("scan-parity");
    let tool = repo().join("tools/quant_attribution");
    let (r, c) = (rows(&d), configs(&d));
    let args = d.join("args.json");
    std::fs::write(&args, json!({"noise": {"routed_experts": 0.3, "linears": 0.05}}).to_string()).unwrap();
    // logits of every configuration, written by the tool's adapter
    let st = Command::new("python3")
        .arg(tool.join("emit.py"))
        .args([
            "--adapter",
            "tiny",
            "--adapter-args",
            s(&args),
            "--rows",
            s(&r),
            "--configs",
            s(&c),
            "--out",
            s(&d.join("logits")),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let reference = d.join("logits/CTRL");
    let py_out = d.join("py");
    let st = Command::new("python3")
        .arg(tool.join("scan.py"))
        .args([
            "--adapter",
            "tiny",
            "--adapter-args",
            s(&args),
            "--rows",
            s(&r),
            "--configs",
            s(&c),
            "--reference",
            s(&reference),
            "--out",
            s(&py_out),
        ])
        .output()
        .unwrap();
    assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
    let out = d.join("rs");
    let o = run(&[
        "scan",
        "--rows",
        s(&r),
        "--configs",
        s(&c),
        "--out",
        s(&out),
        "--groups",
        s(&d.join("logits/groups.json")),
        "--backend",
        "files",
        "--logits",
        s(&d.join("logits")),
        "--reference",
        s(&reference),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let py: Value = serde_json::from_str(&std::fs::read_to_string(py_out.join("report.json")).unwrap()).unwrap();
    let rs: Value = serde_json::from_str(&std::fs::read_to_string(out.join("report.json")).unwrap()).unwrap();
    for cfg in ["CTRL", "experts", "linears", "all", "deep"] {
        for (a, b) in [("kl", "kl"), ("top1", "top1"), ("next_token_logprob", "next_token_logprob")] {
            let (x, y) = (py["results"][cfg][a].as_f64().unwrap(), rs["results"][cfg][b].as_f64().unwrap());
            assert!((x - y).abs() <= 1e-12 * x.abs().max(1.0), "{cfg} {a}: tool {x} engine {y}");
        }
        let (x, y) =
            (py["results"][cfg]["damage"]["est"].as_f64().unwrap(), rs["results"][cfg]["damage"]["est"].as_f64().unwrap());
        assert!((x - y).abs() <= 1e-12, "{cfg} damage: tool {x} engine {y}");
        for k in ["books", "code"] {
            let (x, y) = (
                py["results"][cfg]["per_kind"][k]["damage"].as_f64().unwrap(),
                rs["results"][cfg]["per_kind"][k]["damage"].as_f64().unwrap(),
            );
            assert!((x - y).abs() <= 1e-12, "{cfg} {k}");
        }
    }
    assert_eq!(py["control_ok"], rs["control_ok"]);
    assert_eq!(py["additivity"].as_array().unwrap().len(), rs["additivity"].as_array().unwrap().len());
    // the python backend runs emit.py itself and gives the same report
    let o = run(&[
        "scan",
        "--rows",
        s(&r),
        "--configs",
        s(&c),
        "--out",
        s(&d.join("rs2")),
        "--groups",
        s(&d.join("logits/groups.json")),
        "--backend",
        "python",
        "--tool",
        s(&tool),
        "--adapter",
        "tiny",
        "--adapter-args",
        s(&args),
        "--reference",
        s(&reference),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let rs2: Value = serde_json::from_str(&std::fs::read_to_string(d.join("rs2/report.json")).unwrap()).unwrap();
    assert_eq!(rs2["results"]["experts"]["kl"], rs["results"]["experts"]["kl"]);
    // the floor: the tool's linears-only noise as a second precision; the experts' damage as a multiple of it
    let o = run(&[
        "floor",
        "--rows",
        s(&r),
        "--reference",
        s(&reference),
        "--second",
        s(&d.join("logits/linears")),
        "--repeat",
        s(&reference),
        "--family",
        "tiny",
        "--out",
        s(&d.join("floor")),
        "--table",
        s(&d.join("floors.json")),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let o = run(&[
        "scan",
        "--rows",
        s(&r),
        "--configs",
        s(&c),
        "--out",
        s(&d.join("rs3")),
        "--groups",
        s(&d.join("logits/groups.json")),
        "--backend",
        "files",
        "--logits",
        s(&d.join("logits")),
        "--reference",
        s(&reference),
        "--floor-table",
        s(&d.join("floor/floor.json")),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let rs3: Value = serde_json::from_str(&std::fs::read_to_string(d.join("rs3/report.json")).unwrap()).unwrap();
    let fm = rs3["results"]["linears"]["per_kind"]["books"]["floor_multiple"]["est"].as_f64().unwrap();
    assert!((fm - 1.0).abs() < 1e-9, "the floor run scored against its own floor is 1x: {fm}");
    // eval of the experts' logits as a pack
    let o = run(&[
        "eval",
        "--rows",
        s(&r),
        "--reference",
        s(&reference),
        "--pack-logits",
        s(&d.join("logits/experts")),
        "--out",
        s(&d.join("eval")),
        "--floor-table",
        s(&d.join("floor/floor.json")),
        "--compare",
        "top1=0.5,kl=1",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let ev: Value = serde_json::from_str(&std::fs::read_to_string(d.join("eval/eval.json")).unwrap()).unwrap();
    let kl = ev["pooled"]["kl_mean"].as_f64().unwrap();
    assert!((kl - rs["results"]["experts"]["kl"].as_f64().unwrap()).abs() < 1e-12, "eval KL is the scan's KL");
    assert!(ev["compare"]["kl"]["margin"].as_f64().unwrap() > 0.0);
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn stats_and_check_refuse_with_exit_4() {
    let d = tmp("stats");
    let mut c: Value = serde_json::from_str(include_str!("../testdata/hy_v4_flash/config_excerpt.json")).unwrap();
    c["text_config"]["num_experts_per_tok"] = 16.into();
    c["text_config"]["engram_fp8_embedding"] = true.into();
    std::fs::write(d.join("config.json"), c.to_string()).unwrap();
    let cap = d.join("cap/layer-05");
    std::fs::create_dir_all(&cap).unwrap();
    let mut q = serde_json::Map::new();
    q.insert("latent_in".into(), json!({"count": 10, "k": 1536}));
    for e in 0..512 {
        q.insert(format!("expert_act.{e}"), json!({"count": 2000, "k": 1536}));
    }
    std::fs::write(cap.join("capture.json"), json!({"layer": 5, "qmaps": q, "routing_counts": vec![2000; 512]}).to_string())
        .unwrap();
    let ok = run(&["stats", "--model", s(&d), "--capture", s(&d.join("cap")), "--layer", "5"]);
    assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stderr));
    let shared = run(&[
        "stats",
        "--model",
        s(&d),
        "--capture",
        s(&d.join("cap")),
        "--layer",
        "5",
        "--recipe",
        "routed_experts=4,shared_expert=6",
    ]);
    assert_eq!(shared.status.code(), Some(4));
    let err = String::from_utf8_lossy(&shared.stderr);
    assert!(err.contains("shared_expert layer 5") && err.contains("recorded by `hy4-capture`"), "{err}");
    // the pin: a numerics key changed at the head
    let mut h = c.clone();
    h["text_config"]["engram_fp8_embedding"] = false.into();
    std::fs::write(d.join("head.json"), h.to_string()).unwrap();
    let o = run(&["check", "--model", s(&d), "--head-config", s(&d.join("head.json"))]);
    assert_eq!(o.status.code(), Some(4));
    assert!(String::from_utf8_lossy(&o.stderr).contains("engram_fp8_embedding"));
    let o = run(&["check", "--model", s(&d), "--head-config", s(&d.join("head.json")), "--accept-drift"]);
    assert!(o.status.success());
    std::fs::remove_dir_all(&d).ok();
}
