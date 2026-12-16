//! The `refine` command end to end, through the binary: the dry run, the decision record, the bit-identical fallback, the
//! refusals (each naming what is wrong), usage errors, resume, and the default build's refusal.

mod refine_support;

use refine_support::{self as fx, Dims, Spec};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn rexl3(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rexl3-sage")).arg("refine").args(args).output().expect("run rexl3-sage refine")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn path_str(p: &Path) -> &str {
    p.to_str().expect("a UTF-8 fixture path")
}

/// A source and a record for `spec` in a fresh folder: (root, source folder, record folder).
fn fixture(tag: &str, spec: &Spec) -> (PathBuf, PathBuf, PathBuf) {
    let root = fx::scratch(tag);
    let (src, rec) = (root.join("source"), root.join("record"));
    fx::write_source(&src, Dims::default(), 3);
    fx::write_record(&rec, Dims::default(), spec);
    (root, src, rec)
}

#[cfg(not(feature = "stages"))]
#[test]
fn the_default_build_refuses_a_stage_by_name_and_writes_nothing() {
    let (root, src, rec) = fixture("default", &Spec::small());
    let out = root.join("out");
    let o = rexl3(&[
        "--stage",
        "down-correction",
        "--record",
        path_str(&rec),
        "--source",
        path_str(&src),
        "--encoder",
        "grid",
        "--out",
        path_str(&out),
    ]);
    assert_eq!(o.status.code(), Some(4), "{}", text(&o.stderr));
    let err = text(&o.stderr);
    assert!(err.starts_with("the optional encode stages are not built"), "{err}");
    assert!(err.contains("--features stages"), "{err}");
    assert!(!out.exists(), "a refused run writes nothing");
    std::fs::remove_dir_all(&root).ok();
}

#[cfg(feature = "stages")]
mod with_stages {
    use super::*;
    use serde_json::{json, Value};

    /// The arguments of a down-correction run over `rec` and `src`, into `out`.
    fn down_args<'a>(rec: &'a str, src: &'a str, out: &'a str) -> Vec<&'a str> {
        vec!["--stage", "down-correction", "--record", rec, "--source", src, "--encoder", "grid", "--out", out]
    }

    fn decisions(doc: &Value) -> Vec<Value> {
        doc["decisions"].as_array().cloned().unwrap_or_default()
    }

    /// Each decision either keeps its correction, or ships the plain encode bit for bit.
    fn assert_decisions_backed(ds: &[Value]) {
        for d in ds {
            let kept = d["status"] == json!("kept");
            assert_eq!(d["bit_identical_to_plain"], json!(!kept), "{d}");
            assert_eq!(d["shipped"], json!(if kept { "corrected" } else { "plain" }), "{d}");
        }
    }

    #[test]
    fn a_dry_run_checks_the_inputs_prints_the_plan_and_writes_nothing() {
        let (root, src, rec) = fixture("dry", &Spec::small());
        let out = root.join("out");
        let mut args = down_args(path_str(&rec), path_str(&src), path_str(&out));
        args.push("--dry-run");
        let o = rexl3(&args);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
        let v: Value = serde_json::from_slice(&o.stdout).expect("the plan is JSON");
        assert_eq!(v["dry_run"], json!(true));
        assert_eq!(v["plan"][0]["layer"], json!(1));
        assert_eq!(v["plan"][0]["experts"], json!([0, 1]));
        assert_eq!(v["plan"][1]["experts"], json!([0]));
        assert!(!out.exists(), "a dry run writes nothing");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_run_writes_the_decisions_the_shipped_encodes_the_receipt_and_the_resume_state() {
        let (root, src, rec) = fixture("run", &Spec::small());
        let out = root.join("out");
        let o = rexl3(&down_args(path_str(&rec), path_str(&src), path_str(&out)));
        assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
        let doc: Value = serde_json::from_slice(&std::fs::read(out.join("refine.json")).expect("refine.json")).expect("JSON");
        let printed: Value = serde_json::from_slice(&o.stdout).expect("the report is printed as JSON");
        assert_eq!(printed, doc, "the printed report is the written one");
        assert_eq!(doc["schema"], json!("rexl3.sage.refine.v1"));
        assert_eq!(doc["encoder"]["pack_compatible"], json!(false));
        assert_eq!(doc["record"]["schema"], json!("rexl3.sage.flash-record.v1"));
        let ds = decisions(&doc);
        assert_eq!(ds.len(), 3, "two experts of layer 1 and one of layer 2");
        assert_decisions_backed(&ds);
        // this fixture (seed 1) keeps its corrections: the held-out check passes on the corrected downs
        assert!(doc["summary"]["kept"].as_u64().unwrap_or(0) >= 1, "{}", doc["summary"]);
        assert!(ds.iter().any(|d| d["shipped"] == json!("corrected") && d["bit_identical_to_plain"] == json!(false)));
        assert!(out.join("shipped.safetensors").is_file());
        let receipt: Value =
            serde_json::from_slice(&std::fs::read(out.join("receipt.json")).expect("receipt.json")).expect("JSON");
        assert!(receipt["inputs"]["record.json"].as_str().is_some_and(|h| h.len() == 64), "{receipt}");
        assert_eq!(receipt["outputs"]["refine.json"].as_str().map(str::len), Some(64));
        let state: Value = serde_json::from_slice(&std::fs::read(out.join("stage.json")).expect("stage.json")).expect("JSON");
        assert_eq!(state["status"], json!("done"));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn held_out_documents_that_do_not_improve_revert_every_down_to_the_plain_encode() {
        let mut spec = Spec::small();
        spec.zero_docs = fx::held_docs(spec.docs);
        let (root, src, rec) = fixture("revert", &spec);
        let out = root.join("out");
        let o = rexl3(&down_args(path_str(&rec), path_str(&src), path_str(&out)));
        assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
        let doc: Value = serde_json::from_slice(&o.stdout).expect("JSON");
        let ds = decisions(&doc);
        assert_eq!(ds.len(), 3);
        for d in &ds {
            assert_ne!(d["status"], json!("kept"), "{d}");
        }
        assert_decisions_backed(&ds);
        assert_eq!(doc["summary"]["kept"], json!(0));
        assert_eq!(doc["summary"]["plain_fallbacks"], json!(3));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn the_activation_limit_comes_from_the_config_unless_the_flag_gives_it() {
        let (root, src, rec) = fixture("swiglu", &Spec::small());
        let from_config = root.join("from-config");
        let o = rexl3(&down_args(path_str(&rec), path_str(&src), path_str(&from_config)));
        assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
        let doc: Value = serde_json::from_slice(&o.stdout).expect("JSON");
        assert_eq!(doc["swiglu_limit"], json!(10.0), "the fixture config carries a limit of 10");

        let given = root.join("given");
        let mut args = down_args(path_str(&rec), path_str(&src), path_str(&given));
        args.extend(["--swiglu-limit", "7"]);
        let o = rexl3(&args);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
        let doc: Value = serde_json::from_slice(&o.stdout).expect("JSON");
        assert_eq!(doc["swiglu_limit"], json!(7.0));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn the_head_refit_runs_and_its_decision_carries_the_held_out_gate() {
        let (root, src, rec) = fixture("head", &Spec::small());
        let out = root.join("out");
        let o = rexl3(&[
            "--stage",
            "head-refit",
            "--record",
            path_str(&rec),
            "--source",
            path_str(&src),
            "--encoder",
            "grid",
            "--out",
            path_str(&out),
        ]);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
        let doc: Value = serde_json::from_slice(&o.stdout).expect("JSON");
        let ds = decisions(&doc);
        assert_eq!(ds.len(), 1);
        assert_eq!(ds[0]["key"], json!("lm_head"));
        assert!(ds[0].get("held_kl").is_some() || ds[0].get("reason").is_some(), "{}", ds[0]);
        assert_decisions_backed(&ds);
        // the fixture's refit lowers the held-out KL and keeps top-1, so the refit ships
        assert_eq!(ds[0]["status"], json!("kept"), "{}", ds[0]);
        assert!(ds[0]["held_kl"]["refit"].as_f64().is_some_and(|v| v < ds[0]["held_kl"]["uncorrected"].as_f64().unwrap_or(0.0)));
        assert_eq!(doc["config"]["hidden"], json!(16));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn the_layer_option_selects_layers_and_names_one_the_record_lacks() {
        let (root, src, rec) = fixture("layers", &Spec::small());
        let out = root.join("out");
        let mut args = down_args(path_str(&rec), path_str(&src), path_str(&out));
        args.extend(["--layer", "2"]);
        let o = rexl3(&args);
        assert_eq!(o.status.code(), Some(0), "{}", text(&o.stderr));
        let doc: Value = serde_json::from_slice(&o.stdout).expect("JSON");
        assert_eq!(decisions(&doc).len(), 1);
        assert!(decisions(&doc)[0]["key"].as_str().unwrap_or("").starts_with("model.layers.2."));

        let out0 = root.join("out0");
        let mut args = down_args(path_str(&rec), path_str(&src), path_str(&out0));
        args.extend(["--layer", "0"]);
        let o = rexl3(&args);
        assert_eq!(o.status.code(), Some(4), "{}", text(&o.stderr));
        assert!(text(&o.stderr).contains("layer 0 is not in the record"), "{}", text(&o.stderr));
        assert!(!out0.exists());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_rerun_with_the_same_inputs_is_done_and_changed_inputs_are_refused_until_redo() {
        let (root, src, rec) = fixture("resume", &Spec::small());
        let out = root.join("out");
        let args = down_args(path_str(&rec), path_str(&src), path_str(&out));
        assert_eq!(rexl3(&args).status.code(), Some(0));
        let again = rexl3(&args);
        assert_eq!(again.status.code(), Some(0), "{}", text(&again.stderr));
        assert!(text(&again.stdout).contains("is done with these inputs"), "{}", text(&again.stdout));

        fx::edit_manifest(&rec, |m| m["note"] = json!("a changed manifest"));
        let changed = rexl3(&args);
        assert_eq!(changed.status.code(), Some(4), "{}", text(&changed.stderr));
        assert!(text(&changed.stderr).contains("input `record.json` changed"), "{}", text(&changed.stderr));

        let mut redo = args.clone();
        redo.push("--redo");
        let redone = rexl3(&redo);
        assert_eq!(redone.status.code(), Some(0), "{}", text(&redone.stderr));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn refusals_name_each_missing_file_and_bad_tensor_and_write_nothing() {
        let (root, src, rec) = fixture("refuse", &Spec::small());
        std::fs::remove_file(rec.join("layers/L02.safetensors")).expect("remove a layer file");
        let mut parts = fx::layer_parts(Dims::default(), &Spec::small(), 1, &[0, 1]);
        for p in parts.iter_mut() {
            if p.name == "e000.latent" {
                p.dtype = "F16";
                p.bytes.truncate(192 * 8 * 2);
            }
        }
        fx::write_file(&rec.join("layers/L01.safetensors"), &parts);
        let out = root.join("out");
        let o = rexl3(&down_args(path_str(&rec), path_str(&src), path_str(&out)));
        assert_eq!(o.status.code(), Some(4), "{}", text(&o.stderr));
        let err = text(&o.stderr);
        assert!(err.contains("missing file layers/L02.safetensors"), "{err}");
        assert!(err.contains("tensor `e000.latent` in layers/L01.safetensors is F16"), "{err}");
        assert!(!out.exists(), "a refused run writes nothing");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_manifest_whose_dimensions_disagree_with_the_config_is_refused_by_name() {
        let (root, src, rec) = fixture("dims", &Spec::small());
        fx::edit_manifest(&rec, |m| m["dims"]["hidden"] = json!(32));
        let out = root.join("out");
        let o = rexl3(&down_args(path_str(&rec), path_str(&src), path_str(&out)));
        assert_eq!(o.status.code(), Some(4), "{}", text(&o.stderr));
        assert!(text(&o.stderr).contains("dims.hidden is 32, the config has 16"), "{}", text(&o.stderr));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn the_gb10_core_encoder_is_refused_by_name_until_it_is_wired() {
        let (root, src, rec) = fixture("core", &Spec::small());
        let out = root.join("out");
        let args = [
            "--stage",
            "down-correction",
            "--record",
            path_str(&rec),
            "--source",
            path_str(&src),
            "--encoder",
            "core",
            "--out",
            path_str(&out),
        ];
        let o = rexl3(&args);
        assert_eq!(o.status.code(), Some(4), "{}", text(&o.stderr));
        assert!(text(&o.stderr).contains("the GB10 core encoder is not wired to refine yet"), "{}", text(&o.stderr));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn usage_errors_exit_two_and_name_the_argument() {
        let (root, src, rec) = fixture("usage", &Spec::small());
        let (r, s, o_dir) = (path_str(&rec), path_str(&src), root.join("out"));
        let o = path_str(&o_dir);
        let cases: Vec<(Vec<&str>, &str)> = vec![
            (vec!["--stage", "down-correction", "--record", r, "--source", s, "--out", o], "--encoder grid is required"),
            (vec!["--stage", "down-correction", "--source", s, "--encoder", "grid", "--out", o], "--record DIR and --source DIR"),
            (
                vec!["--stage", "no-such-stage", "--record", r, "--source", s, "--encoder", "grid", "--out", o],
                "--stage is one of",
            ),
            (
                vec!["--stage", "down-correction", "--record", r, "--source", s, "--encoder", "grid", "--layer", "x", "--out", o],
                "is not a layer number",
            ),
            (
                vec!["--stage", "head-refit", "--record", r, "--source", s, "--encoder", "grid", "--layer", "1", "--out", o],
                "--layer applies to down-correction only",
            ),
            (
                vec![
                    "--stage",
                    "down-correction",
                    "--record",
                    r,
                    "--source",
                    s,
                    "--encoder",
                    "grid",
                    "--swiglu-limit",
                    "high",
                    "--out",
                    o,
                ],
                "is not a number",
            ),
            (vec!["--stage", "down-correction", "--record", r, "--source", s, "--encoder", "grid"], "--out DIR is required"),
        ];
        for (args, want) in cases {
            let out = rexl3(&args);
            assert_eq!(out.status.code(), Some(2), "{args:?}: {}", text(&out.stderr));
            assert!(text(&out.stderr).contains(want), "{args:?}: {}", text(&out.stderr));
        }
        assert!(!o_dir.exists());
        std::fs::remove_dir_all(&root).ok();
    }
}
