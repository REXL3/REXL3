//! `rexl3-sage refine --stage down-correction|head-refit`: one stage over a flash record, in the `stages` build.
//!
//! Exit codes: 0 done (or already done with these inputs), 1 failed, 2 usage, 4 refused before anything is written.
//! A dry run checks the record, the config and the source, prints the plan, and writes nothing.

use super::answer;
use super::grid::GridEncoder;
use super::pass::{self, Pass, Shipped};
use super::record::FlashRecord;
use crate::commands::REFINE_HELP;
use gb_quant::advanced::args::Args;
use gb_quant::advanced::record::{sha256_bytes, write_json, Begin, Receipt, Refusal, StageFail, StageRecord, StageResult};
use gb_quant::advanced::{fail, print, usage};
use gb_quant::hy_v4_flash::layer::Encoder;
use gb_quant::hy_v4_flash::roles::Geometry;
use gb_quant::pack::{write_safetensors, Part};
use gb_quant::source::Source;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Runs `refine` with parsed arguments.
pub fn run(a: &Args) -> ExitCode {
    match run_inner(a) {
        Ok(code) => code,
        Err(e) => fail(e),
    }
}

fn refusal(missing: Vec<String>, remedy: &str) -> StageFail {
    StageFail::Refused(Refusal { stage: "refine".into(), missing, remedy: remedy.into() })
}

fn run_inner(a: &Args) -> StageResult<ExitCode> {
    let Some(stage) = a.get("stage") else {
        return Ok(usage("refine", REFINE_HELP, "--stage is required"));
    };
    if !matches!(stage, "down-correction" | "head-refit") {
        let (code, text) = answer(Some(stage));
        eprintln!("{text}");
        return Ok(ExitCode::from(code));
    }
    let (Some(record_dir), Some(source_dir)) = (a.get("record"), a.get("source")) else {
        return Ok(usage("refine", REFINE_HELP, "--record DIR and --source DIR are required"));
    };
    match a.get("encoder") {
        Some("grid") => {}
        Some("core") => {
            return Err(refusal(
                vec!["--encoder core: the GB10 core encoder is not wired to refine yet; it needs the layer's capture \
                     statistics, which a flash record does not carry"
                    .into()],
                "run and verify the pass with --encoder grid (CPU; its output is not a pack)",
            ))
        }
        Some(other) => return Ok(usage("refine", REFINE_HELP, &format!("--encoder `{other}`: grid or core"))),
        None => return Ok(usage("refine", REFINE_HELP, "--encoder grid is required")),
    }
    let mut chosen = Vec::new();
    for v in a.all("layer") {
        match v.parse::<usize>() {
            Ok(l) => chosen.push(l),
            Err(_) => return Ok(usage("refine", REFINE_HELP, &format!("--layer `{v}` is not a layer number"))),
        }
    }
    if stage == "head-refit" && !chosen.is_empty() {
        return Ok(usage("refine", REFINE_HELP, "--layer applies to down-correction only"));
    }
    let swiglu_flag = match a.get("swiglu-limit") {
        None => None,
        Some(v) => match v.parse::<f64>() {
            Ok(x) if x.is_finite() => Some(x),
            _ => return Ok(usage("refine", REFINE_HELP, &format!("--swiglu-limit `{v}` is not a number"))),
        },
    };

    let source = PathBuf::from(source_dir);
    let config_path = a.get("config").map_or_else(|| source.join("config.json"), PathBuf::from);
    let config_bytes = std::fs::read(&config_path)
        .map_err(|e| refusal(vec![format!("{}: {e}", config_path.display())], "the config is the model's config.json"))?;
    let config: Value = serde_json::from_slice(&config_bytes)
        .map_err(|e| refusal(vec![format!("config.json: {e}")], "the config is the model's config.json"))?;
    let config_sha = sha256_bytes(&config_bytes);
    let g = Geometry::from_config(&config).map_err(|e| refusal(vec![e], "the config is the model's config.json"))?;
    // the family's activation limit: the flag, else the config's `text_config.swiglu_limit` when it has one
    let swiglu = swiglu_flag.or_else(|| config["text_config"]["swiglu_limit"].as_f64());

    let record = FlashRecord::open(Path::new(record_dir), &g)?;
    let src = Source::open(&source)
        .map_err(|e| refusal(vec![format!("{}: {e}", source.display())], "the source must be a folder of safetensors files"))?;
    let layers = if stage == "down-correction" {
        let held = record.layers();
        chosen.sort_unstable();
        chosen.dedup();
        if chosen.is_empty() {
            held
        } else {
            let missing: Vec<String> =
                chosen.iter().filter(|l| !held.contains(*l)).map(|l| format!("layer {l} is not in the record")).collect();
            if !missing.is_empty() {
                return Err(refusal(missing, "choose layers the record holds (its manifest lists them)"));
            }
            chosen
        }
    } else {
        Vec::new()
    };
    pass::check_source(stage, &src, &g, &layers)?;

    if a.flag("dry-run") {
        print(&dry_run_report(stage, &record, &layers, &config_sha, swiglu));
        return Ok(ExitCode::SUCCESS);
    }
    let Some(out) = a.get("out").map(PathBuf::from) else {
        return Ok(usage("refine", REFINE_HELP, "--out DIR is required (or --dry-run)"));
    };

    let mut inputs = BTreeMap::new();
    inputs.insert("record.json".to_string(), record.manifest_sha256.clone());
    inputs.insert("config.json".to_string(), config_sha.clone());
    inputs.insert("source.tensors".to_string(), tensor_index_sha(&src));
    inputs.insert("stage".to_string(), stage.to_string());
    inputs.insert("encoder".to_string(), "grid".to_string());
    inputs.insert("layers".to_string(), layers.iter().map(usize::to_string).collect::<Vec<_>>().join(","));
    inputs.insert("swiglu_limit".to_string(), swiglu.map_or_else(|| "none".to_string(), |x| x.to_string()));
    let mut st = StageRecord::new(stage, inputs.clone());
    if st.begin(&out, a.flag("redo"))? == Begin::AlreadyDone {
        println!("refine: {} is done with these inputs (pass --redo to run again)", out.display());
        return Ok(ExitCode::SUCCESS);
    }

    let record_summary = record.summary();
    let pass = if stage == "down-correction" {
        pass::down_correction(record, &src, &g, &layers, swiglu)?
    } else {
        pass::head_refit(record, &src, &g)?
    };
    let doc = report(stage, record_summary, &config_sha, &g, swiglu, &pass);
    write_json(&out.join("refine.json"), &doc)?;
    write_shipped(&out.join("shipped.safetensors"), &pass.shipped)?;
    let mut receipt = Receipt::new(
        stage,
        &inputs,
        json!({"encoder": "grid", "layers": layers, "swiglu_limit": swiglu, "pack_compatible": false}),
    );
    receipt.tool = format!("rexl3-sage {}", env!("CARGO_PKG_VERSION"));
    receipt.figures = pass.figures;
    receipt.outputs.insert("refine.json".into(), String::new());
    receipt.outputs.insert("shipped.safetensors".into(), String::new());
    receipt.write(&out)?;
    st.finish(&out)?;
    print(&doc);
    Ok(ExitCode::SUCCESS)
}

/// SHA-256 over the source's tensor index (name, dtype, shape), sorted by name: the source's identity in the inputs.
fn tensor_index_sha(src: &Source) -> String {
    let mut index = String::new();
    for name in src.names() {
        let dtype = src.dtype(name).unwrap_or("");
        let shape = src.shape(name).map(<[usize]>::to_vec).unwrap_or_default();
        index.push_str(&format!("{name} {dtype} {shape:?}\n"));
    }
    sha256_bytes(index.as_bytes())
}

fn encoder_block() -> Value {
    json!({"name": "grid", "pack_compatible": false, "describe": GridEncoder.describe()})
}

fn report(stage: &str, record: Value, config_sha: &str, g: &Geometry, swiglu: Option<f64>, pass: &Pass) -> Value {
    json!({
        "schema": "rexl3.sage.refine.v1",
        "stage": stage,
        "status": "done",
        "encoder": encoder_block(),
        "record": record,
        "config": {
            "sha256": config_sha,
            "hidden": g.hidden,
            "latent": g.latent,
            "expert_inter": g.expert_inter,
            "experts": g.experts,
            "layers": g.layers(),
        },
        "swiglu_limit": swiglu,
        "decisions": pass.decisions,
        "summary": pass.summary,
        "shipped": {"file": "shipped.safetensors", "linears": pass.shipped.len()},
    })
}

fn dry_run_report(stage: &str, record: &FlashRecord, layers: &[usize], config_sha: &str, swiglu: Option<f64>) -> Value {
    let plan: Vec<Value> = layers.iter().map(|l| json!({"layer": l, "experts": record.experts_of(*l)})).collect();
    json!({
        "stage": stage,
        "dry_run": true,
        "status": "checked",
        "encoder": encoder_block(),
        "record": record.summary(),
        "config_sha256": config_sha,
        "swiglu_limit": swiglu,
        "plan": plan,
        "reads": ["record.json", "the record's listed files", "config.json", "the source's stacked expert tensors of the planned layers, or lm_head.weight"],
        "writes": ["OUT/refine.json", "OUT/shipped.safetensors", "OUT/receipt.json", "OUT/stage.json"],
        "cost": ["CPU only; no GPU is used. Each planned expert encodes its gate, up and down, then runs the held-out check in fp64 on the host."],
    })
}

/// The shipped encodes as one safetensors file: `KEY.suh`, `KEY.svh` (fp16) and `KEY.codes` (int16 `[k, n]`). These are
/// grid codes, not a pack's trellis.
fn write_shipped(path: &Path, shipped: &BTreeMap<String, Shipped>) -> StageResult<()> {
    let mut parts = Vec::with_capacity(shipped.len() * 3);
    for (key, s) in shipped {
        parts.push(Part::f16(format!("{key}.suh"), vec![s.k], &s.enc.suh));
        parts.push(Part::f16(format!("{key}.svh"), vec![s.n], &s.enc.svh));
        parts.push(Part::i16(format!("{key}.codes"), vec![s.k, s.n], &s.enc.trellis));
    }
    let mut meta = Map::new();
    meta.insert("encoder".into(), json!("grid"));
    meta.insert("pack_compatible".into(), json!("false"));
    write_safetensors(path, &parts, Some(meta))?;
    Ok(())
}
