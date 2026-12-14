//! `rexl3-quant scan`: the command line of [`super::scan`].

use super::args::{Args, Parsed};
use super::family::{adapter_for, ScanGroup};
use super::record::{self, Begin, Receipt, StageFail, StageRecord, StageResult};
use super::scan::{self, Backend, Floor, ScanInput};
use super::{fail, print, read_config, usage};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub const HELP: &str = "rexl3-quant scan: where a pack's loss comes from, by substituted group (KL attribution)

usage: rexl3-quant scan --rows ROWS.json --configs CONFIGS.json --out DIR
                        (--model DIR | --groups GROUPS.json) --backend files|python|served|host|tiny [backend options]
                        [--reference DIR] [--floor-logits DIR | --floor-table FLOOR.json] [--cache-form NAME]
                        [--control-tol X] [--dry-run] [--redo]

  --rows          development rows: [{id, kind, tokens (list or .npy), positions or stride}]
  --configs       {name: [selectors]}; CTRL: [] is required. A selector is a group (L5.routed_experts), a kind
                  (routed_experts, linears, head), a kind over layers (routed_experts@20-41) or an expert range
                  (L5.routed_experts[0:64])
  --model         the source model folder (its config.json names the family and its groups)
  --groups        the groups as a list [{name, kind, layer}] (emit.py writes one) for a family without an adapter here
  --reference     reference logits: DIR/<row>.npy or DIR/<row>/logits.npy (every position or the scored ones)
  --floor-logits  logits of the floor run (the reference in a second precision): damage is reported above it, and as
                  a multiple of it per kind, resampled jointly
  --floor-table   a floor table from `rexl3-quant floor`: damage as a multiple of its KL per kind

backends:
  files   --logits DIR           DIR/<config>/<row>.npy from any producer
  python  --tool DIR --adapter NAME --adapter-args FILE [--python BIN]
                                 runs DIR/emit.py (tools/quant_attribution) with that adapter, then reads its logits
  served  --logits DIR           DIR/<config>/<row>.json with prompt_logprobs: top-k KL only, labelled so
  host                           the family's host reference in this build
  tiny                           the synthetic family of the tool's tests (no --model needed)

writes DIR/report.json, DIR/report.md, DIR/receipt.json, DIR/stage.json.
exit 0 done, 1 failed, 2 usage, 3 the control failed, 4 refused.";

pub fn command(argv: impl Iterator<Item = String>) -> ExitCode {
    let a = match Args::parse(
        argv,
        &[
            "rows",
            "configs",
            "out",
            "model",
            "groups",
            "backend",
            "logits",
            "tool",
            "adapter",
            "adapter-args",
            "python",
            "reference",
            "floor-logits",
            "floor-table",
            "cache-form",
            "control-tol",
        ],
        &["dry-run", "redo"],
    ) {
        Ok(Parsed::Args(a)) => a,
        Ok(Parsed::Help) => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(e) => return usage("scan", HELP, &e),
    };
    match run(&a) {
        Ok(code) => code,
        Err(e) => fail(e),
    }
}

fn run(a: &Args) -> StageResult<ExitCode> {
    let need = |n: &str| a.need(n).map(PathBuf::from).map_err(StageFail::Failed);
    let (rows_p, configs_p, out) = (need("rows")?, need("configs")?, need("out")?);
    let backend_name = a.need("backend").map_err(StageFail::Failed)?.to_string();
    let rows = scan::load_rows(&rows_p)?;
    let mut tiny = (backend_name == "tiny").then(|| scan::Tiny::new(4, 16, 32, 0, 0.05));
    let (groups, family): (Vec<ScanGroup>, String) = if let Some(t) = &tiny {
        let f = t.family();
        (super::family::FamilyAdapter::scan_groups(&f), "tiny".into())
    } else if let Some(m) = a.get("model") {
        let f = adapter_for(&read_config(Path::new(m))?).map_err(|e| {
            StageFail::Refused(record::Refusal {
                stage: "scan".into(),
                missing: vec![e],
                remedy: "pass --groups GROUPS.json (emit.py writes the shared tool's adapter groups)".into(),
            })
        })?;
        (f.scan_groups(), f.family().to_string())
    } else if let Some(g) = a.get("groups") {
        let v: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(g)?)?;
        let gs = v
            .iter()
            .map(|x| ScanGroup {
                name: x["name"].as_str().unwrap_or("").into(),
                kind: x["kind"].as_str().unwrap_or("").into(),
                layer: x["layer"].as_u64().map(|l| l as usize),
            })
            .collect();
        (gs, "groups-file".into())
    } else {
        return Err(StageFail::Failed("--model DIR or --groups GROUPS.json is required (or --backend tiny)".into()));
    };
    let configs = scan::load_configs(&configs_p, &groups)?;
    let floor = match (a.get("floor-logits"), a.get("floor-table")) {
        (Some(_), Some(_)) => return Err(StageFail::Failed("give --floor-logits or --floor-table, not both".into())),
        (Some(d), None) => Floor::Logits(d.into()),
        (None, Some(t)) => Floor::table(Path::new(t))?,
        (None, None) => Floor::None,
    };
    let reference = match (a.get("reference"), &tiny) {
        (Some(r), _) => PathBuf::from(r),
        (None, Some(_)) => out.join("reference"),
        (None, None) => return Err(StageFail::Failed("--reference DIR is required".into())),
    };
    let positions: usize = rows.iter().map(|r| r.positions.len()).sum();
    if a.flag("dry-run") {
        let substituted: usize = configs.values().map(|s| s.len()).sum();
        print(&record::plan(
            "scan",
            &[rows_p.display().to_string(), configs_p.display().to_string(), reference.display().to_string()],
            &["report.json", "report.md", "receipt.json", "stage.json"]
                .iter()
                .map(|f| out.join(f).display().to_string())
                .collect::<Vec<_>>(),
            &[
                format!(
                    "{} rows, {positions} scored positions, {} configurations ({substituted} group substitutions in all)",
                    rows.len(),
                    configs.len()
                ),
                format!("backend {backend_name}: {} forwards of every row", configs.len()),
                "scoring holds one row's reference and run logits at a time (positions x vocab x 8 bytes each); the reference is read once per configuration".into(),
                "inputs are identified by the SHA-256 of their files (folders of logits are read once for it)".into(),
            ],
        ));
        return Ok(ExitCode::SUCCESS);
    }
    let mut paths: Vec<(&str, &Path)> = vec![("rows", &rows_p), ("configs", &configs_p)];
    if tiny.is_none() {
        paths.push(("reference", &reference));
    }
    let settings = vec![
        ("backend", backend_name.clone()),
        ("family", family.clone()),
        ("floor", a.get("floor-logits").or(a.get("floor-table")).unwrap_or("none").to_string()),
        ("cache_form", a.get("cache-form").unwrap_or("none").to_string()),
        ("logits", a.get("logits").unwrap_or("").to_string()),
        ("adapter", a.get("adapter").unwrap_or("").to_string()),
    ];
    let ins = record::inputs(&paths, &settings)?;
    let mut st = StageRecord::new("scan", ins.clone());
    if st.begin(&out, a.flag("redo"))? == Begin::AlreadyDone {
        println!("scan: {} is done with these inputs (pass --redo to run again)", out.display());
        return Ok(ExitCode::SUCCESS);
    }
    if let Some(t) = &tiny {
        t.write_reference(&rows, &reference)?;
    }
    let mut backend: Box<dyn Backend> = match backend_name.as_str() {
        "tiny" => Box::new(tiny.take().ok_or_else(|| StageFail::Failed("tiny".into()))?),
        "files" => Box::new(scan::Files(PathBuf::from(a.need("logits").map_err(StageFail::Failed)?))),
        "served" => Box::new(scan::Served(PathBuf::from(a.need("logits").map_err(StageFail::Failed)?))),
        "host" => Box::new(scan::Host { family: family.clone() }),
        "python" => Box::new(scan::Python {
            tool: PathBuf::from(a.get("tool").unwrap_or("tools/quant_attribution")),
            adapter: a.need("adapter").map_err(StageFail::Failed)?.into(),
            adapter_args: PathBuf::from(a.need("adapter-args").map_err(StageFail::Failed)?),
            rows: rows_p.clone(),
            configs: configs_p.clone(),
            out: out.join("logits"),
            python: a.get("python").unwrap_or("python3").into(),
        }),
        b => return Err(StageFail::Failed(format!("--backend `{b}`: files, python, served, host or tiny"))),
    };
    let control_tol = match a.get("control-tol") {
        Some(v) => Some(v.parse::<f64>().map_err(|_| StageFail::Failed(format!("--control-tol `{v}`")))?),
        None => None,
    };
    let input = ScanInput {
        groups: &groups,
        rows: &rows,
        configs: &configs,
        reference: &reference,
        floor: &floor,
        cache_form: a.get("cache-form"),
        control_tol,
    };
    let (rep, figures) = scan::run(&input, backend.as_mut())?;
    record::write_json(&out.join("report.json"), &rep)?;
    let md = scan::markdown(&rep);
    std::fs::write(out.join("report.md"), &md)?;
    let mut r = Receipt::new(
        "scan",
        &ins,
        json!({"backend": backend.name(), "family": family, "control": rep["control"], "control_ok": rep["control_ok"]}),
    );
    r.figures = figures;
    r.outputs.insert("report.json".into(), String::new());
    r.outputs.insert("report.md".into(), String::new());
    r.write(&out)?;
    st.finish(&out)?;
    print!("{md}");
    Ok(if rep["control_ok"] == true { ExitCode::SUCCESS } else { ExitCode::from(3) })
}
