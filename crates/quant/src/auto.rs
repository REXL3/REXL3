//! The guided pipeline, `rexl3-quant auto`: from a source checkpoint (a folder, or a Hugging Face id it fetches) to a validated
//! pack, and, with `--launcher BUNDLE`, to a pack the launcher serves.
//!
//! Every stage is a command a user can run by hand (`docs/QUANTIZE_TO_SERVE.md`): this binary's own `inventory`, `capture`,
//! `allocation`, `encode`, `pack` and `validate`, the serving binary's `--pack-layout` and `--capabilities`, the generic
//! capture's Python tool, `hf download`, and the launcher's `local add`. The walker adds what a user would otherwise do by
//! hand: it derives each stage's arguments from the work folder, checks disk and memory before a stage, keeps a record of each
//! finished stage, and on a rerun skips every stage whose record still matches its inputs, so a stopped run continues where
//! it stopped. Long stages (capture, encode) also resume inside themselves.
//!
//! The work folder:
//! - `auto.json` (`rexl3.auto.v1`): the settings of the run. A rerun with other settings is refused, with the differences
//!   named, unless they only change stages that have not finished ([`check_settings`]): each setting takes effect from one
//!   stage on, and a change is refused when that stage or a later one has a record.
//! - `reference/<id>.safetensors`: the KL check's reference logits, named by the identities of the source checkpoint, the
//!   held-out rows and the device it ran on, so changed held-out text or a changed source gets a reference of its own instead
//!   of the earlier one.
//! - `stages/<name>.json` (`rexl3.auto-stage.v1`): one record per finished stage: its command, the identities of its inputs,
//!   its exit, its wall time and its outputs. Records are keyed by stage and `shard` (`0/1` on one node), so a multi-node
//!   runner can add shards without a new format.
//! - `logs/<name>.log`: each stage's own output.
//!
//! Choices are parameters with defaults; a terminal gets a prompt for each one that was not given, and a run without a
//! terminal uses the defaults (and needs `--yes` to start).

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const SCHEMA: &str = "rexl3.auto.v1";
pub const STAGE_SCHEMA: &str = "rexl3.auto-stage.v1";

/// The widths a run uses when `--widths` is not given: the MiniCPM-V-4.7 proof pack's (a preset, not a measured optimum;
/// the public tier's defaults are an open maintainer decision and replace this value only).
pub const DEFAULT_WIDTHS: &str = "expert=6,attention=8,shared_expert=8,head=6";
/// The rows a run builds from text when `--rows` is not given.
pub const DEFAULT_CALIB_ROWS: usize = 128;
pub const DEFAULT_HELDOUT_ROWS: usize = 16;
pub const DEFAULT_COLS: usize = 2048;
/// MemAvailable below which a GPU stage does not start, GiB.
pub const MEM_FLOOR_GIB: f64 = 10.0;

/// Where calibration and held-out rows come from.
#[derive(Clone, Debug, PartialEq)]
pub enum Rows {
    /// Rows files the user made (`input_ids` I64 `[rows, cols]`, optional `lengths`).
    Files { calib: PathBuf, heldout: PathBuf },
    /// Text files, tokenized with the source's own tokenizer into rows of `cols` tokens.
    Text { calib: PathBuf, heldout: PathBuf, calib_rows: usize, heldout_rows: usize, cols: usize },
}

/// How the capture runs: the family's built-in reference in this binary, or the transformers-based tool.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Route {
    /// From the serving binary's capability export for the family.
    Auto,
    Rust,
    Generic,
}

/// The settings of one run (`auto.json`).
#[derive(Clone, Debug)]
pub struct Settings {
    /// A local source folder, or `None` when `hf_id` is fetched into `WORK/source`.
    pub model: Option<PathBuf>,
    pub hf_id: Option<String>,
    pub revision: Option<String>,
    pub work: PathBuf,
    pub serve: PathBuf,
    pub quant: PathBuf,
    pub name: String,
    pub widths: String,
    pub rows: Rows,
    pub route: Route,
    /// `identity` or `refuse` for a linear the capture has no statistic for (`encode --missing-statistic`).
    pub missing_statistic: String,
    pub python: String,
    pub hf_bin: String,
    /// The `tools/generic_capture` folder (capture.py, kl_check.py).
    pub tools: Option<PathBuf>,
    pub kl_device: String,
    pub no_kl: Option<String>,
    pub launcher: Option<PathBuf>,
    pub port: u16,
}

impl Settings {
    pub fn source(&self) -> PathBuf {
        self.model.clone().unwrap_or_else(|| self.work.join("source"))
    }

    pub fn pack_dir(&self) -> PathBuf {
        let name = if self.name.ends_with(crate::PACK_SUFFIX) {
            self.name.clone()
        } else {
            format!("{}{}", self.name, crate::PACK_SUFFIX)
        };
        self.work.join("packs").join(name)
    }

    pub fn to_json(&self) -> Value {
        let rows = match &self.rows {
            Rows::Files { calib, heldout } => json!({"files": {"calib": calib, "heldout": heldout}}),
            Rows::Text { calib, heldout, calib_rows, heldout_rows, cols } => json!({"text": {
                "calib": calib, "heldout": heldout, "calib_rows": calib_rows, "heldout_rows": heldout_rows, "cols": cols}}),
        };
        json!({
            "schema": SCHEMA,
            "model": self.model, "hf_id": self.hf_id, "revision": self.revision,
            "serve": self.serve, "name": self.name, "widths": self.widths, "rows": rows,
            "route": format!("{:?}", self.route).to_lowercase(), "missing_statistic": self.missing_statistic,
            "python": self.python, "tools": self.tools, "kl_device": self.kl_device, "no_kl": self.no_kl,
            "launcher": self.launcher, "port": self.port,
        })
    }
}

/// Refuses a pack name that is not one folder name: empty, `.` or `..`, or holding a path separator (it would place the pack
/// outside `WORK/packs`).
pub fn check_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\']) {
        return Err(format!(
            "auto: --name `{name}` is not a folder name: give one name, not empty, `.` or `..`, without `/` or `\\`"
        ));
    }
    Ok(())
}

/// The stages in their order, `fetch` first (a run without `--hf` has no fetch, and one without `--launcher` no
/// serve-record).
pub const STAGES: [&str; 12] = [
    "fetch",
    "inventory",
    "layout",
    "capabilities",
    "rows",
    "capture",
    "allocation",
    "encode",
    "pack-check",
    "pack",
    "validate",
    "serve-record",
];

/// The first stage a setting of `auto.json` changes; that stage and every later one depend on it. A key this table does not
/// name changes every stage.
pub fn first_stage_of(key: &str) -> &'static str {
    match key {
        "serve" => "layout",
        "rows" | "python" => "rows",
        "route" | "tools" => "capture",
        "widths" => "allocation",
        "missing_statistic" => "encode",
        "name" => "pack-check",
        "kl_device" | "no_kl" | "port" => "validate",
        "launcher" => "serve-record",
        // model, hf_id, revision, schema and anything new: the source, so every stage
        _ => "fetch",
    }
}

/// Compares `st` with the work folder's `auto.json`, if there is one. A setting that differs is allowed only when the stage it
/// first changes and every later stage have no record yet; otherwise the run is refused with each such setting, its old and
/// new value, and the finished stages it would change.
pub fn check_settings(st: &Settings) -> Result<(), String> {
    let path = st.work.join("auto.json");
    let text = match std::fs::read(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let old: Value = serde_json::from_slice(&text)
        .map_err(|e| format!("{}: {e} (the settings of the earlier run cannot be read; use a new --work)", path.display()))?;
    let new = st.to_json();
    let empty = serde_json::Map::new();
    let (o, n) = (old.as_object().unwrap_or(&empty), new.as_object().unwrap_or(&empty));
    let keys: std::collections::BTreeSet<&String> = o.keys().chain(n.keys()).collect();
    let mut refused = Vec::new();
    for k in keys {
        let (was, now) = (o.get(k).unwrap_or(&Value::Null), n.get(k).unwrap_or(&Value::Null));
        if was == now {
            continue;
        }
        let from = STAGES.iter().position(|x| *x == first_stage_of(k)).unwrap_or(0);
        let finished: Vec<&str> =
            STAGES[from..].iter().copied().filter(|x| st.work.join("stages").join(format!("{x}.json")).is_file()).collect();
        if !finished.is_empty() {
            refused.push(format!(
                "{k}: was {was}, now {now}; it changes {} and later, and {} finished",
                STAGES[from],
                finished.join(", ")
            ));
        }
    }
    if refused.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{} was started with other settings, and the change would redo finished stages:\n  {}\nRun again with the earlier \
         settings (in {}), use a new --work, or remove the records under {} of the stages to redo.",
        st.work.display(),
        refused.join("\n  "),
        path.display(),
        st.work.join("stages").display()
    ))
}

/// The KL check's reference for this source, these held-out rows and this device: `WORK/reference/<id>.safetensors`, `<id>`
/// from their identities ([`identity`]). Before the rows exist the id is `pending` (the plan is rebuilt before each stage).
pub fn reference_path(st: &Settings, heldout: &Path) -> PathBuf {
    let id = match (identity(&st.source()), identity(heldout)) {
        (Ok(m), Ok(r)) => {
            let h = sha256_bytes(format!("model {m}\nrows {r}\ndevice {}\n", st.kl_device).as_bytes());
            h["sha256:".len()..].chars().take(16).collect::<String>()
        }
        _ => "pending".into(),
    };
    st.work.join("reference").join(format!("{id}.safetensors"))
}

/// One stage: a command, where its standard output goes, what it reads and writes.
#[derive(Clone, Debug)]
pub struct Stage {
    pub name: &'static str,
    pub title: String,
    pub argv: Vec<String>,
    /// A file that receives the command's standard output (`--pack-layout`, `--capabilities`), else the log.
    pub stdout: Option<PathBuf>,
    /// Files whose identity keys the record (the stage is redone when one changes).
    pub inputs: Vec<PathBuf>,
    /// What must exist after a successful run (a record without it is stale).
    pub outputs: Vec<PathBuf>,
    pub gpu: bool,
    /// Bytes the stage is expected to add on the work folder's disk.
    pub disk_bytes: u64,
}

/// Something that runs a stage's command and returns its exit code (the real one spawns it; tests record it).
pub trait Runner {
    fn run(&mut self, stage: &Stage, log: &Path) -> Result<i32, String>;
}

pub struct ProcessRunner;

impl Runner for ProcessRunner {
    fn run(&mut self, stage: &Stage, log: &Path) -> Result<i32, String> {
        let log_file = std::fs::File::create(log).map_err(|e| format!("{}: {e}", log.display()))?;
        let stdout: std::process::Stdio = match &stage.stdout {
            Some(p) => std::fs::File::create(p).map_err(|e| format!("{}: {e}", p.display()))?.into(),
            None => log_file.try_clone().map_err(|e| e.to_string())?.into(),
        };
        let status = std::process::Command::new(&stage.argv[0])
            .args(&stage.argv[1..])
            .stdin(std::process::Stdio::null())
            .stdout(stdout)
            .stderr(log_file)
            .status()
            .map_err(|e| format!("cannot run {}: {e}", stage.argv[0]))?;
        Ok(status.code().unwrap_or(128 + 9))
    }
}

fn s(p: &Path) -> String {
    p.display().to_string()
}

fn sha256_bytes(b: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(b))
}

/// A file's identity: its SHA-256 (small files), or, for a source checkpoint folder, the hashes of `config.json` and the
/// safetensors index plus every shard's name and size (reading 70 GB to key a record would cost more than the stage).
pub fn identity(path: &Path) -> Result<String, String> {
    if path.is_dir() {
        let mut parts = Vec::new();
        for small in ["config.json", "model.safetensors.index.json"] {
            let p = path.join(small);
            if p.is_file() {
                parts.push(format!("{small} {}", sha256_bytes(&std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?)));
            }
        }
        let mut shards: Vec<(String, u64)> = std::fs::read_dir(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
            .filter_map(|e| Some((e.file_name().to_string_lossy().into_owned(), e.metadata().ok()?.len())))
            .collect();
        shards.sort();
        for (n, len) in shards {
            parts.push(format!("{n} {len}"));
        }
        return Ok(sha256_bytes(parts.join("\n").as_bytes()));
    }
    Ok(sha256_bytes(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?))
}

/// The decoder layer count the built-in capture needs (`num_hidden_layers`, top level or in the text section).
pub fn decoder_layers(config: &Value) -> Option<u64> {
    [Some(config), config.get("text_config"), config.get("llm_config"), config.get("language_config")]
        .into_iter()
        .flatten()
        .find_map(|c| c.get("num_hidden_layers").and_then(Value::as_u64))
}

/// Total bytes of the source's safetensors shards (0 before the fetch).
pub fn source_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
                .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                .sum()
        })
        .unwrap_or(0)
}

const ROWS_SCRIPT: &str = r#"import sys, numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from safetensors.numpy import save_file
src, out, cols = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
tok = Tokenizer.from_file(str(src / "tokenizer.json"))
def rows(text_file, n):
    ids = tok.encode(Path(text_file).read_text()).ids
    got = [ids[i:i + cols] for i in range(0, len(ids) - cols + 1, cols)][:n]
    if len(got) < n:
        sys.exit("%s: only %d rows of %d tokens; %d are needed: add text" % (text_file, len(got), cols, n))
    return {"input_ids": np.array(got, dtype=np.int64), "lengths": np.full(n, cols, dtype=np.int64)}
out.mkdir(parents=True, exist_ok=True)
save_file(rows(sys.argv[4], int(sys.argv[5])), str(out / "calib.safetensors"))
save_file(rows(sys.argv[6], int(sys.argv[7])), str(out / "heldout.safetensors"))
"#;

/// The stages of a run, in order. `family` and `route` come from the layout and capability stages, so the plan is built in
/// two steps: `plan(s, None)` before they ran (capture shown as pending), `plan(s, Some(..))` after.
pub fn plan(st: &Settings, resolved: Option<(&str, Route, u64)>) -> Vec<Stage> {
    let w = &st.work;
    let src = st.source();
    let q = s(&st.quant);
    let bytes = source_bytes(&src);
    let frac = |f: f64| (bytes as f64 * f) as u64;
    let mut v = Vec::new();
    if let Some(id) = &st.hf_id {
        let mut argv = vec![st.hf_bin.clone(), "download".into(), id.clone(), "--local-dir".into(), s(&src)];
        if let Some(r) = &st.revision {
            argv.extend(["--revision".into(), r.clone()]);
        }
        v.push(Stage {
            name: "fetch",
            title: format!("fetch {id} from Hugging Face"),
            argv,
            stdout: None,
            inputs: vec![],
            outputs: vec![src.join("config.json")],
            gpu: false,
            disk_bytes: 0,
        });
    }
    let inv = w.join("inventory.json");
    let layout = w.join("layout.json");
    let caps = w.join("capabilities.json");
    v.push(Stage {
        name: "inventory",
        title: "list the linear layers to quantize".into(),
        argv: vec![q.clone(), "inventory".into(), "--model".into(), s(&src), "--out".into(), s(&inv)],
        stdout: None,
        inputs: vec![src.clone()],
        outputs: vec![inv.clone()],
        gpu: false,
        disk_bytes: 0,
    });
    v.push(Stage {
        name: "layout",
        title: "ask the engine for the family's pack layout".into(),
        argv: vec![s(&st.serve), "--pack-layout".into(), "--model".into(), s(&src)],
        stdout: Some(layout.clone()),
        inputs: vec![src.clone(), st.serve.clone()],
        outputs: vec![layout.clone()],
        gpu: false,
        disk_bytes: 0,
    });
    let family = resolved.map(|r| r.0.to_string()).unwrap_or_else(|| "<family from the layout>".into());
    v.push(Stage {
        name: "capabilities",
        title: "ask the engine how the family is captured and served".into(),
        argv: vec![s(&st.serve), "--capabilities".into(), "--family".into(), family],
        stdout: Some(caps.clone()),
        inputs: vec![layout.clone(), st.serve.clone()],
        outputs: vec![caps.clone()],
        gpu: false,
        disk_bytes: 0,
    });
    let rows_dir = w.join("rows");
    let (calib, heldout) = match &st.rows {
        Rows::Files { calib, heldout } => (calib.clone(), heldout.clone()),
        Rows::Text { calib, heldout, calib_rows, heldout_rows, cols } => {
            v.push(Stage {
                name: "rows",
                title: format!(
                    "tokenize the text into {calib_rows} calibration and {heldout_rows} held-out rows of {cols} tokens"
                ),
                argv: vec![
                    st.python.clone(),
                    "-c".into(),
                    ROWS_SCRIPT.into(),
                    s(&src),
                    s(&rows_dir),
                    cols.to_string(),
                    s(calib),
                    calib_rows.to_string(),
                    s(heldout),
                    heldout_rows.to_string(),
                ],
                stdout: None,
                inputs: vec![src.clone(), calib.clone(), heldout.clone()],
                outputs: vec![rows_dir.join("calib.safetensors"), rows_dir.join("heldout.safetensors")],
                gpu: false,
                disk_bytes: 0,
            });
            (rows_dir.join("calib.safetensors"), rows_dir.join("heldout.safetensors"))
        }
    };
    let capture = w.join("capture");
    let tools = st.tools.clone().unwrap_or_else(|| PathBuf::from("tools/generic_capture"));
    let capture_argv = match resolved {
        Some((_, Route::Rust, layers)) => {
            let (cr, cc) = match &st.rows {
                Rows::Text { calib_rows, cols, .. } => (*calib_rows, *cols),
                _ => (DEFAULT_CALIB_ROWS, DEFAULT_COLS),
            };
            vec![
                q.clone(),
                "capture".into(),
                "--model".into(),
                s(&src),
                "--rows".into(),
                s(&calib),
                "--out".into(),
                s(&capture),
                "--layers".into(),
                layers.to_string(),
                "--cal-rows".into(),
                cr.to_string(),
                "--cal-cols".into(),
                cc.to_string(),
            ]
        }
        Some((_, _, _)) => vec![
            st.python.clone(),
            s(&tools.join("capture.py")),
            "--model".into(),
            s(&src),
            "--inventory".into(),
            s(&inv),
            "--rows".into(),
            s(&calib),
            "--out".into(),
            s(&capture),
        ],
        None => vec!["<the family's capture route, from the capabilities stage>".into()],
    };
    v.push(Stage {
        name: "capture",
        title: "capture the calibration statistics".into(),
        argv: capture_argv,
        stdout: None,
        inputs: vec![src.clone(), calib.clone(), inv.clone()],
        outputs: vec![capture.clone()],
        gpu: true,
        disk_bytes: frac(0.25),
    });
    let alloc = w.join("allocation.json");
    v.push(Stage {
        name: "allocation",
        title: format!("give each role its width ({})", st.widths),
        argv: vec![
            q.clone(),
            "allocation".into(),
            "--inventory".into(),
            s(&inv),
            "--widths".into(),
            st.widths.clone(),
            "--out".into(),
            s(&alloc),
        ],
        stdout: None,
        inputs: vec![inv.clone()],
        outputs: vec![alloc.clone()],
        gpu: false,
        disk_bytes: 0,
    });
    let parts = w.join("parts");
    v.push(Stage {
        name: "encode",
        title: "encode every allocated linear".into(),
        argv: vec![
            q.clone(),
            "encode".into(),
            "--model".into(),
            s(&src),
            "--inventory".into(),
            s(&inv),
            "--allocation".into(),
            s(&alloc),
            "--capture".into(),
            s(&capture),
            "--out".into(),
            s(&parts),
            "--missing-statistic".into(),
            st.missing_statistic.clone(),
        ],
        stdout: None,
        inputs: vec![src.clone(), inv.clone(), alloc.clone()],
        outputs: vec![parts.join("encode.json")],
        gpu: true,
        disk_bytes: frac(0.40),
    });
    let packs = w.join("packs");
    let pack_argv = |check: bool| {
        let mut a = vec![
            q.clone(),
            "pack".into(),
            "--model".into(),
            s(&src),
            "--layout".into(),
            s(&layout),
            "--parts".into(),
            s(&parts),
            "--out".into(),
            s(&packs),
            "--name".into(),
            st.name.clone(),
        ];
        if check {
            a.push("--check-only".into());
        }
        a
    };
    v.push(Stage {
        name: "pack-check",
        title: "check that every declared tensor can be written".into(),
        argv: pack_argv(true),
        stdout: None,
        inputs: vec![layout.clone(), parts.join("encode.json")],
        outputs: vec![],
        gpu: false,
        disk_bytes: 0,
    });
    let pack = st.pack_dir();
    v.push(Stage {
        name: "pack",
        title: format!("write the pack {}", pack.file_name().unwrap_or_default().to_string_lossy()),
        argv: pack_argv(false),
        stdout: None,
        inputs: vec![layout.clone(), parts.join("encode.json")],
        outputs: vec![pack.join("rexl3-pack.json")],
        gpu: false,
        disk_bytes: frac(0.45),
    });
    let val = w.join("validate");
    let mut va = vec![
        q.clone(),
        "validate".into(),
        "--pack".into(),
        s(&pack),
        "--serve".into(),
        s(&st.serve),
        "--out".into(),
        s(&val),
        "--port".into(),
        st.port.to_string(),
    ];
    match &st.no_kl {
        Some(reason) => va.extend(["--no-kl".into(), reason.clone()]),
        None => va.extend([
            "--model".into(),
            s(&src),
            "--inventory".into(),
            s(&inv),
            "--rows".into(),
            s(&heldout),
            "--reference".into(),
            s(&reference_path(st, &heldout)),
            "--kl-check".into(),
            s(&tools.join("kl_check.py")),
            "--python".into(),
            st.python.clone(),
            "--kl-device".into(),
            st.kl_device.clone(),
        ]),
    }
    v.push(Stage {
        name: "validate",
        title: "measure the pack's quality, serve it once and write its receipt and plan".into(),
        argv: va,
        stdout: None,
        // the source too: the KL check's reference is made from it
        inputs: vec![pack.join("rexl3-pack.json"), heldout.clone(), st.serve.clone(), src.clone()],
        outputs: vec![pack.join("rexl3-local-validation.json"), val.join("local-plan.json")],
        gpu: true,
        disk_bytes: if st.no_kl.is_some() { 0 } else { frac(1.0) },
    });
    if let Some(bundle) = &st.launcher {
        let local = st.pack_dir().file_name().unwrap_or_default().to_string_lossy().to_lowercase();
        v.push(Stage {
            name: "serve-record",
            title: "record the pack with the launcher (local add)".into(),
            argv: vec![
                s(&bundle.join("launch.sh")),
                "local".into(),
                "add".into(),
                s(&pack),
                "--plan".into(),
                s(&val.join("local-plan.json")),
                "--name".into(),
                local,
            ],
            stdout: None,
            inputs: vec![pack.join("rexl3-local-validation.json"), val.join("local-plan.json")],
            outputs: vec![],
            gpu: false,
            disk_bytes: 0,
        });
    }
    v
}

/// The record key of a stage: its command and the identities of its inputs (missing inputs make it unkeyable).
pub fn stage_key(stage: &Stage) -> Result<BTreeMap<String, String>, String> {
    let mut k = BTreeMap::new();
    k.insert("argv".into(), sha256_bytes(stage.argv.join("\0").as_bytes()));
    for p in &stage.inputs {
        k.insert(s(p), identity(p)?);
    }
    Ok(k)
}

fn record_path(work: &Path, stage: &Stage) -> PathBuf {
    work.join("stages").join(format!("{}.json", stage.name))
}

/// Whether a finished record still covers the stage: same command, same inputs, outputs present.
pub fn done(work: &Path, stage: &Stage) -> bool {
    let Ok(text) = std::fs::read(record_path(work, stage)) else { return false };
    let Ok(rec) = serde_json::from_slice::<Value>(&text) else { return false };
    let Ok(key) = stage_key(stage) else { return false };
    rec["schema"] == STAGE_SCHEMA
        && rec["exit"] == 0
        && rec["key"] == serde_json::to_value(&key).unwrap_or(Value::Null)
        && stage.outputs.iter().all(|o| o.exists())
}

fn write_json(path: &Path, v: &Value) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(v).expect("json") + "\n").map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Free bytes on the filesystem holding `dir`, for an unprivileged user (`statvfs`: `f_bavail` blocks of `f_frsize` bytes);
/// `None` when the platform does not report them.
#[cfg(unix)]
pub fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: `statvfs` is plain old data, so all-zero is a valid value; the call only writes into it.
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c` is a NUL-terminated path and `st` is a valid, writable `statvfs` of the platform's own layout.
    if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
        return None;
    }
    // the field types differ by platform (u32 or u64)
    #[allow(clippy::unnecessary_cast, clippy::useless_conversion)]
    (st.f_bavail as u64).checked_mul(st.f_frsize as u64)
}

#[cfg(not(unix))]
pub fn free_bytes(_dir: &Path) -> Option<u64> {
    None
}

pub fn mem_available_gib() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1048576.0)
}

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
}

/// The checks before a stage starts: disk for what it adds, and memory for a GPU stage. Both numbers are printed.
pub trait Host {
    fn free_bytes(&self, dir: &Path) -> Option<u64>;
    fn mem_available_gib(&self) -> Option<f64>;
}

pub struct RealHost;

impl Host for RealHost {
    fn free_bytes(&self, dir: &Path) -> Option<u64> {
        free_bytes(dir)
    }
    fn mem_available_gib(&self) -> Option<f64> {
        mem_available_gib()
    }
}

/// Returns the line to print and the record of what was found (`"unknown"` for a figure the host does not report). A stage
/// that adds bytes needs the free space known and enough of it; a GPU stage needs MemAvailable known and above the floor.
pub fn preflight(stage: &Stage, work: &Path, host: &dyn Host) -> Result<(String, Value), String> {
    let mut said = Vec::new();
    let free = host.free_bytes(work);
    let mem = host.mem_available_gib();
    if stage.disk_bytes > 0 {
        match free {
            Some(free) if free < stage.disk_bytes => {
                return Err(format!(
                    "{}: needs about {} on the work folder's disk and {} is free: free space, or move --work, then run again",
                    stage.name,
                    gib(stage.disk_bytes),
                    gib(free)
                ))
            }
            Some(free) => said.push(format!("disk: needs about {}, {} free", gib(stage.disk_bytes), gib(free))),
            None => {
                return Err(format!(
                    "{}: needs about {} on the work folder's disk, and this host does not report the free space of {}: \
                     not started",
                    stage.name,
                    gib(stage.disk_bytes),
                    work.display()
                ))
            }
        }
    }
    if stage.gpu {
        match mem {
            Some(m) if m < MEM_FLOOR_GIB => {
                return Err(format!(
                    "{}: {m:.1} GiB of memory is available, under the {MEM_FLOOR_GIB} GiB floor: stop other work, then run again",
                    stage.name
                ))
            }
            Some(m) => said.push(format!("memory: {m:.1} GiB available")),
            None => {
                return Err(format!(
                    "{}: this host does not report MemAvailable (/proc/meminfo), so the {MEM_FLOOR_GIB} GiB floor of a GPU \
                     stage cannot be checked: not started",
                    stage.name
                ))
            }
        }
    }
    let rec = json!({
        "disk_needed_bytes": stage.disk_bytes,
        "disk_free_bytes": free.map_or(json!("unknown"), |f| json!(f)),
        "mem_available_gib": mem.map_or(json!("unknown"), |m| json!(m)),
        "mem_floor_gib": stage.gpu.then_some(MEM_FLOOR_GIB),
    });
    Ok((said.join("; "), rec))
}

/// The family and capture route the layout and capability stages report, and the decoder layer count.
pub fn resolve(st: &Settings) -> Result<(String, Route, u64), String> {
    let layout: Value =
        serde_json::from_slice(&std::fs::read(st.work.join("layout.json")).map_err(|e| format!("layout.json: {e}"))?)
            .map_err(|e| format!("layout.json: {e}"))?;
    let family = layout["family"].as_str().ok_or("layout.json names no family")?.to_string();
    let caps_path = st.work.join("capabilities.json");
    let route = match st.route {
        Route::Auto if caps_path.exists() => {
            let caps: Value = serde_json::from_slice(&std::fs::read(&caps_path).map_err(|e| e.to_string())?)
                .map_err(|e| format!("capabilities.json: {e}"))?;
            let c = match caps.get("families") {
                Some(fams) => fams.get(&family).cloned().ok_or_else(|| {
                    format!("capabilities.json lists no family `{family}` (the layout's family): this serving binary does not describe it")
                })?,
                None => caps,
            };
            if let Some(f) = c.get("family").and_then(Value::as_str).filter(|f| *f != family) {
                return Err(format!("capabilities.json describes family `{f}`, and the layout names `{family}`"));
            }
            match c["capture"]["route"].as_str() {
                Some("rust") => Route::Rust,
                Some("generic") => Route::Generic,
                Some("none") => {
                    return Err(format!(
                        "family `{family}` has no capture route in this build ({}); --capture-route generic runs the \
                         transformers-based capture instead",
                        c["capture"]["reason"].as_str().unwrap_or("no reason given")
                    ))
                }
                Some(o) => {
                    return Err(format!(
                        "family `{family}`: capture route `{o}` is not one this rexl3-quant runs (rust or generic)"
                    ))
                }
                None => return Err(format!("capabilities.json names no capture route for family `{family}`")),
            }
        }
        // before the capability stage has run: only its own command needs the family, and the route is resolved again after it
        Route::Auto => Route::Generic,
        r => r,
    };
    let config: Value =
        serde_json::from_slice(&std::fs::read(st.source().join("config.json")).map_err(|e| format!("config.json: {e}"))?)
            .map_err(|e| format!("config.json: {e}"))?;
    let layers = decoder_layers(&config).ok_or("config.json gives no num_hidden_layers")?;
    Ok((family, route, layers))
}

/// Run every stage not yet covered by its record. `say` gets the progress lines. Returns the stages run.
pub fn run(
    st: &Settings,
    runner: &mut dyn Runner,
    host: &dyn Host,
    say: &mut dyn FnMut(&str),
) -> Result<Vec<&'static str>, String> {
    check_name(&st.name)?;
    check_settings(st)?;
    // the KL check writes its reference into WORK/reference and does not make the folder
    for dir in ["logs", "reference"] {
        std::fs::create_dir_all(st.work.join(dir)).map_err(|e| format!("{}: {e}", st.work.display()))?;
    }
    write_json(&st.work.join("auto.json"), &st.to_json())?;
    let began = Instant::now();
    let mut ran = Vec::new();
    let mut resolved: Option<(String, Route, u64)> = None;
    let mut i = 0;
    loop {
        let stages = plan(st, resolved.as_ref().map(|(f, r, l)| (f.as_str(), *r, *l)));
        let Some(stage) = stages.get(i).cloned() else { break };
        let n = stages.len();
        if (stage.name == "capabilities" || stage.name == "capture") && resolved.is_none() {
            // the layout has run: rebuild the plan with the family it names
            resolved = Some(resolve(st)?);
            continue;
        }
        let head = format!("[{:>7.1} s] [{}/{n}] {}", began.elapsed().as_secs_f64(), i + 1, stage.name);
        if done(&st.work, &stage) {
            say(&format!("{head}: done before (its record matches), skipped"));
            if stage.name == "capabilities" {
                resolved = Some(resolve(st)?);
            }
            i += 1;
            continue;
        }
        let (checks, host_rec) = preflight(&stage, &st.work, host)?;
        say(&format!("{head}: {}{}", stage.title, if checks.is_empty() { String::new() } else { format!(" ({checks})") }));
        let key = stage_key(&stage).ok();
        let log = st.work.join("logs").join(format!("{}.log", stage.name));
        let t0 = Instant::now();
        let code = runner.run(&stage, &log)?;
        let secs = t0.elapsed().as_secs_f64();
        let rec = json!({"schema": STAGE_SCHEMA, "stage": stage.name, "shard": "0/1", "argv": stage.argv, "key": key, "exit": code,
            "seconds": secs, "log": log, "outputs": stage.outputs, "preflight": host_rec});
        if code != 0 {
            write_json(&st.work.join("stages").join(format!("{}.failed.json", stage.name)), &rec)?;
            let tail = std::fs::read_to_string(&log).unwrap_or_default();
            let last: Vec<&str> = tail.lines().filter(|l| !l.trim().is_empty()).collect();
            let last = last.iter().rev().take(5).rev().cloned().collect::<Vec<_>>().join("\n  ");
            let next = if stage.name == "layout" {
                "This engine declares no pack layout for the model's family, so a pack made from it could not be served; nothing more was run."
            } else {
                "Run the same command again to continue from this stage."
            };
            return Err(format!(
                "{} exited with {code} after {secs:.1} s; its log is {}{}\n{next}",
                stage.name,
                log.display(),
                if last.is_empty() { String::new() } else { format!(":\n  {last}") }
            ));
        }
        let missing: Vec<String> = stage.outputs.iter().filter(|o| !o.exists()).map(|o| s(o)).collect();
        if !missing.is_empty() {
            return Err(format!(
                "{} exited 0 but did not write {}; its log is {}",
                stage.name,
                missing.join(", "),
                log.display()
            ));
        }
        // keyed after the run: a stage whose inputs it wrote itself (fetch) is keyed by what it left
        write_json(
            &record_path(&st.work, &stage),
            &json!({"schema": STAGE_SCHEMA, "stage": stage.name, "shard": "0/1", "argv": stage.argv,
            "key": stage_key(&stage).ok(), "exit": 0, "seconds": secs, "log": log, "outputs": stage.outputs, "preflight": host_rec}),
        )?;
        say(&format!("[{:>7.1} s] [{}/{n}] {} finished in {secs:.1} s", began.elapsed().as_secs_f64(), i + 1, stage.name));
        if stage.name == "capabilities" {
            resolved = Some(resolve(st)?);
        }
        ran.push(stage.name);
        i += 1;
    }
    Ok(ran)
}

/// Ask on a terminal, with the default shown; without a terminal, the default.
pub fn ask(question: &str, default: &str) -> String {
    if !std::io::stdin().is_terminal() {
        return default.to_string();
    }
    eprint!("{question} [{default}]: ");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    let _ = std::io::stdin().lock().read_line(&mut line);
    let t = line.trim();
    if t.is_empty() {
        default.to_string()
    } else {
        t.to_string()
    }
}

pub fn interactive() -> bool {
    std::io::stdin().is_terminal()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rexl3-auto-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Writes each stage's declared outputs (and the layout and capability exports) and records the order.
    struct Fake {
        route: &'static str,
        ran: Vec<String>,
        fail: Option<&'static str>,
        skip_outputs: Option<&'static str>,
    }

    impl Runner for Fake {
        fn run(&mut self, stage: &Stage, log: &Path) -> Result<i32, String> {
            self.ran.push(stage.name.to_string());
            // like kl_check.py, the validate stage does not make the folder its reference goes into
            if let Some(at) = stage.argv.iter().position(|a| a == "--reference") {
                let parent = Path::new(&stage.argv[at + 1]).parent().unwrap();
                assert!(parent.is_dir(), "{} does not exist", parent.display());
            }
            std::fs::write(log, format!("{} ran\nlast line of {}\n", stage.name, stage.name)).unwrap();
            if self.fail == Some(stage.name) {
                return Ok(3);
            }
            if let Some(p) = &stage.stdout {
                let body = match stage.name {
                    "layout" => json!({"schema": "rexl3.pack-layout.v1", "family": "toyfam"}),
                    _ => json!({"schema": "rexl3.capabilities.v1", "family": "toyfam", "capture": {"route": self.route}}),
                };
                std::fs::write(p, body.to_string()).unwrap();
            }
            if self.skip_outputs == Some(stage.name) {
                return Ok(0);
            }
            for o in stage.outputs.iter().filter(|o| Some(*o) != stage.stdout.as_ref()) {
                if o.extension().is_some() {
                    std::fs::create_dir_all(o.parent().unwrap()).unwrap();
                    std::fs::write(o, format!("{} output of {}", stage.name, sha256_bytes(stage.argv.join(" ").as_bytes())))
                        .unwrap();
                } else {
                    std::fs::create_dir_all(o).unwrap();
                }
            }
            Ok(0)
        }
    }

    struct H {
        free: u64,
        mem: f64,
    }

    impl Host for H {
        fn free_bytes(&self, _: &Path) -> Option<u64> {
            Some(self.free)
        }
        fn mem_available_gib(&self) -> Option<f64> {
            Some(self.mem)
        }
    }

    const ROOMY: H = H { free: 1 << 50, mem: 100.0 };

    fn settings(d: &Path) -> Settings {
        let src = d.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("config.json"), r#"{"text_config": {"num_hidden_layers": 4}}"#).unwrap();
        std::fs::write(src.join("model-00001-of-00001.safetensors"), vec![0u8; 4096]).unwrap();
        std::fs::write(d.join("calib.txt"), "calibration text").unwrap();
        std::fs::write(d.join("heldout.txt"), "held-out text").unwrap();
        std::fs::write(d.join("serve"), "#!/bin/sh\n").unwrap();
        Settings {
            model: Some(src),
            hf_id: None,
            revision: None,
            work: d.join("work"),
            serve: d.join("serve"),
            quant: "/opt/rexl3-quant".into(),
            name: "Toy-EXL3".into(),
            widths: DEFAULT_WIDTHS.into(),
            rows: Rows::Text {
                calib: d.join("calib.txt"),
                heldout: d.join("heldout.txt"),
                calib_rows: 8,
                heldout_rows: 2,
                cols: 64,
            },
            route: Route::Auto,
            missing_statistic: "identity".into(),
            python: "/venv/bin/python".into(),
            hf_bin: "hf".into(),
            tools: Some("/opt/tools/generic_capture".into()),
            kl_device: "cpu".into(),
            no_kl: None,
            launcher: Some(d.join("bundle")),
            port: 18990,
        }
    }

    fn fake(route: &'static str) -> Fake {
        Fake { route, ran: vec![], fail: None, skip_outputs: None }
    }

    const ALL: [&str; 12] = [
        "inventory",
        "layout",
        "capabilities",
        "rows",
        "capture",
        "allocation",
        "encode",
        "pack-check",
        "pack",
        "validate",
        "serve-record",
        "",
    ];

    #[test]
    fn a_run_goes_through_every_stage_once_and_a_rerun_skips_them_all() {
        let d = tmp("all");
        let st = settings(&d);
        let mut r = fake("rust");
        run(&st, &mut r, &ROOMY, &mut |_| {}).unwrap();
        assert_eq!(r.ran, ALL[..11].iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(st.work.join("stages/encode.json").is_file() && st.work.join("auto.json").is_file());
        let rec: Value = serde_json::from_slice(&std::fs::read(st.work.join("stages/capture.json")).unwrap()).unwrap();
        assert_eq!(rec["shard"], "0/1");
        let mut again = fake("rust");
        let mut lines = vec![];
        let ran = run(&st, &mut again, &ROOMY, &mut |l| lines.push(l.to_string())).unwrap();
        assert!(ran.is_empty() && again.ran.is_empty(), "{:?}", again.ran);
        assert_eq!(lines.iter().filter(|l| l.contains("skipped")).count(), 11);
    }

    #[test]
    fn the_capture_route_comes_from_the_family_s_capability_export() {
        for (route, first) in [("rust", "/opt/rexl3-quant"), ("generic", "/venv/bin/python")] {
            let d = tmp(route);
            let st = settings(&d);
            run(&st, &mut fake(route), &ROOMY, &mut |_| {}).unwrap();
            let rec: Value = serde_json::from_slice(&std::fs::read(st.work.join("stages/capture.json")).unwrap()).unwrap();
            let argv: Vec<String> = serde_json::from_value(rec["argv"].clone()).unwrap();
            assert_eq!(argv[0], first);
            if route == "rust" {
                assert_eq!(&argv[1..2], ["capture"]);
                let at = argv.iter().position(|a| a == "--layers").unwrap();
                assert_eq!(argv[at + 1], "4", "num_hidden_layers from the text section");
                assert!(argv.windows(2).any(|w| w == ["--cal-rows", "8"]) && argv.windows(2).any(|w| w == ["--cal-cols", "64"]));
            } else {
                assert!(argv[1].ends_with("generic_capture/capture.py"));
            }
            let caps: Value = serde_json::from_slice(&std::fs::read(st.work.join("stages/capabilities.json")).unwrap()).unwrap();
            assert_eq!(caps["argv"][3], "toyfam", "the family comes from the layout");
        }
    }

    #[test]
    fn other_settings_are_refused_by_name_unless_they_only_change_unfinished_stages() {
        let d = tmp("widths");
        let mut st = settings(&d);
        // the run stops at allocation: new widths only change stages that have not finished, so they are taken
        let mut r = fake("rust");
        r.fail = Some("allocation");
        run(&st, &mut r, &ROOMY, &mut |_| {}).unwrap_err();
        st.widths = "expert=4,attention=6,shared_expert=6,head=6".into();
        let mut r = fake("rust");
        run(&st, &mut r, &ROOMY, &mut |_| {}).unwrap();
        assert_eq!(r.ran[..2], ["allocation", "encode"]);
        assert!(
            !r.ran.iter().any(|s| ["inventory", "layout", "capabilities", "rows", "capture"].contains(&s.as_str())),
            "{:?}",
            r.ran
        );
        let saved = std::fs::read(st.work.join("auto.json")).unwrap();
        // once allocation has finished, other widths (and another port) are refused, each named, and nothing runs
        st.widths = DEFAULT_WIDTHS.into();
        st.port += 1;
        let mut r = fake("rust");
        let e = run(&st, &mut r, &ROOMY, &mut |_| {}).unwrap_err();
        assert!(e.contains("widths: was \"expert=4,attention=6,shared_expert=6,head=6\", now \"expert=6"), "{e}");
        assert!(e.contains("it changes allocation and later, and allocation, encode, pack-check, pack, validate"), "{e}");
        assert!(
            e.contains("port: was 18990, now 18991; it changes validate and later, and validate, serve-record finished"),
            "{e}"
        );
        assert!(r.ran.is_empty() && std::fs::read(st.work.join("auto.json")).unwrap() == saved, "a refused run changes nothing");
        // a setting whose stages have no record yet is taken: a launcher added to a run that had none
        let d2 = tmp("launcher");
        let mut st2 = settings(&d2);
        st2.launcher = None;
        run(&st2, &mut fake("rust"), &ROOMY, &mut |_| {}).unwrap();
        st2.launcher = Some(d2.join("bundle"));
        let mut r = fake("rust");
        run(&st2, &mut r, &ROOMY, &mut |_| {}).unwrap();
        assert_eq!(r.ran, ["serve-record"]);
        // an unreadable auto.json is refused rather than overwritten
        std::fs::write(st2.work.join("auto.json"), "{").unwrap();
        assert!(check_settings(&st2).unwrap_err().contains("cannot be read"));
    }

    #[test]
    fn a_changed_input_file_redoes_only_what_reads_it() {
        let d = tmp("input");
        let st = settings(&d);
        run(&st, &mut fake("rust"), &ROOMY, &mut |_| {}).unwrap();
        // the same settings, but the allocation file is not the one encode was keyed by
        std::fs::write(st.work.join("allocation.json"), "edited by hand").unwrap();
        let mut r = fake("rust");
        run(&st, &mut r, &ROOMY, &mut |_| {}).unwrap();
        assert_eq!(r.ran, ["encode"]);
    }

    #[test]
    fn the_kl_reference_is_named_by_the_source_the_held_out_rows_and_the_device() {
        let d = tmp("reference");
        let mut st = settings(&d);
        st.rows = Rows::Files { calib: d.join("c.safetensors"), heldout: d.join("h.safetensors") };
        let reference = |st: &Settings| {
            let p = plan(st, Some(("toyfam", Route::Rust, 4)));
            let v = p.iter().find(|s| s.name == "validate").unwrap().clone();
            let at = v.argv.iter().position(|a| a == "--reference").unwrap();
            (v.argv[at + 1].clone(), v.inputs)
        };
        // before the rows exist the name is pending
        assert!(reference(&st).0.ends_with("reference/pending.safetensors"));
        std::fs::write(d.join("h.safetensors"), "held-out rows A").unwrap();
        let (a, inputs) = reference(&st);
        assert!(a.contains("/reference/") && !a.contains("pending"), "{a}");
        assert!(inputs.contains(&st.source()), "the source keys the validate record");
        assert_eq!(reference(&st).0, a, "the same inputs name the same reference");
        // the same path with other held-out rows, another source, or another device: another reference
        std::fs::write(d.join("h.safetensors"), "held-out rows B").unwrap();
        let b = reference(&st).0;
        assert_ne!(a, b);
        std::fs::write(st.source().join("config.json"), r#"{"text_config": {"num_hidden_layers": 5}}"#).unwrap();
        let c = reference(&st).0;
        assert_ne!(b, c);
        st.kl_device = "cuda".into();
        assert_ne!(reference(&st).0, c);
    }

    #[test]
    fn a_failed_stage_names_its_log_and_the_rerun_continues_from_it() {
        let d = tmp("fail");
        let st = settings(&d);
        let mut r = fake("rust");
        r.fail = Some("encode");
        let e = run(&st, &mut r, &ROOMY, &mut |_| {}).unwrap_err();
        assert!(e.contains("encode exited with 3") && e.contains("logs/encode.log") && e.contains("last line of encode"), "{e}");
        assert!(e.contains("Run the same command again"));
        assert!(st.work.join("stages/encode.failed.json").is_file() && !st.work.join("stages/encode.json").exists());
        let mut again = fake("rust");
        run(&st, &mut again, &ROOMY, &mut |_| {}).unwrap();
        assert_eq!(again.ran[0], "encode");
        let mut r = fake("rust");
        r.skip_outputs = Some("validate");
        let d2 = tmp("nooutput");
        let e = run(&settings(&d2), &mut r, &ROOMY, &mut |_| {}).unwrap_err();
        assert!(e.contains("validate exited 0 but did not write") && e.contains("rexl3-local-validation.json"), "{e}");
    }

    #[test]
    fn disk_and_memory_are_checked_before_a_stage_with_both_numbers() {
        let d = tmp("pre");
        let st = settings(&d);
        let mut r = fake("rust");
        let e = run(&st, &mut r, &H { free: 10, mem: 100.0 }, &mut |_| {}).unwrap_err();
        assert!(e.starts_with("capture: needs about") && e.contains("free"), "{e}");
        assert!(!r.ran.contains(&"capture".to_string()));
        let mut r = fake("rust");
        let e = run(&st, &mut r, &H { free: 1 << 50, mem: 4.0 }, &mut |_| {}).unwrap_err();
        assert!(e.contains("4.0 GiB of memory is available, under the 10 GiB floor"), "{e}");
    }

    struct Unknown {
        free: Option<u64>,
        mem: Option<f64>,
    }

    impl Host for Unknown {
        fn free_bytes(&self, _: &Path) -> Option<u64> {
            self.free
        }
        fn mem_available_gib(&self) -> Option<f64> {
            self.mem
        }
    }

    #[test]
    fn a_figure_the_host_does_not_report_is_recorded_unknown_and_refused_where_the_stage_needs_it() {
        let d = tmp("unknown");
        let st = settings(&d);
        // no disk figure: the stages that add nothing run, with "unknown" in their records; capture (adds bytes) is refused
        let mut r = fake("rust");
        let e = run(&st, &mut r, &Unknown { free: None, mem: Some(100.0) }, &mut |_| {}).unwrap_err();
        assert!(e.starts_with("capture: needs about") && e.contains("does not report the free space"), "{e}");
        assert!(!r.ran.contains(&"capture".to_string()) && r.ran.contains(&"rows".to_string()));
        let rec: Value = serde_json::from_slice(&std::fs::read(st.work.join("stages/inventory.json")).unwrap()).unwrap();
        assert_eq!(rec["preflight"]["disk_free_bytes"], "unknown");
        assert_eq!(rec["preflight"]["mem_available_gib"], 100.0);
        // no memory figure: a GPU stage is refused
        let mut r = fake("rust");
        let e = run(&st, &mut r, &Unknown { free: Some(1 << 50), mem: None }, &mut |_| {}).unwrap_err();
        assert!(e.starts_with("capture: this host does not report MemAvailable"), "{e}");
        assert!(r.ran.is_empty());
        // the real host reports the work folder's free space
        assert!(free_bytes(&d).is_some_and(|b| b > 0));
    }

    #[test]
    fn an_unknown_family_or_capture_route_is_refused_by_name() {
        let d = tmp("resolve");
        let st = settings(&d);
        std::fs::create_dir_all(&st.work).unwrap();
        std::fs::write(st.work.join("layout.json"), r#"{"family": "toyfam"}"#).unwrap();
        let caps = |v: Value| std::fs::write(st.work.join("capabilities.json"), v.to_string()).unwrap();
        // before the capability export exists the route is provisional
        assert_eq!(resolve(&st).unwrap().1, Route::Generic);
        caps(json!({"families": {"other": {"capture": {"route": "rust"}}}}));
        assert!(resolve(&st).unwrap_err().contains("lists no family `toyfam`"));
        caps(json!({"family": "other", "capture": {"route": "rust"}}));
        assert!(resolve(&st).unwrap_err().contains("describes family `other`"));
        caps(json!({"family": "toyfam", "capture": {"route": "teleport"}}));
        assert!(resolve(&st).unwrap_err().contains("capture route `teleport`"));
        caps(json!({"family": "toyfam", "capture": {"route": "none", "reason": "no teacher"}}));
        let e = resolve(&st).unwrap_err();
        assert!(e.contains("no capture route in this build (no teacher)") && e.contains("--capture-route generic"), "{e}");
        caps(json!({"family": "toyfam", "capture": {}}));
        assert!(resolve(&st).unwrap_err().contains("names no capture route"));
        caps(json!({"families": {"toyfam": {"capture": {"route": "rust"}}}}));
        assert_eq!(resolve(&st).unwrap(), ("toyfam".to_string(), Route::Rust, 4));
        // a route given on the command line is used as given
        let mut forced = st.clone();
        forced.route = Route::Generic;
        caps(json!({"family": "toyfam", "capture": {"route": "none"}}));
        assert_eq!(resolve(&forced).unwrap().1, Route::Generic);
    }

    #[test]
    fn a_pack_name_is_one_folder_name() {
        for bad in ["", ".", "..", "../x", "a/b", "a\\b"] {
            assert!(check_name(bad).is_err(), "{bad:?}");
        }
        for good in ["Toy-EXL3", "v1.2_x", "a..b"] {
            check_name(good).unwrap();
        }
    }

    #[test]
    fn the_plan_before_the_layout_names_what_is_pending_and_options_shape_it() {
        let d = tmp("plan");
        let mut st = settings(&d);
        let p = plan(&st, None);
        assert_eq!(p.iter().map(|s| s.name).collect::<Vec<_>>(), ALL[..11]);
        assert!(p[4].argv[0].contains("capture route"));
        st.hf_id = Some("org/Model".into());
        st.model = None;
        st.revision = Some("abc123".into());
        st.launcher = None;
        st.no_kl = Some("a reason".into());
        st.rows = Rows::Files { calib: d.join("c.safetensors"), heldout: d.join("h.safetensors") };
        let p = plan(&st, Some(("toyfam", Route::Generic, 4)));
        let names: Vec<_> = p.iter().map(|s| s.name).collect();
        assert_eq!(names.first(), Some(&"fetch"));
        assert!(!names.contains(&"rows") && !names.contains(&"serve-record"));
        assert_eq!(
            p[0].argv,
            ["hf", "download", "org/Model", "--local-dir", &s(&st.work.join("source")), "--revision", "abc123"]
        );
        let v = p.iter().find(|s| s.name == "validate").unwrap();
        assert!(v.argv.windows(2).any(|w| w == ["--no-kl", "a reason"]) && !v.argv.contains(&"--kl-device".to_string()));
        assert!(st.pack_dir().ends_with("packs/Toy-EXL3-SAGE-REXL3"));
    }
}
