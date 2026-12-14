//! What every advanced stage writes beside its output, and how it refuses.
//!
//! - [`Figure`]: one number with its unit, its method and its label: `measured` (this run measured it), `estimated` (computed
//!   from measured inputs by a stated model), or `imported` (read from another record, with its source). A figure never
//!   travels without its method.
//! - [`Receipt`]: the stage's result: its inputs (path and SHA-256), its settings, its figures and its outputs. Written as
//!   `OUT/receipt.json`.
//! - [`StageRecord`]: `OUT/stage.json`, the resume state. Running a stage again with the same inputs finds it `done` and
//!   does nothing; with changed inputs it refuses, naming each input that changed, unless `--redo` is given.
//! - [`Refusal`]: a stage that will not run, with what is missing and the step that provides it. Exit code 4.
//!
//! Exit codes of the advanced stages: 0 done (or already done), 1 failed, 2 usage, 3 a control failed (the scan's
//! `CTRL` did not reproduce its reference), 4 refused before any work.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// How a figure was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    Measured,
    Estimated,
    Imported,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Figure {
    pub name: String,
    pub value: f64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub ci95: Option<[f64; 2]>,
    pub unit: String,
    pub label: Label,
    pub method: String,
}

impl Figure {
    pub fn new(name: impl Into<String>, value: f64, unit: &str, label: Label, method: impl Into<String>) -> Figure {
        Figure { name: name.into(), value, ci95: None, unit: unit.into(), label, method: method.into() }
    }
    pub fn ci(mut self, ci: [f64; 2]) -> Figure {
        self.ci95 = Some(ci);
        self
    }
}

/// A stage that will not run.
#[derive(Debug, Clone, PartialEq)]
pub struct Refusal {
    pub stage: String,
    /// what is missing or wrong, one line each
    pub missing: Vec<String>,
    /// how to provide it
    pub remedy: String,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "{} refused: {} problem(s)", self.stage, self.missing.len())?;
        for m in self.missing.iter().take(20) {
            writeln!(f, "  - {m}")?;
        }
        if self.missing.len() > 20 {
            writeln!(f, "  ... and {} more", self.missing.len() - 20)?;
        }
        write!(f, "{}", self.remedy)
    }
}

impl std::error::Error for Refusal {}

/// The error of an advanced stage: a refusal (exit 4) or a failure (exit 1).
#[derive(Debug)]
pub enum StageFail {
    Refused(Refusal),
    Failed(String),
}

impl std::fmt::Display for StageFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StageFail::Refused(r) => write!(f, "{r}"),
            StageFail::Failed(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for StageFail {}

impl From<Refusal> for StageFail {
    fn from(r: Refusal) -> Self {
        StageFail::Refused(r)
    }
}
impl From<std::io::Error> for StageFail {
    fn from(e: std::io::Error) -> Self {
        StageFail::Failed(e.to_string())
    }
}
impl From<String> for StageFail {
    fn from(e: String) -> Self {
        StageFail::Failed(e)
    }
}
impl From<serde_json::Error> for StageFail {
    fn from(e: serde_json::Error) -> Self {
        StageFail::Failed(e.to_string())
    }
}

pub type StageResult<T> = Result<T, StageFail>;

/// The SHA-256 of a file, or of every file under a folder (sorted relative paths and contents), as hex.
pub fn sha256_path(p: &Path) -> std::io::Result<String> {
    let mut h = Sha256::new();
    if p.is_dir() {
        let mut files = Vec::new();
        walk(p, p, &mut files)?;
        files.sort();
        for rel in files {
            h.update(rel.to_string_lossy().as_bytes());
            h.update([0]);
            hash_file(&p.join(&rel), &mut h)?;
        }
    } else {
        hash_file(p, &mut h)?;
    }
    Ok(hex(&h.finalize()))
}

fn walk(root: &Path, d: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for e in std::fs::read_dir(d)? {
        let e = e?;
        let p = e.path();
        if e.file_type()?.is_dir() {
            walk(root, &p, out)?;
        } else if let Ok(rel) = p.strip_prefix(root) {
            out.push(rel.to_path_buf());
        }
    }
    Ok(())
}

fn hash_file(p: &Path, h: &mut Sha256) -> std::io::Result<()> {
    let mut f = std::fs::File::open(p)?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        h.update(&buf[..n]);
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub fn sha256_bytes(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

/// The resume state of a stage in its output folder.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageRecord {
    pub stage: String,
    /// input name -> SHA-256 (paths) or the setting's text
    pub inputs: BTreeMap<String, String>,
    pub status: String,
}

/// What [`StageRecord::begin`] found in the output folder.
#[derive(Debug, PartialEq)]
pub enum Begin {
    /// nothing there, or `--redo`: run the stage
    Run,
    /// the same stage with the same inputs is done: nothing to do
    AlreadyDone,
}

impl StageRecord {
    pub fn new(stage: &str, inputs: BTreeMap<String, String>) -> StageRecord {
        StageRecord { stage: stage.into(), inputs, status: "running".into() }
    }

    /// Compares with `OUT/stage.json`. Same inputs and `done`: [`Begin::AlreadyDone`]. Other inputs: a refusal naming each
    /// changed input, unless `redo`. Writes the record as `running` when the stage is to run.
    pub fn begin(&self, out: &Path, redo: bool) -> StageResult<Begin> {
        let path = out.join("stage.json");
        if let Ok(text) = std::fs::read_to_string(&path) {
            let old: StageRecord = serde_json::from_str(&text)
                .map_err(|e| StageFail::Failed(format!("{}: {e}; remove it or pass --redo", path.display())))?;
            if old.stage != self.stage && !redo {
                return Err(Refusal {
                    stage: self.stage.clone(),
                    missing: vec![format!("{} holds the `{}` stage", out.display(), old.stage)],
                    remedy: "choose another --out folder".into(),
                }
                .into());
            }
            if old.inputs == self.inputs && old.status == "done" && !redo {
                return Ok(Begin::AlreadyDone);
            }
            let changed: Vec<String> = self
                .inputs
                .iter()
                .filter(|(k, v)| old.inputs.get(*k) != Some(*v))
                .map(|(k, v)| {
                    format!("input `{k}` changed: was {}, now {v}", old.inputs.get(k).map(String::as_str).unwrap_or("absent"))
                })
                .chain(
                    old.inputs
                        .keys()
                        .filter(|k| !self.inputs.contains_key(*k))
                        .map(|k| format!("input `{k}` is no longer given")),
                )
                .collect();
            if !changed.is_empty() && !redo {
                return Err(Refusal {
                    stage: self.stage.clone(),
                    missing: changed,
                    remedy: format!(
                        "{} was made from other inputs: pass --redo to replace it, or choose another --out",
                        out.display()
                    ),
                }
                .into());
            }
        }
        std::fs::create_dir_all(out)?;
        write_json(&path, &serde_json::to_value(self)?)?;
        Ok(Begin::Run)
    }

    pub fn finish(&mut self, out: &Path) -> StageResult<()> {
        self.status = "done".into();
        write_json(&out.join("stage.json"), &serde_json::to_value(&*self)?)
    }
}

/// Writes JSON through a temporary file and a rename, so a stopped stage never leaves half a file.
pub fn write_json(path: &Path, v: &Value) -> StageResult<()> {
    let tmp = path.with_extension("json.part");
    std::fs::write(&tmp, serde_json::to_string_pretty(v)? + "\n")?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// A stage's receipt.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Receipt {
    pub schema: String,
    pub stage: String,
    pub tool: String,
    pub inputs: BTreeMap<String, String>,
    pub settings: Value,
    pub figures: Vec<Figure>,
    pub outputs: BTreeMap<String, String>,
}

impl Receipt {
    pub fn new(stage: &str, inputs: &BTreeMap<String, String>, settings: Value) -> Receipt {
        Receipt {
            schema: "rexl3.quant.receipt.v1".into(),
            stage: stage.into(),
            tool: format!("rexl3-quant {}", env!("CARGO_PKG_VERSION")),
            inputs: inputs.clone(),
            settings,
            figures: vec![],
            outputs: BTreeMap::new(),
        }
    }

    /// Writes `OUT/receipt.json`, after hashing each output listed.
    pub fn write(&mut self, out: &Path) -> StageResult<()> {
        for (name, h) in self.outputs.iter_mut() {
            if h.is_empty() {
                *h = sha256_path(&out.join(name))?;
            }
        }
        write_json(&out.join("receipt.json"), &serde_json::to_value(&*self)?)
    }
}

/// Inputs as recorded: each path's SHA-256, each setting's text.
pub fn inputs(paths: &[(&str, &Path)], settings: &[(&str, String)]) -> StageResult<BTreeMap<String, String>> {
    let mut m = BTreeMap::new();
    for (k, p) in paths {
        let h = sha256_path(p).map_err(|e| StageFail::Failed(format!("input `{k}` {}: {e}", p.display())))?;
        m.insert((*k).to_string(), h);
    }
    for (k, v) in settings {
        m.insert((*k).to_string(), v.clone());
    }
    Ok(m)
}

/// The dry-run plan every stage prints with `--dry-run`: what it reads, what it would write, and its cost.
pub fn plan(stage: &str, reads: &[String], writes: &[String], cost: &[String]) -> Value {
    json!({"stage": stage, "dry_run": true, "reads": reads, "writes": writes, "cost": cost})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stage_resumes_refuses_changed_inputs_and_redoes_on_request() {
        let d = std::env::temp_dir().join(format!("rec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let ins = |v: &str| [("rows".to_string(), v.to_string())].into_iter().collect::<BTreeMap<_, _>>();
        let mut r = StageRecord::new("floor", ins("a"));
        assert_eq!(r.begin(&d, false).unwrap(), Begin::Run);
        // a stopped stage (still `running`) with the same inputs runs again
        assert_eq!(r.begin(&d, false).unwrap(), Begin::Run);
        r.finish(&d).unwrap();
        assert_eq!(r.begin(&d, false).unwrap(), Begin::AlreadyDone);
        let other = StageRecord::new("floor", ins("b"));
        match other.begin(&d, false) {
            Err(StageFail::Refused(f)) => assert!(f.missing[0].contains("input `rows` changed: was a, now b"), "{f}"),
            e => panic!("{e:?}"),
        }
        assert_eq!(other.begin(&d, true).unwrap(), Begin::Run);
        let scan = StageRecord::new("scan", ins("b"));
        assert!(matches!(scan.begin(&d, false), Err(StageFail::Refused(_))));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn folder_hashes_cover_names_and_contents() {
        let d = std::env::temp_dir().join(format!("hash-{}", std::process::id()));
        std::fs::create_dir_all(d.join("x")).unwrap();
        std::fs::write(d.join("x/a"), b"1").unwrap();
        let a = sha256_path(&d).unwrap();
        std::fs::write(d.join("x/a"), b"2").unwrap();
        assert_ne!(a, sha256_path(&d).unwrap());
        std::fs::remove_dir_all(&d).ok();
    }
}
