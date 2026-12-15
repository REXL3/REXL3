//! `rexl3-quant check`: before a capture, is the pinned source config the one the Hub serves now?
//!
//! Compares the pinned `config.json` (the source folder's, or `--pin-config`) with the Hub head's (`--head-config FILE`,
//! or `--hub REPO` fetched read-only over HTTPS), key by key, and classes every change with the family adapter:
//! `numerics` (the forward's arithmetic changes, so statistics captured under the pin do not hold for the head),
//! `generation` (stop tokens, drafting settings), `bookkeeping`, or `unclassified` (treated as numerics until the
//! family classes it). With `--capture DIR` it also checks that the capture's recorded source revision and config hash
//! are the pin's. It also states the family's known capture limits before any node time is spent.
//!
//! Exit 0: no change that matters. Exit 4: a numerics or unclassified key changed, or the capture was made under
//! another config; `--accept-drift` reports and exits 0 (the choice is recorded in the receipt).

use super::args::{Args, Parsed};
use super::family::{adapter_for, KeyClass};
use super::record::{self, Refusal, StageFail, StageResult};
use super::{fail, print, read_config, usage};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Flattens a config into dotted keys; arrays are compared whole.
pub fn flatten(v: &Value, prefix: &str, out: &mut BTreeMap<String, Value>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                let key = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                flatten(x, &key, out);
            }
        }
        _ => {
            out.insert(prefix.to_string(), v.clone());
        }
    }
}

/// One changed key.
#[derive(Debug, Clone, PartialEq)]
pub struct Change {
    pub key: String,
    pub pinned: Option<Value>,
    pub head: Option<Value>,
    pub class: KeyClass,
}

pub fn diff(pinned: &Value, head: &Value, class: &dyn Fn(&str) -> KeyClass) -> Vec<Change> {
    let (mut a, mut b) = (BTreeMap::new(), BTreeMap::new());
    flatten(pinned, "", &mut a);
    flatten(head, "", &mut b);
    let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    keys.into_iter()
        .filter(|k| a.get(*k) != b.get(*k))
        .map(|k| Change { key: k.clone(), pinned: a.get(k).cloned(), head: b.get(k).cloned(), class: class(k) })
        .collect()
}

/// Known limits of a family's capture, stated up front.
fn capture_limits(family: &str) -> Vec<&'static str> {
    match family {
        "hy_v4_flash" => vec![
            "calibration rows longer than the sparse layers' key budget (2,048 keys) are refused by the capture: the sparse selection is not in the capture forward yet",
            "image and video rows are not captured; the vision tower is kept as stored",
            "the source shards must be on the node that runs each stage (the n-gram tables and the trunk may sit on different nodes)",
        ],
        _ => vec![],
    }
}

fn fetch_hub(repo: &str, revision: &str) -> StageResult<Value> {
    if !repo.chars().all(|c| c.is_ascii_alphanumeric() || "-_./".contains(c))
        || !revision.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
    {
        return Err(StageFail::Failed(format!("--hub `{repo}` / --revision `{revision}`: not a repository id")));
    }
    let url = format!("https://huggingface.co/{repo}/raw/{revision}/config.json");
    let o = std::process::Command::new("curl")
        .args(["-sSfL", "--max-time", "30", &url])
        .output()
        .map_err(|e| StageFail::Failed(format!("curl: {e}; pass --head-config FILE instead")))?;
    if !o.status.success() {
        return Err(StageFail::Failed(format!(
            "{url}: {}; pass --head-config FILE instead",
            String::from_utf8_lossy(&o.stderr).trim()
        )));
    }
    serde_json::from_slice(&o.stdout).map_err(|e| StageFail::Failed(format!("{url}: {e}")))
}

pub const HELP: &str = "rexl3-quant check: pinned source config against the Hub head, before a capture

usage: rexl3-quant check --model DIR [--pin-config FILE] (--head-config FILE | --hub REPO [--revision main])
                         [--capture DIR] [--accept-drift] [--out FILE]

  --model        the source folder (its config.json is the pin unless --pin-config is given)
  --head-config  the Hub head's config.json, saved (works offline)
  --hub          fetch the head's config.json from the Hub (read-only)
  --capture      a capture folder: its manifest's source revision and config hash must be the pin's
  --accept-drift report numerics changes and exit 0 anyway
exit 0 nothing that changes numerics, 4 a numerics or unclassified key changed (or the capture is not the pin's).";

pub fn command(argv: impl Iterator<Item = String>) -> ExitCode {
    let a = match Args::parse(
        argv,
        &["model", "pin-config", "head-config", "hub", "revision", "capture", "out"],
        &["accept-drift"],
    ) {
        Ok(Parsed::Args(a)) => a,
        Ok(Parsed::Help) => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(e) => return usage("check", HELP, &e),
    };
    match run(&a) {
        Ok(c) => c,
        Err(e) => fail(e),
    }
}

/// Ties a capture's manifest to the pin. A manifest that names no `identity.config_sha256` cannot be tied to the pin, so it
/// is a problem by name, not a silent pass; one that names another config is a problem too.
fn capture_tie(capture: &str, manifest: &Value, pin_sha: &str) -> (Value, Vec<String>) {
    let id = &manifest["identity"];
    let rec = id["config_sha256"].as_str().unwrap_or("");
    let mut problems = Vec::new();
    if rec.is_empty() {
        problems
            .push(format!("the capture in {capture} has no identity.config_sha256, so it cannot be tied to the pin {pin_sha}"));
    } else if rec != pin_sha {
        problems.push(format!("the capture in {capture} was made under config sha256 {rec}, the pin is {pin_sha}"));
    }
    let v = json!({"config_sha256": rec, "source_revision": id["source_revision"], "pin_config_sha256": pin_sha,
        "same_config": !rec.is_empty() && rec == pin_sha});
    (v, problems)
}

fn run(a: &Args) -> StageResult<ExitCode> {
    let model = PathBuf::from(a.need("model").map_err(StageFail::Failed)?);
    let pin_path = a.get("pin-config").map(PathBuf::from).unwrap_or_else(|| model.join("config.json"));
    let pinned = read_config(&pin_path)?;
    let f = adapter_for(&pinned).map_err(StageFail::Failed)?;
    let head = match (a.get("head-config"), a.get("hub")) {
        (Some(h), _) => read_config(Path::new(h))?,
        (None, Some(r)) => fetch_hub(r, a.get("revision").unwrap_or("main"))?,
        (None, None) => return Err(StageFail::Failed("--head-config FILE or --hub REPO is required".into())),
    };
    let changes = diff(&pinned, &head, &|k| f.key_class(k));
    let pin_sha = record::sha256_path(&pin_path)?;
    let mut problems: Vec<String> = changes
        .iter()
        .filter(|c| matches!(c.class, KeyClass::Numerics | KeyClass::Unclassified))
        .map(|c| {
            format!(
                "`{}` ({:?}): pinned {} -> head {}",
                c.key,
                c.class,
                c.pinned.as_ref().map(Value::to_string).unwrap_or("absent".into()),
                c.head.as_ref().map(Value::to_string).unwrap_or("absent".into())
            )
        })
        .collect();
    let mut capture = Value::Null;
    if let Some(c) = a.get("capture") {
        let m: Value = serde_json::from_str(&std::fs::read_to_string(Path::new(c).join("manifest.json"))?)?;
        let (v, more) = capture_tie(c, &m, &pin_sha);
        capture = v;
        problems.extend(more);
    }
    let v = json!({
        "family": f.family(),
        "pin": pin_path, "pin_config_sha256": pin_sha,
        "changes": changes.iter().map(|c| json!({"key": c.key, "class": c.class, "pinned": c.pinned, "head": c.head})).collect::<Vec<_>>(),
        "numerics_changes": problems.len(),
        "capture": capture,
        "capture_limits": capture_limits(f.family()),
        "accepted_drift": a.flag("accept-drift"),
    });
    if let Some(o) = a.get("out") {
        record::write_json(Path::new(o), &v)?;
    }
    print(&v);
    if !problems.is_empty() && !a.flag("accept-drift") {
        return Err(Refusal {
            stage: "check".into(),
            missing: problems,
            remedy: "statistics captured under the pin do not hold for the head: decide the pin (keep it, or move it and capture under the new config) before the capture; --accept-drift records the choice and goes on".into(),
        }
        .into());
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::advanced::family::{FamilyAdapter, HyV4Flash};

    #[test]
    fn numerics_keys_are_told_from_bookkeeping() {
        let mut c: Value = serde_json::from_str(include_str!("../../testdata/hy_v4_flash/config_excerpt.json")).unwrap();
        c["text_config"]["num_experts_per_tok"] = 16.into();
        c["text_config"]["engram_fp8_embedding"] = true.into();
        c["dfly_block_size"] = 6.into();
        let mut h = c.clone();
        h["text_config"]["engram_fp8_embedding"] = false.into();
        h["dfly_block_size"] = 8.into();
        h["transformers_version"] = "5.0".into();
        let f = HyV4Flash::from_config(&c).unwrap();
        let d = diff(&c, &h, &|k| f.key_class(k));
        let class = |k: &str| d.iter().find(|x| x.key == k).map(|x| x.class);
        assert_eq!(class("text_config.engram_fp8_embedding"), Some(KeyClass::Numerics));
        assert_eq!(class("dfly_block_size"), Some(KeyClass::Generation));
        assert_eq!(class("transformers_version"), Some(KeyClass::Bookkeeping));
        assert_eq!(d.len(), 3);
        assert!(diff(&c, &c, &|k| f.key_class(k)).is_empty());
        assert!(!capture_limits(f.family()).is_empty());
    }

    #[test]
    fn a_capture_is_tied_to_the_pin_or_refused_by_name() {
        let pin = "sha256:aa";
        let (_, p) = capture_tie("cap", &json!({"identity": {}}), pin);
        assert!(p.iter().any(|x| x.contains("has no identity.config_sha256")), "{p:?}");
        let (_, p) = capture_tie("cap", &json!({"identity": {"config_sha256": "sha256:bb"}}), pin);
        assert!(p.iter().any(|x| x.contains("was made under config sha256 sha256:bb")), "{p:?}");
        let (v, p) = capture_tie("cap", &json!({"identity": {"config_sha256": pin}}), pin);
        assert!(p.is_empty());
        assert_eq!(v["same_config"], true);
    }
}
