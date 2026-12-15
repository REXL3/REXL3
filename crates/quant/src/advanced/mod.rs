//! The advanced quantization tier's measurement stages, as `rexl3-quant` commands.
//!
//! | Command | What it answers |
//! |---|---|
//! | `check` | is the pinned source config the one the Hub serves now, and which changed keys change the model's arithmetic |
//! | `stats` | which statistic each quantized group of a recipe needs, whether the capture holds it, and which step records it |
//! | `floor` | the reference noise floor on the user's rows: two precisions and a repeat, per kind of row |
//! | `scan` | where a pack's loss comes from: KL by substituted group, as a multiple of the floor, with intervals |
//! | `eval` | the quick validation of a pack (KL, top-1, NLL against saved reference logits, against the floor), and a drafter's acceptance against its source |
//!
//! The allocation, the plan table, recipe import and export and preset regeneration are the advanced module's
//! (`rexl3-sage`, crate `gb-sage`); `rexl3-quant allocate|plan|recipe|presets` hands over to it when it is built.
//!
//! Every stage: `--help`; `--dry-run` prints what it would read and write and its cost, and does nothing; the output
//! folder holds `stage.json` (resume: the same inputs again do nothing, changed inputs are refused by name unless
//! `--redo`) and `receipt.json` (inputs with their SHA-256, settings, every figure with its method and label);
//! refusals name what is missing and the step that provides it (exit 4).
//!
//! - [`record`]: receipts, stage records, refusals. [`boot`]: seeded bootstrap intervals. [`npy`]: `.npy` arrays.
//! - [`family`]: the family adapter interface and its implementations. [`args`]: command lines.

pub mod args;
pub mod boot;
pub mod check;
pub mod eval;
pub mod family;
pub mod floor;
pub mod handoff;
pub mod npy;
pub mod record;
pub mod scan;
pub mod scan_cmd;
pub mod stats;

use record::StageFail;
use serde_json::Value;
use std::path::Path;
use std::process::ExitCode;

/// The exit code of a failed stage: 4 refused, 1 failed.
pub fn fail(e: StageFail) -> ExitCode {
    eprintln!("error: {e}");
    match e {
        StageFail::Refused(_) => ExitCode::from(4),
        StageFail::Failed(_) => ExitCode::FAILURE,
    }
}

pub fn usage(cmd: &str, help: &str, msg: &str) -> ExitCode {
    eprintln!("error: {cmd}: {msg}\n\n{help}");
    ExitCode::from(2)
}

pub fn print(v: &Value) {
    println!("{}", serde_json::to_string_pretty(v).unwrap_or_default());
}

/// A model folder's `config.json`, or a config file.
pub fn read_config(p: &Path) -> Result<Value, StageFail> {
    let f = if p.is_dir() { p.join("config.json") } else { p.to_path_buf() };
    let text = std::fs::read_to_string(&f).map_err(|e| StageFail::Failed(format!("{}: {e}", f.display())))?;
    serde_json::from_str(&text).map_err(|e| StageFail::Failed(format!("{}: {e}", f.display())))
}
