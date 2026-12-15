//! `rexl3-sage presets regenerate`: a family's preset table generated from advanced runs' receipts, never hand-edited.
//!
//! Inputs: one or more `allocate` output folders (their `frontier.json` and `receipt.json`) and floor tables from
//! `rexl3-quant floor`. For each level (a name and the largest mean damage over the floor it accepts) the preset takes
//! the smallest frontier point that meets it, and records its widths per decision, its predicted ratio, its bytes,
//! whether it used a width past measurement, and the receipt it came from (path and SHA-256). The floors of the family
//! are carried beside the levels. The same inputs give the same file, byte for byte.

use gb_quant::advanced::record::sha256_path;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// A level: its name and the largest mean ratio to the floor it accepts.
pub fn parse_levels(s: &str) -> Result<Vec<(String, f64)>, String> {
    s.split(',')
        .map(|p| {
            let (n, v) = p.split_once('=').ok_or_else(|| format!("`{p}`: NAME=RATIO"))?;
            Ok((n.to_string(), v.parse::<f64>().map_err(|_| format!("`{p}`: NAME=RATIO"))?))
        })
        .collect()
}

pub fn regenerate(family: &str, runs: &[PathBuf], floors: &[PathBuf], levels: &[(String, f64)]) -> Result<Value, String> {
    let read = |p: &Path| -> Result<Value, String> {
        serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?)
            .map_err(|e| format!("{}: {e}", p.display()))
    };
    let mut points = Vec::new();
    for r in runs {
        let f = read(&r.join("frontier.json"))?;
        let receipt = r.join("receipt.json");
        let sha =
            sha256_path(&receipt).map_err(|e| format!("{}: {e} (every preset row names its receipt)", receipt.display()))?;
        for p in f["frontier"].as_array().into_iter().flatten() {
            points.push((p.clone(), receipt.display().to_string(), sha.clone()));
        }
    }
    if points.is_empty() {
        return Err("no frontier points in the runs given".into());
    }
    points.sort_by(|a, b| {
        a.0["pack_bytes_quantized"].as_f64().unwrap_or(0.0).total_cmp(&b.0["pack_bytes_quantized"].as_f64().unwrap_or(0.0))
    });
    let mut out = Map::new();
    for (name, max) in levels {
        let hit = points.iter().find(|(p, _, _)| p["mean_ratio"].as_f64().is_some_and(|m| m <= *max));
        out.insert(
            name.clone(),
            match hit {
                Some((p, path, sha)) => {
                    json!({"accepts_mean_ratio": max, "widths": p["widths"], "predicted_mean_ratio": p["mean_ratio"],
                    "ratio_per_kind": p["ratio_per_kind"], "decode_bytes_per_token": p["decode_bytes_per_token"],
                    "pack_bytes_quantized": p["pack_bytes_quantized"], "beyond_measured": p["beyond_measured"],
                    "receipt": {"path": path, "sha256": sha}})
                }
                None => json!({"accepts_mean_ratio": max, "none": "no measured frontier point meets this level"}),
            },
        );
    }
    let mut fl = Map::new();
    for f in floors {
        let v = read(f)?;
        if let Some(e) = v["families"][family].as_array() {
            fl.insert(f.display().to_string(), json!(e));
        } else if v["family"] == family {
            fl.insert(
                f.display().to_string(),
                json!([{"rows_sha256": v["rows_sha256"], "per_kind": v["per_kind"], "method": v["method"]}]),
            );
        }
    }
    Ok(json!({"schema": "rexl3.sage.presets.v1", "family": family, "generated_from": "allocate receipts; do not edit by hand",
        "quality_label": "estimated from measured forks (predicted ratios), until a level's pack is encoded and evaluated",
        "levels": out, "floors": fl}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_pick_the_smallest_point_that_meets_them_and_regenerate_identically() {
        let d = std::env::temp_dir().join(format!("presets-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = json!({"frontier": [
            {"widths": {"E": 2}, "mean_ratio": 9.0, "pack_bytes_quantized": 1.0},
            {"widths": {"E": 3}, "mean_ratio": 6.0, "pack_bytes_quantized": 2.0},
            {"widths": {"E": 5}, "mean_ratio": 3.0, "pack_bytes_quantized": 3.0}]});
        std::fs::write(d.join("frontier.json"), f.to_string()).unwrap();
        std::fs::write(d.join("receipt.json"), "{}").unwrap();
        let lv = parse_levels("small=8,quality=3,best=1").unwrap();
        let a = regenerate("toy", std::slice::from_ref(&d), &[], &lv).unwrap();
        assert_eq!(a["levels"]["small"]["widths"]["E"], 3);
        assert_eq!(a["levels"]["quality"]["widths"]["E"], 5);
        assert!(a["levels"]["best"]["none"].is_string());
        let b = regenerate("toy", std::slice::from_ref(&d), &[], &lv).unwrap();
        assert_eq!(serde_json::to_string_pretty(&a).unwrap(), serde_json::to_string_pretty(&b).unwrap());
        std::fs::remove_dir_all(&d).ok();
    }
}
