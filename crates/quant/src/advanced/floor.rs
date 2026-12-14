//! `rexl3-quant floor`: the reference noise floor on the user's own rows.
//!
//! The floor is the KL between two runs of the unquantized reference that differ only in arithmetic: the reference in its
//! own precision (A) and in a second precision (B, for example the bf16 activations a served pack uses). No pack can be
//! told apart from the reference by less than this, so the scan and the validation report damage as a multiple of it, per
//! kind of row. A repeat of A (A') checks that the reference itself is deterministic: KL(A || A') must be zero to the
//! arithmetic's resolution, or the floor is not a floor and the stage says so.
//!
//! Writes `OUT/floor.json` (per kind: KL with an interval, top-1, rows, positions; pooled; the repeat check) and, with
//! `--table FILE`, merges the result into a per-family floor table keyed by the rows' SHA-256 (the table the default
//! tier's presets ship with).

use super::args::{Args, Parsed};
use super::boot::{self, pooled};
use super::record::{self, Begin, Figure, Label, Receipt, Refusal, StageFail, StageRecord, StageResult};
use super::scan::{load_rows, read_row_logits, score_full, Row};
use super::{fail, print, usage};
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub const HELP: &str = "rexl3-quant floor: the reference noise floor on your rows, per kind of row

usage: rexl3-quant floor --rows ROWS.json --reference DIR --second DIR --repeat DIR --family NAME --out DIR
                         [--table FLOOR_TABLE.json] [--repeat-tol X] [--dry-run] [--redo]

  --reference   logits of the reference in its own precision (A): DIR/<row>.npy
  --second      logits of the same reference in a second precision (B), e.g. bf16 activations
  --repeat      a second run of A (A'): checks that the reference is deterministic
  --family      the family the table entry is filed under (hy_v4_flash, ...)
  --table       merge this floor into a per-family floor table (created if absent), keyed by the rows' SHA-256
  --repeat-tol  the largest KL(A || A') accepted as deterministic (default 1e-9 nats)

writes DIR/floor.json, DIR/receipt.json, DIR/stage.json; exit 4 when the repeat is not deterministic.";

/// The floor of one set of rows.
pub fn measure(rows: &[Row], a: &Path, b: &Path, a2: &Path, family: &str, repeat_tol: f64) -> StageResult<(Value, Vec<Figure>)> {
    let mut kl = Vec::new();
    let mut top1 = Vec::new();
    let mut rep = Vec::new();
    for r in rows {
        let ra = read_row_logits(a, r)?;
        let next = r.next_tokens();
        let sb = score_full(&ra, &read_row_logits(b, r)?, &next).map_err(StageFail::Failed)?;
        let s2 = score_full(&ra, &read_row_logits(a2, r)?, &next).map_err(StageFail::Failed)?;
        let m = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        kl.push(m(&sb.kl));
        top1.push(m(&sb.top1));
        rep.push(s2.kl.iter().cloned().fold(0.0f64, f64::max));
    }
    let w: Vec<f64> = rows.iter().map(|r| r.positions.len() as f64).collect();
    let method = format!(
        "KL(A || B) in float64 over the full vocabulary, A = the reference in its own precision, B = the same reference in a second precision; per row the mean over scored positions, then position-weighted; {}",
        boot::METHOD
    );
    let kinds: BTreeSet<&str> = rows.iter().map(|r| r.kind.as_str()).collect();
    let mut per_kind = Map::new();
    let mut figures = vec![];
    for k in kinds {
        let ix: Vec<usize> = (0..rows.len()).filter(|i| rows[*i].kind == k).collect();
        let (v, wk, t): (Vec<f64>, Vec<f64>, Vec<f64>) =
            (ix.iter().map(|i| kl[*i]).collect(), ix.iter().map(|i| w[*i]).collect(), ix.iter().map(|i| top1[*i]).collect());
        let ci = boot::interval(&v, &wk);
        per_kind.insert(k.into(), json!({"kl": {"est": pooled(&v, &wk), "ci95": ci}, "top1": pooled(&t, &wk), "rows": ix.len(), "positions": wk.iter().sum::<f64>()}));
        figures.push(Figure::new(format!("floor.{k}"), pooled(&v, &wk), "nats", Label::Measured, method.clone()).ci(ci));
    }
    let worst = rep.iter().cloned().fold(0.0f64, f64::max);
    let deterministic = worst <= repeat_tol;
    figures.push(Figure::new("repeat.max_kl", worst, "nats", Label::Measured, "largest per-position KL(A || A') over every row"));
    let ids: Vec<String> = rows.iter().map(|r| format!("{}:{}:{:?}:{:?}", r.id, r.kind, r.tokens, r.positions)).collect();
    let out = json!({
        "schema": "rexl3.quant.floor.v1", "family": family, "method": method,
        "rows_sha256": record::sha256_bytes(ids.join("\n").as_bytes()), "rows": rows.len(), "positions": w.iter().sum::<f64>(),
        "per_kind": per_kind,
        "pooled": {"kl": {"est": pooled(&kl, &w), "ci95": boot::interval(&kl, &w)}, "top1": pooled(&top1, &w)},
        "repeat": {"max_kl": worst, "tolerance": repeat_tol, "deterministic": deterministic},
    });
    Ok((out, figures))
}

/// Merges a floor into a per-family table.
pub fn merge_table(table: &Path, floor: &Value) -> StageResult<Value> {
    let mut t: Value = match std::fs::read_to_string(table) {
        Ok(s) => serde_json::from_str(&s)?,
        Err(_) => json!({"schema": "rexl3.quant.floor-table.v1", "families": {}}),
    };
    let fam = floor["family"].as_str().unwrap_or("unknown").to_string();
    let entries = t["families"][&fam].as_array().cloned().unwrap_or_default();
    let mut kept: Vec<Value> = entries.into_iter().filter(|e| e["rows_sha256"] != floor["rows_sha256"]).collect();
    kept.push(json!({"rows_sha256": floor["rows_sha256"], "rows": floor["rows"], "positions": floor["positions"],
        "per_kind": floor["per_kind"], "method": floor["method"]}));
    t["families"][&fam] = Value::Array(kept);
    record::write_json(table, &t)?;
    Ok(t)
}

pub fn command(argv: impl Iterator<Item = String>) -> ExitCode {
    let a = match Args::parse(
        argv,
        &["rows", "reference", "second", "repeat", "family", "out", "table", "repeat-tol"],
        &["dry-run", "redo"],
    ) {
        Ok(Parsed::Args(a)) => a,
        Ok(Parsed::Help) => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(e) => return usage("floor", HELP, &e),
    };
    match run(&a) {
        Ok(c) => c,
        Err(e) => fail(e),
    }
}

fn run(a: &Args) -> StageResult<ExitCode> {
    let p = |n: &str| a.need(n).map(PathBuf::from).map_err(StageFail::Failed);
    let (rows_p, ra, rb, r2, out) = (p("rows")?, p("reference")?, p("second")?, p("repeat")?, p("out")?);
    let family = a.need("family").map_err(StageFail::Failed)?.to_string();
    let tol: f64 = a.num("repeat-tol", 1e-9).map_err(StageFail::Failed)?;
    let rows = load_rows(&rows_p)?;
    if a.flag("dry-run") {
        print(&record::plan(
            "floor",
            &[rows_p, ra, rb, r2].iter().map(|x| x.display().to_string()).collect::<Vec<_>>(),
            &[out.join("floor.json").display().to_string(), a.get("table").unwrap_or("(no table)").to_string()],
            &[format!(
                "{} rows, {} positions; three logits files a row are read one row at a time",
                rows.len(),
                rows.iter().map(|r| r.positions.len()).sum::<usize>()
            )],
        ));
        return Ok(ExitCode::SUCCESS);
    }
    let ins = record::inputs(
        &[("rows", &rows_p), ("reference", &ra), ("second", &rb), ("repeat", &r2)],
        &[("family", family.clone()), ("repeat_tol", tol.to_string())],
    )?;
    let mut st = StageRecord::new("floor", ins.clone());
    if st.begin(&out, a.flag("redo"))? == Begin::AlreadyDone {
        println!("floor: {} is done with these inputs (pass --redo to run again)", out.display());
        return Ok(ExitCode::SUCCESS);
    }
    let (floor, figures) = measure(&rows, &ra, &rb, &r2, &family, tol)?;
    record::write_json(&out.join("floor.json"), &floor)?;
    let mut r = Receipt::new("floor", &ins, json!({"family": family, "repeat_tol": tol}));
    r.figures = figures;
    r.outputs.insert("floor.json".into(), String::new());
    r.write(&out)?;
    if floor["repeat"]["deterministic"] != true {
        return Err(Refusal {
            stage: "floor".into(),
            missing: vec![format!("the reference is not deterministic: KL(A || A') reaches {} (tolerance {tol})", floor["repeat"]["max_kl"])],
            remedy: "fix the reference run (threads, nondeterministic kernels) before using this floor; floor.json is kept for inspection, the table is not updated".into(),
        }
        .into());
    }
    if let Some(t) = a.get("table") {
        merge_table(Path::new(t), &floor)?;
    }
    st.finish(&out)?;
    print(&json!({"per_kind": floor["per_kind"], "pooled": floor["pooled"], "repeat": floor["repeat"]}));
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::advanced::npy;

    #[test]
    fn the_floor_is_the_second_precisions_kl_and_a_nondeterministic_repeat_is_caught() {
        let d = std::env::temp_dir().join(format!("floor-{}", std::process::id()));
        let rows: Vec<Row> = (0..4)
            .map(|i| Row {
                id: format!("r{i}"),
                kind: if i < 2 { "books".into() } else { "tools".into() },
                tokens: vec![1, 2, 3, 0],
                positions: vec![0, 1, 2],
            })
            .collect();
        for (sub, eps) in [("a", 0.0), ("b", 0.01), ("a2", 0.0), ("a3", 0.2)] {
            std::fs::create_dir_all(d.join(sub)).unwrap();
            for (i, r) in rows.iter().enumerate() {
                let data: Vec<f64> = (0..12).map(|j| (j as f64 * 0.3).sin() + eps * ((i + j) as f64).cos()).collect();
                npy::write(&d.join(sub).join(format!("{}.npy", r.id)), &[3, 4], &data, npy::Dtype::F8).unwrap();
            }
        }
        let (f, figs) = measure(&rows, &d.join("a"), &d.join("b"), &d.join("a2"), "tiny", 1e-9).unwrap();
        assert_eq!(f["repeat"]["deterministic"], true);
        assert!(f["per_kind"]["books"]["kl"]["est"].as_f64().unwrap() > 0.0);
        assert!(figs.iter().any(|x| x.name == "floor.tools"));
        let (g, _) = measure(&rows, &d.join("a"), &d.join("b"), &d.join("a3"), "tiny", 1e-9).unwrap();
        assert_eq!(g["repeat"]["deterministic"], false);
        let t = d.join("table.json");
        merge_table(&t, &f).unwrap();
        let t2 = merge_table(&t, &f).unwrap();
        assert_eq!(t2["families"]["tiny"].as_array().unwrap().len(), 1, "same rows replace their entry");
        std::fs::remove_dir_all(&d).ok();
    }
}
