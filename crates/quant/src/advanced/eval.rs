// The token metrics, the exact McNemar test and the drafter's prefix acceptance below are ported from vcruz305's
// SAGE-EXL3 (`hy4_flash/evaluate.py`), MIT License, Copyright (c) 2026 Victor Angel Cruz; recorded in
// THIRD_PARTY_NOTICES.md. Re-expressed in Rust; the floor multiples and the paired acceptance interval are REXL3's.

//! `rexl3-quant eval`: the quick validation of a pack, and the evaluation of a drafter pack.
//!
//! **Pack (`--role target`, the default).** Scores a pack's logits against saved reference logits on the same rows, in
//! float64 over the full vocabulary: KL (mean and quantiles), total variation, top-1 and top-5 agreement, top-5
//! overlap, logit cosine, the reference's and the pack's NLL of the labels and their difference, and an exact McNemar
//! test of top-1 correctness against the labels. Per kind of row, and pooled; with `--floor-table` the KL is also given
//! as a multiple of the floor for each kind. Labels are the next token (`--labels next`, the scan's convention) or the
//! token at the same position (`--labels same`, for logits stored already shifted).
//!
//! **Drafter (`--role drafter`).** A drafter pack is judged by acceptance, not KL: on identical anchors, its proposals and
//! its source's are each accepted as long as they match the target's tokens (a prefix: the first miss ends the round).
//! Reports accepted tokens per round for both, per position match rates, and the paired difference with an anchor
//! bootstrap interval.
//!
//! No figure here is a pass mark: `--compare top1=X,kl=Y` prints the margins against thresholds the user names.

use super::args::{Args, Parsed};
use super::boot;
use super::npy;
use super::record::{self, Begin, Figure, Label, Receipt, StageFail, StageRecord, StageResult};
use super::scan::{load_rows, read_row_logits, Floor, Row};
use super::{fail, print, usage};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Per-token metric arrays.
#[derive(Default, Clone, Debug)]
pub struct Tokens {
    pub kl: Vec<f64>,
    pub tv: Vec<f64>,
    pub top1: Vec<f64>,
    pub top5: Vec<f64>,
    pub top5_overlap: Vec<f64>,
    pub cosine: Vec<f64>,
    pub nll_t: Vec<f64>,
    pub nll_s: Vec<f64>,
    pub t_correct: Vec<bool>,
    pub s_correct: Vec<bool>,
}

impl Tokens {
    fn extend(&mut self, o: &Tokens) {
        self.kl.extend(&o.kl);
        self.tv.extend(&o.tv);
        self.top1.extend(&o.top1);
        self.top5.extend(&o.top5);
        self.top5_overlap.extend(&o.top5_overlap);
        self.cosine.extend(&o.cosine);
        self.nll_t.extend(&o.nll_t);
        self.nll_s.extend(&o.nll_s);
        self.t_correct.extend(&o.t_correct);
        self.s_correct.extend(&o.s_correct);
    }
}

fn log_softmax(x: &[f64]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let s = x.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    x.iter().map(|v| v - m - s).collect()
}

fn top_k(x: &[f64], k: usize) -> Vec<usize> {
    let mut ix: Vec<usize> = (0..x.len()).collect();
    ix.sort_by(|a, b| x[*b].total_cmp(&x[*a]).then(a.cmp(b)));
    ix.truncate(k);
    ix
}

/// The token metrics of one row: teacher (reference) against student (pack) logits, with labels.
pub fn token_metrics(t: &npy::Array, s: &npy::Array, labels: &[Option<usize>]) -> Result<Tokens, String> {
    if t.shape != s.shape || t.shape.len() != 2 {
        return Err(format!("reference {:?} and pack {:?} logits must be the same [positions, vocab]", t.shape, s.shape));
    }
    if t.rows() != labels.len() {
        return Err(format!("{} positions, {} labels", t.rows(), labels.len()));
    }
    let v = t.cols();
    let mut out = Tokens::default();
    for (i, &slot) in labels.iter().enumerate() {
        let (tr, sr) = (t.row(i), s.row(i));
        if tr.iter().chain(sr).any(|x| !x.is_finite()) {
            return Err(format!("position {i}: non-finite logits"));
        }
        // a position with no label (no next token) is not scored, so no invented label enters a metric
        let Some(label) = slot else { continue };
        if label >= v {
            return Err(format!("position {i}: label {label} outside the vocabulary of {v}"));
        }
        let (lp, ls) = (log_softmax(tr), log_softmax(sr));
        out.kl.push(lp.iter().zip(&ls).map(|(a, b)| a.exp() * (a - b)).sum());
        out.tv.push(0.5 * lp.iter().zip(&ls).map(|(a, b)| (a.exp() - b.exp()).abs()).sum::<f64>());
        let (t5, s5) = (top_k(tr, 5), top_k(sr, 5));
        out.top1.push(f64::from(t5[0] == s5[0]));
        out.top5.push(f64::from(s5.contains(&t5[0])));
        out.top5_overlap.push(s5.iter().filter(|x| t5.contains(x)).count() as f64 / s5.len() as f64);
        let den = tr.iter().map(|x| x * x).sum::<f64>().sqrt() * sr.iter().map(|x| x * x).sum::<f64>().sqrt();
        out.cosine.push(if den > 0.0 { tr.iter().zip(sr).map(|(a, b)| a * b).sum::<f64>() / den } else { 0.0 });
        out.nll_t.push(-lp[label]);
        out.nll_s.push(-ls[label]);
        out.t_correct.push(t5[0] == label);
        out.s_correct.push(s5[0] == label);
    }
    Ok(out)
}

/// The exact two-sided McNemar test of paired correctness.
pub fn mcnemar(t: &[bool], s: &[bool]) -> Value {
    let t_only = t.iter().zip(s).filter(|(a, b)| **a && !**b).count();
    let s_only = t.iter().zip(s).filter(|(a, b)| !**a && **b).count();
    let n = t_only + s_only;
    let p = if n == 0 {
        1.0
    } else {
        let k = t_only.min(s_only);
        let mut lc = 0.0f64;
        let mut terms = Vec::with_capacity(k + 1);
        for i in 0..=k {
            if i > 0 {
                lc += ((n - i + 1) as f64).ln() - (i as f64).ln();
            }
            terms.push(lc - n as f64 * 2f64.ln());
        }
        let peak = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (2.0 * peak.exp() * terms.iter().map(|x| (x - peak).exp()).sum::<f64>()).min(1.0)
    };
    json!({"tokens": t.len(), "both_correct": t.iter().zip(s).filter(|(a, b)| **a && **b).count(),
        "teacher_only": t_only, "student_only": s_only, "discordant": n, "p_value_exact_two_sided": p})
}

fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    boot::percentile(&s, q * 100.0)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// The summary of a set of tokens.
pub fn summary(m: &Tokens) -> Value {
    let (nt, ns) = (mean(&m.nll_t), mean(&m.nll_s));
    json!({
        "tokens": m.kl.len(), "kl_mean": mean(&m.kl), "kl_p50": quantile(&m.kl, 0.5), "kl_p95": quantile(&m.kl, 0.95),
        "kl_p99": quantile(&m.kl, 0.99), "mean_tv": mean(&m.tv), "top1_agreement": mean(&m.top1), "top5_agreement": mean(&m.top5),
        "top5_overlap": mean(&m.top5_overlap), "logit_cosine": mean(&m.cosine), "teacher_nll": nt, "student_nll": ns,
        "nll_delta": ns - nt, "teacher_ppl": nt.exp(), "student_ppl": ns.exp(), "mcnemar": mcnemar(&m.t_correct, &m.s_correct),
    })
}

/// A pack's quick validation over rows.
pub fn eval_target(
    rows: &[Row],
    reference: &Path,
    pack: &Path,
    labels_next: bool,
    floor: &Floor,
) -> StageResult<(Value, Vec<Figure>)> {
    let mut by_kind: BTreeMap<String, Tokens> = BTreeMap::new();
    let mut row_kl = Vec::new();
    let mut row_w = Vec::new();
    let mut all = Tokens::default();
    for r in rows {
        let t = read_row_logits(reference, r)?;
        let s = read_row_logits(pack, r)?;
        // the label of a position is the token after it; a row's last token has none, so that position is not scored
        let labels: Vec<Option<usize>> = if labels_next {
            r.positions.iter().map(|&p| r.tokens.get(p + 1).map(|t| *t as usize)).collect()
        } else {
            r.positions.iter().map(|&p| Some(r.tokens[p] as usize)).collect()
        };
        let m = token_metrics(&t, &s, &labels).map_err(|e| StageFail::Failed(format!("row {}: {e}", r.id)))?;
        if m.kl.is_empty() {
            return Err(StageFail::Failed(format!(
                "row {}: no scored position has a label (every scored position is the row's last token)",
                r.id
            )));
        }
        row_kl.push(mean(&m.kl));
        row_w.push(m.kl.len() as f64);
        by_kind.entry(r.kind.clone()).or_default().extend(&m);
        all.extend(&m);
    }
    let method = "float64 over the full vocabulary, pack logits against saved reference logits on the same rows; token-weighted";
    let mut kinds = Map::new();
    let mut figures = vec![];
    for (k, m) in &by_kind {
        let mut s = summary(m);
        let ix: Vec<usize> = (0..rows.len()).filter(|i| &rows[*i].kind == k).collect();
        let ci =
            boot::interval(&ix.iter().map(|i| row_kl[*i]).collect::<Vec<_>>(), &ix.iter().map(|i| row_w[*i]).collect::<Vec<_>>());
        s["kl_mean_ci95"] = json!(ci);
        figures.push(
            Figure::new(
                format!("kl.{k}"),
                s["kl_mean"].as_f64().unwrap_or(f64::NAN),
                "nats",
                Label::Measured,
                format!("{method}; {}", boot::METHOD),
            )
            .ci(ci),
        );
        figures.push(Figure::new(
            format!("top1.{k}"),
            s["top1_agreement"].as_f64().unwrap_or(f64::NAN),
            "fraction",
            Label::Measured,
            method,
        ));
        if let Floor::Table { per_kind, path, .. } = floor {
            match per_kind.get(k) {
                Some(f) if *f > 0.0 => {
                    let x = s["kl_mean"].as_f64().unwrap_or(f64::NAN) / f;
                    s["floor_multiple"] = json!({"est": x, "ci95": [ci[0] / f, ci[1] / f]});
                    figures.push(
                        Figure::new(
                            format!("floor_multiple.{k}"),
                            x,
                            "x floor",
                            Label::Measured,
                            format!(
                                "pack KL over the floor table's KL for this kind ({}); the table's interval is not propagated",
                                path.display()
                            ),
                        )
                        .ci([ci[0] / f, ci[1] / f]),
                    );
                }
                _ => {
                    s["floor_multiple"] = json!(format!("no floor for kind `{k}`: run `rexl3-quant floor` on rows of this kind"))
                }
            }
        }
        kinds.insert(k.clone(), s);
    }
    let pooled = summary(&all);
    figures.push(
        Figure::new("kl.pooled", pooled["kl_mean"].as_f64().unwrap_or(f64::NAN), "nats", Label::Measured, method)
            .ci(boot::interval(&row_kl, &row_w)),
    );
    figures.push(Figure::new(
        "top1.pooled",
        pooled["top1_agreement"].as_f64().unwrap_or(f64::NAN),
        "fraction",
        Label::Measured,
        method,
    ));
    let keys = [
        "top1_agreement",
        "top5_agreement",
        "top5_overlap",
        "kl_mean",
        "mean_tv",
        "logit_cosine",
        "teacher_nll",
        "student_nll",
        "nll_delta",
    ];
    let macro_: Map<String, Value> = keys
        .iter()
        .map(|k| (k.to_string(), json!(mean(&kinds.values().filter_map(|c| c[*k].as_f64()).collect::<Vec<_>>()))))
        .collect();
    Ok((
        json!({"role": "target", "method": method, "labels": if labels_next { "next" } else { "same" }, "rows": rows.len(),
        "pooled": pooled, "macro_over_kinds": macro_, "per_kind": kinds}),
        figures,
    ))
}

/// Accepted tokens of one round: the prefix of proposals equal to the target's tokens (a pad never matches).
pub fn accepted(proposed: &[usize], target: &[usize]) -> usize {
    proposed.iter().zip(target).take_while(|(a, b)| a == b && **a != PAD).count()
}

/// The value a `-1` in a token array stands for: a proposal or a target that ends before the full depth. It matches
/// nothing, so a pad never extends an accepted prefix, and two pads do not agree.
pub const PAD: usize = usize::MAX;

/// One token-array value: a token id, or the `-1` pad ([`PAD`]). Any other negative or fractional value is refused.
fn token_or_pad(x: f64, p: &Path) -> StageResult<usize> {
    if x == -1.0 {
        Ok(PAD)
    } else if x >= 0.0 && x.fract() == 0.0 {
        Ok(x as usize)
    } else {
        Err(StageFail::Failed(format!("{}: value {x} is neither a token id nor the -1 pad", p.display())))
    }
}

/// Proposed (or target) tokens `[anchors, depth]`: an id array, or logits `[anchors, depth, vocab]` (argmax).
fn tokens_2d(p: &Path) -> StageResult<Vec<Vec<usize>>> {
    let a = npy::read(p)?;
    match a.shape.len() {
        2 => (0..a.shape[0])
            .map(|i| {
                a.data[i * a.shape[1]..(i + 1) * a.shape[1]]
                    .iter()
                    .map(|x| token_or_pad(*x, p))
                    .collect::<StageResult<Vec<usize>>>()
            })
            .collect(),
        3 => {
            let (n, d, v) = (a.shape[0], a.shape[1], a.shape[2]);
            Ok((0..n).map(|i| (0..d).map(|j| top_k(&a.data[(i * d + j) * v..(i * d + j + 1) * v], 1)[0]).collect()).collect())
        }
        _ => Err(StageFail::Failed(format!(
            "{}: {:?} is neither [anchors, depth] tokens nor [anchors, depth, vocab] logits",
            p.display(),
            a.shape
        ))),
    }
}

/// A drafter pack against its source, on identical anchors.
pub fn eval_drafter(rows: &[String], source: &Path, pack: &Path, target: &Path) -> StageResult<(Value, Vec<Figure>)> {
    let (mut acc_s, mut acc_p) = (Vec::new(), Vec::new());
    let mut depth = 0;
    let mut pos_match = (Vec::<usize>::new(), Vec::<usize>::new(), 0usize);
    for r in rows {
        let f = |d: &Path| d.join(format!("{r}.npy"));
        let (s, p, t) = (tokens_2d(&f(source))?, tokens_2d(&f(pack))?, tokens_2d(&f(target))?);
        if s.len() != t.len() || p.len() != t.len() {
            return Err(StageFail::Failed(format!(
                "row {r}: anchors differ (source {}, pack {}, target {}): the anchors must be identical",
                s.len(),
                p.len(),
                t.len()
            )));
        }
        if let Some(i) = (0..t.len()).find(|&i| s[i].len() != t[i].len() || p[i].len() != t[i].len()) {
            return Err(StageFail::Failed(format!(
                "row {r}: anchor {i} has depths source {}, pack {}, target {}: the depths must be identical, or a shorter \
                 proposal caps the accepted count",
                s[i].len(),
                p[i].len(),
                t[i].len()
            )));
        }
        for i in 0..t.len() {
            depth = depth.max(t[i].len());
            acc_s.push(accepted(&s[i], &t[i]) as f64);
            acc_p.push(accepted(&p[i], &t[i]) as f64);
            if pos_match.0.len() < depth {
                pos_match.0.resize(depth, 0);
                pos_match.1.resize(depth, 0);
            }
            for j in 0..t[i].len() {
                pos_match.0[j] += usize::from(s[i].get(j) == Some(&t[i][j]) && t[i][j] != PAD);
                pos_match.1[j] += usize::from(p[i].get(j) == Some(&t[i][j]) && t[i][j] != PAD);
            }
            pos_match.2 += 1;
        }
    }
    let n = acc_s.len();
    if n == 0 {
        return Err(StageFail::Failed("no anchors".into()));
    }
    let d: Vec<f64> = acc_p.iter().zip(&acc_s).map(|(a, b)| a - b).collect();
    let w = vec![1.0; n];
    let ci = boot::interval(&d, &w);
    let method = "greedy proposals accepted as a prefix of the target's tokens on identical anchors (the first miss ends the round); paired by anchor";
    let rate = |v: &[usize]| v.iter().map(|x| *x as f64 / pos_match.2 as f64).collect::<Vec<_>>();
    let v = json!({"role": "drafter", "method": method, "anchors": n, "depth": depth,
        "source_accepted_per_round": mean(&acc_s), "pack_accepted_per_round": mean(&acc_p),
        "difference": {"est": mean(&d), "ci95": ci, "method": boot::METHOD.replace("position-weighted", "anchor resamples")},
        "source_match_rate_by_position": rate(&pos_match.0), "pack_match_rate_by_position": rate(&pos_match.1)});
    let figs = vec![
        Figure::new("source_accepted_per_round", mean(&acc_s), "tokens", Label::Measured, method),
        Figure::new("pack_accepted_per_round", mean(&acc_p), "tokens", Label::Measured, method),
        Figure::new(
            "accepted_difference",
            mean(&d),
            "tokens",
            Label::Measured,
            format!("{method}; pack minus source; anchor bootstrap, 10,000 resamples, SplitMix64 seed 0"),
        )
        .ci(ci),
    ];
    Ok((v, figs))
}

pub const HELP: &str = "rexl3-quant eval: quick validation of a pack, or a drafter pack's acceptance against its source

usage: rexl3-quant eval --rows ROWS.json --reference DIR --pack-logits DIR --out DIR [--floor-table FLOOR.json]
                        [--labels next|same] [--compare top1=X,kl=Y] [--dry-run] [--redo]
       rexl3-quant eval --role drafter --anchors ROW,ROW,... --source-draft DIR --pack-draft DIR --target DIR --out DIR

  target: --reference and --pack-logits hold DIR/<row>.npy logits at the rows' scored positions (or every position)
  drafter: DIR/<row>.npy per anchor set: proposed tokens [anchors, depth] or logits [anchors, depth, vocab]; --target
           holds the target's tokens at the same anchors
  --compare NAME=X,... margins against thresholds you name (target: top1, kl; drafter: accepted, difference); nothing is a pass mark
writes DIR/eval.json, DIR/receipt.json, DIR/stage.json.";

pub fn command(argv: impl Iterator<Item = String>) -> ExitCode {
    let a = match Args::parse(
        argv,
        &[
            "rows",
            "reference",
            "pack-logits",
            "out",
            "floor-table",
            "labels",
            "compare",
            "role",
            "anchors",
            "source-draft",
            "pack-draft",
            "target",
        ],
        &["dry-run", "redo"],
    ) {
        Ok(Parsed::Args(a)) => a,
        Ok(Parsed::Help) => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(e) => return usage("eval", HELP, &e),
    };
    match run(&a) {
        Ok(c) => c,
        Err(e) => fail(e),
    }
}

fn run(a: &Args) -> StageResult<ExitCode> {
    let p = |n: &str| a.need(n).map(PathBuf::from).map_err(StageFail::Failed);
    let out = p("out")?;
    let role = a.get("role").unwrap_or("target");
    type Named<'a, T> = Vec<(&'a str, T)>;
    let (paths, settings): (Named<PathBuf>, Named<String>) = match role {
        "target" => (
            vec![("rows", p("rows")?), ("reference", p("reference")?), ("pack_logits", p("pack-logits")?)],
            vec![
                ("labels", a.get("labels").unwrap_or("next").into()),
                ("floor_table", a.get("floor-table").unwrap_or("none").into()),
                ("compare", a.get("compare").unwrap_or("").into()),
            ],
        ),
        "drafter" => (
            vec![("source_draft", p("source-draft")?), ("pack_draft", p("pack-draft")?), ("target", p("target")?)],
            vec![
                ("anchors", a.need("anchors").map_err(StageFail::Failed)?.into()),
                ("compare", a.get("compare").unwrap_or("").into()),
            ],
        ),
        r => return Err(StageFail::Failed(format!("--role `{r}`: target or drafter"))),
    };
    if a.flag("dry-run") {
        print(&record::plan(
            "eval",
            &paths.iter().map(|(_, x)| x.display().to_string()).collect::<Vec<_>>(),
            &[out.join("eval.json").display().to_string()],
            &[format!("role {role}; one row's logits in memory at a time")],
        ));
        return Ok(ExitCode::SUCCESS);
    }
    let refs: Vec<(&str, &Path)> = paths.iter().map(|(k, x)| (*k, x.as_path())).collect();
    let ins = record::inputs(&refs, &settings)?;
    let mut st = StageRecord::new("eval", ins.clone());
    if st.begin(&out, a.flag("redo"))? == Begin::AlreadyDone {
        println!("eval: {} is done with these inputs (pass --redo to run again)", out.display());
        return Ok(ExitCode::SUCCESS);
    }
    let (mut v, figs) = if role == "target" {
        let rows = load_rows(&paths[0].1)?;
        let floor = match a.get("floor-table") {
            Some(t) => Floor::table(Path::new(t))?,
            None => Floor::None,
        };
        let labels_next = match a.get("labels").unwrap_or("next") {
            "next" => true,
            "same" => false,
            l => return Err(StageFail::Failed(format!("--labels `{l}`: next or same"))),
        };
        eval_target(&rows, &paths[1].1, &paths[2].1, labels_next, &floor)?
    } else {
        let anchors: Vec<String> = a.need("anchors").map_err(StageFail::Failed)?.split(',').map(String::from).collect();
        eval_drafter(&anchors, &paths[0].1, &paths[1].1, &paths[2].1)?
    };
    if let Some(c) = a.get("compare") {
        let mut m = Map::new();
        for part in c.split(',') {
            let (k, x) = part.split_once('=').ok_or_else(|| StageFail::Failed(format!("--compare `{part}`: NAME=VALUE")))?;
            let x: f64 = x.parse().map_err(|_| StageFail::Failed(format!("--compare `{part}`")))?;
            // the value this role's stage reports under the name, and whether lower is better; any other name is refused
            // by name rather than left null
            let (have, lower_is_better) = match (role, k) {
                ("target", "top1") => (v["pooled"]["top1_agreement"].as_f64(), false),
                ("target", "kl") => (v["pooled"]["kl_mean"].as_f64(), true),
                ("drafter", "accepted") => (v["pack_accepted_per_round"].as_f64(), false),
                ("drafter", "difference") => (v["difference"]["est"].as_f64(), false),
                _ => {
                    return Err(StageFail::Failed(format!(
                        "--compare `{k}`: not a metric of role {role} (target: top1, kl; drafter: accepted, difference)"
                    )))
                }
            };
            let margin = have.map(|h| if lower_is_better { x - h } else { h - x });
            m.insert(k.into(), json!({"threshold": x, "value": have, "margin": margin}));
        }
        v["compare"] = Value::Object(m);
    }
    record::write_json(&out.join("eval.json"), &v)?;
    let mut r = Receipt::new("eval", &ins, json!({"role": role}));
    r.figures = figs;
    r.outputs.insert("eval.json".into(), String::new());
    r.write(&out)?;
    st.finish(&out)?;
    print(&v);
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_logits_score_zero_and_metrics_agree_with_their_definitions() {
        let t = npy::Array { shape: vec![2, 6], data: vec![1.0, 2.0, 0.5, 0.1, 3.0, -1.0, 0.0, 0.0, 1.0, 2.0, 0.3, 0.2] };
        let m = token_metrics(&t, &t, &[Some(4), Some(3)]).unwrap();
        assert!(m.kl.iter().all(|x| x.abs() < 1e-15) && m.tv.iter().all(|x| x.abs() < 1e-15));
        assert_eq!(m.top1, [1.0, 1.0]);
        assert_eq!(m.t_correct, [true, true]);
        let mut s = t.clone();
        s.data[4] = -5.0;
        let m2 = token_metrics(&t, &s, &[Some(4), Some(3)]).unwrap();
        assert!(m2.kl[0] > 0.0 && m2.top1[0] == 0.0 && m2.nll_s[0] > m2.nll_t[0]);
        assert!(token_metrics(&t, &s, &[Some(9), Some(0)]).unwrap_err().contains("outside the vocabulary"));
    }

    #[test]
    fn mcnemar_matches_the_exact_binomial() {
        // 1 vs 7 discordant: p = 2 * P(X <= 1), X ~ Bin(8, 1/2) = 2 * 9/256
        let t = [true, false, false, false, false, false, false, false];
        let s = [false, true, true, true, true, true, true, true];
        let v = mcnemar(&t, &s);
        assert!((v["p_value_exact_two_sided"].as_f64().unwrap() - 18.0 / 256.0).abs() < 1e-12);
        assert_eq!(mcnemar(&[true], &[true])["p_value_exact_two_sided"], 1.0);
    }

    #[test]
    fn acceptance_is_a_prefix_and_paired_by_anchor() {
        assert_eq!(accepted(&[1, 2, 3, 9, 5], &[1, 2, 3, 4, 5]), 3);
        assert_eq!(accepted(&[0, 2], &[1, 2]), 0);
        let d = std::env::temp_dir().join(format!("draft-{}", std::process::id()));
        for (sub, rows) in [
            ("src", vec![1.0, 2.0, 3.0, 1.0, 2.0, 9.0]),
            ("pack", vec![1.0, 2.0, 9.0, 1.0, 2.0, 9.0]),
            ("tgt", vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]),
        ] {
            std::fs::create_dir_all(d.join(sub)).unwrap();
            npy::write(&d.join(sub).join("a.npy"), &[2, 3], &rows, npy::Dtype::I8).unwrap();
        }
        let (v, _) = eval_drafter(&["a".into()], &d.join("src"), &d.join("pack"), &d.join("tgt")).unwrap();
        assert_eq!(v["source_accepted_per_round"], 2.5);
        assert_eq!(v["pack_accepted_per_round"], 2.0);
        assert_eq!(v["difference"]["est"], -0.5);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn a_position_without_a_next_token_is_not_scored_against_an_invented_label() {
        let t = npy::Array { shape: vec![2, 6], data: vec![1.0, 2.0, 0.5, 0.1, 3.0, -1.0, 0.0, 0.0, 1.0, 2.0, 0.3, 0.2] };
        let m = token_metrics(&t, &t, &[Some(4), None]).unwrap();
        assert_eq!((m.kl.len(), m.nll_t.len(), m.t_correct.len()), (1, 1, 1));
        let d = std::env::temp_dir().join(format!("eval-last-{}", std::process::id()));
        for sub in ["ref", "pack"] {
            std::fs::create_dir_all(d.join(sub)).unwrap();
        }
        let logits: Vec<f64> = (0..18).map(|i| ((i * 7) % 5) as f64 * 0.5).collect();
        npy::write(&d.join("ref").join("a.npy"), &[3, 6], &logits, npy::Dtype::F8).unwrap();
        npy::write(&d.join("pack").join("a.npy"), &[3, 6], &logits, npy::Dtype::F8).unwrap();
        let row = |positions: Vec<usize>| Row { id: "a".into(), kind: "text".into(), tokens: vec![1, 2, 3], positions };
        // position 0 is scored against token 2; position 2 (the row's last token) is not scored at all
        let (v, _) = eval_target(&[row(vec![0, 2])], &d.join("ref"), &d.join("pack"), true, &Floor::None).unwrap();
        assert_eq!(v["pooled"]["tokens"], 1);
        let e = match eval_target(&[row(vec![2])], &d.join("ref"), &d.join("pack"), true, &Floor::None) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a row with no labelled position is refused"),
        };
        assert!(e.contains("no scored position has a label"), "{e}");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn a_pad_never_matches_and_drafter_depths_must_agree() {
        assert_eq!(accepted(&[0, 5], &[PAD, 5]), 0, "a target pad does not match a proposed 0");
        assert_eq!(accepted(&[PAD, 5], &[PAD, 5]), 0, "two pads do not agree");
        let d = std::env::temp_dir().join(format!("draft-pad-{}", std::process::id()));
        for sub in ["src", "pack", "tgt"] {
            std::fs::create_dir_all(d.join(sub)).unwrap();
        }
        // the target pads its second depth and the proposals offer 0 there: a pad must not be accepted as that 0
        npy::write(&d.join("tgt").join("a.npy"), &[1, 2], &[1.0, -1.0], npy::Dtype::I8).unwrap();
        npy::write(&d.join("src").join("a.npy"), &[1, 2], &[1.0, 0.0], npy::Dtype::I8).unwrap();
        npy::write(&d.join("pack").join("a.npy"), &[1, 2], &[1.0, 0.0], npy::Dtype::I8).unwrap();
        let (v, _) = eval_drafter(&["a".into()], &d.join("src"), &d.join("pack"), &d.join("tgt")).unwrap();
        assert_eq!(v["source_accepted_per_round"], 1.0);
        assert_eq!(v["pack_accepted_per_round"], 1.0);
        // proposals of another depth are refused by name, not capped
        npy::write(&d.join("pack").join("a.npy"), &[1, 3], &[1.0, 2.0, 3.0], npy::Dtype::I8).unwrap();
        let e = match eval_drafter(&["a".into()], &d.join("src"), &d.join("pack"), &d.join("tgt")) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("differing depths are refused"),
        };
        assert!(e.contains("the depths must be identical"), "{e}");
        std::fs::remove_dir_all(&d).ok();
    }
}
