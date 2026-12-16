//! The refine passes over a flash record, with the grid encoder: every decision with its held-out figures, and the encode
//! each linear ships. A decision that is not kept must ship the plain encode, bit for bit; each pass checks that and
//! fails instead of reporting a decision it cannot back.

use super::down_correction::DownCorrected;
use super::grid::{GridDecode, GridEncoder};
use super::head_refit::HeadRefit;
use super::record::FlashRecord;
use gb_quant::advanced::record::{Figure, Label, Refusal, StageFail, StageResult};
use gb_quant::hy_v4_flash::experts::{self, Linear};
use gb_quant::hy_v4_flash::layer::{Encoded, Encoder};
use gb_quant::hy_v4_flash::roles::Geometry;
use gb_quant::source::Source;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// The method every held-out figure carries.
pub const METHOD: &str =
    "held-out relative error of the decoded linear on held-out documents (grid encoder: CPU verification, not a pack)";

/// The head's key: the name its linear carries in the pack, and in the refit's records.
pub const HEAD_KEY: &str = "lm_head";

/// A shipped encode and its linear's shape: `k` inputs, `n` outputs.
pub struct Shipped {
    pub k: usize,
    pub n: usize,
    pub enc: Encoded,
}

/// What a pass decided and shipped.
pub struct Pass {
    /// One per decision, in order: the library's record fields, plus `key`, `status` (`kept`, `reverted` or `skipped`),
    /// `shipped` (`corrected` or `plain`) and `bit_identical_to_plain`.
    pub decisions: Vec<Value>,
    /// The shipped encode of every linear, by key.
    pub shipped: BTreeMap<String, Shipped>,
    pub summary: Value,
    pub figures: Vec<Figure>,
}

fn refusal(missing: Vec<String>) -> StageFail {
    StageFail::Refused(Refusal {
        stage: "refine".into(),
        missing,
        remedy: "the source must be the checkpoint folder of the config's model: the stacked expert tensors and lm_head.weight"
            .into(),
    })
}

fn internal(msg: String) -> StageFail {
    StageFail::Failed(format!("internal: {msg}: the decision cannot be backed by the encode it ships"))
}

fn same(a: &Encoded, b: &Encoded) -> bool {
    a.suh == b.suh && a.svh == b.svh && a.trellis == b.trellis
}

/// `kept`: the corrected down ships. `reverted`: a candidate or a strength lost on the held-out rows. `skipped`: no
/// trial was made, and the record's reason says why.
fn down_status(rec: &Value) -> &'static str {
    if rec["down"].as_str() == Some("corrected") {
        "kept"
    } else if rec.get("held_error").is_some() || rec["reason"].as_str().is_some_and(|r| r.starts_with("no strength")) {
        "reverted"
    } else {
        "skipped"
    }
}

fn head_status(body: &Value) -> &'static str {
    if body["kept"].as_bool() == Some(true) {
        "kept"
    } else if body.get("held_kl").is_some() {
        "reverted"
    } else {
        "skipped"
    }
}

fn decision(rec: &Value, key: &str, status: &str, bit: bool) -> Value {
    let mut v = rec.clone();
    if let Some(o) = v.as_object_mut() {
        let shipped = if status == "kept" { "corrected" } else { "plain" };
        o.insert("key".into(), json!(key));
        o.insert("status".into(), json!(status));
        o.insert("shipped".into(), json!(shipped));
        o.insert("bit_identical_to_plain".into(), json!(bit));
    }
    v
}

fn figure(name: String, value: &Value) -> Option<Figure> {
    value.as_f64().map(|v| Figure::new(name, v, "relative", Label::Measured, METHOD))
}

/// The down correction over `layers` of the record. Each routed expert's gate and up are encoded plain; its down is
/// corrected and kept only when the held-out check passes. `src` is the checkpoint folder, `g` the config's geometry.
pub fn down_correction(
    record: FlashRecord,
    src: &Source,
    g: &Geometry,
    layers: &[usize],
    swiglu_limit: Option<f64>,
) -> StageResult<Pass> {
    let mut wrap = DownCorrected::new(GridEncoder, GridDecode, record, swiglu_limit);
    let mut plain = GridEncoder;
    let mut shipped = BTreeMap::new();
    let mut decisions = Vec::new();
    let mut figures = Vec::new();
    let (mut kept, mut reverted, mut skipped, mut rows) = (0usize, 0usize, 0usize, 0usize);
    for &layer in layers {
        experts::check_layer(src, layer, g).map_err(|e| refusal(vec![e.to_string()]))?;
        for expert in wrap.inputs.experts_of(layer) {
            let ex = experts::read_expert(src, layer, expert, g).map_err(|e| refusal(vec![e.to_string()]))?;
            let p = format!("model.layers.{layer}.mlp.experts.{expert}.");
            let (kg, ku, kd) = (format!("{p}gate_proj"), format!("{p}up_proj"), format!("{p}down_proj"));
            let eg = wrap.encode(&(), &kg, &ex.gate).map_err(StageFail::Failed)?;
            let eu = wrap.encode(&(), &ku, &ex.up).map_err(StageFail::Failed)?;
            let ed = wrap.encode(&(), &kd, &ex.down).map_err(StageFail::Failed)?;
            let ep = plain.encode(&(), &kd, &ex.down).map_err(StageFail::Failed)?;
            let rec =
                wrap.records.last().cloned().ok_or_else(|| StageFail::Failed("internal: a down encode left no record".into()))?;
            let status = down_status(&rec);
            let bit = same(&ed, &ep);
            if (status == "kept") == bit {
                return Err(internal(format!("{kd}: status {status}, bit_identical_to_plain {bit}")));
            }
            shipped.insert(kg, Shipped { k: ex.gate.k, n: ex.gate.n, enc: eg });
            shipped.insert(ku, Shipped { k: ex.up.k, n: ex.up.n, enc: eu });
            shipped.insert(kd.clone(), Shipped { k: ex.down.k, n: ex.down.n, enc: ed });
            if let Some(se) = rec.get("solve_held_error") {
                figures.extend(figure(format!("{kd}.solve_held_error.source"), &se["source"]));
                figures.extend(figure(format!("{kd}.solve_held_error.corrected"), &se["corrected"]));
            }
            if let Some(he) = rec.get("held_error") {
                figures.extend(figure(format!("{kd}.held_error.uncorrected"), &he["uncorrected"]));
                figures.extend(figure(format!("{kd}.held_error.corrected"), &he["corrected"]));
            }
            match status {
                "kept" => kept += 1,
                "reverted" => reverted += 1,
                _ => skipped += 1,
            }
            rows += rec["train_rows"].as_u64().unwrap_or(0) as usize + rec["held_rows"].as_u64().unwrap_or(0) as usize;
            decisions.push(decision(&rec, &kd, status, bit));
        }
    }
    let errors = wrap.inputs.take_errors();
    if !errors.is_empty() {
        return Err(refusal(errors));
    }
    let summary = json!({
        "layers": layers.len(),
        "experts": decisions.len(),
        "kept": kept,
        "reverted": reverted,
        "skipped": skipped,
        "plain_fallbacks": reverted + skipped,
        "rows_in_trials": rows,
    });
    Ok(Pass { decisions, shipped, summary, figures })
}

/// The head's shape from the source header: `lm_head.weight` as `[vocab, hidden]`, BF16, F16 or F32.
fn head_shape(src: &Source, g: &Geometry) -> StageResult<(usize, usize)> {
    const NAME: &str = "lm_head.weight";
    if !src.has(NAME) {
        return Err(refusal(vec![format!("missing tensor `{NAME}` in the source")]));
    }
    let dtype = src.dtype(NAME).unwrap_or("");
    if !["BF16", "F16", "F32"].contains(&dtype) {
        return Err(refusal(vec![format!("tensor `{NAME}` is {dtype}: read as BF16, F16 or F32")]));
    }
    let shape = src.shape(NAME).map(<[usize]>::to_vec).unwrap_or_default();
    if shape.len() != 2 || shape[1] != g.hidden || shape[0] == 0 {
        return Err(refusal(vec![format!("tensor `{NAME}` is {shape:?}, want [vocab, {}]", g.hidden)]));
    }
    Ok((shape[0], shape[1]))
}

/// Checks the source for `stage` before anything runs: each planned layer's stacked expert tensors, or the head.
pub fn check_source(stage: &str, src: &Source, g: &Geometry, layers: &[usize]) -> StageResult<()> {
    if stage == "head-refit" {
        head_shape(src, g)?;
        return Ok(());
    }
    for &layer in layers {
        experts::check_layer(src, layer, g).map_err(|e| refusal(vec![e.to_string()]))?;
    }
    Ok(())
}

/// The head refit: the head's stored scales refit on the record's development rows, kept only when the held-out check
/// passes.
pub fn head_refit(record: FlashRecord, src: &Source, g: &Geometry) -> StageResult<Pass> {
    let (vocab, hidden) = head_shape(src, g)?;
    let raw = src.raw("lm_head.weight").map_err(|e| refusal(vec![format!("lm_head.weight: {e}")]))?;
    let vals = raw.to_f32().map_err(|e| refusal(vec![format!("lm_head.weight: {e}")]))?;
    if vals.len() != vocab * hidden {
        return Err(refusal(vec![format!("lm_head.weight holds {} values, want {vocab} x {hidden}", vals.len())]));
    }
    let dev = record.dev_rows()?;
    let head = Linear::from_out_in(&vals, vocab, hidden);
    let mut refit = HeadRefit::new(GridEncoder, GridDecode, HEAD_KEY, dev);
    let mut plain = GridEncoder;
    let enc = refit.encode(&(), HEAD_KEY, &head).map_err(StageFail::Failed)?;
    let ep = plain.encode(&(), HEAD_KEY, &head).map_err(StageFail::Failed)?;
    let body = refit
        .records
        .last()
        .and_then(|r| r.get("body"))
        .cloned()
        .ok_or_else(|| StageFail::Failed("internal: the head refit left no record".into()))?;
    let status = head_status(&body);
    let bit = same(&enc, &ep);
    if (status == "kept") == bit {
        return Err(internal(format!("{HEAD_KEY}: status {status}, bit_identical_to_plain {bit}")));
    }
    let mut figures = Vec::new();
    figures.extend(figure(format!("{HEAD_KEY}.logit_error.before"), &body["logit_error"]["before"]));
    figures.extend(figure(format!("{HEAD_KEY}.logit_error.after"), &body["logit_error"]["after"]));
    figures.extend(figure(format!("{HEAD_KEY}.held_kl.uncorrected"), &body["held_kl"]["uncorrected"]));
    figures.extend(figure(format!("{HEAD_KEY}.held_kl.refit"), &body["held_kl"]["refit"]));
    let summary = json!({
        "linears": 1,
        "status": status,
        "vocab": vocab,
        "hidden": hidden,
        "plain_fallbacks": usize::from(status != "kept"),
    });
    let shipped = BTreeMap::from([(HEAD_KEY.to_string(), Shipped { k: hidden, n: vocab, enc })]);
    Ok(Pass { decisions: vec![decision(&body, HEAD_KEY, status, bit)], shipped, summary, figures })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refine::support::{self as fx, Dims, Spec};
    use gb_quant::pack::Part;
    use std::path::{Path, PathBuf};

    fn geometry(d: Dims) -> Geometry {
        Geometry::from_config(&fx::config(d)).expect("the fixture config is a valid Hy4 config")
    }

    /// A source (seed 3) and a record for `spec`, in a fresh folder.
    fn setup(tag: &str, spec: &Spec) -> (PathBuf, Dims) {
        let dir = fx::scratch(tag);
        let d = Dims::default();
        fx::write_source(&dir.join("source"), d, 3);
        fx::write_record(&dir.join("record"), d, spec);
        (dir, d)
    }

    fn open(dir: &Path, d: Dims) -> (FlashRecord, Source, Geometry) {
        let g = geometry(d);
        let rec = FlashRecord::open(&dir.join("record"), &g).expect("the fixture record opens");
        let src = Source::open(&dir.join("source")).expect("the fixture source opens");
        (rec, src, g)
    }

    #[test]
    fn held_out_zero_documents_revert_every_down_to_the_plain_encode() {
        let mut spec = Spec::small();
        spec.zero_docs = fx::held_docs(spec.docs);
        let (dir, d) = setup("revert", &spec);
        let (rec, src, g) = open(&dir, d);
        let pass = down_correction(rec, &src, &g, &[1, 2], None).expect("the pass runs");
        assert_eq!(pass.decisions.len(), 3);
        for dec in &pass.decisions {
            assert_ne!(dec["status"], json!("kept"), "{dec}");
            assert_eq!(dec["bit_identical_to_plain"], json!(true), "{dec}");
            assert_eq!(dec["shipped"], json!("plain"), "{dec}");
        }
        assert_eq!(pass.summary["kept"], json!(0));
        assert_eq!(pass.summary["plain_fallbacks"], json!(3));
        assert_eq!(pass.shipped.len(), 9, "gate, up and down of each of the three experts");
        assert_eq!(pass.figures.len(), 6, "the solve's held-out error before and after, per expert");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn every_down_decision_is_backed_by_the_bits_it_ships() {
        let (dir, d) = setup("gate", &Spec::small());
        let (rec, src, g) = open(&dir, d);
        let pass = down_correction(rec, &src, &g, &[1, 2], None).expect("the pass runs");
        assert_eq!(pass.decisions.len(), 3);
        for dec in &pass.decisions {
            let kept = dec["status"] == json!("kept");
            assert_eq!(dec["bit_identical_to_plain"], json!(!kept), "{dec}");
            assert_eq!(dec["shipped"], json!(if kept { "corrected" } else { "plain" }), "{dec}");
            assert!(dec["key"].as_str().unwrap_or("").ends_with(".down_proj"), "{dec}");
        }
        let k = pass.summary["kept"].as_u64().unwrap_or(0);
        let r = pass.summary["reverted"].as_u64().unwrap_or(0);
        let s = pass.summary["skipped"].as_u64().unwrap_or(0);
        assert_eq!(k + r + s, 3, "{}", pass.summary);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_layer_the_source_cannot_hold_is_refused_before_any_encode() {
        let (dir, d) = setup("dense", &Spec::small());
        let (_, src, g) = open(&dir, d);
        let err = check_source("down-correction", &src, &g, &[0]).expect_err("layer 0 is dense");
        let msg = match err {
            StageFail::Refused(r) => r.missing.join("; "),
            StageFail::Failed(m) => m,
        };
        assert!(msg.contains("layer 0 has no routed experts"), "{msg}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_head_refit_ships_one_linear_and_reports_its_gate() {
        let (dir, d) = setup("head", &Spec::small());
        let (rec, src, g) = open(&dir, d);
        let pass = head_refit(rec, &src, &g).expect("the head refit runs");
        assert_eq!(pass.decisions.len(), 1);
        let dec = &pass.decisions[0];
        assert_eq!(dec["key"], json!("lm_head"));
        let kept = dec["status"] == json!("kept");
        assert_eq!(dec["bit_identical_to_plain"], json!(!kept), "{dec}");
        let s = pass.shipped.get("lm_head").expect("the head ships");
        assert_eq!((s.k, s.n), (d.hidden, d.vocab));
        assert_eq!(s.enc.trellis.len(), d.hidden * d.vocab);
        assert_eq!(pass.figures.len(), 4, "logit error before and after, held KL before and after");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_head_refit_on_zero_held_documents_reverts_to_the_plain_head() {
        let mut spec = Spec::small();
        spec.zero_docs = fx::held_docs(spec.docs);
        let (dir, d) = setup("head-revert", &spec);
        let (rec, src, g) = open(&dir, d);
        let pass = head_refit(rec, &src, &g).expect("the head refit runs");
        let dec = &pass.decisions[0];
        assert_ne!(dec["status"], json!("kept"), "{dec}");
        assert_eq!(dec["bit_identical_to_plain"], json!(true), "{dec}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_source_without_the_head_or_with_a_head_of_another_dtype_is_refused_by_name() {
        let (dir, d) = setup("head-source", &Spec::small());
        let src_dir = dir.join("source");
        let embed = fx::part("model.embed_tokens.weight", "BF16", &[2, d.hidden], fx::bf16_bytes(&vec![0.0; 2 * d.hidden]));
        fx::write_file(&src_dir.join("model.safetensors"), &[embed]);
        let (rec, src, g) = open(&dir, d);
        let msg = match head_refit(rec, &src, &g) {
            Err(StageFail::Refused(r)) => r.missing.join("; "),
            _ => panic!("a source without the head is refused"),
        };
        assert_eq!(msg, "missing tensor `lm_head.weight` in the source");

        let int_head: Vec<Part> =
            vec![fx::part("lm_head.weight", "I32", &[d.vocab, d.hidden], fx::i32_bytes(&vec![0; d.vocab * d.hidden]))];
        fx::write_file(&src_dir.join("model.safetensors"), &int_head);
        let src = Source::open(&src_dir).expect("the source opens");
        let err = check_source("head-refit", &src, &geometry(d), &[]).expect_err("an I32 head is refused");
        let msg = match err {
            StageFail::Refused(r) => r.missing.join("; "),
            StageFail::Failed(m) => m,
        };
        assert!(msg.contains("tensor `lm_head.weight` is I32"), "{msg}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
