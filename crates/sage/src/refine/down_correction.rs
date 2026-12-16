//! Optional down-projection stage for the routed experts of a flash layer.
//!
//! The stage corrects the expert's down projection on its training rows, encodes the corrected weight, and keeps it only
//! when it passes a check on the held rows. The strength is chosen on those same held rows, so the check is a post-selection
//! check, not an independent holdout. Otherwise the plain encode is returned unchanged, bit for bit. Formulas re-expressed
//! from SAGE-EXL3 (MIT); see `THIRD_PARTY_NOTICES.md`.
//!
//! The rows come from a flash record ([`RoutedInputs`]). The record reader is not on this branch: the GB10 wiring
//! supplies it. The family's activation convention must be confirmed against the engine's expert kernel before the stage
//! is on, and the held-out split is by document (`polish::held_documents`).
//!
//! The solve is the output correction already on `main` (`gb_quant::polish`). No other solver is used here.

use super::{transpose, Decode};
use gb_quant::hy_v4_flash::experts::Linear;
use gb_quant::hy_v4_flash::layer::{Encoded, Encoder, InputStat};
use gb_quant::polish;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// One expert's routed rows: the layer's latent input per row (`[rows, latent]`, row-major), the route weight and the
/// document (calibration row) of each.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutedRows {
    pub latent: Vec<f64>,
    pub weight: Vec<f32>,
    pub doc: Vec<i32>,
}

/// Where a layer's routed rows come from. The flash record reader implements this; tests supply a table.
pub trait RoutedInputs {
    fn expert(&self, layer: usize, expert: usize) -> Option<RoutedRows>;
}

/// `model.layers.{L}.mlp.experts.{E}.{proj}`, the names `hy_v4_flash::layer` writes, to `(L, E, proj)`.
pub fn parse_key(key: &str) -> Option<(usize, usize, &str)> {
    let (layer, rest) = key.strip_prefix("model.layers.")?.split_once(".mlp.experts.")?;
    let (expert, proj) = rest.split_once('.')?;
    Some((layer.parse().ok()?, expert.parse().ok()?, proj))
}

/// The routed activation of each row. `x` is `[rows, k]`; `g` and `u` are `[k, i]`, the `Linear` layout.
pub fn swiglu(x: &[f64], rows: usize, k: usize, g: &[f64], u: &[f64], i: usize, limit: Option<f64>) -> Vec<f64> {
    let mut out = vec![0f64; rows * i];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..i {
            let (mut gv, mut uv) = (0f64, 0f64);
            for (p, xp) in xr.iter().enumerate() {
                gv += xp * g[p * i + c];
                uv += xp * u[p * i + c];
            }
            if let Some(l) = limit {
                gv = gv.min(l);
                uv = uv.clamp(-l, l);
            }
            out[r * i + c] = gv / (1.0 + (-gv).exp()) * uv;
        }
    }
    out
}

/// A gate or up projection as encoded: its source weight and its decoded weight, both `[k, n]`.
#[derive(Clone)]
struct Projection {
    k: usize,
    n: usize,
    source: Vec<f64>,
    decoded: Vec<f64>,
}

#[derive(Clone, Default)]
struct GateUp {
    gate: Option<Projection>,
    up: Option<Projection>,
}

fn merged(mut base: Value, extra: Value) -> Value {
    if let (Some(b), Some(e)) = (base.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            b.insert(k.clone(), v.clone());
        }
    }
    base
}

/// The down-correction wrapper around a layer encoder. Gate and up are encoded as the inner encoder encodes them, and
/// their decoded weights are kept for the routed activations. Only `down_proj` changes.
pub struct DownCorrected<E: Encoder, D: Decode, R: RoutedInputs> {
    pub inner: E,
    pub decode: D,
    pub inputs: R,
    /// the family's activation limit; `None` when the family has none
    pub swiglu_limit: Option<f64>,
    /// one record per routed down, in conversion order (the layer sidecar's per-expert entries)
    pub records: Vec<Value>,
    gate_up: BTreeMap<(usize, usize), GateUp>,
}

impl<E: Encoder, D: Decode, R: RoutedInputs> DownCorrected<E, D, R> {
    pub fn new(inner: E, decode: D, inputs: R, swiglu_limit: Option<f64>) -> Self {
        DownCorrected { inner, decode, inputs, swiglu_limit, records: Vec::new(), gate_up: BTreeMap::new() }
    }

    fn record(&mut self, layer: usize, expert: usize, body: Value) {
        let head = json!({"layer": layer, "expert": expert, "stage": "down-correction"});
        self.records.push(merged(head, body));
    }

    fn encode_down(&mut self, prep: &E::Prepared, key: &str, layer: usize, expert: usize, w: &Linear) -> Result<Encoded, String> {
        let plain = self.inner.encode(prep, key, w)?;
        match self.correct(prep, key, layer, expert, w, &plain)? {
            Some(corrected) => Ok(corrected),
            None => Ok(plain),
        }
    }

    /// `Some(corrected)` when the corrected down scores strictly lower on the held documents (the same documents that chose its strength); `None` otherwise.
    fn correct(
        &mut self,
        prep: &E::Prepared,
        key: &str,
        layer: usize,
        expert: usize,
        w: &Linear,
        plain: &Encoded,
    ) -> Result<Option<Encoded>, String> {
        let (inter, hidden) = (w.k, w.n);
        // the gate and up of this expert are used once: taking them here frees them whether or not the down is corrected
        let Some(gu) = self.gate_up.remove(&(layer, expert)) else {
            self.record(layer, expert, json!({"down": "uncorrected", "reason": "gate and up were not encoded before the down"}));
            return Ok(None);
        };
        let (Some(gate), Some(up)) = (gu.gate, gu.up) else {
            self.record(layer, expert, json!({"down": "uncorrected", "reason": "gate or up was not encoded before the down"}));
            return Ok(None);
        };
        let Some(rows) = self.inputs.expert(layer, expert) else {
            self.record(layer, expert, json!({"down": "uncorrected", "reason": "no saved routed rows for this expert"}));
            return Ok(None);
        };
        let n_rows = rows.weight.len();
        let latent = gate.k;
        if gate.n != inter || up.k != latent || up.n != inter || rows.doc.len() != n_rows || rows.latent.len() != n_rows * latent
        {
            return Err(format!(
                "{key}: {n_rows} routed rows with {} latent values and {} documents do not fit a latent of {latent} and an intermediate of {inter}",
                rows.latent.len(),
                rows.doc.len()
            ));
        }

        let held_set = polish::held_documents(rows.doc.iter().copied());
        let (mut train, mut held) = (Vec::new(), Vec::new());
        for r in 0..n_rows {
            if held_set.contains(&rows.doc[r]) {
                held.push(r);
            } else {
                train.push(r);
            }
        }
        let held_docs = held.iter().map(|r| rows.doc[*r]).collect::<BTreeSet<i32>>().len();
        if let Err(skip) = polish::ready(train.len(), held.len(), held_docs) {
            let body = json!({"down": "uncorrected", "reason": skip.as_str(), "train_rows": train.len(),
                              "held_rows": held.len(), "held_documents": held_docs});
            self.record(layer, expert, body);
            return Ok(None);
        }

        let limit = self.swiglu_limit;
        let a = swiglu(&rows.latent, n_rows, latent, &gate.source, &up.source, inter, limit);
        let q = swiglu(&rows.latent, n_rows, latent, &gate.decoded, &up.decoded, inter, limit);
        let a32: Vec<f32> = a.iter().map(|v| *v as f32).collect();
        let q32: Vec<f32> = q.iter().map(|v| *v as f32).collect();
        let pick = |src: &[f32], idx: &[usize]| -> Vec<f32> {
            idx.iter().flat_map(|r| src[r * inter..(r + 1) * inter].iter().copied()).collect()
        };
        let (a_train, q_train) = (pick(&a32, &train), pick(&q32, &train));
        let (a_held, q_held) = (pick(&a32, &held), pick(&q32, &held));
        let weight: Vec<f32> = held.iter().map(|r| rows.weight[*r]).collect();
        let docs: Vec<i32> = held.iter().map(|r| rows.doc[*r]).collect();

        let g = polish::cross_sum_host(&q_train, &q_train, train.len(), inter);
        let c = polish::cross_sum_host(&a_train, &q_train, train.len(), inter);
        let source: Vec<f64> = w.w.iter().map(|v| f64::from(*v)).collect();
        let source_oi = transpose(&source, inter, hidden);
        let solved = polish::solve_host(inter, hidden, &g, &c, &source_oi, &a_held, &q_held, &weight, &docs, &polish::STRENGTHS);
        let base = json!({"train_rows": train.len(), "held_rows": held.len(), "held_documents": held_docs,
                          "solve_held_error": {"source": solved.held_error_source, "corrected": solved.held_error},
                          "strength_chosen_on": "the held rows, which also decide the keep (post-selection check)"});
        let Some(strength) = solved.strength else {
            let body = json!({"down": "uncorrected", "reason": "no strength beat the uncorrected down on the held rows"});
            self.record(layer, expert, merged(base, body));
            return Ok(None);
        };

        // the corrected weight back in the `[inter, hidden]` Linear layout, then encoded by the inner encoder
        let mut cand = vec![0f32; inter * hidden];
        for o in 0..hidden {
            for i in 0..inter {
                cand[i * hidden + o] = solved.weight[o * inter + i] as f32;
            }
        }
        let enc_corr = self.inner.encode(prep, key, &Linear { k: inter, n: hidden, w: cand })?;
        let d_plain = transpose(&self.decode.decode(key, plain, inter, hidden), inter, hidden);
        let d_corr = transpose(&self.decode.decode(key, &enc_corr, inter, hidden), inter, hidden);
        let e_plain = polish::held_error_host(inter, hidden, &source_oi, &d_plain, &a_held, &q_held, &weight, &docs);
        let e_corr = polish::held_error_host(inter, hidden, &source_oi, &d_corr, &a_held, &q_held, &weight, &docs);
        let keep = polish::accept(e_plain, e_corr);
        let body = json!({
            "down": if keep { "corrected" } else { "uncorrected" },
            "strength": strength,
            "held_error": {"uncorrected": e_plain, "corrected": e_corr},
        });
        self.record(layer, expert, merged(base, body));
        Ok(keep.then_some(enc_corr))
    }
}

impl<E: Encoder, D: Decode, R: RoutedInputs> Encoder for DownCorrected<E, D, R> {
    type Prepared = E::Prepared;

    fn prepare(&mut self, label: &str, stat: &InputStat) -> Result<Self::Prepared, String> {
        self.inner.prepare(label, stat)
    }

    fn encode(&mut self, prep: &Self::Prepared, key: &str, w: &Linear) -> Result<Encoded, String> {
        match parse_key(key) {
            Some((layer, expert, proj @ ("gate_proj" | "up_proj"))) => {
                let enc = self.inner.encode(prep, key, w)?;
                let decoded = self.decode.decode(key, &enc, w.k, w.n);
                let projection = Projection { k: w.k, n: w.n, source: w.w.iter().map(|v| f64::from(*v)).collect(), decoded };
                let slot = self.gate_up.entry((layer, expert)).or_default();
                if proj == "gate_proj" {
                    slot.gate = Some(projection);
                } else {
                    slot.up = Some(projection);
                }
                Ok(enc)
            }
            Some((layer, expert, "down_proj")) => self.encode_down(prep, key, layer, expert, w),
            _ => self.inner.encode(prep, key, w),
        }
    }

    fn describe(&self) -> Value {
        let mut v = self.inner.describe();
        if let Some(o) = v.as_object_mut() {
            o.insert(
                "down_correction".into(),
                json!({
                    "strengths": polish::STRENGTHS,
                    "held_every": polish::HELD_EVERY,
                    "held_at": polish::HELD_AT,
                    "swiglu_limit": self.swiglu_limit,
                    "gate": "held-rows check passes (polish::accept); the strength was chosen on the same held rows",
                }),
            );
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refine::testutil::{Lcg, Stand};

    struct Table(Vec<((usize, usize), RoutedRows)>);

    impl RoutedInputs for Table {
        fn expert(&self, layer: usize, expert: usize) -> Option<RoutedRows> {
            self.0.iter().find(|(k, _)| *k == (layer, expert)).map(|(_, r)| r.clone())
        }
    }

    const PREFIX: &str = "model.layers.3.mlp.experts.2.";

    fn lin(rng: &mut Lcg, k: usize, n: usize, amp: f64) -> Linear {
        Linear { k, n, w: (0..k * n).map(|_| (rng.next() * amp) as f32).collect() }
    }

    /// `docs` documents of `per_doc` rows each, ids `0..docs`.
    fn rows(rng: &mut Lcg, latent: usize, docs: usize, per_doc: usize) -> RoutedRows {
        let n = docs * per_doc;
        RoutedRows {
            latent: (0..n * latent).map(|_| rng.next() * 2.0).collect(),
            weight: (0..n).map(|r| 0.5 + (r % 3) as f32 * 0.25).collect(),
            doc: (0..n).map(|r| (r / per_doc) as i32).collect(),
        }
    }

    /// The stand-in pair: gate and up are coarse, down is fine. Encoder and decoder are built the same way.
    fn stand() -> Stand {
        let mut s = Stand::new(0.01);
        s.steps.insert("gate_proj".into(), 0.25);
        s.steps.insert("up_proj".into(), 0.25);
        s
    }

    fn fixture() -> (Linear, Linear, Linear) {
        let mut rng = Lcg::new(7);
        // latent 8, intermediate 4
        (lin(&mut rng, 8, 4, 1.0), lin(&mut rng, 8, 4, 1.0), lin(&mut rng, 4, 8, 1.0))
    }

    fn run_layer(wrap: &mut DownCorrected<Stand, Stand, Table>, gate: &Linear, up: &Linear, down: &Linear) -> Encoded {
        wrap.encode(&(), &format!("{PREFIX}gate_proj"), gate).unwrap();
        wrap.encode(&(), &format!("{PREFIX}up_proj"), up).unwrap();
        wrap.encode(&(), &format!("{PREFIX}down_proj"), down).unwrap()
    }

    #[test]
    fn parse_key_reads_layer_expert_and_projection() {
        assert_eq!(parse_key("model.layers.3.mlp.experts.2.down_proj"), Some((3, 2, "down_proj")));
        assert_eq!(parse_key("model.layers.x.mlp.experts.2.down_proj"), None);
        assert_eq!(parse_key("lm_head"), None);
    }

    #[test]
    fn swiglu_matches_silu_times_up_with_the_clamp() {
        // one row, k = 1, i = 2: gate = [0.5, 10], up = [2, -20]; the activation limit 7 in effect
        let out = swiglu(&[1.0], 1, 1, &[0.5, 10.0], &[2.0, -20.0], 2, Some(7.0));
        let silu = |x: f64| x / (1.0 + (-x).exp());
        assert_eq!(out[0].to_bits(), (silu(0.5) * 2.0).to_bits());
        assert_eq!(out[1].to_bits(), (silu(7.0) * -7.0).to_bits());
        let free = swiglu(&[1.0], 1, 1, &[10.0], &[-20.0], 1, None);
        assert_eq!(free[0].to_bits(), (silu(10.0) * -20.0).to_bits());
    }

    #[test]
    fn a_corrected_down_is_kept_when_it_scores_lower_on_held_documents() {
        let (gate, up, down) = fixture();
        let mut rng = Lcg::new(11);
        let table = Table(vec![((3, 2), rows(&mut rng, 8, 24, 4))]);
        let mut wrap = DownCorrected::new(stand(), stand(), table, Some(7.0));
        let out = run_layer(&mut wrap, &gate, &up, &down);
        let plain = stand().encode(&(), &format!("{PREFIX}down_proj"), &down).unwrap();
        assert_eq!(wrap.records.len(), 1);
        let rec = &wrap.records[0];
        assert_eq!(rec["down"], json!("corrected"), "{rec}");
        assert!(wrap.gate_up.is_empty(), "an expert's gate and up are freed once its down is processed");
        let (e0, e1) = (rec["held_error"]["uncorrected"].as_f64().unwrap(), rec["held_error"]["corrected"].as_f64().unwrap());
        assert!(e1 < e0, "held error must fall: {e1} vs {e0}");
        assert_ne!(out.trellis, plain.trellis, "the kept down must be the corrected encode");
        assert_eq!(rec["held_documents"], json!(3));
    }

    #[test]
    fn a_cold_expert_keeps_the_plain_down_bit_for_bit() {
        let (gate, up, down) = fixture();
        let mut rng = Lcg::new(11);
        // 8 documents: the held set is document 7 alone, below the gate's two
        let table = Table(vec![((3, 2), rows(&mut rng, 8, 8, 4))]);
        let mut wrap = DownCorrected::new(stand(), stand(), table, Some(7.0));
        let out = run_layer(&mut wrap, &gate, &up, &down);
        let plain = stand().encode(&(), &format!("{PREFIX}down_proj"), &down).unwrap();
        assert_eq!(wrap.records[0]["down"], json!("uncorrected"));
        assert_eq!(wrap.records[0]["reason"], json!("fewer held-out documents than the gate needs"));
        assert_eq!(out.trellis, plain.trellis);
        assert_eq!(out.suh, plain.suh);
        assert_eq!(out.svh, plain.svh);
    }

    #[test]
    fn a_candidate_that_scores_worse_is_refused_and_the_plain_down_is_returned() {
        let (gate, up, down) = fixture();
        let mut rng = Lcg::new(11);
        let table = Table(vec![((3, 2), rows(&mut rng, 8, 24, 4))]);
        let mut poisoned = stand();
        // the first encode of the down (the plain one) is good; the second (the candidate) decodes to zeros
        poisoned.poison = Some(format!("{PREFIX}down_proj"));
        let mut wrap = DownCorrected::new(poisoned, stand(), table, Some(7.0));
        let out = run_layer(&mut wrap, &gate, &up, &down);
        let plain = stand().encode(&(), &format!("{PREFIX}down_proj"), &down).unwrap();
        assert_eq!(wrap.records[0]["down"], json!("uncorrected"));
        assert!(
            wrap.records[0]["held_error"]["corrected"].as_f64().unwrap()
                >= wrap.records[0]["held_error"]["uncorrected"].as_f64().unwrap()
        );
        assert_eq!(out.trellis, plain.trellis, "a refused candidate must leave the plain encode unchanged");
    }

    #[test]
    fn a_missing_routed_input_is_named_and_the_plain_down_kept() {
        let (gate, up, down) = fixture();
        let mut wrap = DownCorrected::new(stand(), stand(), Table(vec![]), Some(7.0));
        let out = run_layer(&mut wrap, &gate, &up, &down);
        let plain = stand().encode(&(), &format!("{PREFIX}down_proj"), &down).unwrap();
        assert_eq!(wrap.records[0]["reason"], json!("no saved routed rows for this expert"));
        assert_eq!(out.trellis, plain.trellis);
    }

    #[test]
    fn other_keys_pass_through_unchanged() {
        let (gate, _, _) = fixture();
        let mut wrap = DownCorrected::new(stand(), stand(), Table(vec![]), None);
        let via = wrap.encode(&(), &format!("{PREFIX}gate_proj"), &gate).unwrap();
        let direct = stand().encode(&(), &format!("{PREFIX}gate_proj"), &gate).unwrap();
        assert_eq!(via.trellis, direct.trellis);
        assert!(wrap.records.is_empty());
    }

    #[test]
    fn the_same_input_gives_the_same_decision_and_bits_twice() {
        let (gate, up, down) = fixture();
        let run = || {
            let mut rng = Lcg::new(11);
            let table = Table(vec![((3, 2), rows(&mut rng, 8, 24, 4))]);
            let mut wrap = DownCorrected::new(stand(), stand(), table, Some(7.0));
            let out = run_layer(&mut wrap, &gate, &up, &down);
            (out.trellis, out.suh, out.svh, wrap.records)
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn the_solver_matches_the_explicit_2x2_formula_to_fp64_rounding() {
        // An independent check of the solver's layout, with an explicit 2x2 inverse. Agreement is to fp64 rounding,
        // not bit for bit (the solver uses a Cholesky factor), so the tolerance is 1e-9 relative.
        let mut rng = Lcg::new(3);
        let rows_n = 40usize;
        let a: Vec<f32> = (0..rows_n * 2).map(|_| rng.next() as f32).collect();
        let q: Vec<f32> = a.iter().enumerate().map(|(idx, v)| (f64::from(*v) * [2.0, 0.5][idx % 2]) as f32).collect();
        let g = polish::cross_sum_host(&q, &q, rows_n, 2);
        let c = polish::cross_sum_host(&a, &q, rows_n, 2);
        let w = [0.7f64, -0.3]; // out 1, inp 2
        let doc: Vec<i32> = (0..rows_n as i32).map(|r| r / 4).collect();
        let weight = vec![1.0f32; rows_n];
        let solved = polish::solve_host(2, 1, &g, &c, &w, &a, &q, &weight, &doc, &polish::STRENGTHS);
        let s = solved.strength.expect("a strength beats the source on these rows");
        let m = (g[0] + g[3]) / 2.0;
        let (a00, a01, a11) = (g[0] + s * m, g[1], g[3] + s * m); // A = G + s m I, symmetric
        let det = a00 * a11 - a01 * a01;
        let inv = [[a11 / det, -a01 / det], [-a01 / det, a00 / det]];
        // the second step of that check
        let z = [w[0] * (c[0] + s * m) + w[1] * c[2], w[0] * c[1] + w[1] * (c[3] + s * m)];
        let want = [z[0] * inv[0][0] + z[1] * inv[1][0], z[0] * inv[0][1] + z[1] * inv[1][1]];
        for (i, want_i) in want.iter().enumerate() {
            assert!(
                (solved.weight[i] - want_i).abs() <= 1e-9 * want_i.abs().max(1.0),
                "input {i}: {} vs {}",
                solved.weight[i],
                want_i
            );
        }
    }
}
