//! Optional head stage: a host-side refit of a quantized head's stored scale vectors on development rows.
//!
//! The refit is kept only when a held-out check passes. Otherwise the plain encode is returned. Formulas re-expressed
//! from SAGE-EXL3 (MIT); see `THIRD_PARTY_NOTICES.md`.
//!
//! Cost: the refit runs on the host in f64 with O(k²·n) work per round. On a full-size head that is impractical (the review
//! estimate is about 2e15 multiply-adds per round), so this stage is a reference path and is off by default. A device path
//! is a follow-up.
//!
//! The stage ships as a wrapper around the head's encoder. It is off unless its key is the configured head key.

use super::Decode;
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_quant::hy_v4_flash::experts::Linear;
use gb_quant::hy_v4_flash::layer::{Encoded, Encoder, InputStat};
use gb_quant::polish;
use serde_json::{json, Value};
use std::collections::BTreeSet;

/// Bounds on each refit round's scale factors.
pub const GUARD_CLAMP: (f64, f64) = (0.25, 4.0);

/// Development rows at the head's input: the final hidden states (`[rows, hidden]`, row-major) and each row's document.
#[derive(Clone, Debug, PartialEq)]
pub struct DevRows {
    pub hidden: Vec<f64>,
    pub doc: Vec<i32>,
}

/// `[m, k] x [k, n]`, row-major.
pub fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0f64; m * n];
    for r in 0..m {
        for p in 0..k {
            let x = a[r * k + p];
            for c in 0..n {
                out[r * n + c] += x * b[p * n + c];
            }
        }
    }
    out
}

/// `H = X^T X` for `X` `[rows, k]`: the sum of the rows' outer products, `[k, k]`.
pub fn gram(x: &[f64], rows: usize, k: usize) -> Vec<f64> {
    let mut h = vec![0f64; k * k];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        for (a, xa) in xr.iter().enumerate() {
            for (b, xb) in xr.iter().enumerate() {
                h[a * k + b] += xa * xb;
            }
        }
    }
    h
}

fn gather(x: &[f64], k: usize, idx: &[usize]) -> Vec<f64> {
    idx.iter().flat_map(|r| x[r * k..(r + 1) * k].iter().copied()).collect()
}

/// The held-out error of `q` against `w` over the rows that `h` sums, relative to the error of zero.
pub fn logit_error(h: &[f64], w: &[f64], q: &[f64], k: usize, n: usize) -> f64 {
    let e: Vec<f64> = w.iter().zip(q).map(|(a, b)| a - b).collect();
    let he = matmul(h, &e, k, k, n);
    let num: f64 = e.iter().zip(&he).map(|(a, b)| a * b).sum();
    let hw = matmul(h, w, k, k, n);
    let den: f64 = w.iter().zip(&hw).map(|(a, b)| a * b).sum();
    num / den.max(1e-30)
}

/// Cholesky solve of the symmetric positive definite `a x = b` (`a` is `[n, n]`); `None` when not positive definite.
fn solve_spd(a: &[f64], n: usize, b: &[f64]) -> Option<Vec<f64>> {
    let mut l = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for p in 0..j {
                s -= l[i * n + p] * l[j * n + p];
            }
            if i == j {
                if s <= 0.0 || !s.is_finite() {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    let mut y = vec![0f64; n];
    for i in 0..n {
        let mut s = b[i];
        for p in 0..i {
            s -= l[i * n + p] * y[p];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for p in i + 1..n {
            s -= l[p * n + i] * x[p];
        }
        x[i] = s / l[i * n + i];
    }
    Some(x)
}

/// Per output column: the closed-form scale of that column, or 1 where it is degenerate.
fn column_scales(h: &[f64], q: &[f64], hw: &[f64], k: usize, n: usize) -> Vec<f64> {
    let hq = matmul(h, q, k, k, n);
    (0..n)
        .map(|j| {
            let (mut num, mut den) = (0f64, 0f64);
            for i in 0..k {
                num += q[i * n + j] * hw[i * n + j];
                den += q[i * n + j] * hq[i * n + j];
            }
            if den > 1e-30 {
                num / den
            } else {
                1.0
            }
        })
        .collect()
}

/// Per input row: the solution of the row system. A non-finite or non-positive entry becomes 1, and a singular system
/// keeps every row at 1.
fn row_scales(h: &[f64], q: &[f64], hw: &[f64], k: usize, n: usize) -> Vec<f64> {
    let mut a = vec![0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            let qq: f64 = (0..n).map(|c| q[i * n + c] * q[j * n + c]).sum();
            a[i * k + j] = qq * h[i * k + j];
        }
    }
    let rhs: Vec<f64> = (0..k).map(|i| (0..n).map(|c| q[i * n + c] * hw[i * n + c]).sum()).collect();
    let m = (0..k).map(|i| a[i * k + i]).sum::<f64>() / k as f64;
    for i in 0..k {
        a[i * k + i] += m * 1e-6;
    }
    match solve_spd(&a, k, &rhs) {
        Some(r) => r.into_iter().map(|v| if v.is_finite() && v > 0.0 { v } else { 1.0 }).collect(),
        None => vec![1.0; k],
    }
}

fn f16_round(v: f64) -> f64 {
    f16_to_f64(f64_to_f16(v))
}

/// The outcome of a host refit. `kept` is false when the guard rejected the refit, and then the scales are the inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Refit {
    pub q: Vec<f64>,
    pub su: Vec<f64>,
    pub sv: Vec<f64>,
    pub err_before: f64,
    pub err_after: f64,
    pub kept: bool,
}

/// Refits `su` (`[k]`) and `sv` (`[n]`) with the codes fixed. `q0` is the decoded weight at the input scales; `w` is the
/// source weight; `h` is `[k, k]`. With `guard`, each round's factors are bounded, and the refit is kept
/// only when the error with the fp16-rounded scales, applied to `q0`, is no worse than before.
#[allow(clippy::too_many_arguments)]
pub fn refit_scales_host(
    q0: &[f64],
    w: &[f64],
    su0: &[f64],
    sv0: &[f64],
    k: usize,
    n: usize,
    h: &[f64],
    rounds: usize,
    guard: bool,
) -> Refit {
    let err_before = logit_error(h, w, q0, k, n);
    let clamp = |v: f64| if guard { v.clamp(GUARD_CLAMP.0, GUARD_CLAMP.1) } else { v };
    let hw = matmul(h, w, k, k, n);
    let (mut q, mut su, mut sv) = (q0.to_vec(), su0.to_vec(), sv0.to_vec());
    for _ in 0..rounds {
        let c: Vec<f64> = column_scales(h, &q, &hw, k, n).into_iter().map(clamp).collect();
        for i in 0..k {
            for j in 0..n {
                q[i * n + j] *= c[j];
            }
        }
        for (s, cj) in sv.iter_mut().zip(&c) {
            *s *= cj;
        }
        let r: Vec<f64> = row_scales(h, &q, &hw, k, n).into_iter().map(clamp).collect();
        for i in 0..k {
            for j in 0..n {
                q[i * n + j] *= r[i];
            }
        }
        for (s, ri) in su.iter_mut().zip(&r) {
            *s *= ri;
        }
    }
    if !guard {
        let err_after = logit_error(h, w, &q, k, n);
        return Refit { q, su, sv, err_before, err_after, kept: true };
    }
    // the guard: the scales as fp16 will store them, applied to the input decode
    let su_h: Vec<f64> = su.iter().map(|v| f16_round(*v)).collect();
    let sv_h: Vec<f64> = sv.iter().map(|v| f16_round(*v)).collect();
    let ratio = |new: &[f64], old: &[f64]| -> Vec<f64> {
        new.iter().zip(old).map(|(a, b)| if b.abs() > 1e-8 { a / b } else { *a }).collect()
    };
    let (rs, rc) = (ratio(&su_h, su0), ratio(&sv_h, sv0));
    let mut qh = q0.to_vec();
    for i in 0..k {
        for j in 0..n {
            qh[i * n + j] = q0[i * n + j] * rs[i] * rc[j];
        }
    }
    let err_after = logit_error(h, w, &qh, k, n);
    if err_after <= err_before {
        Refit { q: qh, su: su_h, sv: sv_h, err_before, err_after, kept: true }
    } else {
        Refit { q: q0.to_vec(), su: su0.to_vec(), sv: sv0.to_vec(), err_before, err_after: err_before, kept: false }
    }
}

fn log_softmax(row: &[f64]) -> Vec<f64> {
    let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = m + row.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    row.iter().map(|v| v - lse).collect()
}

fn argmax(row: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best
}

/// Held-out comparison of two heads' logits over the rows: a mean KL and an agreement fraction. Both are `[rows, n]` logits.
/// A row whose candidate is not finite has no finite divergence, so it scores +inf and never 0. `f64::max` takes a NaN as 0,
/// and an argmax over NaN is not an agreement, so a NaN logit can only refuse the refit.
pub fn kl_and_top1(reference: &[f64], candidate: &[f64], rows: usize, n: usize) -> (f64, f64) {
    let (mut kl, mut agree) = (0f64, 0usize);
    for r in 0..rows {
        let (rr, cr) = (&reference[r * n..(r + 1) * n], &candidate[r * n..(r + 1) * n]);
        let finite = cr.iter().all(|v| v.is_finite());
        let (lp, lq) = (log_softmax(rr), log_softmax(cr));
        let k: f64 = lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum();
        kl += if k.is_finite() { k.max(0.0) } else { f64::INFINITY };
        if finite && argmax(rr) == argmax(cr) {
            agree += 1;
        }
    }
    (kl / rows as f64, agree as f64 / rows as f64)
}

/// The gate: the refit is kept only when both KLs are finite, the refit's is lower, and its top-1 agreement holds.
pub fn keep_refit(kl_before: f64, kl_after: f64, top1_before: f64, top1_after: f64) -> bool {
    kl_before.is_finite() && kl_after.is_finite() && kl_after < kl_before && top1_after >= top1_before
}

/// The head-refit wrapper around a layer encoder. Only the linear under `head_key` changes, and only its scale vectors.
pub struct HeadRefit<E: Encoder, D: Decode> {
    pub inner: E,
    pub decode: D,
    pub head_key: String,
    pub dev: DevRows,
    pub rounds: usize,
    pub guard: bool,
    /// one record per head encode, in order
    pub records: Vec<Value>,
}

impl<E: Encoder, D: Decode> HeadRefit<E, D> {
    pub fn new(inner: E, decode: D, head_key: &str, dev: DevRows) -> Self {
        HeadRefit { inner, decode, head_key: head_key.to_string(), dev, rounds: 2, guard: true, records: Vec::new() }
    }

    /// `Some(refit)` when the gate keeps it; `None` otherwise, and the caller returns the plain encode.
    fn refit(&mut self, key: &str, w: &Linear, plain: &Encoded) -> Result<Option<Encoded>, String> {
        let (k, n) = (w.k, w.n);
        let rows = self.dev.doc.len();
        if self.dev.hidden.len() != rows * k {
            return Err(format!("{key}: {} development values for {rows} rows of width {k}", self.dev.hidden.len()));
        }
        let held_set = polish::held_documents(self.dev.doc.iter().copied());
        let (mut train, mut held) = (Vec::new(), Vec::new());
        for r in 0..rows {
            if held_set.contains(&self.dev.doc[r]) {
                held.push(r);
            } else {
                train.push(r);
            }
        }
        let held_docs = held.iter().map(|r| self.dev.doc[*r]).collect::<BTreeSet<i32>>().len();
        if let Err(skip) = polish::ready(train.len(), held.len(), held_docs) {
            let body = json!({"key": key, "kept": false, "reason": skip.as_str(), "train_rows": train.len(),
                              "held_rows": held.len(), "held_documents": held_docs});
            self.records.push(json!({"stage": "head-refit", "body": body}));
            return Ok(None);
        }
        let x_train = gather(&self.dev.hidden, k, &train);
        let x_held = gather(&self.dev.hidden, k, &held);
        let h = gram(&x_train, train.len(), k);
        let w_src: Vec<f64> = w.w.iter().map(|v| f64::from(*v)).collect();
        let q0 = self.decode.decode(key, plain, k, n);
        let su0: Vec<f64> = plain.suh.iter().map(|b| f16_to_f64(*b)).collect();
        let sv0: Vec<f64> = plain.svh.iter().map(|b| f16_to_f64(*b)).collect();
        let r = refit_scales_host(&q0, &w_src, &su0, &sv0, k, n, &h, self.rounds, self.guard);
        let cand = Encoded {
            bits: plain.bits,
            suh: r.su.iter().map(|v| f64_to_f16(*v)).collect(),
            svh: r.sv.iter().map(|v| f64_to_f16(*v)).collect(),
            trellis: plain.trellis.clone(),
            proxy_err: plain.proxy_err,
        };
        // the gate scores what the pack will hold: both decodes, against the source head's logits on the held rows
        let q1 = self.decode.decode(key, &cand, k, n);
        let reference = matmul(&x_held, &w_src, held.len(), k, n);
        let (kl0, top0) = kl_and_top1(&reference, &matmul(&x_held, &q0, held.len(), k, n), held.len(), n);
        let (kl1, top1) = kl_and_top1(&reference, &matmul(&x_held, &q1, held.len(), k, n), held.len(), n);
        // a non-finite scale ships a non-finite head (guard off can overflow): refused here, and the KL gate refuses it too
        let scales_finite = r.su.iter().chain(&r.sv).all(|v| v.is_finite());
        let keep = r.kept && scales_finite && keep_refit(kl0, kl1, top0, top1);
        let body = json!({
            "key": key, "kept": keep, "rounds": self.rounds, "guard": self.guard,
            "train_rows": train.len(), "held_rows": held.len(), "held_documents": held_docs,
            "logit_error": {"before": r.err_before, "after": r.err_after},
            "held_kl": {"uncorrected": kl0, "refit": kl1},
            "held_top1": {"uncorrected": top0, "refit": top1},
        });
        self.records.push(json!({"stage": "head-refit", "body": body}));
        Ok(keep.then_some(cand))
    }
}

impl<E: Encoder, D: Decode> Encoder for HeadRefit<E, D> {
    type Prepared = E::Prepared;

    fn prepare(&mut self, label: &str, stat: &InputStat) -> Result<Self::Prepared, String> {
        self.inner.prepare(label, stat)
    }

    fn encode(&mut self, prep: &Self::Prepared, key: &str, w: &Linear) -> Result<Encoded, String> {
        if key != self.head_key {
            return self.inner.encode(prep, key, w);
        }
        let plain = self.inner.encode(prep, key, w)?;
        match self.refit(key, w, &plain)? {
            Some(refit) => Ok(refit),
            None => Ok(plain),
        }
    }

    fn describe(&self) -> Value {
        let mut v = self.inner.describe();
        if let Some(o) = v.as_object_mut() {
            o.insert(
                "head_refit".into(),
                json!({
                    "head_key": self.head_key, "rounds": self.rounds, "guard": self.guard,
                    "guard_clamp": [GUARD_CLAMP.0, GUARD_CLAMP.1],
                    "gate": "held-out check passes (keep_refit)",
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

    const HEAD: &str = "lm_head";

    /// A `[k, n]` head with values in [-1, 1), and `rows` development rows in [-1, 1) split into documents.
    fn head_and_rows(seed: u64, k: usize, n: usize, docs: usize, per_doc: usize) -> (Linear, DevRows) {
        let mut rng = Lcg::new(seed);
        let w = Linear { k, n, w: (0..k * n).map(|_| (rng.next() * 2.0) as f32).collect() };
        let rows = docs * per_doc;
        let hidden: Vec<f64> = (0..rows * k).map(|_| rng.next() * 2.0).collect();
        let doc: Vec<i32> = (0..rows).map(|r| (r / per_doc) as i32).collect();
        (w, DevRows { hidden, doc })
    }

    #[test]
    fn the_logit_error_is_the_h_form_of_the_same_error() {
        let (k, n, rows) = (5usize, 4usize, 30usize);
        let mut rng = Lcg::new(9);
        let x: Vec<f64> = (0..rows * k).map(|_| rng.next()).collect();
        let w: Vec<f64> = (0..k * n).map(|_| rng.next()).collect();
        let q: Vec<f64> = w.iter().map(|v| v + 0.05 * rng.next()).collect();
        // direct: sum over rows of |(Q - W)^T h_r|^2 over the sum of |W^T h_r|^2
        let (mut num, mut den) = (0f64, 0f64);
        for r in 0..rows {
            for v in 0..n {
                let e: f64 = (0..k).map(|i| x[r * k + i] * (q[i * n + v] - w[i * n + v])).sum();
                let y: f64 = (0..k).map(|i| x[r * k + i] * w[i * n + v]).sum();
                num += e * e;
                den += y * y;
            }
        }
        let direct = num / den;
        let h = gram(&x, rows, k);
        let via_h = logit_error(&h, &w, &q, k, n);
        assert!((direct - via_h).abs() <= 1e-10 * direct.abs(), "{direct} vs {via_h}");
    }

    #[test]
    fn the_guard_clamp_bounds_a_column_factor_and_the_unguarded_refit_is_not_bounded() {
        // the decoded column 0 is ten times the source's, so an unbounded refit moves it past the bound
        let (k, n, rows) = (4usize, 2usize, 64usize);
        let mut rng = Lcg::new(21);
        let x: Vec<f64> = (0..rows * k).map(|_| rng.next() * 2.0).collect();
        let w: Vec<f64> = (0..k * n).map(|_| rng.next() * 2.0).collect();
        let mut q0 = w.clone();
        for i in 0..k {
            q0[i * n] *= 10.0;
        }
        let h = gram(&x, rows, k);
        let (su0, sv0) = (vec![1.0; k], vec![1.0; n]);
        let guarded = refit_scales_host(&q0, &w, &su0, &sv0, k, n, &h, 1, true);
        assert!(guarded.kept, "the clamped refit must lower the error here");
        assert_eq!(guarded.sv[0], 0.25, "the guard allows a factor of 0.25 per round");
        assert!(guarded.err_after < guarded.err_before);
        let free = refit_scales_host(&q0, &w, &su0, &sv0, k, n, &h, 1, false);
        assert!((free.sv[0] - 0.1).abs() < 1e-9, "unguarded column factor {}", free.sv[0]);
        assert!(free.err_after <= guarded.err_after + 1e-12, "the unguarded optimum is no worse");
    }

    #[test]
    fn a_refit_lowers_the_logit_error_of_a_head_with_wrong_scales() {
        let (k, n) = (16usize, 32usize);
        let (w, dev) = head_and_rows(5, k, n, 1, 1);
        let h = gram(&dev.hidden, dev.doc.len(), k);
        // the encoder stored a scale 1.5x too high for output 3 and 0.6x for output 9
        let mut q0 = w.w.iter().map(|v| f64::from(*v)).collect::<Vec<f64>>();
        for i in 0..k {
            q0[i * n + 3] *= 1.5;
            q0[i * n + 9] *= 0.6;
        }
        let su0 = vec![1.0; k];
        let sv0 = vec![1.0; n];
        let wf: Vec<f64> = w.w.iter().map(|v| f64::from(*v)).collect();
        let r = refit_scales_host(&q0, &wf, &su0, &sv0, k, n, &h, 2, true);
        assert!(r.kept);
        assert!(r.err_after < 0.9 * r.err_before, "before {} after {}", r.err_before, r.err_after);
        assert!((r.sv[3] - 1.0 / 1.5).abs() < 0.05, "sv[3] {}", r.sv[3]);
        assert!((r.sv[9] - 1.0 / 0.6).abs() < 0.2, "sv[9] {}", r.sv[9]);
    }

    /// The stored per-output scales: wrong for outputs 3 (stored 1.5x too high) and 9 (0.6x too low), so the decoded head
    /// is off by those factors until the scales are refit.
    fn stored_scales(n: usize) -> Vec<f64> {
        (0..n)
            .map(|j| {
                if j == 3 {
                    1.5
                } else if j == 9 {
                    0.6
                } else {
                    1.0
                }
            })
            .collect()
    }

    fn wrap(dev: DevRows) -> HeadRefit<Stand, Stand> {
        let mut inner = Stand::new(0.05);
        inner.assumed.insert(HEAD.into(), stored_scales(32));
        HeadRefit::new(inner, Stand::new(0.05), HEAD, dev)
    }

    #[test]
    fn the_refit_is_kept_when_held_out_kl_and_top1_both_hold_and_it_ships() {
        let (k, n) = (16usize, 32usize);
        let (w, dev) = head_and_rows(5, k, n, 24, 4);
        let mut stand_plain = Stand::new(0.05);
        stand_plain.assumed.insert(HEAD.into(), stored_scales(n));
        let plain = stand_plain.encode(&(), HEAD, &w).unwrap();
        let mut hr = wrap(dev);
        let out = hr.encode(&(), HEAD, &w).unwrap();
        let rec = &hr.records[0]["body"];
        assert_eq!(rec["kept"], json!(true), "{rec}");
        let (kl0, kl1) = (rec["held_kl"]["uncorrected"].as_f64().unwrap(), rec["held_kl"]["refit"].as_f64().unwrap());
        assert!(kl1 < kl0, "held KL must fall: {kl1} vs {kl0}");
        assert!(rec["held_top1"]["refit"].as_f64().unwrap() >= rec["held_top1"]["uncorrected"].as_f64().unwrap());
        assert_eq!(out.trellis, plain.trellis, "the codes are not touched");
        assert_ne!(out.svh, plain.svh, "the shipped scales are the refit's");
    }

    #[test]
    fn a_refused_refit_returns_the_plain_encode_bit_for_bit() {
        // the held rows are all zero: both decodes give zero logits, so the two results are equal and the strict gate refuses
        let (k, n) = (16usize, 32usize);
        let (w, mut dev) = head_and_rows(5, k, n, 24, 4);
        for (r, d) in dev.doc.iter().enumerate() {
            if [7, 15, 23].contains(d) {
                dev.hidden[r * k..(r + 1) * k].iter_mut().for_each(|v| *v = 0.0);
            }
        }
        let mut hr = wrap(dev);
        let out = hr.encode(&(), HEAD, &w).unwrap();
        let mut plain_stand = Stand::new(0.05);
        plain_stand.assumed.insert(HEAD.into(), hr.inner.assumed.get(HEAD).unwrap().clone());
        let plain = plain_stand.encode(&(), HEAD, &w).unwrap();
        assert_eq!(hr.records[0]["body"]["kept"], json!(false));
        assert_eq!(out.trellis, plain.trellis);
        assert_eq!(out.suh, plain.suh);
        assert_eq!(out.svh, plain.svh);
    }

    #[test]
    fn a_head_with_too_few_held_documents_is_not_refit() {
        let (k, n) = (16usize, 32usize);
        let (w, dev) = head_and_rows(5, k, n, 8, 4);
        let mut hr = wrap(dev);
        hr.encode(&(), HEAD, &w).unwrap();
        assert_eq!(hr.records[0]["body"]["reason"], json!("fewer held-out documents than the gate needs"));
    }

    /// The plain decode is finite; the candidate's decode is NaN. A refit decodes the plain encode first and the candidate second.
    struct NanOnCandidate {
        inner: Stand,
        calls: std::cell::Cell<usize>,
    }

    impl Decode for NanOnCandidate {
        fn decode(&self, key: &str, enc: &Encoded, k: usize, n: usize) -> Vec<f64> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            let q = self.inner.decode(key, enc, k, n);
            if call % 2 == 1 {
                vec![f64::NAN; q.len()]
            } else {
                q
            }
        }
    }

    #[test]
    fn a_refit_whose_candidate_decodes_to_nan_is_refused_and_the_plain_encode_is_returned() {
        // Before the fix the NaN candidate scored held KL 0 and top-1 agreement, so this refit was kept.
        let (k, n) = (16usize, 32usize);
        let (w, dev) = head_and_rows(5, k, n, 24, 4);
        let mut inner = Stand::new(0.05);
        inner.assumed.insert(HEAD.into(), stored_scales(n));
        let decode = NanOnCandidate { inner: Stand::new(0.05), calls: std::cell::Cell::new(0) };
        let mut hr = HeadRefit::new(inner, decode, HEAD, dev);
        let out = hr.encode(&(), HEAD, &w).unwrap();
        let mut plain_stand = Stand::new(0.05);
        plain_stand.assumed.insert(HEAD.into(), stored_scales(n));
        let plain = plain_stand.encode(&(), HEAD, &w).unwrap();
        let rec = &hr.records[0]["body"];
        assert_eq!(rec["kept"], json!(false), "{rec}");
        assert_eq!(rec["held_kl"]["refit"], json!(null), "a non-finite KL is recorded as no number, never 0: {rec}");
        assert_eq!(out.trellis, plain.trellis);
        assert_eq!(out.suh, plain.suh);
        assert_eq!(out.svh, plain.svh);
    }

    #[test]
    fn other_keys_pass_through_and_the_gate_is_strict() {
        let (k, n) = (16usize, 32usize);
        let (w, dev) = head_and_rows(5, k, n, 24, 4);
        let mut hr = wrap(dev);
        let via = hr.encode(&(), "model.layers.0.mlp.experts.0.gate_proj", &w).unwrap();
        assert!(hr.records.is_empty());
        assert_eq!(via.trellis, Stand::new(0.05).encode(&(), "model.layers.0.mlp.experts.0.gate_proj", &w).unwrap().trellis);
        assert!(keep_refit(0.5, 0.4, 0.8, 0.8));
        assert!(!keep_refit(0.5, 0.5, 0.8, 0.8), "equal KL is not an improvement");
        assert!(!keep_refit(0.5, 0.4, 0.8, 0.7), "a top-1 loss refuses the refit");
    }

    #[test]
    fn a_non_finite_candidate_scores_infinite_kl_and_is_never_kept() {
        // the reviewed case: candidate [3, 1, 0, NaN] against reference [3, 1, 0, -1] was KL 0 and top-1 1, so it was kept
        let reference = [3.0, 1.0, 0.0, -1.0];
        let (kl, top1) = kl_and_top1(&reference, &[3.0, 1.0, 0.0, f64::NAN], 1, 4);
        assert!(kl.is_infinite() && kl > 0.0, "a NaN candidate has no finite divergence, not 0: {kl}");
        assert_eq!(top1, 0.0, "a row with a NaN logit does not agree on top-1");
        assert!(!keep_refit(0.5, kl, 1.0, top1));
        // an overflowed logit is refused the same way
        let (kl_inf, top1_inf) = kl_and_top1(&reference, &[f64::INFINITY, 1.0, 0.0, -1.0], 1, 4);
        assert!(!keep_refit(0.5, kl_inf, 1.0, top1_inf));
        // a non-finite uncorrected KL leaves nothing finite to improve on
        assert!(!keep_refit(f64::NAN, 0.1, 1.0, 1.0));
        assert!(!keep_refit(f64::INFINITY, 0.1, 1.0, 1.0));
        // a finite candidate is scored as before
        let (kl_same, top1_same) = kl_and_top1(&reference, &reference, 1, 4);
        assert!(kl_same.abs() < 1e-12 && top1_same == 1.0, "{kl_same} {top1_same}");
    }

    #[test]
    fn kl_is_zero_for_equal_logits_and_positive_otherwise() {
        let row = [0.1, 2.0, -1.0, 0.5];
        let (kl, top) = kl_and_top1(&row, &row, 1, 4);
        assert!(kl.abs() < 1e-15);
        assert_eq!(top, 1.0);
        let other = [0.1, -2.0, 1.0, 0.5];
        let (kl2, top2) = kl_and_top1(&row, &other, 1, 4);
        assert!(kl2 > 0.0);
        assert_eq!(top2, 0.0);
    }

    #[test]
    fn the_same_input_gives_the_same_records_and_bits_twice() {
        let (k, n) = (16usize, 32usize);
        let run = || {
            let (w, dev) = head_and_rows(5, k, n, 24, 4);
            let mut hr = wrap(dev);
            let out = hr.encode(&(), HEAD, &w).unwrap();
            (out.svh, out.suh, hr.records)
        };
        assert_eq!(run(), run());
    }
}
