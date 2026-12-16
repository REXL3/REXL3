//! The served backend against a real server response. `fixtures/served_prompt_logprobs.json` is the response of the
//! server's `/v1/completions` (the `prompt_logprobs` readout, over the mock backend) to the request beside it. The scan
//! reads it through the served backend and scores it: a control that is the served model reproduces its reference with
//! zero KL, and a damaged configuration gets the exact KL of its top-k distributions, which the test computes from the
//! numbers alone, without the reader.

use gb_quant::advanced::npy;
use gb_quant::advanced::scan::{run, Floor, Row, ScanInput, Served};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const FIXTURE: &str = include_str!("fixtures/served_prompt_logprobs.json");
/// The mock backend's vocabulary: every token id in the fixture is below it.
const VOCAB: usize = 4096;

fn fixture() -> (Vec<i64>, Value) {
    let f: Value = serde_json::from_str(FIXTURE).unwrap();
    let tokens = f["request"]["prompt"].as_array().unwrap().iter().map(|t| t.as_i64().unwrap()).collect();
    (tokens, f["response"].clone())
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("served-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The served top-k of the position that scores `entry - 1`'s next token: entry `entry` of the response.
fn top_of(resp: &Value, entry: usize) -> (Vec<u64>, Vec<f64>) {
    let e = &resp["prompt_logprobs"][entry];
    let ids = e["top_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect();
    let lps = e["top_logprobs"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    (ids, lps)
}

/// The reference that the served model is: at each scored position it puts the served log-probabilities on the served
/// top-k tokens and nothing else, so renormalised over the top-k the reference and the served model are the same.
fn reference_of_the_served(resp: &Value, positions: usize) -> Vec<f64> {
    let mut data = vec![-1000.0; positions * VOCAB];
    for p in 0..positions {
        let (ids, lps) = top_of(resp, p + 1);
        for (t, lp) in ids.iter().zip(lps) {
            data[p * VOCAB + *t as usize] = lp;
        }
    }
    data
}

/// The response with every top-k log-probability moved by `shift(position, index)`.
fn perturbed(resp: &Value, shift: impl Fn(usize, usize) -> f64) -> Value {
    let mut v = resp.clone();
    for (e, entry) in v["prompt_logprobs"].as_array_mut().unwrap().iter_mut().enumerate().skip(1) {
        for (j, x) in entry["top_logprobs"].as_array_mut().unwrap().iter_mut().enumerate() {
            let moved = x.as_f64().unwrap() + shift(e - 1, j);
            *x = serde_json::json!(moved);
        }
    }
    v
}

/// KL(p || q) over one position's served top-k, each renormalised over the k tokens, from the log-probabilities alone.
fn kl_over_top_k(reference_lp: &[f64], served_lp: &[f64]) -> f64 {
    let soft = |v: &[f64]| {
        let m = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = v.iter().map(|x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        e.iter().map(|x| x / z).collect::<Vec<f64>>()
    };
    let (p, q) = (soft(reference_lp), soft(served_lp));
    p.iter().zip(&q).map(|(a, b)| a * (a.ln() - b.ln())).sum()
}

fn one_row(tokens: &[i64]) -> Vec<Row> {
    vec![Row { id: "r0".into(), kind: "text".into(), tokens: tokens.to_vec(), positions: (0..tokens.len() - 1).collect() }]
}

/// The reference folder and the served folder (`CTRL` and `damaged` configurations) for the response, the damaged one
/// shifted by `shift`.
fn folders(root: &Path, tokens: usize, resp: &Value, damaged: &Value) -> (PathBuf, PathBuf) {
    let reference = root.join("reference");
    std::fs::create_dir_all(&reference).unwrap();
    npy::write(&reference.join("r0.npy"), &[tokens - 1, VOCAB], &reference_of_the_served(resp, tokens - 1), npy::Dtype::F8)
        .unwrap();
    let served = root.join("served");
    for c in ["CTRL", "damaged"] {
        std::fs::create_dir_all(served.join(c)).unwrap();
    }
    std::fs::write(served.join("CTRL").join("r0.json"), resp.to_string()).unwrap();
    std::fs::write(served.join("damaged").join("r0.json"), damaged.to_string()).unwrap();
    (reference, served)
}

#[test]
fn the_served_control_reproduces_the_reference_it_was_served_from() {
    let (tokens, resp) = fixture();
    let root = scratch("control");
    let (reference, served) = folders(&root, tokens.len(), &resp, &resp);
    let rows = one_row(&tokens);
    let mut configs = BTreeMap::new();
    configs.insert("CTRL".to_string(), BTreeSet::new());
    let input = ScanInput {
        groups: &[],
        rows: &rows,
        configs: &configs,
        reference: &reference,
        floor: &Floor::None,
        cache_form: None,
        control_tol: None,
    };
    let (report, _) = run(&input, &mut Served(served)).unwrap();
    assert_eq!(report["topk_only"], true);
    assert_eq!(report["control_ok"], true, "{report}");
    let kl = report["results"]["CTRL"]["kl"].as_f64().unwrap();
    assert!(kl.abs() < 1e-12, "a served control against its own reference is exactly zero: {kl}");
    assert_eq!(report["results"]["CTRL"]["top1"].as_f64(), Some(1.0), "{report}");
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_served_damaged_configuration_gets_its_exact_top_k_kl_not_zero() {
    let (tokens, resp) = fixture();
    let n = tokens.len();
    let damaged = perturbed(&resp, |p, j| 0.4 * (((p + j) % 3) as f64 - 1.0));
    let root = scratch("damaged");
    let (reference, served) = folders(&root, n, &resp, &damaged);
    let rows = one_row(&tokens);
    let mut configs = BTreeMap::new();
    configs.insert("CTRL".to_string(), BTreeSet::new());
    configs.insert("damaged".to_string(), ["linears".to_string()].into_iter().collect());
    let input = ScanInput {
        groups: &[],
        rows: &rows,
        configs: &configs,
        reference: &reference,
        floor: &Floor::None,
        cache_form: None,
        control_tol: None,
    };
    let (report, _) = run(&input, &mut Served(served)).unwrap();
    assert_eq!(report["control_ok"], true, "{report}");
    // one row, so the pooled KL is the mean over its scored positions; each position's KL is computed from the numbers
    let per: Vec<f64> = (0..n - 1)
        .map(|p| {
            // the reference's top-k values are the served control's (the reference is that model): the damaged model's
            // values are the run's
            let (ids, ref_lp) = top_of(&resp, p + 1);
            let (ids2, dam_lp) = top_of(&damaged, p + 1);
            assert_eq!(ids, ids2, "the damage moves values, not ids");
            kl_over_top_k(&ref_lp, &dam_lp)
        })
        .collect();
    let want = per.iter().sum::<f64>() / per.len() as f64;
    let got = report["results"]["damaged"]["kl"].as_f64().unwrap();
    assert!(got > 1e-3, "a damaged configuration is not scored as perfect: {got}");
    assert!((got - want).abs() < 1e-12, "the served KL is exact: got {got}, computed {want}");
    // the next-token log-probability is the served one at every position: exact, not NaN
    let next: f64 = (0..n - 1).map(|p| resp["prompt_logprobs"][p + 1]["logprob"].as_f64().unwrap()).sum::<f64>() / (n - 1) as f64;
    let got_next = report["results"]["CTRL"]["next_token_logprob"].as_f64().unwrap();
    assert!((got_next - next).abs() < 1e-12, "next-token logprob: got {got_next}, served {next}");
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_served_response_for_other_tokens_is_refused_by_name() {
    let (tokens, resp) = fixture();
    let root = scratch("refuse");
    let (reference, served) = folders(&root, tokens.len(), &resp, &resp);
    let mut other = tokens.clone();
    other[3] += 1;
    let rows = one_row(&other);
    let mut configs = BTreeMap::new();
    configs.insert("CTRL".to_string(), BTreeSet::new());
    let input = ScanInput {
        groups: &[],
        rows: &rows,
        configs: &configs,
        reference: &reference,
        floor: &Floor::None,
        cache_form: None,
        control_tol: None,
    };
    let err = match run(&input, &mut Served(served)) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("a served request that is not the row's tokens is refused"),
    };
    assert!(err.contains("not the row's tokens"), "{err}");
    std::fs::remove_dir_all(&root).ok();
}
