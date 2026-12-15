//! The output correction (`gb_quant::polish`) against a saved case from the reference implementation
//! (`testdata/output_correction`): the train sums, the chosen strength, the held-out errors per strength, the corrected
//! weight, the held-out documents and the gate's decision. The host form must agree to fp64 rounding; the device form
//! (fp32 products, fp64 solve) to fp32 rounding. Device tests are skipped on a stub build or without a GPU.

use gb_quant::polish::{self, held_documents, held_error_host, solve_host, Held, Sums};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

struct Fixture {
    t: BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
    j: Value,
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/output_correction")
}

fn load() -> Fixture {
    let raw = std::fs::read(dir().join("fixture.safetensors")).unwrap();
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let h: Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
    let body = &raw[8 + n..];
    let mut t = BTreeMap::new();
    for (k, v) in h.as_object().unwrap() {
        if k == "__metadata__" {
            continue;
        }
        let off: Vec<usize> = v["data_offsets"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let shape = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        t.insert(k.clone(), (v["dtype"].as_str().unwrap().to_string(), shape, body[off[0]..off[1]].to_vec()));
    }
    let j = serde_json::from_str(&std::fs::read_to_string(dir().join("fixture.json")).unwrap()).unwrap();
    Fixture { t, j }
}

impl Fixture {
    fn f32(&self, k: &str) -> Vec<f32> {
        let (d, _, b) = &self.t[k];
        assert_eq!(d, "F32", "{k}");
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn f64(&self, k: &str) -> Vec<f64> {
        let (d, _, b) = &self.t[k];
        if d == "F32" {
            return self.f32(k).into_iter().map(f64::from).collect();
        }
        assert_eq!(d, "F64", "{k}");
        b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn i32(&self, k: &str) -> Vec<i32> {
        let (d, _, b) = &self.t[k];
        assert_eq!(d, "I32", "{k}");
        b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn n(&self, k: &str) -> usize {
        self.j[k].as_u64().unwrap() as usize
    }
    /// the held-out rows in calibration order: (route weights, documents)
    fn held(&self) -> (Vec<f32>, Vec<i32>) {
        let docs = self.i32("docs");
        let w = self.f32("route_w");
        let val: Vec<i32> = self.j["val_docs"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
        docs.iter().zip(&w).filter(|(d, _)| val.contains(d)).map(|(d, w)| (*w, *d)).unzip()
    }
    fn grid(&self) -> Vec<f64> {
        self.j["grid"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    }
}

fn rel(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(1e-300)
}

fn chosen(j: &Value) -> Option<f64> {
    j["chosen"].as_f64()
}

#[test]
fn held_documents_are_the_reference_split() {
    let f = load();
    let want: Vec<i32> = f.j["val_docs"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
    assert_eq!(held_documents(f.i32("docs")).into_iter().collect::<Vec<_>>(), want);
    let (w, _) = f.held();
    assert_eq!(w.len(), f.n("val_rows"));
}

#[test]
fn host_train_sums_equal_the_reference() {
    let f = load();
    let (i, rows) = (f.n("inter"), f.n("train_rows"));
    let (a, q) = (f.f32("a_train"), f.f32("aq_train"));
    assert!(rel(&polish::cross_sum_host(&q, &q, rows, i), &f.f64("g_train")) < 1e-13);
    assert!(rel(&polish::cross_sum_host(&a, &q, rows, i), &f.f64("c_train")) < 1e-13);
}

#[test]
fn host_solve_matches_the_reference() {
    let f = load();
    let (h, i) = (f.n("hidden"), f.n("inter"));
    let (w, d) = f.held();
    let r = solve_host(
        i,
        h,
        &f.f64("g_train"),
        &f.f64("c_train"),
        &f.f64("w_down"),
        &f.f32("a_val"),
        &f.f32("aq_val"),
        &w,
        &d,
        &f.grid(),
    );
    assert_eq!(r.strength, chosen(&f.j), "{r:?}");
    assert!(close(r.held_error_source, f.j["val_err_source"].as_f64().unwrap(), 1e-10));
    assert!(close(r.held_error, f.j["val_err_chosen"].as_f64().unwrap(), 1e-10));
    for (got, want) in r.per_strength.iter().zip(f.j["val_err_per_strength"].as_array().unwrap()) {
        assert!(close(*got, want.as_f64().unwrap(), 1e-10), "{got} against {want}");
    }
    let e = rel(&r.weight, &f.f64("w_solved"));
    assert!(e < 1e-10, "corrected weight differs by {e}");
}

#[test]
fn host_gate_decides_as_the_reference() {
    let f = load();
    let (h, i) = (f.n("hidden"), f.n("inter"));
    let (w, d) = f.held();
    let src = f.f64("w_down");
    let err = |k: &str| held_error_host(i, h, &src, &f.f64(k), &f.f32("a_val"), &f.f32("aq_val"), &w, &d);
    let (e0, e1) = (err("d_base"), err("d_cand"));
    // the reference scored these in fp32 products, so agreement is to fp32 rounding
    assert!(close(e0, f.j["gate_base"].as_f64().unwrap(), 1e-6), "{e0}");
    assert!(close(e1, f.j["gate_cand"].as_f64().unwrap(), 1e-6), "{e1}");
    assert_eq!(polish::accept(e0, e1), f.j["gate_keeps_candidate"].as_bool().unwrap());
    // the other way round the gate keeps the base
    assert!(!polish::accept(e1, e0));
}

fn gpu() -> Option<gb_quant::core::dev::Gpu> {
    if cfg!(gb_quant_no_cuda) || !gb_cuda::rt::device_available() {
        eprintln!("skipped: no CUDA device in this build");
        return None;
    }
    Some(gb_quant::core::dev::Gpu::new(gb_quant::gpu::cublas::MathMode::Pedantic).unwrap())
}

#[test]
fn device_solve_matches_the_reference() {
    let Some(g) = gpu() else { return };
    use gb_quant::core::dev::Mat;
    let f = load();
    let (h, i, rows) = (f.n("hidden"), f.n("inter"), f.n("train_rows"));
    let (wr, d) = f.held();
    let nv = wr.len();
    let mut sums = Sums::new(i).unwrap();
    let (a, q) = (Mat::from_host(&f.f32("a_train"), rows, i).unwrap(), Mat::from_host(&f.f32("aq_train"), rows, i).unwrap());
    sums.add_mats(&g, &a, &q, rows).unwrap();
    let (gs, cs) = sums.to_host(&g).unwrap();
    assert!(rel(&gs, &f.f64("g_train")) < 1e-6, "G {}", rel(&gs, &f.f64("g_train")));
    assert!(rel(&cs, &f.f64("c_train")) < 1e-6, "C {}", rel(&cs, &f.f64("c_train")));
    let w = Mat::from_host(&f.f32("w_down"), h, i).unwrap();
    let held = Held::new(
        &g,
        &Mat::from_host(&f.f32("a_val"), nv, i).unwrap(),
        Mat::from_host(&f.f32("aq_val"), nv, i).unwrap(),
        &w,
        wr,
        d,
    )
    .unwrap();
    let r = polish::solve(&g, &sums, &w, &held, &f.grid()).unwrap();
    assert_eq!(r.strength, chosen(&f.j), "{:?}", r.per_strength);
    assert!(close(r.held_error_source, f.j["val_err_source"].as_f64().unwrap(), 1e-5));
    for (got, want) in r.per_strength.iter().zip(f.j["val_err_per_strength"].as_array().unwrap()) {
        assert!(close(*got, want.as_f64().unwrap(), 1e-5), "{got} against {want}");
    }
    let wc: Vec<f64> = r.weight.to_host(&g).unwrap().into_iter().map(f64::from).collect();
    let e = rel(&wc, &f.f64("w_solved"));
    assert!(e < 1e-5, "corrected weight differs by {e}");
    // the gate's two scores on the device
    let e0 = held.error(&g, &Mat::from_host(&f.f32("d_base"), h, i).unwrap()).unwrap();
    let e1 = held.error(&g, &Mat::from_host(&f.f32("d_cand"), h, i).unwrap()).unwrap();
    assert!(close(e0, f.j["gate_base"].as_f64().unwrap(), 1e-5), "{e0}");
    assert!(close(e1, f.j["gate_cand"].as_f64().unwrap(), 1e-5), "{e1}");
    assert_eq!(polish::accept(e0, e1), f.j["gate_keeps_candidate"].as_bool().unwrap());
}

#[test]
fn device_solve_keeps_a_weight_no_strength_improves() {
    let Some(g) = gpu() else { return };
    use gb_quant::core::dev::Mat;
    let f = load();
    let (h, i, rows) = (f.n("hidden"), f.n("inter"), f.n("train_rows"));
    let (wr, d) = f.held();
    let nv = wr.len();
    // encoded activations equal to the source ones: the source weight is already the best
    let a = Mat::from_host(&f.f32("a_train"), rows, i).unwrap();
    let mut sums = Sums::new(i).unwrap();
    sums.add_mats(&g, &a, &a, rows).unwrap();
    let w = Mat::from_host(&f.f32("w_down"), h, i).unwrap();
    let av = Mat::from_host(&f.f32("a_val"), nv, i).unwrap();
    let held = Held::new(&g, &av, Mat::from_host(&f.f32("a_val"), nv, i).unwrap(), &w, wr, d).unwrap();
    let r = polish::solve(&g, &sums, &w, &held, &f.grid()).unwrap();
    assert_eq!(r.strength, None, "{:?}", r.per_strength);
    assert_eq!(r.weight.to_host(&g).unwrap(), f.f32("w_down"));
}
