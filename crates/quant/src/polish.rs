//! Post-encode corrections that are accepted only on a held-out gate.
//!
//! **Output correction.** A linear `W` (`[out, inp]`) reads activations that an encoded upstream stage changed: `a` from
//! the source weights, `q` from the encoded ones. Its corrected weight at strength `s` is
//! `W_s = W (C + s m I) (G + s m I)^-1`, with `G = sum q^T q` and `C = sum a^T q` over the train rows and `m` the mean of
//! `G`'s diagonal: the ridge-damped weight whose output on `q` is closest to the source output `a W^T`. The strength
//! with the lowest held-out error on a fixed grid ([`STRENGTHS`]) is chosen; when none beats `W` itself, `W` is the
//! candidate.
//!
//! **Held-out error** ([`held_error`]): per held-out row `r` with route weight `w_r`, `e_r = w_r^2 |y'_r - y_r|^2` and
//! `o_r = w_r^2 |y_r|^2`; per document the ratio of the sums `E_d / O_d`; the mean over documents weighted by their row
//! counts; its square root. One unusual document cannot dominate.
//!
//! **Held-out rows** are the rows of the calibration documents at positions 7, 15, 23, ... of the sorted document ids
//! ([`held_documents`]); the train sums use the other rows.
//!
//! **Gate** ([`accept`]): an encoded correction is kept only when its decoded weight scores strictly lower on the
//! held-out rows than the encoded uncorrected weight. A linear with too few held-out rows or documents is not tried
//! ([`ready`]).
//!
//! The sums are fp32 products of chunks of at most [`CHUNK_ROWS`] rows, summed in fp64. The solve is fp64 (Cholesky);
//! weight products and outputs are fp32, their squared norms fp64. [`solve_host`] is the fp64 host form of the same steps.

use crate::core::dev::{binary, download, reduce, Bin, Gpu, Mat, QuantError, Red, Result};
use crate::gpu::cublas::Op;
use crate::gpu::cusolver::Fill;
use gb_cuda::rt::DevBuf;
use std::collections::{BTreeMap, BTreeSet};

/// The strengths tried, as multiples of the mean diagonal of the train sum `G`.
pub const STRENGTHS: [f64; 6] = [0.001, 0.01, 0.03, 0.1, 0.3, 1.0];

/// Every `HELD_EVERY`-th document from position [`HELD_AT`] of the sorted ids is held out.
pub const HELD_EVERY: usize = 8;
pub const HELD_AT: usize = 7;

/// Fewer held-out documents than this, and the gate does not try a correction.
pub const MIN_HELD_DOCUMENTS: usize = 2;

/// Rows of one fp32 product of the train sums.
pub const CHUNK_ROWS: usize = 4096;

mod ffi {
    use core::ffi::c_void;
    crate::gpu::foreign! { 100;
        pub fn rq_pt_shifted_f64(out: *mut f64, src: *const f64, n: i64, shift: f64, stream: *mut c_void) -> i32;
        pub fn rq_pt_f64_to_f32(out: *mut f32, x: *const f64, n: i64, stream: *mut c_void) -> i32;
        pub fn rq_pt_add_f32_to_f64(acc: *mut f64, x: *const f32, n: i64, stream: *mut c_void) -> i32;
    }
}

fn ck(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else if cfg!(gb_quant_no_cuda) {
        Err(crate::gpu::GpuError::NoCuda.into())
    } else {
        Err(crate::gpu::GpuError::Cuda(rc).into())
    }
}

/// The held-out documents of a set of document ids (any order, repeats allowed).
pub fn held_documents(ids: impl IntoIterator<Item = i32>) -> BTreeSet<i32> {
    let sorted: BTreeSet<i32> = ids.into_iter().collect();
    sorted.into_iter().skip(HELD_AT).step_by(HELD_EVERY).collect()
}

/// The gate: keep the candidate only when it is strictly better (a NaN is never better).
pub fn accept(base: f64, candidate: f64) -> bool {
    candidate < base
}

/// Why a linear keeps its uncorrected weight without a trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    NoTrainRows,
    NoHeldRows,
    FewHeldDocuments,
}

impl Skip {
    pub fn as_str(&self) -> &'static str {
        match self {
            Skip::NoTrainRows => "no train rows",
            Skip::NoHeldRows => "no held-out rows",
            Skip::FewHeldDocuments => "fewer held-out documents than the gate needs",
        }
    }
}

/// Whether a linear with these rows can be tried at all.
pub fn ready(train_rows: usize, held_rows: usize, held_docs: usize) -> std::result::Result<(), Skip> {
    if train_rows == 0 {
        Err(Skip::NoTrainRows)
    } else if held_rows == 0 {
        Err(Skip::NoHeldRows)
    } else if held_docs < MIN_HELD_DOCUMENTS {
        Err(Skip::FewHeldDocuments)
    } else {
        Ok(())
    }
}

/// The held-out error from per-row sums: `err_sq[r] = |y'_r - y_r|^2`, `out_sq[r] = |y_r|^2`, with the rows' route
/// weights and documents. NaN without rows.
pub fn held_error(err_sq: &[f64], out_sq: &[f64], weight: &[f32], doc: &[i32]) -> f64 {
    let mut per: BTreeMap<i32, (f64, f64, f64)> = BTreeMap::new();
    for (((e, o), w), d) in err_sq.iter().zip(out_sq).zip(weight).zip(doc) {
        let w2 = f64::from(*w) * f64::from(*w);
        let p = per.entry(*d).or_insert((0.0, 0.0, 0.0));
        p.0 += w2 * e;
        p.1 += w2 * o;
        p.2 += 1.0;
    }
    let (mut num, mut den) = (0f64, 0f64);
    for (e, o, n) in per.values() {
        let ratio = if *o > 0.0 {
            e / o
        } else if *e == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
        num += n * ratio;
        den += n;
    }
    (num / den).sqrt()
}

/// What a correction solve found.
#[derive(Clone, Debug)]
pub struct Solved<W> {
    /// the chosen strength; `None` when no strength beat the source weight
    pub strength: Option<f64>,
    /// held-out error of the candidate, and of the source weight
    pub held_error: f64,
    pub held_error_source: f64,
    /// per strength of the grid (infinite where the damped sum did not factor)
    pub per_strength: Vec<f64>,
    /// the candidate weight `[out, inp]`
    pub weight: W,
}

// ------------------------------------------------------------------------------------------------------------- host

/// In-place lower Cholesky of the row-major n x n `a`; false when not positive definite.
fn cholesky(a: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d <= 0.0 || !d.is_finite() {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    true
}

/// Solves `L L^T x = b` in place.
fn cholesky_solve(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= l[k * n + i] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
}

/// `sum_r x_r^T y_r` in fp64 over `rows` rows of `k` (row-major `[k, k]`).
pub fn cross_sum_host(x: &[f32], y: &[f32], rows: usize, k: usize) -> Vec<f64> {
    let mut s = vec![0f64; k * k];
    for r in 0..rows {
        let (xr, yr) = (&x[r * k..(r + 1) * k], &y[r * k..(r + 1) * k]);
        for (p, xp) in xr.iter().enumerate() {
            let xp = f64::from(*xp);
            for (q, yq) in yr.iter().enumerate() {
                s[p * k + q] += xp * f64::from(*yq);
            }
        }
    }
    s
}

/// The per-row squared distances of `q w^T` from `y` (`[rows, out]`), all fp64.
fn row_err_host(q: &[f32], w: &[f64], y: &[f64], rows: usize, inp: usize, out: usize) -> Vec<f64> {
    (0..rows)
        .map(|r| {
            let qr = &q[r * inp..(r + 1) * inp];
            (0..out)
                .map(|o| {
                    let v: f64 = qr.iter().zip(&w[o * inp..(o + 1) * inp]).map(|(a, b)| f64::from(*a) * b).sum();
                    (v - y[r * out + o]).powi(2)
                })
                .sum()
        })
        .collect()
}

/// The source output `a_held w_src^T` (`[rows, out]`, fp64) and its per-row squared norms.
fn target_host(a_held: &[f32], w_src: &[f64], rows: usize, inp: usize, out: usize) -> (Vec<f64>, Vec<f64>) {
    let y: Vec<f64> = (0..rows)
        .flat_map(|r| {
            let ar = &a_held[r * inp..(r + 1) * inp];
            (0..out).map(move |o| ar.iter().zip(&w_src[o * inp..(o + 1) * inp]).map(|(a, b)| f64::from(*a) * b).sum::<f64>())
        })
        .collect();
    let out_sq = y.chunks(out.max(1)).map(|r| r.iter().map(|v| v * v).sum()).collect();
    (y, out_sq)
}

/// The host form of [`Held::error`]: the held-out error of `q_held w^T` against `a_held w_src^T` (weights `[out, inp]`).
#[allow(clippy::too_many_arguments)]
pub fn held_error_host(
    inp: usize,
    out: usize,
    w_src: &[f64],
    w: &[f64],
    a_held: &[f32],
    q_held: &[f32],
    weight: &[f32],
    doc: &[i32],
) -> f64 {
    let rows = weight.len();
    let (y, out_sq) = target_host(a_held, w_src, rows, inp, out);
    held_error(&row_err_host(q_held, w, &y, rows, inp, out), &out_sq, weight, doc)
}

/// The host form of [`solve`]: `g` and `c` the train sums (row-major `[inp, inp]`), `w` `[out, inp]`, the held-out
/// rows' activations `a_held` (source) and `q_held` (encoded) `[rows, inp]` with their route weights and documents.
#[allow(clippy::too_many_arguments)]
pub fn solve_host(
    inp: usize,
    out: usize,
    g: &[f64],
    c: &[f64],
    w: &[f64],
    a_held: &[f32],
    q_held: &[f32],
    weight: &[f32],
    doc: &[i32],
    strengths: &[f64],
) -> Solved<Vec<f64>> {
    let rows = weight.len();
    let (y, out_sq) = target_host(a_held, w, rows, inp, out);
    let err = |wc: &[f64]| held_error(&row_err_host(q_held, wc, &y, rows, inp, out), &out_sq, weight, doc);
    let source = err(w);
    let mean_diag = (0..inp).map(|i| g[i * inp + i]).sum::<f64>() / inp as f64;
    let mut best: (Option<f64>, f64, Vec<f64>) = (None, source, w.to_vec());
    let mut per = Vec::with_capacity(strengths.len());
    for &s in strengths {
        let shift = s * mean_diag;
        let mut a = g.to_vec();
        for i in 0..inp {
            a[i * inp + i] += shift;
        }
        if !cholesky(&mut a, inp) {
            per.push(f64::INFINITY);
            continue;
        }
        // W_s = Z A^-1 with Z = W (C + shift I); A is symmetric, so each row of W_s solves A x = z
        let mut wc = vec![0f64; out * inp];
        for o in 0..out {
            let wr = &w[o * inp..(o + 1) * inp];
            let z = &mut wc[o * inp..(o + 1) * inp];
            for (p, wp) in wr.iter().enumerate() {
                for q in 0..inp {
                    z[q] += wp * c[p * inp + q];
                }
                z[p] += wp * shift;
            }
            cholesky_solve(&a, inp, z);
        }
        let v = err(&wc);
        per.push(v);
        if v < best.1 {
            best = (Some(s), v, wc);
        }
    }
    Solved { strength: best.0, held_error: best.1, held_error_source: source, per_strength: per, weight: best.2 }
}

// ----------------------------------------------------------------------------------------------------------- device

/// Row-major `c [m, n] = op(a) op(b)` (`k` the inner size; `lda`, `ldb`, `ldc` the row lengths as stored).
///
/// # Safety
/// Device pointers holding the matrices the shapes name.
#[allow(clippy::too_many_arguments)]
unsafe fn mm(
    g: &Gpu,
    ta: Op,
    tb: Op,
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
) -> Result<()> {
    unsafe { g.sgemm(tb, ta, n, m, k, 1.0, b, ldb, a, lda, 0.0, c, ldc) }
}

/// The train sums of a correction: `G = sum q^T q` and `C = sum a^T q` (fp64, row-major `[k, k]`).
pub struct Sums {
    pub k: usize,
    pub rows: u64,
    g: DevBuf,
    c: DevBuf,
    scratch: Mat,
}

impl Sums {
    pub fn new(k: usize) -> Result<Sums> {
        Ok(Sums { k, rows: 0, g: DevBuf::zeroed(k * k * 8)?, c: DevBuf::zeroed(k * k * 8)?, scratch: Mat::alloc(k, k)? })
    }

    /// Adds `rows` rows of the source activations `a` and the encoded ones `q` (`[rows, k]` each), chunk by chunk.
    ///
    /// # Safety
    /// `a` and `q` hold `rows * k` fp32 values on the device.
    pub unsafe fn add(&mut self, gpu: &Gpu, a: *const f32, q: *const f32, rows: usize) -> Result<()> {
        let k = self.k;
        let mut r0 = 0;
        while r0 < rows {
            let r = CHUNK_ROWS.min(rows - r0);
            let (ac, qc) = unsafe { (a.add(r0 * k), q.add(r0 * k)) };
            for (acc, x) in [(&self.g, qc), (&self.c, ac)] {
                unsafe { mm(gpu, Op::T, Op::N, k, k, r, x, k, qc, k, self.scratch.ptr(), k)? };
                ck(unsafe { ffi::rq_pt_add_f32_to_f64(acc.ptr() as *mut f64, self.scratch.ptr(), (k * k) as i64, gpu.s()) })?;
            }
            r0 += r;
        }
        self.rows += rows as u64;
        Ok(())
    }

    /// [`Sums::add`] of two device matrices of the same shape.
    pub fn add_mats(&mut self, gpu: &Gpu, a: &Mat, q: &Mat, rows: usize) -> Result<()> {
        if a.cols != self.k || q.cols != self.k || a.rows < rows || q.rows < rows {
            return Err(QuantError::Shape(format!(
                "{} x {} and {} x {} activations for sums of width {} over {rows} rows",
                a.rows, a.cols, q.rows, q.cols, self.k
            )));
        }
        unsafe { self.add(gpu, a.ptr(), q.ptr(), rows) }
    }

    /// `(G, C)` on the host.
    pub fn to_host(&self, gpu: &Gpu) -> Result<(Vec<f64>, Vec<f64>)> {
        Ok((download::<f64>(gpu, &self.g, self.k * self.k)?, download::<f64>(gpu, &self.c, self.k * self.k)?))
    }
}

/// The held-out rows of a correction on the device: the encoded activations, the source output they are scored
/// against and the rows' route weights and documents.
pub struct Held {
    pub rows: usize,
    pub out: usize,
    q: Mat,
    target: Mat,
    out_sq: Vec<f64>,
    weight: Vec<f32>,
    doc: Vec<i32>,
}

impl Held {
    /// `a` and `q`: the source and encoded activations of the held-out rows (`[rows, inp]`); `w` the source weight
    /// `[out, inp]`; per row its route weight and document.
    pub fn new(gpu: &Gpu, a: &Mat, q: Mat, w: &Mat, weight: Vec<f32>, doc: Vec<i32>) -> Result<Held> {
        let rows = weight.len();
        if doc.len() != rows || a.rows < rows || q.rows < rows || a.cols != w.cols || q.cols != w.cols || rows == 0 {
            return Err(QuantError::Shape(format!(
                "{rows} held-out rows ({} documents) with {} x {} and {} x {} activations for a {} x {} weight",
                doc.len(),
                a.rows,
                a.cols,
                q.rows,
                q.cols,
                w.rows,
                w.cols
            )));
        }
        let (inp, out) = (w.cols, w.rows);
        let target = Mat::alloc(rows, out)?;
        unsafe { mm(gpu, Op::N, Op::T, rows, out, inp, a.ptr(), inp, w.ptr(), inp, target.ptr(), out)? };
        let out_sq = reduce(gpu, target.ptr(), target.ptr(), rows, out, 1, out, Red::SumSq)?;
        Ok(Held { rows, out, q, target, out_sq, weight, doc })
    }

    /// The held-out error of the weight `w` (`[out, inp]`): of `q w^T` against the source output.
    pub fn error(&self, gpu: &Gpu, w: &Mat) -> Result<f64> {
        if w.rows != self.out || w.cols != self.q.cols {
            return Err(QuantError::Shape(format!(
                "a {} x {} weight for {} x {} held-out rows",
                w.rows, w.cols, self.rows, self.out
            )));
        }
        let (rows, out, inp) = (self.rows, self.out, w.cols);
        let y = Mat::alloc(rows, out)?;
        unsafe { mm(gpu, Op::N, Op::T, rows, out, inp, self.q.ptr(), inp, w.ptr(), inp, y.ptr(), out)? };
        binary(gpu, y.ptr(), out, y.ptr(), out, self.target.ptr(), out, rows, out, Bin::Sub)?;
        let err_sq = reduce(gpu, y.ptr(), y.ptr(), rows, out, 1, out, Red::SumSq)?;
        Ok(held_error(&err_sq, &self.out_sq, &self.weight, &self.doc))
    }
}

/// The corrected weight of `w` (`[out, inp]`, `inp = sums.k`) at each strength of `strengths`, scored on `held`; the
/// best one, or `w` itself when none is better.
pub fn solve(gpu: &Gpu, sums: &Sums, w: &Mat, held: &Held, strengths: &[f64]) -> Result<Solved<Mat>> {
    let k = sums.k;
    if w.cols != k || held.out != w.rows {
        return Err(QuantError::Shape(format!("a {} x {} weight for sums of width {k}", w.rows, w.cols)));
    }
    if sums.rows == 0 {
        return Err(QuantError::Shape("a correction without train rows".into()));
    }
    let source = held.error(gpu, w)?;
    let gh = download::<f64>(gpu, &sums.g, k * k)?;
    let mean_diag = (0..k).map(|i| gh[i * k + i]).sum::<f64>() / k as f64;
    let a = DevBuf::alloc(k * k * 8)?;
    let b = DevBuf::alloc(k * k * 8)?;
    let m32 = Mat::alloc(k, k)?;
    let cand = Mat::alloc(w.rows, k)?;
    let info = DevBuf::zeroed(4)?;
    let (dbytes, hbytes) = gpu.solver.potrf_f64_workspace(Fill::Lower, k as i64, k as i64)?;
    let work = DevBuf::alloc(dbytes.max(8))?;
    let mut host_work = vec![0u8; hbytes];
    let mut best: (Option<f64>, f64, Option<Mat>) = (None, source, None);
    let mut per = Vec::with_capacity(strengths.len());
    for &s in strengths {
        let shift = s * mean_diag;
        ck(unsafe { ffi::rq_pt_shifted_f64(a.ptr() as *mut f64, sums.g.ptr() as *const f64, k as i64, shift, gpu.s()) })?;
        // C read as column-major is C^T: the right-hand side C^T + shift I, solved in place to M^T (column-major), which
        // read row-major is M = (C + shift I) A^-1 (A symmetric)
        ck(unsafe { ffi::rq_pt_shifted_f64(b.ptr() as *mut f64, sums.c.ptr() as *const f64, k as i64, shift, gpu.s()) })?;
        unsafe {
            gpu.solver.potrf_f64(
                Fill::Lower,
                k as i64,
                a.ptr() as *mut f64,
                k as i64,
                work.ptr(),
                dbytes,
                &mut host_work,
                info.ptr() as *mut i32,
            )?
        };
        if download::<i32>(gpu, &info, 1)?[0] != 0 {
            per.push(f64::INFINITY);
            continue;
        }
        unsafe {
            gpu.solver.potrs_f64(
                Fill::Lower,
                k as i64,
                k as i64,
                a.ptr() as *const f64,
                k as i64,
                b.ptr() as *mut f64,
                k as i64,
                info.ptr() as *mut i32,
            )?
        };
        if download::<i32>(gpu, &info, 1)?[0] != 0 {
            per.push(f64::INFINITY);
            continue;
        }
        ck(unsafe { ffi::rq_pt_f64_to_f32(m32.ptr(), b.ptr() as *const f64, (k * k) as i64, gpu.s()) })?;
        unsafe { mm(gpu, Op::N, Op::N, w.rows, k, k, w.ptr(), k, m32.ptr(), k, cand.ptr(), k)? };
        let v = held.error(gpu, &cand)?;
        per.push(v);
        if v < best.1 {
            best = (Some(s), v, Some(cand.clone_on(gpu)?));
        }
    }
    let weight = match best.2 {
        Some(m) => m,
        None => w.clone_on(gpu)?,
    };
    gpu.sync()?;
    Ok(Solved { strength: best.0, held_error: best.1, held_error_source: source, per_strength: per, weight })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_documents_take_every_eighth_from_the_eighth() {
        let ids: Vec<i32> = (0..40).rev().chain(0..40).collect();
        assert_eq!(held_documents(ids).into_iter().collect::<Vec<_>>(), vec![7, 15, 23, 31, 39]);
        assert!(held_documents(0..7).is_empty());
    }

    #[test]
    fn the_gate_keeps_only_a_strictly_better_candidate() {
        assert!(accept(0.5, 0.4));
        assert!(!accept(0.5, 0.5));
        assert!(!accept(0.5, 0.6));
        assert!(!accept(0.5, f64::NAN));
        assert!(!accept(f64::NAN, 0.4));
    }

    #[test]
    fn thin_rows_are_not_tried() {
        assert_eq!(ready(0, 10, 3), Err(Skip::NoTrainRows));
        assert_eq!(ready(10, 0, 0), Err(Skip::NoHeldRows));
        assert_eq!(ready(10, 5, 1), Err(Skip::FewHeldDocuments));
        assert_eq!(ready(10, 5, 2), Ok(()));
    }

    #[test]
    fn the_held_error_weighs_documents_by_rows_not_energy() {
        // document 1: one row, error energy equal to its output; document 2: three rows, no error, large output
        let e = [4.0, 0.0, 0.0, 0.0];
        let o = [4.0, 100.0, 100.0, 100.0];
        let w = [1.0f32; 4];
        let d = [1, 2, 2, 2];
        assert!((held_error(&e, &o, &w, &d) - (0.25f64).sqrt()).abs() < 1e-15);
        // route weights act within a document
        let w2 = [1.0f32, 2.0, 1.0, 1.0];
        let e2 = [0.0, 1.0, 0.0, 0.0];
        let o2 = [1.0, 1.0, 1.0, 1.0];
        let want = (0.75f64 * (4.0 / 6.0)).sqrt();
        assert!((held_error(&e2, &o2, &w2, &d) - want).abs() < 1e-15);
    }

    #[test]
    fn the_host_solve_recovers_a_weight_that_undoes_a_linear_change() {
        // q = a P for an invertible P: the exact correction is W P^-1, which the smallest strength approaches
        let (inp, out, rows) = (4usize, 3usize, 64usize);
        let p = [1.0f32, 0.2, 0.0, 0.1, 0.0, 0.9, 0.1, 0.0, 0.3, 0.0, 1.1, 0.0, 0.0, 0.1, 0.0, 0.8];
        let mut s = 12345u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f64 / (1u64 << 31) as f64 - 0.5) as f32
        };
        let a: Vec<f32> = (0..rows * inp).map(|_| rnd()).collect();
        let mut q = vec![0f32; rows * inp];
        for r in 0..rows {
            for j in 0..inp {
                q[r * inp + j] = (0..inp).map(|i| a[r * inp + i] * p[i * inp + j]).sum::<f32>();
            }
        }
        let w: Vec<f64> = (0..out * inp).map(|_| f64::from(rnd())).collect();
        let g = cross_sum_host(&q, &q, rows, inp);
        let c = cross_sum_host(&a, &q, rows, inp);
        let weight = vec![1.0f32; rows];
        let doc: Vec<i32> = (0..rows as i32).map(|r| r / 8).collect();
        let r = solve_host(inp, out, &g, &c, &w, &a, &q, &weight, &doc, &STRENGTHS);
        assert_eq!(r.strength, Some(0.001));
        assert!(r.held_error < 0.01 * r.held_error_source, "{r:?}");
        // a weight that is already right is kept: q = a
        let g = cross_sum_host(&a, &a, rows, inp);
        let r = solve_host(inp, out, &g, &g, &w, &a, &a, &weight, &doc, &STRENGTHS);
        assert_eq!(r.strength, None);
        assert_eq!(r.weight, w);
    }
}
