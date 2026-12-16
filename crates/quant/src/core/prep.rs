//! Input Hessian preparation, once per Hessian (shared by every tensor fed the same activation):
//! H = H_sum / count; m = mean(diag H) (fallback if count is 0, m is not finite or m < 1e-20); H += sigma m I;
//! H <- P S H S P with the input signs S; block LDL (unless in fallback; a Cholesky that fails after every damping retry
//! is a fallback too). With the options' energy order and refit, also the energy-ordered factor and the refit H, which
//! every tensor of the Hessian shares. A fallback Hessian quantizes its tensors without calibration
//! ([`Uncalibrated`] says why), and every output of such a tensor carries the reason.

use super::dev::{diag, mul_scalar, Diag, Gpu, Mat, QuantError, Result};
use super::hadamard::{rotate_sym_interleaved, unrotate_sym};
use super::ldl::{block_ldl, diag_mean};
use super::ldlq::energy_factor;
use super::Options;

/// Why a Hessian cannot calibrate the rounding of its tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Uncalibrated {
    /// no Hessian, or one summed over no rows (an expert no calibration token was routed to)
    NoRows,
    /// the mean of the Hessian's diagonal is not finite, or below 1e-20
    DegenerateDiagonal,
    /// the damped Hessian is not positive definite after every damping retry (the Cholesky's message)
    NotPositiveDefinite(String),
}

impl std::fmt::Display for Uncalibrated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Uncalibrated::NoRows => write!(f, "no calibration rows"),
            Uncalibrated::DegenerateDiagonal => write!(f, "degenerate Hessian diagonal"),
            Uncalibrated::NotPositiveDefinite(m) => write!(f, "Hessian not positive definite ({m})"),
        }
    }
}

pub struct Prepared {
    pub k: usize,
    /// `uncalibrated.is_some()`
    pub fallback: bool,
    /// why the Hessian cannot calibrate its tensors (None: it can)
    pub uncalibrated: Option<Uncalibrated>,
    /// the input signs (k)
    pub su: Vec<f32>,
    /// the rotated, damped H (absent when uncalibrated)
    pub h_rot: Option<Mat>,
    /// block LDL factor with zero diagonal blocks (absent in fallback)
    pub l: Option<Mat>,
    pub diag_mean: f64,
    pub count: u64,
    /// the damped H in the original basis (the rotated H rotated back), for the refit; when `opts.refit`
    pub refit_h: Option<Mat>,
    /// the energy block order (None: the identity) and the factor of the permuted H; when `opts.energy_order`
    pub energy: Option<(Option<super::ldlq::BlockOrder>, Option<Mat>)>,
}

/// `h_sum` is the (k x k) sum of x^T x over `count` rows, `su` the input signs.
pub fn prepare(g: &Gpu, h_sum: Option<&[f32]>, k: usize, count: u64, su: &[f32], opts: &Options) -> Result<Prepared> {
    if su.len() != k {
        return Err(QuantError::Shape(format!("{} input signs for k = {k}", su.len())));
    }
    let base = |uncalibrated: Option<Uncalibrated>, h_rot, l, diag_mean| Prepared {
        k,
        fallback: uncalibrated.is_some(),
        uncalibrated,
        su: su.to_vec(),
        h_rot,
        l,
        diag_mean,
        count,
        refit_h: None,
        energy: None,
    };
    let Some(h_sum) = h_sum else {
        return Ok(base(Some(Uncalibrated::NoRows), None, None, 0.0));
    };
    let mut h = Mat::from_host(h_sum, k, k)?;
    let (mut why, dm) = if count == 0 {
        (Some(Uncalibrated::NoRows), 0.0)
    } else {
        mul_scalar(g, h.ptr(), h.ptr(), k * k, (1.0 / count as f64) as f32)?;
        let m = diag_mean(g, &h)? as f64;
        if !m.is_finite() {
            (Some(Uncalibrated::DegenerateDiagonal), 0.0)
        } else {
            ((m < 1e-20).then_some(Uncalibrated::DegenerateDiagonal), m)
        }
    };
    diag(g, &mut h, (opts.sigma_reg * dm) as f32, Diag::Add)?;
    rotate_sym_interleaved(g, &mut h, su)?;
    let l = if why.is_some() {
        None
    } else {
        // only a factorization that fails after every retry falls back; a device or shape error stays an error
        match block_ldl(g, &mut h, opts.cholesky_retries, opts.cholesky_retry_damping) {
            Ok(l) => Some(l),
            Err(QuantError::Cholesky(m)) => {
                why = Some(Uncalibrated::NotPositiveDefinite(m));
                None
            }
            Err(e) => return Err(e),
        }
    };
    let fallback = why.is_some();
    let mut p = base(why, None, l, dm);
    if !fallback {
        if opts.energy_order {
            p.energy = Some(energy_factor(g, &h, opts.cholesky_retries, opts.cholesky_retry_damping)?);
        }
        if opts.refit {
            p.refit_h = Some(unrotate_sym(g, &h, su)?);
        }
    }
    p.h_rot = Some(h);
    g.sync()?;
    Ok(p)
}
