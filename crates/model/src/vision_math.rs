//! Vision math shared by the towers and the ropes: the error function and the exact GELU, the YaRN inverse frequencies with their attention
//! factor, and the blocked three-axis M-RoPE pair layout. One implementation of each, so a tower calls these rather than keeping a copy.
//!
//! What each one replaces, and what the tests pin (`tests/vision_weights_and_prep.rs`, each against a verbatim copy of its source):
//!
//! - [`erf`] and [`gelu_erf`]: the erf of the Air-VL tower: a Maclaurin series below |x| = 2 and a 200-level continued fraction beyond,
//!   accurate to about 1e-15 in f64. The Ling-3.2 host reference uses a series to |x| = 3, within 6e-14 of this one over |x| <= 6, and
//!   Inkling-2 uses Abramowitz and Stegun 7.1.26, within 1.5e-7. The tests measure both; each family moves to this one with its own oracle.
//! - [`yarn_inv_freq`]: the HF `_compute_yarn_parameters` arithmetic that the Air-VL and Ling-3.2 M-RoPE both carry, which agree bit for
//!   bit. The Ling-3.2 copy always truncates the correction range and the Air-VL one has a flag; [`YarnParams`] carries both.
//! - [`mrope_pair_axes`]: the pair layout of the Air-VL `apply_video_rope`, which the Ling-3.2 pair rule restates. The `get_rope_index` of
//!   the two M-RoPE copies is family code and stays with the family.

/// The error function in f64. Maclaurin series for `|x| < 2` (odd, so the sign rides in the terms), `1 - erfc` from a continued fraction
/// beyond. NaN in, NaN out.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.abs() < 2.0 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        for n in 1..80 {
            term *= -x2 / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() <= 1e-17 * sum.abs() {
                break;
            }
        }
        return sum * 2.0 / std::f64::consts::PI.sqrt();
    }
    let r = 1.0 - erfc_tail(x.abs());
    if x < 0.0 {
        -r
    } else {
        r
    }
}

/// `erfc(x)` for `x >= 2`: `exp(-x^2) / sqrt(pi) / (x + (1/2) / (x + 1 / (x + (3/2) / (x + ...))))`, evaluated bottom-up.
fn erfc_tail(x: f64) -> f64 {
    let mut e = x;
    for k in (1..=200).rev() {
        e = x + (k as f64 / 2.0) / e;
    }
    (-x * x).exp() / std::f64::consts::PI.sqrt() / e
}

/// `nn.GELU()` (exact): `0.5 x (1 + erf(x / sqrt 2))`, with the erf in f64 and the result rounded to f32 once.
pub fn gelu_erf(x: f32) -> f32 {
    (0.5 * x as f64 * (1.0 + erf(x as f64 / std::f64::consts::SQRT_2))) as f32
}

/// YaRN parameters, the HF `rope_scaling` keys that the inverse frequencies read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YarnParams {
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    /// `mscale` and `mscale_all_dim`. When both are set and nonzero, the attention factor is their ratio of [`get_mscale`]s; otherwise it
    /// is `get_mscale(factor, 1)`.
    pub mscale: Option<f64>,
    pub mscale_all_dim: Option<f64>,
    /// HF `truncate` (default true): the correction range is floored and ceiled to whole pairs.
    pub truncate: bool,
}

/// HF `get_mscale`: `1` at or below a factor of one, else `0.1 * mscale * ln(factor) + 1`.
pub fn get_mscale(factor: f64, mscale: f64) -> f64 {
    if factor <= 1.0 {
        1.0
    } else {
        0.1 * mscale * factor.ln() + 1.0
    }
}

/// The YaRN inverse frequencies of a rope of width `dim` (`dim / 2` of them, f64) and the attention factor that scales cos and sin.
///
/// Each pair `i` interpolates `1 / (factor * base^(2i/dim))` against extrapolation `1 / base^(2i/dim)` with the linear ramp between the
/// correction dimensions of `beta_fast` and `beta_slow`. The arithmetic and its operation order are the HF ones, so the result is the
/// reference's bits.
pub fn yarn_inv_freq(dim: usize, base: f64, y: &YarnParams) -> (Vec<f64>, f64) {
    let orig = y.original_max_position_embeddings as f64;
    let correction_dim = |rot: f64| dim as f64 * (orig / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
    let (mut low, mut high) = (correction_dim(y.beta_fast), correction_dim(y.beta_slow));
    if y.truncate {
        low = low.floor();
        high = high.ceil();
    }
    let low = low.max(0.0);
    let mut high = high.min(dim as f64 - 1.0);
    if low == high {
        high += 0.001;
    }
    let inv = (0..dim / 2)
        .map(|i| {
            let pos_freq = base.powf((2 * i) as f64 / dim as f64);
            // the linear ramp: 0 below `low`, 1 above `high`; the extrapolation share is its complement
            let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let extrap = 1.0 - ramp;
            (1.0 / (y.factor * pos_freq)) * (1.0 - extrap) + (1.0 / pos_freq) * extrap
        })
        .collect();
    let attention = match (y.mscale, y.mscale_all_dim) {
        (Some(m), Some(d)) if m != 0.0 && d != 0.0 => get_mscale(y.factor, m) / get_mscale(y.factor, d),
        _ => get_mscale(y.factor, 1.0),
    };
    (inv, attention)
}

/// The axis a 3-D M-RoPE rotary pair reads its position from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    T,
    H,
    W,
}

/// The axis of each rotary pair of a `[T, H, W]` section (pairs per axis), in the blocked layout of `apply_video_rope`: pairs `0..H+W`
/// alternate H (even) and W (odd), and the `T` pairs that follow take T. The rope's cos and sin are this pattern twice over (the `emb =
/// cat(freqs, freqs)` of the rotary), so entry `i` of the full width reads pair `i % (T + H + W)`.
pub fn mrope_pair_axes(section: [usize; 3]) -> Vec<Axis> {
    let [t, h, w] = section;
    let mut out = Vec::with_capacity(t + h + w);
    for j in 0..h + w {
        out.push(if j % 2 == 0 { Axis::H } else { Axis::W });
    }
    out.extend(std::iter::repeat(Axis::T).take(t));
    out
}
