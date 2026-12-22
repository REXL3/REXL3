//! Near-dead output channels: a weight whose output channels include some of RMS near 1e-10 of the mean (as in MXFP4
//! experts whose block scales reach 2^-63) quantizes as well with negative output signs as with positive ones. Before
//! the channel-scale floor went on the magnitude, a negative sign cancelled it, the scale came out near 0 and the
//! channel's column grew until it held the tensor's energy (relative error about 0.5 on such experts). GPU tests print
//! `not run` without a device.

mod common;

use common::{dense_prepared, device, weights};
use gb_quant::core::{quantize, Options, Tensor};

/// A k x n weight (quantizer orientation: column j = output channel j) whose last `dead` columns are scaled so their
/// RMS, over the mean column RMS, runs geometrically from 0.5e-10 to 2e-10: some land within about 1 % of 1e-10.
fn with_dead_channels(k: usize, n: usize, dead: usize) -> Vec<f32> {
    let mut w = weights(17, k, n);
    let rms = |w: &[f32], j: usize| ((0..k).map(|i| (w[i * n + j] as f64).powi(2)).sum::<f64>() / k as f64).sqrt();
    let live = n - dead;
    let mean_live = (0..live).map(|j| rms(&w, j)).sum::<f64>() / n as f64;
    for (t, j) in (live..n).enumerate() {
        let target = 0.5e-10 * 4f64.powf(t as f64 / (dead - 1) as f64) * mean_live;
        let f = target / rms(&w, j);
        for i in 0..k {
            w[i * n + j] = (w[i * n + j] as f64 * f) as f32;
        }
    }
    w
}

#[test]
fn near_dead_output_channels_quantize_the_same_with_either_output_sign() {
    let Some(mut g) = device() else { return };
    let (k, n, dead) = (256, 512, 64);
    let opts = Options::new(4.0);
    let prep = dense_prepared(&g, 3, k, &opts);
    let w = with_dead_channels(k, n, dead);
    let t = Tensor::host(&w, k, n);
    let plus = quantize(&mut g, &prep, &t, &vec![1.0; n], &opts).unwrap();
    let minus = quantize(&mut g, &prep, &t, &vec![-1.0; n], &opts).unwrap();
    for (label, out) in [("+", &plus), ("-", &minus)] {
        assert!(out.proxy_err.is_finite() && out.proxy_err < 0.02, "signs {label}: proxy error {}", out.proxy_err);
        assert!(out.g > 0.3, "signs {label}: global scale {} (a channel that took the energy pulls it down)", out.g);
    }
    let ratio = minus.proxy_err / plus.proxy_err;
    assert!((0.5..2.0).contains(&ratio), "error with negative signs {} vs positive {}", minus.proxy_err, plus.proxy_err);
}
