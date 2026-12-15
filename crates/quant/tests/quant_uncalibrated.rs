//! Tensors whose Hessian cannot calibrate them: each reason, the tile-by-tile rounding they get, the reason carried
//! in the output, and a batch with such a tensor. GPU tests print `not run` without a device.

mod common;

use common::{dense_h_sum, dense_prepared, device, same_output, uniform, weights};
use gb_exl3::Bits;
use gb_quant::core::dev::{download, Mat};
use gb_quant::core::ldlq::{one_sided, round_tiles};
use gb_quant::core::{prepare, quantize, quantize_batch, signs, BatchItem, Options, Tensor, Uncalibrated};
use gb_quant::exl3_trellis::Options as EncodeOptions;

/// An H sum over `count` rows whose 2 x 2 diagonal pairs [[1, 10], [10, 1]] each have eigenvalue -9: indefinite with
/// a positive trace, so no damping retry can make it positive definite.
fn indefinite_h_sum(k: usize, count: u64) -> Vec<f32> {
    let mut h = vec![0f32; k * k];
    for i in 0..k {
        h[i * k + i] = count as f32;
        let j = i ^ 1;
        h[i * k + j] = 10.0 * count as f32;
    }
    h
}

#[test]
fn the_reasons_a_hessian_cannot_calibrate_read_plainly() {
    assert_eq!(Uncalibrated::NoRows.to_string(), "no calibration rows");
    assert_eq!(Uncalibrated::DegenerateDiagonal.to_string(), "degenerate Hessian diagonal");
    assert_eq!(Uncalibrated::NotPositiveDefinite("x".into()).to_string(), "Hessian not positive definite (x)");
}

#[test]
fn a_hessian_that_cannot_calibrate_gives_a_tile_rounded_output_that_says_why() {
    let Some(mut g) = device() else { return };
    let (k, n) = (256, 256);
    let opts = Options::new(4.0);
    let su = signs(9, 0, k);
    let dense = dense_h_sum(3, k, 2 * k);
    let tiny: Vec<f32> = dense.iter().map(|v| v * 1e-36).collect();
    let cases = [
        (prepare(&g, None, k, 0, &su, &opts).unwrap(), Uncalibrated::NoRows),
        (prepare(&g, Some(&dense), k, 0, &su, &opts).unwrap(), Uncalibrated::NoRows),
        (prepare(&g, Some(&tiny), k, 1, &su, &opts).unwrap(), Uncalibrated::DegenerateDiagonal),
        (
            prepare(&g, Some(&indefinite_h_sum(k, 64)), k, 64, &su, &opts).unwrap(),
            Uncalibrated::NotPositiveDefinite(String::new()),
        ),
    ];
    let w = weights(5, k, n);
    let sv = signs(9, 1, n);
    for (prep, want) in &cases {
        assert!(prep.fallback && prep.l.is_none(), "{want}");
        let got = prep.uncalibrated.clone().expect("a reason");
        assert_eq!(std::mem::discriminant(&got), std::mem::discriminant(want), "{got}");
        let out = quantize(&mut g, prep, &Tensor::host(&w, k, n), &sv, &opts).unwrap();
        assert_eq!(out.uncalibrated.as_ref(), Some(&got));
        assert!(out.refit_err_before.is_none() && out.proxy_err == out.proxy_err_rounding);
        // plain 4-bit rounding of a uniform weight: a small, non-zero relative error
        assert!(out.proxy_err > 0.0 && out.proxy_err < 0.02, "{got}: {}", out.proxy_err);
        assert_eq!(out.trellis.len(), k / 16 * (n / 16) * Bits::from_twice(8).unwrap().tile_words());
    }
    if let Uncalibrated::NotPositiveDefinite(m) = cases[3].0.uncalibrated.as_ref().unwrap() {
        assert!(m.contains("retries"), "{m}");
    }
    // a calibrated Hessian says nothing
    let cal = prepare(&g, Some(&dense), k, (2 * k) as u64, &su, &opts).unwrap();
    assert!(cal.uncalibrated.is_none() && !cal.fallback);
    let out = quantize(&mut g, &cal, &Tensor::host(&w, k, n), &sv, &opts).unwrap();
    assert!(out.uncalibrated.is_none());
}

#[test]
fn a_batch_with_a_cold_expert_quantizes_it_alone_and_batches_the_rest() {
    let Some(mut g) = device() else { return };
    let (k, n) = (256, 256);
    let opts = Options::new(2.0);
    let warm = dense_prepared(&g, 3, k, &opts);
    let cold = prepare(&g, Some(&dense_h_sum(4, k, 2 * k)), k, 0, &signs(9, 0, k), &opts).unwrap();
    let w: Vec<Vec<f32>> = (0..3).map(|s| weights(80 + s, k, n)).collect();
    let sv: Vec<Vec<f32>> = (0..3).map(|s| signs(9, 300 + s, n)).collect();
    let items: Vec<BatchItem> = vec![
        (&warm, Tensor::host(&w[0], k, n), sv[0].as_slice()),
        (&cold, Tensor::host(&w[1], k, n), sv[1].as_slice()),
        (&warm, Tensor::host(&w[2], k, n), sv[2].as_slice()),
    ];
    let batch = quantize_batch(&mut g, &items, &opts).unwrap();
    assert_eq!(batch[1].uncalibrated, Some(Uncalibrated::NoRows));
    assert!(batch[0].uncalibrated.is_none() && batch[2].uncalibrated.is_none());
    for (i, ((prep, t, sv), out)) in items.iter().zip(&batch).enumerate() {
        same_output(&quantize(&mut g, prep, t, sv, &opts).unwrap(), out, &format!("tensor {i}"));
    }
}

#[test]
fn tile_rounding_is_the_rounding_without_feedback() {
    let Some(mut g) = device() else { return };
    let (k, n) = (256, 256);
    let xv: Vec<f32> = uniform(23, k * n).iter().map(|v| if *v == 0.0 { 0.5 } else { *v }).collect();
    let x = Mat::from_host(&xv, k, n).unwrap();
    let zero = Mat::zeros(k, k).unwrap();
    for twice in [4u8, 7] {
        let (qa, sa) = round_tiles(&mut g, &x, Bits::from_twice(twice).unwrap(), &EncodeOptions::default()).unwrap();
        let (qb, sb) = one_sided(&mut g, &x, &zero, Bits::from_twice(twice).unwrap(), 128, &EncodeOptions::default()).unwrap();
        let cnt = k / 16 * (n / 16) * 256;
        assert_eq!(download::<i16>(&g, &sa, cnt).unwrap(), download::<i16>(&g, &sb, cnt).unwrap(), "K/2={twice}");
        let (a, b) = (qa.to_host(&g).unwrap(), qb.to_host(&g).unwrap());
        assert!(a.iter().zip(&b).all(|(u, v)| u.to_bits() == v.to_bits()), "K/2={twice}: Q");
    }
}
