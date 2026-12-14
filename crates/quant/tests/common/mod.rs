//! Helpers shared by the quantizer's GPU tests: a device, fixed pseudo-random values, and dense Hessians.
#![allow(dead_code)]

use gb_quant::core::dev::Gpu;
use gb_quant::core::{prepare, signs, Options, Output, Prepared};

/// A CUDA device to run on; None (with a `not run` line) in a stub build or on a host without one.
pub fn device() -> Option<Gpu> {
    if cfg!(gb_quant_no_cuda) || !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: not run");
        return None;
    }
    Some(Gpu::new(gb_quant::gpu::cublas::MathMode::Pedantic).expect("device context"))
}

/// Uniform values in [-1, 1) from a 64-bit LCG (fixed seeds, so every run sees the same problem).
pub fn uniform(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        })
        .collect()
}

/// A weight of uniform values scaled to a typical weight magnitude.
pub fn weights(seed: u64, k: usize, n: usize) -> Vec<f32> {
    uniform(seed, k * n).iter().map(|v| v * 0.02).collect()
}

/// A dense, positive definite H sum = A A^T over `m` rows (A k x m), the rows of A scaled by a factor that changes
/// from block to block, so the blocks' energies differ and the energy order is not the identity.
pub fn dense_h_sum(seed: u64, k: usize, m: usize) -> Vec<f32> {
    let mut a = uniform(seed, k * m);
    for r in 0..k {
        let f = 1.0 + 0.35 * ((r / 16 * 7) % 5) as f32;
        for v in &mut a[r * m..(r + 1) * m] {
            *v *= f;
        }
    }
    let mut h = vec![0f32; k * k];
    for i in 0..k {
        for j in 0..=i {
            let d: f64 = (0..m).map(|t| a[i * m + t] as f64 * a[j * m + t] as f64).sum();
            h[i * k + j] = d as f32;
            h[j * k + i] = d as f32;
        }
    }
    h
}

/// A prepared dense Hessian of `k` inputs over 2k rows, with the energy order and refit as `opts` asks.
pub fn dense_prepared(g: &Gpu, seed: u64, k: usize, opts: &Options) -> Prepared {
    let m = 2 * k;
    prepare(g, Some(&dense_h_sum(seed, k, m)), k, m as u64, &signs(seed, 0, k), opts).unwrap()
}

/// The largest |L| outside the zero diagonal blocks: the feedback the rounding has to carry.
pub fn off_block_max(l: &[f32], k: usize) -> f32 {
    let mut m = 0f32;
    for r in 0..k {
        for c in 0..k {
            if r / 16 != c / 16 {
                m = m.max(l[r * k + c].abs());
            }
        }
    }
    m
}

/// Every field of two outputs, bit for bit.
pub fn same_output(a: &Output, b: &Output, label: &str) {
    assert_eq!(a.states, b.states, "{label}: states");
    assert_eq!(a.trellis, b.trellis, "{label}: trellis");
    assert_eq!(a.suh, b.suh, "{label}: suh");
    assert_eq!(a.svh, b.svh, "{label}: svh");
    assert_eq!(a.g.to_bits(), b.g.to_bits(), "{label}: g");
    assert_eq!(a.proxy_err.to_bits(), b.proxy_err.to_bits(), "{label}: proxy_err");
    assert_eq!(a.proxy_err_rounding.to_bits(), b.proxy_err_rounding.to_bits(), "{label}: proxy_err_rounding");
    assert_eq!(a.refit_err_before.map(f64::to_bits), b.refit_err_before.map(f64::to_bits), "{label}: refit_err_before");
    assert_eq!(
        (a.refit_kept, a.apply_out_scales, a.zeros, a.out_scales_ratio.map(f64::to_bits)),
        (b.refit_kept, b.apply_out_scales, b.zeros, b.out_scales_ratio.map(f64::to_bits)),
        "{label}: flags"
    );
    assert_eq!(a.uncalibrated, b.uncalibrated, "{label}: uncalibrated");
}
