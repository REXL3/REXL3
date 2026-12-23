//! MiniCPM5-MoE's strict-fp32 sigmoid router (kernels in `csrc/minicpm5_router.cu`).
//!
//! The checkpoint keeps both the router weight and `e_score_correction_bias` in fp32. For every row the logits are the
//! fp32 product of the bf16 hidden row with the fp32 gate; the sigmoid scores are unbiased. The correction bias is added
//! only to the key used to choose the top 16 experts: it can change which experts are picked, but it never enters the
//! weights those experts receive. The selected unbiased scores are summed in slot order, renormalised with the reference
//! `+ 1e-20`, and multiplied by the route scale (`3.66` for MiniCPM5-15B-A2.5B). Equal choice keys keep the lower expert
//! id, so repeated runs and differently shaped batches cannot diverge on ties.
//!
//! Row invariance: one warp computes one `(row, expert)` logit in a reduction order fixed by `hidden`, and one thread
//! selects one row. No output bit depends on the row's index, on `rows`, or on which experts other rows chose. The host
//! mirror [`route_host`] repeats the same orders and the same polynomial sigmoid as the CUDA kernel, so integration tests
//! compare device and host bits exactly rather than hiding a different libm behind a tolerance.
//!
//! # Safety
//! The raw-pointer launchers are unsafe for the same reason as `glue`: every pointer must address device memory of the
//! size implied by the shape arguments and must stay alive until the stream has run the launch. They return without
//! synchronising. Zero rows is a successful no-op.
#![allow(clippy::missing_safety_doc)]

use core::ffi::c_void;

use crate::num::bf16_to_f32;
use crate::rt::{CudaError, Stream};

pub const HIDDEN: usize = 2048;
pub const EXPERTS: usize = 160;
pub const TOP_K: usize = 16;
pub const ROUTE_SCALE: f32 = 3.66;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_m5_router_logits_f32(
            x: *const c_void,
            gate: *const c_void,
            logits: *mut c_void,
            rows: i32,
            hidden: i32,
            experts: i32,
            s: *mut c_void,
        ) -> i32;
        pub fn gb_m5_router_select_top16(
            logits: *const c_void,
            bias: *const c_void,
            pick: *mut c_void,
            wts: *mut c_void,
            scale: f32,
            rows: i32,
            experts: i32,
            top_k: i32,
            s: *mut c_void,
        ) -> i32;
    }
}

fn i(v: usize) -> Result<i32, CudaError> {
    i32::try_from(v).map_err(|_| CudaError(1))
}

/// `logits` f32 `[rows, experts]` of bf16 `x` `[rows, hidden]` against fp32 `gate` `[experts, hidden]`.
pub unsafe fn logits(
    x: *const c_void,
    gate: *const c_void,
    rows: usize,
    hidden: usize,
    experts: usize,
    logits: *mut c_void,
    stream: &Stream,
) -> Result<(), CudaError> {
    CudaError::check(ffi::gb_m5_router_logits_f32(x, gate, logits, i(rows)?, i(hidden)?, i(experts)?, stream.raw()))
}

/// Top-`top_k` selection of `logits` under fp32 `bias`, writing `pick` i32 and `wts` f32 `[rows, top_k]`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn select(
    logits: *const c_void,
    bias: *const c_void,
    rows: usize,
    experts: usize,
    top_k: usize,
    scale: f32,
    pick: *mut c_void,
    wts: *mut c_void,
    stream: &Stream,
) -> Result<(), CudaError> {
    CudaError::check(ffi::gb_m5_router_select_top16(
        logits,
        bias,
        pick,
        wts,
        scale,
        i(rows)?,
        i(experts)?,
        i(top_k)?,
        stream.raw(),
    ))
}

/// The production MiniCPM5 shape in one call: fp32 logits then unbiased sigmoid top-16 routing.
#[allow(clippy::too_many_arguments)]
pub unsafe fn route(
    x: *const c_void,
    gate: *const c_void,
    bias: *const c_void,
    rows: usize,
    scale: f32,
    logits_out: *mut c_void,
    pick: *mut c_void,
    wts: *mut c_void,
    stream: &Stream,
) -> Result<(), CudaError> {
    logits(x, gate, rows, HIDDEN, EXPERTS, logits_out, stream)?;
    select(logits_out, bias, rows, EXPERTS, TOP_K, scale, pick, wts, stream)
}

// The constants are written as decimal values whose compile-time rounding is identical in Rust and nvcc. Do not replace
// them with `ln(2)` or `1.0 / n!` expressions evaluated at run time: the point is that both implementations round the
// same fixed operations in the same order.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
const LOG2E: f32 = 1.4426950408889634;
#[allow(clippy::excessive_precision)]
const LN2_HI: f32 = 0.693359375;
#[allow(clippy::excessive_precision)]
const LN2_LO: f32 = -0.00021219444005469057;

/// The host mirror of the kernel's fixed polynomial exponential, clamped to the range that matters to a fp32 sigmoid.
/// It is within about two fp32 ulps of the correctly rounded exponential on `[-80, 80]`; unlike a platform `expf`, its
/// operation order is exactly the CUDA kernel's.
#[allow(clippy::excessive_precision)]
pub fn exp_mirror(x0: f32) -> f32 {
    if x0.is_nan() {
        return x0;
    }
    let x = x0.clamp(-80.0, 80.0);
    let nf = (x * LOG2E).round_ties_even();
    let n = nf as i32;
    let mut t = x - nf * LN2_HI;
    t -= nf * LN2_LO;
    let mut p = 0.0001984126984126984f32; // 1 / 7!
    p = 0.001388888888888889f32 + t * p; // 1 / 6!
    p = 0.008333333333333333f32 + t * p; // 1 / 5!
    p = 0.041666666666666664f32 + t * p; // 1 / 4!
    p = 0.16666666666666666f32 + t * p; // 1 / 3!
    p = 0.5 + t * p;
    p = 1.0 + t * p;
    p = 1.0 + t * p;
    p * f32::from_bits(((n + 127) as u32) << 23)
}

/// The host mirror of the kernel's sigmoid. Inputs outside `[-80, 80]` saturate through the exponential clamp; NaN stays NaN.
pub fn sigmoid_mirror(x: f32) -> f32 {
    1.0 / (1.0 + exp_mirror(-x))
}

/// One `(row, expert)` dot product in the kernel's exact order: lane-strided fp32 fmaf chains folded pairwise by 16/8/4/2/1.
pub fn dot_mirror(x_row: &[u16], gate_row: &[f32]) -> f32 {
    assert_eq!(x_row.len(), gate_row.len());
    let hidden = x_row.len();
    let mut lanes = [0.0f32; 32];
    for (lane, acc) in lanes.iter_mut().enumerate() {
        let mut j = lane;
        while j < hidden {
            *acc = bf16_to_f32(x_row[j]).mul_add(gate_row[j], *acc);
            j += 32;
        }
    }
    for off in [16usize, 8, 4, 2, 1] {
        let old = lanes;
        for lane in 0..off {
            lanes[lane] = old[lane] + old[lane + off];
        }
    }
    lanes[0]
}

/// One row of selection in the kernel's exact order. `logits` and `bias` are fp32; `pick` and `wts` are `[top_k]`.
pub fn select_mirror(logits: &[f32], bias: &[f32], top_k: usize, scale: f32, pick: &mut [i32], wts: &mut [f32]) {
    let experts = logits.len();
    assert!(experts <= EXPERTS && top_k <= experts);
    assert_eq!((bias.len(), pick.len(), wts.len()), (experts, top_k, top_k));
    let mut scores = [0.0f32; EXPERTS];
    let mut keys = [0.0f32; EXPERTS];
    let mut chosen = [false; EXPERTS];
    for e in 0..experts {
        let s = sigmoid_mirror(logits[e]);
        scores[e] = s;
        keys[e] = s + bias[e];
    }
    for slot in pick.iter_mut().take(top_k) {
        let mut best = f32::NEG_INFINITY;
        let mut best_e = -1i32;
        for e in 0..experts {
            if chosen[e] {
                continue;
            }
            let v = keys[e];
            if best_e < 0 || v > best || (v == best && (e as i32) < best_e) {
                best = v;
                best_e = e as i32;
            }
        }
        chosen[best_e as usize] = true;
        *slot = best_e;
    }
    let mut sum = 0.0f32;
    for slot in 0..top_k {
        sum += scores[pick[slot] as usize];
    }
    let denominator = sum + 1e-20;
    for slot in 0..top_k {
        wts[slot] = (scores[pick[slot] as usize] / denominator) * scale;
    }
}

/// The whole router on host memory, in exactly the kernel's reduction and selection order. `x` is bf16 bits
/// `[rows, hidden]`, `gate` is `[experts, hidden]`, and `bias` is `[experts]`; the result is `(logits, pick, wts)`.
#[allow(clippy::too_many_arguments)]
pub fn route_host(
    x: &[u16],
    gate: &[f32],
    bias: &[f32],
    rows: usize,
    hidden: usize,
    experts: usize,
    top_k: usize,
    scale: f32,
) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    assert!(experts <= EXPERTS && top_k <= experts);
    assert_eq!((x.len(), gate.len(), bias.len()), (rows * hidden, experts * hidden, experts));
    let mut logits = vec![0.0; rows * experts];
    for row in 0..rows {
        let xr = &x[row * hidden..(row + 1) * hidden];
        for e in 0..experts {
            logits[row * experts + e] = dot_mirror(xr, &gate[e * hidden..(e + 1) * hidden]);
        }
    }
    let mut pick = vec![0; rows * top_k];
    let mut wts = vec![0.0; rows * top_k];
    for row in 0..rows {
        let lr = &logits[row * experts..(row + 1) * experts];
        select_mirror(
            lr,
            bias,
            top_k,
            scale,
            &mut pick[row * top_k..(row + 1) * top_k],
            &mut wts[row * top_k..(row + 1) * top_k],
        );
    }
    (logits, pick, wts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::f32_to_bf16;

    #[test]
    fn minicpm5_router_the_polynomial_exp_matches_libm_closely() {
        let mut worst = 0.0f32;
        for i in 0..=200_000 {
            let x = -80.0 + 160.0 * i as f32 / 200_000.0;
            let got = exp_mirror(x);
            let want = x.exp();
            let rel = ((got - want) / want).abs();
            worst = worst.max(rel);
            assert!(rel <= 2.5e-7, "x {x}: got {got:e}, want {want:e}, rel {rel:e}");
        }
        assert!(worst > 0.0, "the mirror should be exercised, worst {worst:e}");
    }

    #[test]
    fn minicpm5_router_sigmoid_matches_libm_and_saturates() {
        let mut worst = 0.0f32;
        for i in 0..=200_000 {
            let x = -80.0 + 160.0 * i as f32 / 200_000.0;
            let got = sigmoid_mirror(x);
            let want = 1.0 / (1.0 + (-x).exp());
            worst = worst.max((got - want).abs());
            assert!((got - want).abs() <= 2.0e-7, "x {x}: got {got:e}, want {want:e}");
        }
        assert!(worst < 2.0e-7, "worst {worst:e}");
        assert_eq!(sigmoid_mirror(0.0), 0.5);
        assert_eq!(sigmoid_mirror(80.0), 1.0);
        assert!(sigmoid_mirror(-80.0) > 0.0);
        assert!(sigmoid_mirror(f32::NAN).is_nan());
    }

    #[test]
    fn minicpm5_router_zero_logits_pick_lowest_ids_and_equal_weights() {
        let logits = vec![0.0; EXPERTS];
        let bias = vec![0.0; EXPERTS];
        let mut pick = vec![0; TOP_K];
        let mut wts = vec![0.0; TOP_K];
        select_mirror(&logits, &bias, TOP_K, ROUTE_SCALE, &mut pick, &mut wts);
        assert_eq!(pick, (0..TOP_K as i32).collect::<Vec<_>>());
        let want = (0.5f32 / 8.0f32) * ROUTE_SCALE;
        assert!(wts.iter().all(|&w| w.to_bits() == want.to_bits()), "{wts:?} vs {want}");
        assert!((wts.iter().sum::<f32>() - ROUTE_SCALE).abs() < 1e-6);
    }

    #[test]
    fn minicpm5_router_bias_chooses_without_entering_the_weights() {
        let logits = vec![0.0; EXPERTS];
        let mut bias = vec![0.0; EXPERTS];
        bias[159] = 1.0;
        let mut pick = vec![0; TOP_K];
        let mut wts = vec![0.0; TOP_K];
        select_mirror(&logits, &bias, TOP_K, ROUTE_SCALE, &mut pick, &mut wts);
        assert_eq!(pick[0], 159);
        assert_eq!(pick[1..], (0..15).collect::<Vec<i32>>());
        let want = (0.5f32 / 8.0f32) * ROUTE_SCALE;
        assert!(wts.iter().all(|&w| w.to_bits() == want.to_bits()), "bias must not enter the weights");
    }

    #[test]
    fn minicpm5_router_exact_ties_keep_the_lower_expert_id() {
        let mut logits = vec![-20.0; EXPERTS];
        logits[7] = 3.0;
        logits[23] = 3.0;
        logits[100] = 3.0;
        let bias = vec![0.0; EXPERTS];
        let mut pick = vec![0; TOP_K];
        let mut wts = vec![0.0; TOP_K];
        select_mirror(&logits, &bias, TOP_K, ROUTE_SCALE, &mut pick, &mut wts);
        assert_eq!(&pick[..3], &[7, 23, 100]);
    }

    #[test]
    fn minicpm5_router_the_host_dot_is_a_finite_deterministic_fp32_reduction() {
        let hidden = HIDDEN;
        let x: Vec<u16> = (0..hidden).map(|i| f32_to_bf16((i % 17) as f32 * 0.01 - 0.08)).collect();
        let gate: Vec<f32> = (0..hidden).map(|i| (i % 31) as f32 * 0.001 - 0.015).collect();
        let a = dot_mirror(&x, &gate);
        let b = dot_mirror(&x, &gate);
        assert_eq!(a.to_bits(), b.to_bits());
        assert!(a.is_finite());
        let dense: f64 = x.iter().zip(&gate).map(|(&xb, &g)| bf16_to_f32(xb) as f64 * g as f64).sum();
        assert!((a as f64 - dense).abs() < 1e-3, "host reduction {a} vs dense f64 {dense}");
    }
}
