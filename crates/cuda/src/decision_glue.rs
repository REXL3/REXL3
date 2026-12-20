//! The glue of the Nemotron 3.5 Decision prefill (`csrc/decision_glue.cu`): embedding gather, RMSNorm, the activation
//! quantizer in front of every projection, the output scale, the residual add, SwiGLU and the readout-row gather.
//!
//! Activations between kernels are fp32. A projection is [`act_quant`] (fp32 to the exact fp16 operand), the tensor-core
//! GEMM [`crate::bf16_linear::forward`] (fp16 activations, the stored weights, fp32 accumulation and output), then one
//! fp32 factor on the output ([`scale`], or [`axpy`] where the result joins the residual stream).
//!
//! # The quantizer
//!
//! The checkpoint was distilled with its activations quantized, statically, in front of every projection
//! (`quantization_config.config_groups`: FP8 activations for the FP8 projections, NVFP4 activations for the NVFP4
//! ones), so serving it means evaluating that arithmetic, not a float approximation of it. [`ActQuant`] is the format of
//! one projection's input; the values it writes are exactly representable in fp16 (an E4M3 value; or an E2M1 value times
//! an E4M3 block scale, six significant bits at most), so the GEMM multiplies exactly the quantized operands. The
//! arithmetic is vLLM's (`scaled_fp8_quant` with a static scale, `scaled_fp4_quant`), with two exact fp32 divisions
//! where its NVFP4 kernel uses the approximate reciprocal instruction.
//!
//! # Host twins
//!
//! Every kernel has a `*_host` twin here that does the same fp32 operations in the same order: the model's CPU
//! reference forward is built from them, and `tests/decision_kernels.rs` compares each kernel with its twin on a
//! device. All but SwiGLU are bit-exact by construction (SwiGLU calls `expf`, which the two math libraries round
//! differently in the last place).
//!
//! Every wrapper launches on the stream and returns without synchronising, and checks its buffers' sizes first (a short
//! buffer is `CudaError(1)`, never a device fault). **None of these kernels has run on a GB10 yet.**

use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_decision_embed(table: *const c_void, ids: *const c_void, out: *mut c_void, rows: i32, hidden: i32,
                                 vocab: i32, stream: *mut c_void) -> i32;
        pub fn gb_decision_rmsnorm(x: *const c_void, w: *const c_void, out: *mut c_void, rows: i32, dim: i32, eps: f32,
                                   stream: *mut c_void) -> i32;
        pub fn gb_decision_act_quant(x: *const c_void, y: *mut c_void, rows: i32, cols: i32, mode: i32, inv_scale: f32,
                                     rscale: f32, stream: *mut c_void) -> i32;
        pub fn gb_decision_scale(y: *mut c_void, n: usize, s: f32, stream: *mut c_void) -> i32;
        pub fn gb_decision_axpy(h: *mut c_void, y: *const c_void, n: usize, s: f32, stream: *mut c_void) -> i32;
        pub fn gb_decision_swiglu(g: *mut c_void, u: *const c_void, n: usize, stream: *mut c_void) -> i32;
        pub fn gb_decision_gather(src: *const c_void, idx: *const c_void, dst: *mut c_void, n: i32, width: i32,
                                  stream: *mut c_void) -> i32;
    }
}

/// Inputs under one NVFP4 block scale. A projection's input width is a multiple of it.
pub const QBLOCK: usize = 16;
/// Threads of an RMSNorm row block: thread `t` owns columns `t, t + 128, ...`.
pub const NORM_THREADS: usize = 128;

fn int(v: usize) -> Result<i32, CudaError> {
    i32::try_from(v).map_err(|_| CudaError(1))
}

fn need(buf: &DevBuf, bytes: usize) -> Result<(), CudaError> {
    if buf.bytes() < bytes {
        return Err(CudaError(1));
    }
    Ok(())
}

/// How a projection's input is quantized before the GEMM.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActQuant {
    /// No quantization: the value, clamped to the fp16 range (a BF16 projection, and the head).
    Plain,
    /// Static per-tensor FP8: `e4m3(clamp(x / input_scale, +-448))`.
    Fp8 { input_scale: f32 },
    /// NVFP4: one E4M3 scale per 16 inputs from the block's peak, E2M1 values, under the static `input_scale`.
    Nvfp4 { input_scale: f32 },
}

impl ActQuant {
    /// `(mode, 1 / input_scale, 1 / (1 / input_scale))`: the kernel's arguments, each rounded once to fp32 here so the
    /// device and the host twin multiply by the same bits.
    pub fn args(self) -> (i32, f32, f32) {
        match self {
            ActQuant::Plain => (0, 1.0, 1.0),
            ActQuant::Fp8 { input_scale } => {
                let inv = 1.0f32 / input_scale;
                (1, inv, 1.0f32 / inv)
            }
            ActQuant::Nvfp4 { input_scale } => {
                let inv = 1.0f32 / input_scale;
                (2, inv, 1.0f32 / inv)
            }
        }
    }

    /// The fp32 factor the quantized activations stand for: a projection's output is `factor * weight_scale * (q @ W^T)`.
    pub fn factor(self) -> f32 {
        match self {
            ActQuant::Plain => 1.0,
            ActQuant::Fp8 { input_scale } | ActQuant::Nvfp4 { input_scale } => input_scale,
        }
    }

    /// Refuse a scale the quantizer cannot use (zero, negative, not finite).
    pub fn validate(self) -> Result<(), String> {
        match self {
            ActQuant::Plain => Ok(()),
            ActQuant::Fp8 { input_scale } | ActQuant::Nvfp4 { input_scale } => {
                if input_scale.is_finite() && input_scale > 0.0 && (1.0f32 / input_scale).is_finite() {
                    Ok(())
                } else {
                    Err(format!("activation input_scale {input_scale} is not finite and positive"))
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------- launchers

/// `out[r, :] = table[ids[r], :]` widened to fp32. `table` bf16 `[vocab, hidden]`, `ids` u32 `[rows]`, `out` fp32
/// `[rows, hidden]`. The caller checks the ids (an id outside the table writes a zero row).
pub fn embed(
    table: &DevBuf,
    ids: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    hidden: usize,
    vocab: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    need(table, vocab * hidden * 2)?;
    need(ids, rows * 4)?;
    need(out, rows * hidden * 4)?;
    unsafe {
        CudaError::check(ffi::gb_decision_embed(
            table.ptr(),
            ids.ptr(),
            out.ptr(),
            int(rows)?,
            int(hidden)?,
            int(vocab)?,
            st.raw(),
        ))
    }
}

/// `out[r, c] = (x[r, c] * inv_r) * w[c]`, `inv_r = 1 / sqrt(mean_c x[r, c]^2 + eps)`. `x`, `out` fp32 `[rows, dim]`
/// (distinct buffers), `w` fp32 `[dim]`.
pub fn rmsnorm(
    x: &DevBuf,
    w: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    need(x, rows * dim * 4)?;
    need(w, dim * 4)?;
    need(out, rows * dim * 4)?;
    unsafe { CudaError::check(ffi::gb_decision_rmsnorm(x.ptr(), w.ptr(), out.ptr(), int(rows)?, int(dim)?, eps, st.raw())) }
}

/// Quantize `x` fp32 `[rows, cols]` to the GEMM's fp16 operand `y` `[rows, cols]`. `cols` is a multiple of [`QBLOCK`].
pub fn act_quant(x: &DevBuf, y: &mut DevBuf, rows: usize, cols: usize, how: ActQuant, st: &Stream) -> Result<(), CudaError> {
    if cols == 0 || cols % QBLOCK != 0 || how.validate().is_err() {
        return Err(CudaError(1));
    }
    need(x, rows * cols * 4)?;
    need(y, rows * cols * 2)?;
    let (mode, inv, rscale) = how.args();
    unsafe { CudaError::check(ffi::gb_decision_act_quant(x.ptr(), y.ptr(), int(rows)?, int(cols)?, mode, inv, rscale, st.raw())) }
}

/// `y[i] *= s` over `n` fp32 values.
pub fn scale(y: &mut DevBuf, n: usize, s: f32, st: &Stream) -> Result<(), CudaError> {
    need(y, n * 4)?;
    unsafe { CudaError::check(ffi::gb_decision_scale(y.ptr(), n, s, st.raw())) }
}

/// `h[i] += y[i] * s` over `n` fp32 values.
pub fn axpy(h: &mut DevBuf, y: &DevBuf, n: usize, s: f32, st: &Stream) -> Result<(), CudaError> {
    need(h, n * 4)?;
    need(y, n * 4)?;
    unsafe { CudaError::check(ffi::gb_decision_axpy(h.ptr(), y.ptr(), n, s, st.raw())) }
}

/// `g[i] = silu(g[i]) * u[i]` over `n` fp32 values.
pub fn swiglu(g: &mut DevBuf, u: &DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
    need(g, n * 4)?;
    need(u, n * 4)?;
    unsafe { CudaError::check(ffi::gb_decision_swiglu(g.ptr(), u.ptr(), n, st.raw())) }
}

/// `dst[i, :] = src[idx[i], :]`: `src` fp32 `[rows, width]`, `idx` u32 `[n]` (each below `rows`: the caller checks), `dst`
/// fp32 `[n, width]`.
pub fn gather(
    src: &DevBuf,
    idx: &DevBuf,
    dst: &mut DevBuf,
    rows: usize,
    n: usize,
    width: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    need(src, rows * width * 4)?;
    need(idx, n * 4)?;
    need(dst, n * width * 4)?;
    unsafe { CudaError::check(ffi::gb_decision_gather(src.ptr(), idx.ptr(), dst.ptr(), int(n)?, int(width)?, st.raw())) }
}

// ------------------------------------------------------------------------------------------------------------ host twins

/// The nearest E4M3 value, ties to even, saturating at 448 (`float8_e4m3fn` has no infinity). A NaN stays a NaN.
pub fn e4m3_rne(x: f32) -> f32 {
    let ax = x.abs();
    if ax.is_nan() {
        return x;
    }
    let q = if ax >= 448.0 {
        448.0
    } else if ax < 0.015625 {
        (ax * 512.0).round_ties_even() * 0.001953125 // below 2^-6 the grid is the multiples of 2^-9
    } else {
        let e = (ax.to_bits() >> 23) & 0xff; // biased exponent of a normal fp32
        let step = f32::from_bits((e - 3) << 23); // three mantissa bits: 2^(exponent - 3)
        (ax / step).round_ties_even() * step
    };
    if x < 0.0 {
        -q
    } else {
        q
    }
}

/// The nearest E2M1 value `{0, .5, 1, 1.5, 2, 3, 4, 6}`, ties to the even code, saturating at 6. A NaN stays a NaN.
pub fn e2m1_rne(x: f32) -> f32 {
    let ax = x.abs();
    if ax.is_nan() {
        return x;
    }
    let q = if ax <= 0.25 {
        0.0
    } else if ax < 0.75 {
        0.5
    } else if ax <= 1.25 {
        1.0
    } else if ax < 1.75 {
        1.5
    } else if ax <= 2.5 {
        2.0
    } else if ax < 3.5 {
        3.0
    } else if ax <= 5.0 {
        4.0
    } else {
        6.0
    };
    if x < 0.0 {
        -q
    } else {
        q
    }
}

/// [`embed`]'s twin: `table` bf16 bits `[vocab, hidden]`.
pub fn embed_host(table: &[u16], ids: &[u32], hidden: usize) -> Vec<f32> {
    let vocab = table.len() / hidden.max(1);
    let mut out = vec![0.0f32; ids.len() * hidden];
    for (r, &id) in ids.iter().enumerate() {
        if (id as usize) < vocab {
            for c in 0..hidden {
                out[r * hidden + c] = crate::num::bf16_to_f32(table[id as usize * hidden + c]);
            }
        }
    }
    out
}

/// The sum the kernel's 128 threads form: strided partial sums, the xor butterfly inside each warp, the warps in order.
fn block_sum_128(partial: &[f32; NORM_THREADS]) -> f32 {
    let mut total = 0.0f32;
    for warp in 0..NORM_THREADS / 32 {
        let mut v = [0.0f32; 32];
        v.copy_from_slice(&partial[warp * 32..warp * 32 + 32]);
        for m in [16usize, 8, 4, 2, 1] {
            let prev = v;
            for (lane, slot) in v.iter_mut().enumerate() {
                *slot = prev[lane] + prev[lane ^ m];
            }
        }
        total = if warp == 0 { v[0] } else { total + v[0] };
    }
    total
}

/// [`rmsnorm`]'s twin, bit for bit.
pub fn rmsnorm_host(x: &[f32], w: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (xr, outr) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mut partial = [0.0f32; NORM_THREADS];
        for (c, &v) in xr.iter().enumerate() {
            partial[c % NORM_THREADS] += v * v;
        }
        let inv = 1.0f32 / (block_sum_128(&partial) / dim as f32 + eps).sqrt();
        for c in 0..dim {
            outr[c] = (xr[c] * inv) * w[c];
        }
    }
    out
}

/// [`act_quant`]'s twin, as fp32 values (each exactly representable in fp16; a NaN input gives NaN).
pub fn act_quant_values(x: &[f32], how: ActQuant) -> Vec<f32> {
    let (mode, inv, rscale) = how.args();
    let mut out = vec![0.0f32; x.len()];
    for (xb, yb) in x.chunks(QBLOCK).zip(out.chunks_mut(QBLOCK)) {
        match mode {
            // The kernel stores every mode as fp16; Plain is the unquantized value rounded to fp16
            // (`__float2half_rn`), so the twin rounds the same way to stay exactly representable.
            0 => {
                for (y, &v) in yb.iter_mut().zip(xb) {
                    let v = if v > 65504.0 {
                        65504.0
                    } else if v < -65504.0 {
                        -65504.0
                    } else {
                        v
                    };
                    *y = gb_exl3::f16::f16_to_f64(gb_exl3::f16::f64_to_f16(v as f64)) as f32;
                }
            }
            1 => {
                for (y, &v) in yb.iter_mut().zip(xb) {
                    let mut v = v * inv;
                    if v > 448.0 {
                        v = 448.0;
                    } else if v < -448.0 {
                        v = -448.0;
                    }
                    *y = e4m3_rne(v);
                }
            }
            _ => {
                let mut peak = 0.0f32;
                let mut bad = false;
                for &v in xb {
                    let a = v.abs();
                    if a.is_nan() {
                        bad = true;
                    }
                    if a > peak {
                        peak = a;
                    }
                }
                let sf = e4m3_rne(inv * (peak * (1.0f32 / 6.0f32)));
                let out_scale = if sf != 0.0 { 1.0f32 / (sf * rscale) } else { 0.0 };
                for (y, &v) in yb.iter_mut().zip(xb) {
                    *y = if bad { f32::NAN } else { e2m1_rne(v * out_scale) * sf };
                }
            }
        }
    }
    out
}

/// [`act_quant`]'s twin as the fp16 bits the kernel stores (`__float2half_rn`: nearest even; exact for every quantized
/// value, and for a plain value whatever fp16 rounds it to).
pub fn act_quant_host(x: &[f32], how: ActQuant) -> Vec<u16> {
    act_quant_values(x, how).into_iter().map(|v| gb_exl3::f16::f64_to_f16(v as f64)).collect()
}

/// [`scale`]'s twin.
pub fn scale_host(y: &mut [f32], s: f32) {
    for v in y {
        *v *= s;
    }
}

/// [`axpy`]'s twin: the product rounds, then the sum.
pub fn axpy_host(h: &mut [f32], y: &[f32], s: f32) {
    for (h, &y) in h.iter_mut().zip(y) {
        let t = y * s;
        *h += t;
    }
}

/// [`swiglu`]'s twin (the host's `exp`).
pub fn swiglu_host(g: &mut [f32], u: &[f32]) {
    for (g, &u) in g.iter_mut().zip(u) {
        let x = *g;
        let s = x / (1.0f32 + (-x).exp());
        *g = s * u;
    }
}

/// [`gather`]'s twin.
pub fn gather_host(src: &[f32], idx: &[u32], width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(idx.len() * width);
    for &i in idx {
        out.extend_from_slice(&src[i as usize * width..(i as usize + 1) * width]);
    }
    out
}

/// The GEMM's value on the host: `y[m, n] = x[m, k] @ w[n, k]^T` for fp16 activations (given as the fp32 values the
/// quantizer wrote) and bf16 weights, accumulated in f64 and rounded once to fp32. The device GEMM
/// ([`crate::bf16_linear::forward`]) accumulates in fp32 on the tensor cores in an order this does not reproduce, so the
/// two agree to fp32 accumulation error, not bit for bit.
pub fn linear_host(x: &[f32], w: &[u16], k: usize, n: usize) -> Vec<f32> {
    let m = x.len() / k.max(1);
    let mut y = vec![0.0f32; m * n];
    for (xr, yr) in x.chunks_exact(k).zip(y.chunks_exact_mut(n)) {
        for (wr, y) in w.chunks_exact(k).zip(yr.iter_mut()) {
            let mut acc = 0.0f64;
            for (&a, &b) in xr.iter().zip(wr) {
                acc += a as f64 * crate::num::bf16_to_f32(b) as f64;
            }
            *y = acc as f32;
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8_linear::{e4m3_from_f32, e4m3_to_f32};

    /// Every finite E4M3 value, ascending, without the two zeros' duplicate.
    fn e4m3_grid() -> Vec<f32> {
        let mut v: Vec<f32> = (0u8..0x7f).map(e4m3_to_f32).collect();
        v.dedup();
        v
    }

    #[test]
    fn e4m3_rounding_is_nearest_even_on_the_real_grid() {
        let grid = e4m3_grid();
        assert_eq!((grid[0], grid[1], *grid.last().unwrap()), (0.0, 0.001953125, 448.0));
        // every grid value is its own image, with either sign
        for &g in &grid {
            assert_eq!(e4m3_rne(g), g);
            assert_eq!(e4m3_rne(-g), -g);
        }
        // between neighbours: below the midpoint rounds down, above rounds up, the midpoint goes to the even code
        for (i, pair) in grid.windows(2).enumerate() {
            let (lo, hi) = (pair[0], pair[1]);
            let mid = (lo + hi) / 2.0; // exact: neighbours are a power-of-two step apart
            let below = f32::from_bits(mid.to_bits() - 1);
            let above = f32::from_bits(mid.to_bits() + 1);
            assert_eq!(e4m3_rne(below), lo, "below the midpoint of {lo} and {hi}");
            assert_eq!(e4m3_rne(above), hi, "above the midpoint of {lo} and {hi}");
            // code i is even exactly when the lower neighbour's code is even
            let even = if i % 2 == 0 { lo } else { hi };
            assert_eq!(e4m3_rne(mid), even, "the midpoint of {lo} and {hi}");
            assert_eq!(e4m3_rne(-mid), -even);
        }
        // saturation, never an infinity or the NaN code
        for x in [448.0f32, 449.0, 480.0, 1e9, f32::INFINITY] {
            assert_eq!((e4m3_rne(x), e4m3_rne(-x)), (448.0, -448.0));
        }
        assert!(e4m3_rne(f32::NAN).is_nan());
    }

    #[test]
    fn e4m3_rounding_agrees_with_the_fp8_loaders_encoder() {
        // an independent implementation (bit arithmetic on the code) on a deterministic sweep; exact subnormal ties are
        // left out, where that encoder rounds away from zero and the format's rule (and the device) is ties to even
        let mut state = 0x9e3779b97f4a7c15u64;
        for _ in 0..200_000 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (state >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
            let x = (u * 2.0 - 1.0) * [600.0f32, 8.0, 0.25, 0.01][(state & 3) as usize];
            let tie = x.abs() < 0.015625 && (x.abs() * 1024.0).fract() == 0.0 && (x.abs() * 512.0).fract() != 0.0;
            if !tie {
                assert_eq!(e4m3_rne(x), e4m3_to_f32(e4m3_from_f32(x)), "{x}");
            }
        }
    }

    #[test]
    fn e2m1_rounding_is_nearest_with_ties_to_the_even_code() {
        let grid = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (code, pair) in grid.windows(2).enumerate() {
            let (lo, hi) = (pair[0], pair[1]);
            let mid = (lo + hi) / 2.0;
            assert_eq!((e2m1_rne(lo), e2m1_rne(hi)), (lo, hi));
            assert_eq!(e2m1_rne(f32::from_bits(mid.to_bits() - 1)), lo);
            assert_eq!(e2m1_rne(f32::from_bits(mid.to_bits() + 1)), hi);
            assert_eq!(e2m1_rne(mid), if code % 2 == 0 { lo } else { hi }, "the midpoint of {lo} and {hi}");
            assert_eq!(e2m1_rne(-mid), -(if code % 2 == 0 { lo } else { hi }));
        }
        assert_eq!((e2m1_rne(6.5), e2m1_rne(-1e6), e2m1_rne(f32::INFINITY)), (6.0, -6.0, 6.0));
        assert!(e2m1_rne(f32::NAN).is_nan());
    }

    #[test]
    fn fp8_activations_are_the_static_scaled_e4m3_values() {
        // input_scale 0.5: x / 0.5 rounded on the E4M3 grid, clamped at 448
        let how = ActQuant::Fp8 { input_scale: 0.5 };
        let x = [0.0f32, 0.25, -0.26, 1.03, 100.0, 224.0, 1e6, -1e6, 0.0004, 0.0015, -7.7, 0.5, 0.51, 12.0, 13.0, -0.0];
        let q = act_quant_values(&x, how);
        // 200 is the midpoint of 192 and 208: the even code is 192
        assert_eq!(q[..8], [0.0, 0.5, -0.5, 2.0, 192.0, 448.0, 448.0, -448.0]);
        // below 2^-6 the grid is the multiples of 2^-9: 0.0008 is nearer 0 than 2^-9, 0.003 is nearest 2 * 2^-9
        assert_eq!(q[8..10], [0.0, 0.00390625]);
        for (&v, &x) in q.iter().zip(&x) {
            assert_eq!(v, e4m3_rne((x * 2.0).clamp(-448.0, 448.0)));
            assert_eq!(gb_exl3::f16::f16_to_f64(gb_exl3::f16::f64_to_f16(v as f64)) as f32, v, "{v} must be exact in fp16");
        }
        assert_eq!(how.factor(), 0.5);
    }

    #[test]
    fn nvfp4_activations_follow_the_block_scale_arithmetic() {
        // one block whose peak is 6 * 0.5 with input_scale 1: sf = e4m3(0.5) = 0.5, values are e2m1(x / 0.5) * 0.5
        let how = ActQuant::Nvfp4 { input_scale: 1.0 };
        let mut x = [0.0f32; 16];
        x[..8].copy_from_slice(&[3.0, -3.0, 0.25, 0.5, 0.75, 1.0, 1.24, 2.6]);
        let q = act_quant_values(&x, how);
        assert_eq!(q[..8], [3.0, -3.0, 0.25, 0.5, 0.75, 1.0, 1.0, 3.0]);
        assert!(q[8..].iter().all(|&v| v == 0.0));
        // the static scale divides the block scale and multiplies back through `factor`
        let how = ActQuant::Nvfp4 { input_scale: 0.25 };
        let (_, inv, rscale) = how.args();
        assert_eq!((inv, rscale, how.factor()), (4.0, 0.25, 0.25));
        let q4 = act_quant_values(&x, how);
        // sf = e4m3(4 * 3 / 6) = 2, out_scale = 1 / (2 * 0.25) = 2: q = e2m1(2 x) * 2, and 0.25 * q is x's quantization
        assert_eq!(q4[..8], [12.0, -12.0, 1.0, 2.0, 3.0, 4.0, 4.0, 12.0]);
        // an all-zero block and a block scale that rounds to zero both give zeros, not a division by zero
        assert!(act_quant_values(&[0.0f32; 16], how).iter().all(|&v| v == 0.0));
        assert!(act_quant_values(&[1e-9f32; 16], ActQuant::Nvfp4 { input_scale: 1.0 }).iter().all(|&v| v == 0.0));
        // every value is exact in fp16, whatever the block: E2M1 x E4M3 has six significant bits
        let mut state = 7u64;
        let mut block = [0.0f32; 16];
        for round in 0..2000 {
            for v in block.iter_mut() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *v = ((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * [0.01f32, 1.0, 50.0, 3000.0][round % 4];
            }
            for scale in [0.003f32, 1.0, 37.5] {
                for v in act_quant_values(&block, ActQuant::Nvfp4 { input_scale: scale }) {
                    assert_eq!(
                        gb_exl3::f16::f16_to_f64(gb_exl3::f16::f64_to_f16(v as f64)) as f32,
                        v,
                        "{v} must be exact in fp16"
                    );
                }
            }
        }
    }

    #[test]
    fn a_nan_activation_stays_a_nan_in_every_mode() {
        let mut x = [1.0f32; 16];
        x[5] = f32::NAN;
        assert!(act_quant_values(&x, ActQuant::Plain)[5].is_nan());
        assert!(act_quant_values(&x, ActQuant::Fp8 { input_scale: 1.0 })[5].is_nan());
        // the block scale of an NVFP4 block is undefined with a NaN in it: the whole block is NaN
        assert!(act_quant_values(&x, ActQuant::Nvfp4 { input_scale: 1.0 }).iter().all(|v| v.is_nan()));
        assert_eq!(act_quant_host(&x, ActQuant::Plain)[5] & 0x7c00, 0x7c00);
        assert_eq!(act_quant_values(&[1e9, -1e9], ActQuant::Plain), vec![65504.0, -65504.0]);
        assert!(ActQuant::Fp8 { input_scale: 0.0 }.validate().is_err());
        assert!(ActQuant::Nvfp4 { input_scale: f32::NAN }.validate().is_err());
    }

    #[test]
    fn rmsnorm_is_the_reference_formula_in_the_kernels_summation_order() {
        // a row of 300 columns: threads 0..44 own three columns, the rest two
        let dim = 300;
        let x: Vec<f32> = (0..2 * dim).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.173).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect();
        let out = rmsnorm_host(&x, &w, dim, 1e-5);
        for r in 0..2 {
            let row = &x[r * dim..(r + 1) * dim];
            let mean: f64 = row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / dim as f64;
            let inv = 1.0 / (mean + 1e-5).sqrt();
            for c in 0..dim {
                let want = row[c] as f64 * inv * w[c] as f64;
                assert!((out[r * dim + c] as f64 - want).abs() <= want.abs() * 1e-6 + 1e-9, "row {r} col {c}");
            }
        }
        // row invariance: a row's bits do not depend on the rows beside it
        assert_eq!(rmsnorm_host(&x[dim..], &w, dim, 1e-5), out[dim..]);
        // the butterfly's order is fixed: 128 ones sum exactly, in either warp arrangement
        assert_eq!(block_sum_128(&[1.0; NORM_THREADS]), 128.0);
    }

    #[test]
    fn the_small_twins_do_what_their_kernels_say() {
        let table: Vec<u16> = (0..12).map(|i| crate::num::f32_to_bf16(i as f32 * 0.5)).collect();
        assert_eq!(embed_host(&table, &[2, 0, 9], 4), vec![4.0, 4.5, 5.0, 5.5, 0.0, 0.5, 1.0, 1.5, 0.0, 0.0, 0.0, 0.0]);
        let mut h = vec![1.0f32, 2.0, 3.0];
        axpy_host(&mut h, &[10.0, 20.0, 30.0], 0.5);
        assert_eq!(h, vec![6.0, 12.0, 18.0]);
        scale_host(&mut h, 2.0);
        assert_eq!(h, vec![12.0, 24.0, 36.0]);
        let mut g = vec![0.0f32, 1.0, -1.0, 30.0, -800.0];
        swiglu_host(&mut g, &[5.0, 2.0, 2.0, 1.0, 1.0]);
        assert_eq!(g[0], 0.0);
        assert!((g[1] - 2.0 * 0.7310586).abs() < 1e-6 && (g[2] + 2.0 * 0.26894143).abs() < 1e-6);
        assert!((g[3] - 30.0).abs() < 1e-5 && g[4] == 0.0);
        assert_eq!(gather_host(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 0], 2), vec![5.0, 6.0, 1.0, 2.0]);
        // y = x @ W^T
        let w: Vec<u16> = [1.0f32, 2.0, 0.5, -1.0].iter().map(|&v| crate::num::f32_to_bf16(v)).collect();
        assert_eq!(linear_host(&[3.0, 4.0], &w, 2, 2), vec![11.0, -2.5]);
    }

    #[test]
    fn a_stub_build_refuses_every_launch_by_error() {
        if crate::device_available() {
            return;
        }
        // no device: allocations fail, so nothing can reach a launcher; the checked wrappers never panic on shapes
        assert!(DevBuf::zeroed(64).is_err());
    }
}
