//! Feed-forward kernels of NemoChonk that are not a linear (`csrc/nmc_ffn.cu`): the mixture-of-experts router
//! ([`router_logits`], [`route`]), the tanh-clamped squared ReLU with the model's roundings ([`act`]), and the weighted sum
//! of a token's experts with the latent RMS norm ([`combine_norm`]). The linears between them are the engine's linear
//! kernels.
//!
//! ```text
//! latent MoE   logits = gate . h                              router_logits   (h: the shortcut read, bf16)
//!              pick, weight = top 10 of sigmoid(logits) + bias                route
//!              z8 = fp8(bf16(down . h))                       act(Z)          on the down projection's fp32 output
//!              a  = fp8(relu2c(w1[e] . z8))                   act(EXPERT)     per (token, rank), fp32 in
//!              y  = w2[e] . a                                                 fp32
//!              out = up . norm(sum_k weight[k] * y[k])        combine_norm    then the up projection
//! shared, dense   out = w2 . fp8(bf16(relu2c(bf16(w1 . x8))))   act(MLP)
//! relu2c(a) = max(c * tanh(a / c), 0)^2, c = 16
//! ```
//!
//! Everything is row-local and every reduction has one order fixed by the shape: a row's bits do not depend on the rows
//! that share a launch. [`reference`] is the same arithmetic on the host. Where no `exp` or `tanh` is involved (the
//! logits, the selection given the keys, the FP8 rounding, the combine and its norm) every operation is a correctly
//! rounded IEEE one and the device is tested against it bit for bit; the sigmoid and the tanh may differ from the host's
//! in the last place, so those are compared numerically.
//!
//! Two sets of widths are compiled, those of [`Geom::NANO`] (3072, latent 768) and [`Geom::FLASH`] (5632, latent 1536): the `_for`
//! functions take the geometry, the plain ones are Nano's. The router's bias is added to the sigmoid (Nano) or to the logit
//! (Flash): [`BiasSpace`]. Flash's shared expert and dense feed-forward round nothing to FP8 ([`ActMode::mlp_bf16`]); its routed
//! experts do ([`ActMode::Z`], [`ActMode::expert`]).
//!
//! Layouts: `h` bf16 `[rows][3072]`; gate bf16 `[512][3072]`; logits f32 `[rows][512]`; bias f32 `[512]`; picks i32 and
//! weights f32 `[rows][10]`; expert outputs f32 `[rows][10][768]`; norm weight f32 `[768]`; latent output bf16
//! `[rows][768]`.

use crate::nck_geom::{self, Geom};
use crate::rt::{CudaError, DevBuf, Stream};

/// The model widths and the latent widths a kernel is compiled for.
pub const DIMS: [usize; 2] = [3072, 5632];
pub const LATENTS: [usize; 2] = [768, 1536];
/// Model width (the router's input).
pub const DIM: usize = 3072;
pub const EXPERTS: usize = 512;
/// Experts a token selects.
pub const TOP_K: usize = 10;
/// The experts' latent width.
pub const LATENT: usize = 768;
/// Values one FP8 activation scale covers.
pub const ACT_BLOCK: usize = 32;

/// The steps of [`act`], applied in the order of the fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActMode {
    /// Round the input to bf16 first (an fp32 linear output the model holds in bf16).
    pub pre_round: bool,
    /// `max(c * tanh(a / c), 0)^2` with this `c`.
    pub clamp: Option<f32>,
    /// Round the activation to bf16.
    pub post_round: bool,
    /// The FP8 activation rounding in blocks of 32.
    pub fp8: bool,
}

impl ActMode {
    /// The latent input of the experts: `fp8(bf16(z))`.
    pub const Z: ActMode = ActMode { pre_round: true, clamp: None, post_round: false, fp8: true };
    /// Inside an expert: `fp8(relu2c(a))`, fp32 throughout.
    pub fn expert(clamp: f32) -> ActMode {
        ActMode { pre_round: false, clamp: Some(clamp), post_round: false, fp8: true }
    }
    /// Inside the shared expert and the dense feed-forward: `fp8(bf16(relu2c(bf16(a))))`.
    pub fn mlp(clamp: f32) -> ActMode {
        ActMode { pre_round: true, clamp: Some(clamp), post_round: true, fp8: true }
    }
    /// [`ActMode::mlp`] of a model whose linears take bf16 inputs: `bf16(relu2c(bf16(a)))`.
    pub fn mlp_bf16(clamp: f32) -> ActMode {
        ActMode { fp8: false, ..ActMode::mlp(clamp) }
    }
}

/// Where a router's bias is added before the ten largest keys are picked. The weights never see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiasSpace {
    /// `sigmoid(logit) + bias` (Nano).
    Score,
    /// `logit + bias` (Flash).
    Logit,
}

/// The element type of [`act`]'s input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActIn {
    F32,
    Bf16,
}

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_nmc_router_logits(dim: i32, h: *const c_void, gate: *const c_void, logits: *mut f32, rows: i32, stream: *mut c_void) -> i32;
        pub fn gb_nmc_bf16_rows(dim: i32, x: *const c_void, w: *const c_void, y: *mut f32, rows: i32, n: i32, stream: *mut c_void) -> i32;
        pub fn gb_nmc_route(
            logit_bias: i32,
            logits: *const f32,
            bias: *const f32,
            scale: f32,
            pick: *mut i32,
            wts: *mut f32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_nmc_act(
            input: *const c_void,
            in_f32: i32,
            out: *mut c_void,
            rows: i32,
            width: i32,
            pre_round: i32,
            act: i32,
            post_round: i32,
            fp8: i32,
            clamp: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_nmc_combine_norm(
            latent: i32,
            y: *const f32,
            wts: *const f32,
            wn: *const f32,
            eps: f32,
            out: *mut c_void,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

fn need(buf: &DevBuf, bytes: usize, what: &str) {
    assert!(buf.bytes() >= bytes, "nmc_ffn: {what} holds {} bytes, needs {bytes}", buf.bytes());
}

/// `logits[rows][512] = gate . h` in fp32.
pub fn router_logits(stream: &Stream, h: &DevBuf, gate: &DevBuf, logits: &mut DevBuf, rows: usize) -> Result<(), CudaError> {
    router_logits_for(Geom::NANO, stream, h, gate, logits, rows)
}

/// [`router_logits`] at the geometry's model width.
pub fn router_logits_for(
    g: Geom,
    stream: &Stream,
    h: &DevBuf,
    gate: &DevBuf,
    logits: &mut DevBuf,
    rows: usize,
) -> Result<(), CudaError> {
    nck_geom::check("nmc_ffn::router_logits", "model width", g.dim, &DIMS)?;
    need(h, rows * g.dim * 2, "h");
    need(gate, EXPERTS * g.dim * 2, "gate");
    need(logits, rows * EXPERTS * 4, "logits");
    CudaError::check(unsafe {
        ffi::gb_nmc_router_logits(g.dim as i32, h.ptr(), gate.ptr(), logits.ptr() as *mut f32, rows as i32, stream.raw())
    })
}

/// `y[rows][n] = x . w^T` in fp32 for bf16 `x` `[rows][dim]` and `w` `[n][dim]`, any `n`: the router's sums (eight rows a block)
/// with the bits of [`crate::mla_gated::bf16_linear_f32`], which takes one row a block.
#[allow(clippy::too_many_arguments)]
pub fn bf16_rows(
    stream: &Stream,
    x: &DevBuf,
    w: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    dim: usize,
    n: usize,
) -> Result<(), CudaError> {
    nck_geom::check("nmc_ffn::bf16_rows", "model width", dim, &DIMS)?;
    need(x, rows * dim * 2, "x");
    need(w, n * dim * 2, "w");
    need(y, rows * n * 4, "y");
    CudaError::check(unsafe {
        ffi::gb_nmc_bf16_rows(dim as i32, x.ptr(), w.ptr(), y.ptr() as *mut f32, rows as i32, n as i32, stream.raw())
    })
}

/// The ten experts of every row, largest key first, and their weights.
pub fn route(
    stream: &Stream,
    logits: &DevBuf,
    bias: &DevBuf,
    scale: f32,
    pick: &mut DevBuf,
    weights: &mut DevBuf,
    rows: usize,
) -> Result<(), CudaError> {
    route_in(BiasSpace::Score, stream, logits, bias, scale, pick, weights, rows)
}

/// [`route`] with the bias in the space the model adds it in.
#[allow(clippy::too_many_arguments)]
pub fn route_in(
    space: BiasSpace,
    stream: &Stream,
    logits: &DevBuf,
    bias: &DevBuf,
    scale: f32,
    pick: &mut DevBuf,
    weights: &mut DevBuf,
    rows: usize,
) -> Result<(), CudaError> {
    need(logits, rows * EXPERTS * 4, "logits");
    need(bias, EXPERTS * 4, "bias");
    need(pick, rows * TOP_K * 4, "pick");
    need(weights, rows * TOP_K * 4, "weights");
    CudaError::check(unsafe {
        ffi::gb_nmc_route(
            (space == BiasSpace::Logit) as i32,
            logits.ptr() as *const f32,
            bias.ptr() as *const f32,
            scale,
            pick.ptr() as *mut i32,
            weights.ptr() as *mut i32 as *mut f32,
            rows as i32,
            stream.raw(),
        )
    })
}

/// The activation steps of `mode` on `input` (`[rows][width]`, `width` a multiple of 32), written to `out` as bf16.
pub fn act(
    stream: &Stream,
    input: &DevBuf,
    kind: ActIn,
    out: &mut DevBuf,
    rows: usize,
    width: usize,
    mode: ActMode,
) -> Result<(), CudaError> {
    assert!(width > 0 && width % ACT_BLOCK == 0, "nmc_ffn::act: width {width} is not a multiple of {ACT_BLOCK}");
    assert!(mode.clamp.is_none_or(|c| c > 0.0), "nmc_ffn::act: the clamp must be positive");
    need(input, rows * width * if kind == ActIn::F32 { 4 } else { 2 }, "input");
    need(out, rows * width * 2, "output");
    CudaError::check(unsafe {
        ffi::gb_nmc_act(
            input.ptr(),
            (kind == ActIn::F32) as i32,
            out.ptr(),
            rows as i32,
            width as i32,
            mode.pre_round as i32,
            mode.clamp.is_some() as i32,
            mode.post_round as i32,
            mode.fp8 as i32,
            mode.clamp.unwrap_or(1.0),
            stream.raw(),
        )
    })
}

/// [`act`] on a bf16 buffer in place.
pub fn act_in_place(stream: &Stream, x: &mut DevBuf, rows: usize, width: usize, mode: ActMode) -> Result<(), CudaError> {
    assert!(width > 0 && width % ACT_BLOCK == 0, "nmc_ffn::act: width {width} is not a multiple of {ACT_BLOCK}");
    assert!(mode.clamp.is_none_or(|c| c > 0.0), "nmc_ffn::act: the clamp must be positive");
    need(x, rows * width * 2, "x");
    CudaError::check(unsafe {
        ffi::gb_nmc_act(
            x.ptr(),
            0,
            x.ptr(),
            rows as i32,
            width as i32,
            mode.pre_round as i32,
            mode.clamp.is_some() as i32,
            mode.post_round as i32,
            mode.fp8 as i32,
            mode.clamp.unwrap_or(1.0),
            stream.raw(),
        )
    })
}

/// A token's ten expert outputs (`y` f32 `[rows][10][768]`) weighted and summed in rank order, then the latent RMS norm
/// with weight `norm` (f32 `[768]`): bf16 `[rows][768]`.
pub fn combine_norm(
    stream: &Stream,
    y: &DevBuf,
    weights: &DevBuf,
    norm: &DevBuf,
    eps: f32,
    out: &mut DevBuf,
    rows: usize,
) -> Result<(), CudaError> {
    combine_norm_for(Geom::NANO, stream, y, weights, norm, eps, out, rows)
}

/// [`combine_norm`] at the geometry's latent width.
#[allow(clippy::too_many_arguments)]
pub fn combine_norm_for(
    g: Geom,
    stream: &Stream,
    y: &DevBuf,
    weights: &DevBuf,
    norm: &DevBuf,
    eps: f32,
    out: &mut DevBuf,
    rows: usize,
) -> Result<(), CudaError> {
    nck_geom::check("nmc_ffn::combine_norm", "latent width", g.latent, &LATENTS)?;
    need(y, rows * TOP_K * g.latent * 4, "y");
    need(weights, rows * TOP_K * 4, "weights");
    need(norm, g.latent * 4, "norm weight");
    need(out, rows * g.latent * 2, "output");
    CudaError::check(unsafe {
        ffi::gb_nmc_combine_norm(
            g.latent as i32,
            y.ptr() as *const f32,
            weights.ptr() as *const f32,
            norm.ptr() as *const f32,
            eps,
            out.ptr(),
            rows as i32,
            stream.raw(),
        )
    })
}

/// The kernels' arithmetic on the host, operation for operation.
pub mod reference {
    use super::{ActMode, BiasSpace, ACT_BLOCK, EXPERTS, TOP_K};
    use crate::num::{bf16_to_f32, f32_to_bf16, round_bf16};

    /// The 32 lane sums of a warp reduced by the butterfly `p[l] = p[l] + p[l ^ b]`, b = 16, 8, 4, 2, 1.
    pub fn butterfly(mut p: [f32; 32]) -> f32 {
        let mut b = 16;
        while b > 0 {
            for l in 0..32 {
                if l & b == 0 {
                    let t = p[l] + p[l ^ b];
                    p[l] = t;
                    p[l ^ b] = t;
                }
            }
            b >>= 1;
        }
        p[0]
    }

    /// One logit: lane `l` chains `fma(g, x, acc)` over values `256 c + 8 l ..+ 8`, c ascending; then the butterfly.
    pub fn logit(h: &[u16], gate: &[u16]) -> f32 {
        assert_eq!(h.len(), gate.len());
        assert_eq!(h.len() % 256, 0);
        let mut p = [0f32; 32];
        for c in 0..h.len() / 256 {
            for (l, acc) in p.iter_mut().enumerate() {
                for i in c * 256 + l * 8..c * 256 + l * 8 + 8 {
                    *acc = bf16_to_f32(gate[i]).mul_add(bf16_to_f32(h[i]), *acc);
                }
            }
        }
        butterfly(p)
    }

    /// `[rows][512]` logits; the model width is the gate's.
    pub fn router_logits(h: &[u16], gate: &[u16]) -> Vec<f32> {
        let dim = gate.len() / EXPERTS;
        h.chunks(dim).flat_map(|row| gate.chunks(dim).map(move |g| logit(row, g))).collect()
    }

    pub fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// The selection given the keys' sigmoids `sig` (`[512]`, of one row): the ten largest `sig + bias` in decreasing
    /// order of the IEEE total order (a NaN key is +infinity), the lower expert first among equal keys; and the weights
    /// `(sig / sum) * scale`, the sum taken in rank order from 0.
    pub fn select(sig: &[f32], bias: &[f32], scale: f32) -> ([i32; TOP_K], [f32; TOP_K]) {
        select_on(sig, sig, bias, scale)
    }

    /// [`select`] by the keys `base + bias` (`base` the logits when the bias is in logit space), weights still from `sig`.
    pub fn select_on(base: &[f32], sig: &[f32], bias: &[f32], scale: f32) -> ([i32; TOP_K], [f32; TOP_K]) {
        assert_eq!((base.len(), sig.len(), bias.len()), (EXPERTS, EXPERTS, EXPERTS));
        let mut key: Vec<(f32, usize)> = (0..EXPERTS)
            .map(|e| {
                let k = base[e] + bias[e];
                (if k.is_nan() { f32::INFINITY } else { k }, e)
            })
            .collect();
        key.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut pick = [0i32; TOP_K];
        let mut w = [0f32; TOP_K];
        let mut sum = 0f32;
        for k in 0..TOP_K {
            pick[k] = key[k].1 as i32;
            sum += sig[key[k].1];
        }
        for k in 0..TOP_K {
            w[k] = (sig[pick[k] as usize] / sum) * scale;
        }
        (pick, w)
    }

    /// [`select`] from logits, with the host's `exp` in the sigmoid.
    pub fn route(logits: &[f32], bias: &[f32], scale: f32) -> ([i32; TOP_K], [f32; TOP_K]) {
        route_in(BiasSpace::Score, logits, bias, scale)
    }

    /// [`route`] with the bias in `space`.
    pub fn route_in(space: BiasSpace, logits: &[f32], bias: &[f32], scale: f32) -> ([i32; TOP_K], [f32; TOP_K]) {
        let sig: Vec<f32> = logits.iter().map(|l| sigmoid(*l)).collect();
        select_on(if space == BiasSpace::Logit { logits } else { &sig }, &sig, bias, scale)
    }

    /// `x` clamped to +-448 and rounded to the E4M3 grid (3 mantissa bits, ties to even; steps of 2^-9 below 2^-6).
    pub fn e4m3(x: f32) -> f32 {
        let a = x.abs().min(448.0);
        let e = ((a.to_bits() >> 23) as i32 - 127).max(-6);
        let step = f32::from_bits(((e - 3 + 127) as u32) << 23);
        ((a / step).round_ties_even() * step).copysign(x)
    }

    /// The scale byte of a block whose largest magnitude is `amax`: the smallest power of two `2^(byte - 127)` that is at
    /// least `amax / 448`, read from the bits of `fl32(amax * fl32(1/448))`; 0 for a block written as zeros; at most 254.
    pub fn act_scale_byte(amax: f32) -> u8 {
        let bits = (amax * (1.0f32 / 448.0)).to_bits();
        let (ex, man) = ((bits >> 23) & 0xff, bits & 0x7f_ffff);
        (ex + (man != 0 && (ex != 0 || man > 0x40_0000)) as u32).min(254) as u8
    }

    /// The FP8 activation rounding of consecutive blocks of 32, in place.
    pub fn act_quant(x: &mut [f32]) {
        assert_eq!(x.len() % ACT_BLOCK, 0);
        for b in x.chunks_mut(ACT_BLOCK) {
            let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let byte = act_scale_byte(amax) as u32;
            let (inv, scale) = (f32::from_bits((254 - byte) << 23), f32::from_bits(byte << 23));
            for v in b {
                *v = if byte == 0 { 0.0 } else { e4m3(*v * inv) * scale };
            }
        }
    }

    /// `max(c * tanh(a * (1 / c)), 0)^2` with the host's `tanh`.
    pub fn relu2c(a: f32, c: f32) -> f32 {
        let r = (c * (a * (1.0 / c)).tanh()).max(0.0);
        r * r
    }

    /// The steps of `mode` on `x` (fp32 values; a bf16 input widened), returned as the bf16 the kernel stores.
    pub fn act(x: &[f32], mode: ActMode) -> Vec<u16> {
        let mut y: Vec<f32> = x.to_vec();
        if mode.pre_round {
            y.iter_mut().for_each(|v| *v = round_bf16(*v));
        }
        if let Some(c) = mode.clamp {
            y.iter_mut().for_each(|v| *v = relu2c(*v, c));
        }
        if mode.post_round {
            y.iter_mut().for_each(|v| *v = round_bf16(*v));
        }
        if mode.fp8 {
            act_quant(&mut y);
        }
        y.iter().map(|v| f32_to_bf16(*v)).collect()
    }

    /// The sum of squares of a latent row (768 or 1536 values): runs of 8 left to right, 32 runs a warp by the butterfly, the
    /// warp sums (3 or 6) in order.
    pub fn sum_sq(z: &[f32]) -> f32 {
        assert_eq!(z.len() % 256, 0);
        let mut total = 0f32;
        for (w, warp) in z.chunks(256).enumerate() {
            let mut p = [0f32; 32];
            for (l, run) in warp.chunks(8).enumerate() {
                let mut t = run[0] * run[0];
                for v in &run[1..] {
                    t += v * v;
                }
                p[l] = t;
            }
            let s = butterfly(p);
            total = if w == 0 { s } else { total + s };
        }
        total
    }

    /// One token: `y` f32 `[10][latent]`, `weights` `[10]`, `norm` `[latent]` -> bf16 `[latent]`.
    pub fn combine_norm(y: &[f32], weights: &[f32], norm: &[f32], eps: f32) -> Vec<u16> {
        let latent = norm.len();
        assert_eq!((y.len(), weights.len()), (TOP_K * latent, TOP_K));
        let mut z = vec![0f32; latent];
        for (k, w) in weights.iter().enumerate() {
            for (o, v) in z.iter_mut().zip(&y[k * latent..(k + 1) * latent]) {
                *o = round_bf16(*o + round_bf16(v * w));
            }
        }
        let r = 1.0 / (sum_sq(&z) / latent as f32 + eps).sqrt();
        z.iter().zip(norm).map(|(v, w)| f32_to_bf16(round_bf16(v * r) * w)).collect()
    }

    #[cfg(test)]
    mod tests {
        use super::super::{DIM, LATENT};
        use super::*;

        #[test]
        fn the_selection_orders_by_biased_key_and_weights_by_the_unbiased_sigmoid() {
            let mut sig = vec![0.1f32; EXPERTS];
            let mut bias = vec![0f32; EXPERTS];
            // expert 300 has the largest sigmoid; the bias lifts expert 7 above it; 40 and 41 tie and 40 comes first
            sig[300] = 0.9;
            sig[7] = 0.5;
            bias[7] = 0.45;
            sig[41] = 0.8;
            sig[40] = 0.8;
            let (pick, w) = select(&sig, &bias, 3.16);
            assert_eq!(&pick[..4], &[7, 300, 40, 41]);
            // the rest are the lowest ids among the equal keys
            assert_eq!(&pick[4..], &[0, 1, 2, 3, 4, 5]);
            let sum = ((((0.5f32 + 0.9) + 0.8) + 0.8) + 0.1) + 0.1 + 0.1 + 0.1 + 0.1 + 0.1;
            assert_eq!(w[0], (0.5 / sum) * 3.16);
            assert_eq!(w[1], (0.9 / sum) * 3.16);
            // a NaN key sorts first
            sig[500] = f32::NAN;
            assert_eq!(select(&sig, &bias, 1.0).0[0], 500);
            // -0.0 sorts below +0.0 (the total order), so a negative-zero key loses to a zero key of a higher id
            let mut sig = vec![0f32; EXPERTS];
            let mut bias = vec![0f32; EXPERTS];
            bias[0] = -0.0;
            sig[0] = -0.0;
            let (pick, _) = select(&sig, &bias, 1.0);
            assert_eq!(pick, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        }

        #[test]
        fn the_fp8_rounding_follows_the_scale_rule_at_its_edges() {
            assert_eq!(e4m3(1.0625), 1.0); // a tie rounds to the even mantissa
            assert_eq!(e4m3(1.1875), 1.25);
            assert_eq!(e4m3(-1000.0), -448.0);
            assert_eq!(e4m3(0.001), 0.001953125); // below 2^-6 the step stays 2^-9
                                                  // 448 is exactly one scale step: byte 127; just above it the scale doubles
            assert_eq!(act_scale_byte(448.0), 127);
            assert_eq!(act_scale_byte(448.0001), 128);
            assert_eq!(act_scale_byte(0.0), 0);
            assert_eq!(act_scale_byte(f32::MAX), 247);
            let mut x = vec![0f32; 64];
            x[0] = 448.0;
            x[1] = 3.3;
            x[33] = 1e-3;
            act_quant(&mut x);
            assert_eq!((x[0], x[1]), (448.0, 3.25));
            assert_eq!(x[32], 0.0);
            // the second block's scale comes from its own largest value: 1e-3 is kept to the grid of 2^-17
            assert!((x[33] - 1e-3).abs() <= 1e-3 / 16.0 && x[33] != 0.0);
        }

        #[test]
        fn the_activation_clamps_and_squares() {
            assert_eq!(relu2c(-3.0, 16.0), 0.0);
            assert_eq!(relu2c(0.0, 16.0), 0.0);
            assert!((relu2c(1.0, 16.0) - 0.9974).abs() < 1e-3);
            // far above the clamp the output saturates at c^2
            assert!((relu2c(1000.0, 16.0) - 256.0).abs() < 1e-3);
            assert_eq!(relu2c(f32::NAN, 16.0), 0.0);
            let m = ActMode::mlp(16.0);
            let y = act(&[2.0; 32], m);
            // tanh(1/8) * 16 = 1.98965, bf16 of its square 3.9587 is 3.953125 = 253 / 64; the block's scale is 2^-6 and
            // 253 rounds to 256 on the E4M3 grid (steps of 16 there)
            assert!(y.iter().all(|v| bf16_to_f32(*v) == 4.0));
        }

        #[test]
        fn the_combine_adds_in_bf16_in_rank_order_and_norms_twice_rounded() {
            let mut y = vec![0f32; TOP_K * LATENT];
            let mut w = [0f32; TOP_K];
            // two ranks only: 1 + 2^-9 is not a bf16, so the sum is rounded after every rank
            w[0] = 1.0;
            w[1] = 1.0;
            for c in 0..LATENT {
                y[c] = 1.0;
                y[LATENT + c] = 1.0 / 512.0;
            }
            let norm = vec![1f32; LATENT];
            let out = combine_norm(&y, &w, &norm, 0.0);
            // z = bf16(1 + bf16(2^-9)) = 1 (bf16 steps by 2^-7 there), var = 1, out = 1
            assert!(out.iter().all(|v| bf16_to_f32(*v) == 1.0));
            assert_eq!(sum_sq(&vec![2f32; LATENT]), 4.0 * LATENT as f32);
        }

        #[test]
        fn a_logit_of_small_integers_is_exact() {
            let h: Vec<u16> = (0..DIM).map(|i| f32_to_bf16(((i * 7 + 3) % 13) as f32 - 6.0)).collect();
            let g: Vec<u16> = (0..DIM).map(|i| f32_to_bf16(((i * 5 + 1) % 11) as f32 - 5.0)).collect();
            let want: f64 = (0..DIM).map(|i| bf16_to_f32(h[i]) as f64 * bf16_to_f32(g[i]) as f64).sum();
            assert_eq!(logit(&h, &g) as f64, want);
        }
    }
}
