//! The per-tensor core: Hessian finalize and damping, sign flips and the block-128 Hadamard rotation, block-16 LDL,
//! LDLQ rounding (one-sided, energy order by default), the global scale search, the scale refit (with an optional
//! clamp and no-worse guard) and packing. Strict fp32 (no TF32); reductions accumulate in fp64 and round once.
//!
//! ```text
//! let prep = prepare(&g, Some(&h_sum), k, count, &su_signs, &opts)?;      // once per input Hessian
//! let out = quantize(&mut g, &prep, &tensor, &sv_signs, &opts)?;          // per tensor
//! ```

pub mod dev;
pub mod fixture;
pub mod gscale;
pub mod hadamard;
pub mod ldl;
pub mod ldlq;
pub mod prep;
pub mod refit;
pub mod regularize;

use dev::{binary, download, gather_blocks_i16, gather_rows, scale_mat, upload, Bin, Gpu, Mat, QuantError, Result, Scale};
use gb_exl3::Bits;
use std::time::Instant;

pub use prep::{prepare, Prepared, Uncalibrated};

/// Rates the format stores: 1..8 bits, and 1.5 / 2.5 / 3.5 (mul1 codebook).
pub fn bits_of(k: f64) -> Option<Bits> {
    let t = k * 2.0;
    if t.fract() != 0.0 || !(2.0..=16.0).contains(&t) {
        return None;
    }
    let b = Bits::from_twice(t as u8)?;
    (b.is_integer() || [3, 5, 7].contains(&(t as u8))).then_some(b)
}

/// The mul1 codebook marker (the multiplier's bit pattern as int32).
pub const MUL1_MARKER: i32 = 0x83DCD12Du32 as i32;

/// The RMS drift LDLQ feedback causes, by rate (1.0 for rates not listed).
pub fn ldlq_drift(k: f64) -> f64 {
    match (k * 2.0) as u32 {
        2 => 1.08,
        3 => 1.035,
        4 => 1.018,
        5 => 1.009,
        6 => 1.004,
        _ => 1.0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutScales {
    Auto,
    Always,
    Never,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub k: f64,
    pub sigma_reg: f64,
    pub cholesky_retries: usize,
    pub cholesky_retry_damping: f64,
    pub out_scales: OutScales,
    pub out_scales_max_ratio: f64,
    pub input_scale_divisor: f64,
    pub gscale: bool,
    pub gscale_width: usize,
    pub gscale_max_tiles: usize,
    pub buf_rows: usize,
    /// visit the LDLQ blocks in descending tr(H_bb); off = the reference order
    pub energy_order: bool,
    pub refit: bool,
    pub refit_rounds: usize,
    /// clamp the refit's scales to [0.25, 4] per round and keep the refit only if no worse
    pub refit_guard: bool,
    /// a cheaper tile encoder (fp16 costs, a (64, 64) wrap window) for trial runs that compare rates; it rounds less
    /// accurately, so packs keep it off
    pub fast_sweep: bool,
}

impl Options {
    /// The defaults at rate `k`: energy order on.
    pub fn new(k: f64) -> Options {
        Options {
            k,
            sigma_reg: 0.025,
            cholesky_retries: 10,
            cholesky_retry_damping: 0.05,
            out_scales: OutScales::Auto,
            out_scales_max_ratio: 1.05,
            input_scale_divisor: 1.24371088,
            gscale: true,
            gscale_width: 3,
            gscale_max_tiles: 65536,
            buf_rows: 128,
            energy_order: true,
            refit: true,
            refit_rounds: 2,
            refit_guard: false,
            fast_sweep: false,
        }
    }

    /// The parity profile: the reference block order (energy order off), otherwise the defaults.
    pub fn parity(k: f64) -> Options {
        Options { energy_order: false, ..Options::new(k) }
    }

    pub fn bits(&self) -> Result<Bits> {
        bits_of(self.k).ok_or_else(|| QuantError::Shape(format!("unsupported rate {}", self.k)))
    }

    /// The tile encoder's options: the default, or the cheaper one with `fast_sweep`.
    pub fn encode_options(&self) -> crate::exl3_trellis::Options {
        use crate::exl3_trellis::{Costs, Options as Enc, Window};
        if self.fast_sweep {
            Enc { costs: Costs::Fp16, window: Window { pre: 64, post: 64 }, ..Enc::default() }
        } else {
            Enc::default()
        }
    }

    /// sigma / (1 + sigma): the share of the damped mean diagonal the damping added.
    pub fn damping_share(&self) -> f64 {
        self.sigma_reg / (1.0 + self.sigma_reg)
    }
}

/// n random signs (+1 / -1) from `seed` and a stream id (SplitMix64; the top bit of each draw).
pub fn signs(seed: u64, stream: u64, n: usize) -> Vec<f32> {
    let mut s = seed ^ stream.wrapping_mul(0xD1B5_4A32_D192_ED03);
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            if z >> 63 == 1 {
                -1.0
            } else {
                1.0
            }
        })
        .collect()
}

/// n signs of a named stream: [`signs`] with the stream id FNV-1a 64 of `label` (the converter names the input
/// signs of a qmap `su:<qmap>` and the output signs of a tensor `sv:<key>`).
pub fn signs_named(seed: u64, label: &str, n: usize) -> Vec<f32> {
    signs(seed, gb_exl3::fnv1a(label.bytes()), n)
}

/// One weight in quantizer orientation: W (k = in_features, n = out_features), row-major fp32.
pub struct Tensor<'a> {
    pub weight: &'a [f32],
    pub k: usize,
    pub n: usize,
    pub out_sensitivity: Option<&'a [f32]>,
}

impl<'a> Tensor<'a> {
    /// A host weight W (k x n, row-major fp32) without output sensitivities.
    pub fn host(weight: &'a [f32], k: usize, n: usize) -> Tensor<'a> {
        Tensor { weight, k, n, out_sensitivity: None }
    }
}

/// Seconds per stage (each boundary synchronizes the stream).
#[derive(Clone, Debug, Default)]
pub struct Times {
    pub stages: Vec<(&'static str, f64)>,
}

impl Times {
    fn add(&mut self, name: &'static str, t: &mut Instant) {
        let now = Instant::now();
        let dt = (now - *t).as_secs_f64();
        *t = now;
        if let Some(e) = self.stages.iter_mut().find(|(n, _)| *n == name) {
            e.1 += dt;
        } else {
            self.stages.push((name, dt));
        }
    }
    pub fn merge(&mut self, other: &Times) {
        for (n, v) in &other.stages {
            if let Some(e) = self.stages.iter_mut().find(|(m, _)| m == n) {
                e.1 += v;
            } else {
                self.stages.push((n, *v));
            }
        }
    }
}

pub struct Output {
    /// [k/16, n/16, 256] states, trellis order
    pub states: Vec<i16>,
    /// [k/16, n/16, 16 K] packed words
    pub trellis: Vec<i16>,
    /// fp16 bits
    pub suh: Vec<u16>,
    pub svh: Vec<u16>,
    pub g: f64,
    /// after refit, original basis
    pub proxy_err: f64,
    /// regularized domain, before refit
    pub proxy_err_rounding: f64,
    pub refit_err_before: Option<f64>,
    pub refit_kept: bool,
    pub apply_out_scales: bool,
    pub out_scales_ratio: Option<f64>,
    pub zeros: bool,
    pub times: Times,
    /// Some when the tensor was rounded without calibration (tile by tile, no refit), with the reason; such a tensor
    /// decodes, but at the error of plain rounding, so a pack should list it
    pub uncalibrated: Option<Uncalibrated>,
}

/// tr(A^T B A), summed over 1024-column blocks of B (k x k): per block T = (A^T B[:, j0:j1])^T, then T . A[j0:j1]
/// as one cuBLAS dot product.
pub fn block_trace(g: &Gpu, a: &Mat, b: &Mat) -> Result<f64> {
    let (k, n) = (a.rows, a.cols);
    let mut total = 0.0;
    let out = gb_cuda::rt::DevBuf::alloc(4)?;
    let t = Mat::alloc(1024.min(k), n)?;
    for j0 in (0..k).step_by(1024) {
        let jb = 1024.min(k - j0);
        unsafe {
            g.sgemm(
                crate::gpu::cublas::Op::N,
                crate::gpu::cublas::Op::T,
                n,
                jb,
                k,
                1.0,
                a.ptr(),
                n,
                b.at(0, j0),
                k,
                0.0,
                t.ptr(),
                n,
            )?;
            g.sgemm(
                crate::gpu::cublas::Op::T,
                crate::gpu::cublas::Op::T,
                1,
                1,
                jb * n,
                1.0,
                t.ptr(),
                jb * n,
                a.at(j0, 0),
                1,
                0.0,
                out.ptr() as *mut f32,
                1,
            )?;
        }
        total += download::<f32>(g, &out, 1)?[0] as f64;
    }
    Ok(total)
}

/// diag(su) P_k Q_r P_n diag(sv): the weight the stored tensors decode to (before fp16 rounding of su / sv).
pub fn reconstruct(g: &Gpu, q_r: &Mat, su: &[f32], sv: &[f32]) -> Result<Mat> {
    let mut q = hadamard::rotate_rows(g, q_r)?;
    scale_mat(g, &mut q, su, Scale::MulRows)?;
    let mut q = hadamard::rotate_cols(g, &q)?;
    scale_mat(g, &mut q, sv, Scale::MulCols)?;
    Ok(q)
}

fn f16_bits(v: f32) -> u16 {
    gb_exl3::f16::f64_to_f16(v as f64)
}

/// The weight of one tensor for the steps below: a host tensor, or a matrix already on the device.
#[derive(Clone, Copy)]
enum Src<'a> {
    Host(&'a Tensor<'a>),
    Device(&'a Mat),
}

impl<'a> Src<'a> {
    fn shape(&self) -> (usize, usize) {
        match self {
            Src::Host(t) => (t.k, t.n),
            Src::Device(m) => (m.rows, m.cols),
        }
    }
    fn complete(&self) -> bool {
        match self {
            Src::Host(t) => t.weight.len() == t.k * t.n,
            Src::Device(_) => true,
        }
    }
    fn out_sensitivity(&self) -> Option<&'a [f32]> {
        match self {
            Src::Host(t) => t.out_sensitivity,
            Src::Device(_) => None,
        }
    }
    /// W on the device, a copy the steps may change.
    fn to_device(self, g: &Gpu) -> Result<Mat> {
        match self {
            Src::Host(t) => Mat::from_host(t.weight, t.k, t.n),
            Src::Device(m) => m.clone_on(g),
        }
    }
}

/// The checks every quantization makes before it starts: shapes, and a calibrated Hessian prepared with the
/// energy-order and refit options `opts` asks for.
fn check(prep: &Prepared, src: Src, sv_signs: &[f32], opts: &Options) -> Result<()> {
    let (k, n) = src.shape();
    if prep.k != k || !src.complete() || sv_signs.len() != n {
        return Err(QuantError::Shape(format!("weight {k} x {n}, Hessian k = {}, {} output signs", prep.k, sv_signs.len())));
    }
    if !prep.fallback && ((opts.energy_order && prep.energy.is_none()) || (opts.refit && prep.refit_h.is_none())) {
        return Err(QuantError::Shape("the Hessian was prepared with other energy-order / refit options".into()));
    }
    Ok(())
}

/// A weight ready for rounding: the original W, the regularized and globally scaled W, and the scales.
struct Staged {
    w_orig: Mat,
    w: Mat,
    su: Vec<f32>,
    sv: Vec<f32>,
    g: f64,
    apply_out_scales: bool,
    out_scales_ratio: Option<f64>,
    zeros: bool,
}

/// Uploads, regularizes and globally scales one weight.
#[allow(clippy::too_many_arguments)]
fn stage(
    g: &mut Gpu,
    prep: &Prepared,
    src: Src,
    sv_signs: &[f32],
    opts: &Options,
    bits: Bits,
    times: &mut Times,
    clock: &mut Instant,
) -> Result<Staged> {
    let w_orig = src.to_device(g)?;
    let mut w = w_orig.clone_on(g)?;
    let reg = regularize::regularize(g, &mut w, &prep.su, sv_signs, opts, src.out_sensitivity(), prep.fallback)?;
    let (mut su, sv) = (reg.su, reg.sv);
    times.add("regularize", clock);

    let gs = if opts.gscale {
        let gs = gscale::search(g, &w, bits, opts.gscale_width, ldlq_drift(opts.k), opts.gscale_max_tiles)?;
        regularize::apply_global_scale(g, &mut w, &mut su, gs)?;
        gs
    } else {
        1.0
    };
    g.sync()?;
    times.add("gscale", clock);
    Ok(Staged { w_orig, w, su, sv, g: gs, apply_out_scales: reg.apply_out_scales, out_scales_ratio: reg.ratio, zeros: reg.zeros })
}

/// The block order (None: the reference order) and the factor the rounding of a tensor of `prep` uses.
fn factor<'p>(prep: &'p Prepared, opts: &Options) -> (Option<&'p ldlq::BlockOrder>, &'p Mat) {
    match (&prep.energy, opts.energy_order) {
        (Some((Some(order), Some(l))), true) => (Some(order), l),
        _ => (None, prep.l.as_ref().expect("calibrated")),
    }
}

/// A tensor's output, and its decoded weight when asked for ([`decoded`]).
type Quantized = (Output, Option<Mat>);

/// The weight a stored tensor decodes to: diag(su) P Q_r P diag(sv) with the stored (fp16) scales, (k x n) fp32.
fn decoded(g: &Gpu, q_r: &Mat, out: &Output) -> Result<Mat> {
    let f32s = |h: &[u16]| -> Vec<f32> { h.iter().map(|v| gb_exl3::f16::f16_to_f64(*v) as f32).collect() };
    reconstruct(g, q_r, &f32s(&out.suh), &f32s(&out.svh))
}

/// The steps after rounding: the proxy error, the reconstruction, the refit and the packing; with `keep`, also the
/// decoded weight.
#[allow(clippy::too_many_arguments)]
fn finish(
    g: &mut Gpu,
    prep: &Prepared,
    st: Staged,
    q_r: Mat,
    states: gb_cuda::rt::DevBuf,
    opts: &Options,
    bits: Bits,
    mut times: Times,
    clock: &mut Instant,
    keep: bool,
) -> Result<Quantized> {
    let (k, n) = (st.w.rows, st.w.cols);
    let h_rot = prep.h_rot.as_ref().expect("calibrated");
    let e = Mat::alloc(k, n)?;
    binary(g, e.ptr(), n, st.w.ptr(), n, q_r.ptr(), n, k, n, Bin::Sub)?;
    let num = block_trace(g, &e, h_rot)?;
    let den = block_trace(g, &st.w, h_rot)?;
    drop(e);
    let proxy_rounding = num / den.max(1e-8);
    times.add("proxy", clock);

    let q = reconstruct(g, &q_r, &st.su, &st.sv)?;
    let q_r = keep.then_some(q_r);
    times.add("reconstruct", clock);

    let (su_f, sv_f, proxy, e_before, kept) = if opts.refit {
        let h_fit = prep.refit_h.as_ref().expect("checked above");
        let metric = refit::Metric::new(g, h_fit, &st.w_orig, opts.damping_share())?;
        let r = refit::refit_scales(g, q, &st.su, &st.sv, &metric, opts.refit_rounds, opts.refit_guard)?;
        (r.su, r.sv, r.e_after, Some(r.e_before), r.kept)
    } else {
        (st.su, st.sv, proxy_rounding, None, true)
    };
    times.add("refit", clock);

    let (trellis, states) = pack(g, &states, k, n, bits)?;
    times.add("pack", clock);
    let out = Output {
        states,
        trellis,
        suh: su_f.iter().map(|v| f16_bits(*v)).collect(),
        svh: sv_f.iter().map(|v| f16_bits(*v)).collect(),
        g: st.g,
        proxy_err: proxy,
        proxy_err_rounding: proxy_rounding,
        refit_err_before: e_before,
        refit_kept: kept,
        apply_out_scales: st.apply_out_scales,
        out_scales_ratio: st.out_scales_ratio,
        zeros: st.zeros,
        times,
        uncalibrated: None,
    };
    let rec = match q_r {
        Some(q_r) => Some(decoded(g, &q_r, &out)?),
        None => None,
    };
    Ok((out, rec))
}

/// The packed trellis words ([k/16, n/16, words]) and the states ([k/16, n/16, 256]) on the host.
fn pack(g: &Gpu, states: &gb_cuda::rt::DevBuf, k: usize, n: usize, bits: Bits) -> Result<(Vec<i16>, Vec<i16>)> {
    let (tk, tn) = (k / 16, n / 16);
    let words = bits.tile_words();
    let mut packed = gb_cuda::rt::DevBuf::alloc(tk * tn * words * 2)?;
    gb_cuda::exl3_encode::pack_trellis(&mut packed, states, tk as i32, tn as i32, bits.twice() as i32, &g.stream)?;
    Ok((download(g, &packed, tk * tn * words)?, download(g, states, tk * tn * 256)?))
}

/// A tensor whose Hessian cannot calibrate it: regularized and globally scaled as any other, then every tile rounded
/// on its own (no feedback, no refit). The proxy error is the unweighted relative error |W - Q|^2 / |W|^2 of the
/// regularized W, in both proxy fields.
fn quantize_uncalibrated(
    g: &mut Gpu,
    prep: &Prepared,
    src: Src,
    sv_signs: &[f32],
    opts: &Options,
    keep: bool,
) -> Result<Quantized> {
    let bits = opts.bits()?;
    let mut times = Times::default();
    let mut clock = Instant::now();
    let st = stage(g, prep, src, sv_signs, opts, bits, &mut times, &mut clock)?;
    let (k, n) = src.shape();
    let (q_r, states) = ldlq::round_tiles(g, &st.w, bits, &opts.encode_options())?;
    times.add("ldlq", &mut clock);
    let e = Mat::alloc(k, n)?;
    binary(g, e.ptr(), n, st.w.ptr(), n, q_r.ptr(), n, k, n, Bin::Sub)?;
    let num = dev::reduce_all(g, e.ptr(), e.ptr(), k * n, dev::Red::SumSq)?;
    let den = dev::reduce_all(g, st.w.ptr(), st.w.ptr(), k * n, dev::Red::SumSq)?;
    let proxy = num / den.max(1e-30);
    if !proxy.is_finite() || st.su.iter().chain(&st.sv).any(|v| !v.is_finite()) {
        return Err(QuantError::Shape(format!("uncalibrated rounding of {k} x {n}: non-finite scales or error")));
    }
    times.add("proxy", &mut clock);
    let (trellis, states) = pack(g, &states, k, n, bits)?;
    times.add("pack", &mut clock);
    let out = Output {
        states,
        trellis,
        suh: st.su.iter().map(|v| f16_bits(*v)).collect(),
        svh: st.sv.iter().map(|v| f16_bits(*v)).collect(),
        g: st.g,
        proxy_err: proxy,
        proxy_err_rounding: proxy,
        refit_err_before: None,
        refit_kept: false,
        apply_out_scales: st.apply_out_scales,
        out_scales_ratio: st.out_scales_ratio,
        zeros: st.zeros,
        times,
        uncalibrated: prep.uncalibrated.clone(),
    };
    let rec = if keep { Some(decoded(g, &q_r, &out)?) } else { None };
    Ok((out, rec))
}

/// Quantizes one tensor with its prepared input Hessian and output signs `sv_signs` (n). A Hessian that cannot
/// calibrate (`prep.fallback`) gives an uncalibrated output that says why ([`Output::uncalibrated`]).
pub fn quantize(g: &mut Gpu, prep: &Prepared, t: &Tensor, sv_signs: &[f32], opts: &Options) -> Result<Output> {
    Ok(quantize_src(g, prep, Src::Host(t), sv_signs, opts, false)?.0)
}

fn quantize_src(g: &mut Gpu, prep: &Prepared, src: Src, sv_signs: &[f32], opts: &Options, keep: bool) -> Result<Quantized> {
    check(prep, src, sv_signs, opts)?;
    if prep.fallback {
        return quantize_uncalibrated(g, prep, src, sv_signs, opts, keep);
    }
    let bits = opts.bits()?;
    let mut times = Times::default();
    let mut clock = Instant::now();
    let st = stage(g, prep, src, sv_signs, opts, bits, &mut times, &mut clock)?;
    let (order, l) = factor(prep, opts);
    let (q_r, states) = ldlq::one_sided_ordered(g, &st.w, l, order, bits, opts.buf_rows, &opts.encode_options())?;
    times.add("ldlq", &mut clock);
    finish(g, prep, st, q_r, states, opts, bits, times, &mut clock, keep)
}

/// One tensor of a batch: its prepared input Hessian, the weight and its output signs (n).
pub type BatchItem<'a> = (&'a Prepared, Tensor<'a>, &'a [f32]);

/// One tensor of a batch whose weight W (k x n, row-major fp32) is already on the device.
pub type DeviceItem<'a> = (&'a Prepared, &'a Mat, &'a [f32]);

/// The share of free device memory one round of a batch may take.
const BATCH_MEMORY_SHARE: usize = 2;

/// Device bytes one tensor adds to a round of a batch: the original and the staged W, its row of the batch's X, cache
/// and Q (fp32), its states (int16), and its own factor unless the round shares one.
pub fn batch_bytes_per_tensor(k: usize, n: usize, shared_factor: bool) -> usize {
    k * n * (5 * 4 + 2) + if shared_factor { 0 } else { k * k * 4 }
}

/// How many tensors of one shape a round takes with `free` device bytes: at most 1 / [`BATCH_MEMORY_SHARE`] of them,
/// and always at least one.
pub fn batch_round_size(free: usize, k: usize, n: usize, shared_factor: bool) -> usize {
    (free / BATCH_MEMORY_SHARE / batch_bytes_per_tensor(k, n, shared_factor).max(1)).max(1)
}

/// Quantizes a batch of tensors: each output is bit for bit what [`quantize`] gives that tensor alone, in the order of
/// `items`. Tensors of one shape round together, so the tile encoder runs once per block row over all of them, in
/// rounds sized by [`batch_round_size`] from the free device memory (a round of one is [`quantize`]). Tensors whose
/// Hessian cannot calibrate them are quantized one at a time, as [`quantize`] does. Every tensor is checked before any
/// work starts.
pub fn quantize_batch(g: &mut Gpu, items: &[BatchItem<'_>], opts: &Options) -> Result<Vec<Output>> {
    let srcs: Vec<(&Prepared, Src, &[f32])> = items.iter().map(|(p, t, sv)| (*p, Src::Host(t), *sv)).collect();
    Ok(batch(g, &srcs, opts, false)?.into_iter().map(|(out, _)| out).collect())
}

/// [`quantize_batch`] for weights already on the device. With `decode`, every tensor also comes back with the weight
/// its stored form decodes to: diag(su) P Q_r P diag(sv) with the stored fp16 scales, (k x n) fp32 on the device.
pub fn quantize_batch_device(
    g: &mut Gpu,
    items: &[DeviceItem<'_>],
    opts: &Options,
    decode: bool,
) -> Result<Vec<(Output, Option<Mat>)>> {
    let srcs: Vec<(&Prepared, Src, &[f32])> = items.iter().map(|(p, w, sv)| (*p, Src::Device(w), *sv)).collect();
    batch(g, &srcs, opts, decode)
}

fn batch(g: &mut Gpu, items: &[(&Prepared, Src, &[f32])], opts: &Options, keep: bool) -> Result<Vec<Quantized>> {
    for (prep, src, sv) in items {
        check(prep, *src, sv, opts)?;
    }
    let bits = opts.bits()?;
    let mut outs: Vec<Option<Quantized>> = (0..items.len()).map(|_| None).collect();
    let mut groups: Vec<((usize, usize), Vec<usize>)> = Vec::new();
    for (i, (prep, src, sv)) in items.iter().enumerate() {
        if prep.fallback {
            outs[i] = Some(quantize_uncalibrated(g, prep, *src, sv, opts, keep)?);
            continue;
        }
        match groups.iter_mut().find(|(shape, _)| *shape == src.shape()) {
            Some((_, idx)) => idx.push(i),
            None => groups.push((src.shape(), vec![i])),
        }
    }
    for ((k, n), idx) in groups {
        let shared = idx.windows(2).all(|w| std::ptr::eq(factor(items[w[0]].0, opts).1, factor(items[w[1]].0, opts).1));
        let free = gb_cuda::rt::mem_info().map(|(free, _)| free).unwrap_or(0);
        for round in idx.chunks(batch_round_size(free, k, n, shared)) {
            if let [i] = round {
                let (prep, src, sv) = &items[*i];
                outs[*i] = Some(quantize_src(g, prep, *src, sv, opts, keep)?);
                continue;
            }
            for (i, out) in round.iter().zip(round_together(g, items, round, opts, bits, keep)?) {
                outs[*i] = Some(out);
            }
        }
    }
    Ok(outs.into_iter().map(|o| o.expect("every tensor of the batch is quantized")).collect())
}

/// One round of [`quantize_batch`]: tensors `round` of `items`, all of one shape, rounded in one batched pass.
fn round_together(
    g: &mut Gpu,
    items: &[(&Prepared, Src, &[f32])],
    round: &[usize],
    opts: &Options,
    bits: Bits,
    keep: bool,
) -> Result<Vec<Quantized>> {
    let (k, n) = items[round[0]].1.shape();
    let mut clock = Instant::now();
    let mut staged = Vec::with_capacity(round.len());
    let mut times = Vec::with_capacity(round.len());
    for &i in round {
        let (prep, src, sv) = &items[i];
        let mut tm = Times::default();
        staged.push(stage(g, prep, *src, sv, opts, bits, &mut tm, &mut clock)?);
        times.push(tm);
    }
    let factors: Vec<_> = round.iter().map(|&i| factor(items[i].0, opts)).collect();
    let shared = factors.windows(2).all(|w| std::ptr::eq(w[0].1, w[1].1));
    let mut x = dev::MatBatch::alloc(round.len(), k, n)?;
    for (b, (st, (order, _))) in staged.iter().zip(&factors).enumerate() {
        match order {
            Some(o) => x.set(g, b, &gather_rows(g, &st.w, &upload(&ldlq::BlockOrder::rows(&o.blocks))?)?)?,
            None => x.set(g, b, &st.w)?,
        }
    }
    let own;
    let l = if shared {
        &factors[0].1.buf
    } else {
        let mut lb = gb_cuda::rt::DevBuf::alloc(round.len() * k * k * 4)?;
        for (b, (_, f)) in factors.iter().enumerate() {
            lb.copy_from_at(b * k * k * 4, &f.buf, 0, k * k * 4, &g.stream)?;
        }
        own = lb;
        &own
    };
    let t0 = Instant::now();
    let (q, states) = ldlq::one_sided_batched(g, &x, l, shared, bits, opts.buf_rows, &opts.encode_options())?;
    drop(x);
    let share = t0.elapsed().as_secs_f64() / round.len() as f64;
    let width = n / 16 * 256;
    let mut outs = Vec::with_capacity(round.len());
    for (b, ((st, (order, _)), mut tm)) in staged.into_iter().zip(&factors).zip(times).enumerate() {
        let mut q_r = q.get(g, b)?;
        let mut st_dev = gb_cuda::rt::DevBuf::alloc(k * n * 2)?;
        st_dev.copy_from_at(0, &states, b * k * n * 2, k * n * 2, &g.stream)?;
        if let Some(o) = order {
            // back to the original row order, as one_sided_ordered puts it
            let inv = o.inverse();
            q_r = gather_rows(g, &q_r, &upload(&ldlq::BlockOrder::rows(&inv))?)?;
            let back = gb_cuda::rt::DevBuf::alloc(k * n * 2)?;
            let inv32: Vec<i32> = inv.iter().map(|v| *v as i32).collect();
            gather_blocks_i16(g, &back, &st_dev, &upload(&inv32)?, inv.len(), width)?;
            st_dev = back;
        }
        g.sync()?;
        tm.stages.push(("ldlq", share));
        let mut c = Instant::now();
        outs.push(finish(g, items[round[b]].0, st, q_r, st_dev, opts, bits, tm, &mut c, keep)?);
    }
    Ok(outs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_drift_and_defaults() {
        for k in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0] {
            assert_eq!(bits_of(k).unwrap().as_f64(), k);
        }
        for k in [0.5, 4.5, 9.0, 1.25] {
            assert!(bits_of(k).is_none(), "{k}");
        }
        assert_eq!(ldlq_drift(1.0), 1.08);
        assert_eq!(ldlq_drift(2.5), 1.009);
        assert_eq!(ldlq_drift(4.0), 1.0);
        let o = Options::new(2.0);
        assert!(o.energy_order && !o.refit_guard && o.refit);
        assert!(!Options::parity(2.0).energy_order);
        // packs use the default encoder; the fast sweep is a valid, different one
        assert!(!o.fast_sweep);
        assert_eq!(o.encode_options(), crate::exl3_trellis::Options::default());
        let fast = Options { fast_sweep: true, ..Options::new(2.0) }.encode_options();
        assert_eq!(fast.window, crate::exl3_trellis::Window::new(64, 64).unwrap());
        assert_eq!(fast.costs, crate::exl3_trellis::Costs::Fp16);
        assert_eq!(fast.max_scratch_bytes, crate::exl3_trellis::Options::default().max_scratch_bytes);
        assert!((o.damping_share() - 0.025 / 1.025).abs() < 1e-18);
        assert_eq!(MUL1_MARKER as u32, 0x83DCD12D);
        let s = signs(7, 0, 4096);
        assert_eq!(s, signs(7, 0, 4096));
        assert_ne!(s, signs(7, 1, 4096));
        // the converter oracle's sign source (forward_parity.py) draws the same values
        assert_eq!(signs_named(7, "su:a", 8), vec![-1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0]);
        assert!(s.iter().all(|v| *v == 1.0 || *v == -1.0));
        let neg = s.iter().filter(|v| **v < 0.0).count();
        assert!((1848..2248).contains(&neg), "{neg}");
    }
}
