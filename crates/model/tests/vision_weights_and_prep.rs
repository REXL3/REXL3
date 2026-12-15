//! Vision weights and preprocessing: the streamed EXL3 and dense loader against the full-buffer decode, the host peak of a stream of
//! linears, the vision math against verbatim copies of the sources it replaces, and the Inkling-2 preprocessing through the
//! `ImagePreprocessor` trait and the cache key the server builds from it.
//!
//! The peak measurements count the bytes this test thread holds (a counting global allocator with thread-local totals), so the other
//! tests of this binary, which run on their own threads, do not move them.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use gb_exl3::{Bits, Codebook};
use gb_model::error::ModelError;
use gb_model::vision_math::{self, Axis, YarnParams};
use gb_model::vision_weights::{stream_linears, Exl3Tensor, HalfDtype, RawLinear, VisionWeightStreamer};
use gb_vision::inkling2::{interpolate_posemb, Inkling2Preprocessing, INKLING2_PATCH_DIM};
use gb_vision::key::{fnv1a64, PreprocessKey};
use gb_vision::posemb::INKLING2_POSEMB_SIDE;
use gb_vision::preprocessor::ImagePreprocessor;
use gb_vision::Rgb;

// ---------------------------------------------------------------------------------------------------------------------------------------
// The counting allocator: live bytes and their peak, per thread.

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

struct Counting;

#[inline]
fn track(delta: isize) {
    LIVE.with(|live| {
        let now = live.get() + delta;
        live.set(now);
        PEAK.with(|peak| {
            if now > peak.get() {
                peak.set(now);
            }
        });
    });
}

// SAFETY: every call forwards to the system allocator with the same arguments; the bookkeeping is thread-local and allocation-free.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            track(layout.size() as isize);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        track(-(layout.size() as isize));
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            track(new_size as isize - layout.size() as isize);
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The bytes this thread holds above its level at the call, at their peak while `f` runs, and `f`'s result.
fn peak_extra<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let base = LIVE.with(|l| l.get());
    PEAK.with(|p| p.set(base));
    let r = f();
    let peak = PEAK.with(|p| p.get());
    (r, (peak - base).max(0) as usize)
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Synthetic checkpoints: any trellis word pattern decodes to a valid weight, so random words stand in for a quantised tensor.

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// xorshift64*
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn scales(r: &mut Rng, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let m = 0.5 + r.unit();
            if r.next_u64() & 1 == 1 {
                -m
            } else {
                m
            }
        })
        .collect()
}

fn synth_exl3(seed: u64, bits: Bits, kt: usize, nt: usize, codebook: Codebook) -> Exl3Tensor {
    let mut r = Rng::new(seed);
    let trellis = (0..kt * nt * bits.tile_words()).map(|_| r.next_u64() as u16 as i16).collect();
    let suh = scales(&mut r, 16 * kt);
    let svh = scales(&mut r, 16 * nt);
    Exl3Tensor { bits, codebook, kt, nt, trellis, suh, svh }
}

/// The full-buffer reference: `gb_exl3::decode_weight` of the whole layer, transposed to the checkpoint's `[out, in]` and converted to fp16.
fn full_buffer_fp16(t: &Exl3Tensor, out: usize, inp: usize) -> Vec<u16> {
    let table = gb_exl3::codebook(t.codebook);
    let w = gb_exl3::decode_weight(&t.trellis, t.kt, t.nt, t.bits, &table, &t.suh, &t.svh);
    let n = 16 * t.nt;
    let mut fp16 = vec![0u16; out * inp];
    for row in 0..out {
        for k in 0..inp {
            fp16[row * inp + k] = gb_exl3::f16::f64_to_f16(w[k * n + row]);
        }
    }
    fp16
}

fn streamed_one(t: &Exl3Tensor, out: usize, inp: usize) -> Vec<u16> {
    let mut s = VisionWeightStreamer::new();
    let raw = RawLinear::Exl3 { name: "t".into(), out, inp, tensor: t.clone() };
    s.decode(&raw).expect("a well-formed EXL3 linear decodes").fp16.to_vec()
}

fn digest(words: &[u16], seed: u64) -> u64 {
    let bytes = words.iter().flat_map(|w| w.to_le_bytes());
    bytes.fold(seed, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// The loader against the full-buffer decode.

#[test]
fn every_exl3_width_streams_to_the_bits_of_the_full_decode_at_full_and_cropped_sizes() {
    // 1 to 8 bits, the half widths included: `Bits` doubled
    let widths = [2u8, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16];
    for (i, &twice) in widths.iter().enumerate() {
        let bits = Bits::from_twice(twice).expect("a width the EXL3 format writes");
        let codebook = Codebook::ALL[i % 3];
        // the padded layer is [in 256, out 384]; the active sizes are the whole layer, a cropped one, and one 128-column strip
        let t = synth_exl3(1000 + i as u64, bits, 16, 24, codebook);
        for (out, inp) in [(384usize, 256usize), (300, 200), (128, 128)] {
            assert_eq!(
                streamed_one(&t, out, inp),
                full_buffer_fp16(&t, out, inp),
                "{} bits ({codebook:?}), [out {out}, in {inp}]",
                bits.as_f64()
            );
        }
    }
}

#[test]
fn a_dense_tensor_converts_exactly_and_is_reported() {
    // bf16: 1.0, -2.0, 0.5 and 0.0 (a 2 x 2 linear); f16 carries the same values as its own bits
    let bf = vec![0x3F80u16, 0xC000, 0x3F00, 0x0000];
    let f16_in = vec![0x3C00u16, 0xC000, 0x3800, 0x0000];
    let want = vec![0x3C00u16, 0xC000, 0x3800, 0x0000];
    let mut s = VisionWeightStreamer::new();
    let got = s
        .decode(&RawLinear::Dense { name: "bf".into(), out: 2, inp: 2, dtype: HalfDtype::Bf16, bits: bf })
        .unwrap()
        .fp16
        .to_vec();
    assert_eq!(got, want);
    let got = s
        .decode(&RawLinear::Dense { name: "f16".into(), out: 2, inp: 2, dtype: HalfDtype::F16, bits: f16_in })
        .unwrap()
        .fp16
        .to_vec();
    assert_eq!(got, want);
    assert_eq!(s.report().tensors, 2);
    assert_eq!(s.report().elements, 8);

    // a bf16 value below 2^-14 is an fp16 subnormal: 2^-15 is 512 * 2^-24, bits 0x0200
    let mut s = VisionWeightStreamer::new();
    let tiny = RawLinear::Dense { name: "tiny".into(), out: 1, inp: 1, dtype: HalfDtype::Bf16, bits: vec![0x3800] };
    let sub = s.decode(&tiny).unwrap();
    assert_eq!(sub.fp16, &[0x0200]);
    assert_eq!(s.report().subnormal, 1);

    // a bf16 value beyond fp16's range (69632) is refused by name, not loaded as infinity
    let mut s = VisionWeightStreamer::new();
    let err = s
        .decode(&RawLinear::Dense { name: "huge".into(), out: 1, inp: 1, dtype: HalfDtype::Bf16, bits: vec![0x4788] })
        .unwrap_err();
    match err {
        ModelError::Config(msg) => assert!(msg.contains("huge") && msg.contains("beyond fp16's range"), "{msg}"),
        other => panic!("want a config refusal, got {other:?}"),
    }
}

#[test]
fn malformed_linears_are_refused_not_panicked() {
    let bits = Bits::from_twice(8).unwrap();
    let t = synth_exl3(5, bits, 8, 8, Codebook::Mcg); // K = N = 128
    let mut s = VisionWeightStreamer::new();
    // more output rows than the padded layer
    let too_big = RawLinear::Exl3 { name: "a".into(), out: 129, inp: 64, tensor: t.clone() };
    assert!(matches!(s.decode(&too_big), Err(ModelError::Config(_))));
    // a trellis of the wrong length
    let mut short = t.clone();
    short.trellis.pop();
    assert!(matches!(s.decode(&RawLinear::Exl3 { name: "b".into(), out: 8, inp: 8, tensor: short }), Err(ModelError::Config(_))));
    // a dense tensor of the wrong length
    assert!(matches!(
        s.decode(&RawLinear::Dense { name: "c".into(), out: 2, inp: 3, dtype: HalfDtype::F16, bits: vec![0; 5] }),
        Err(ModelError::Config(_))
    ));
}

#[test]
fn a_stream_of_170_linears_holds_one_tensor_at_a_time_and_matches_the_full_buffer() {
    const N: usize = 170;
    let bits = Bits::from_twice(8).unwrap(); // 4 bits
    let linear = |i: usize| -> Result<RawLinear, ModelError> {
        Ok(RawLinear::Exl3 {
            name: format!("blocks.{i}.linear"),
            out: 256,
            inp: 256,
            tensor: synth_exl3(7 + i as u64, bits, 16, 16, Codebook::ALL[i % 3]),
        })
    };

    // streamed: each decoded linear is folded into a digest and dropped before the next raw linear is read
    let (streamed, peak) = peak_extra(|| {
        let mut s = VisionWeightStreamer::new();
        let mut d = 0xcbf2_9ce4_8422_2325u64;
        let report = stream_linears(&mut s, (0..N).map(linear), |view| {
            d = digest(view.fp16, d);
            Ok(())
        })
        .unwrap();
        (d, report)
    });

    // the same stream three linears long (one per codebook, so the same tables are built): the peak is one linear's worth, so it is the same
    let (_, peak_three) = peak_extra(|| {
        let mut s = VisionWeightStreamer::new();
        stream_linears(&mut s, (0..3).map(linear), |_| Ok(())).unwrap()
    });
    assert_eq!(peak, peak_three, "the host peak must not grow with the number of linears");
    assert!(peak < 1 << 20, "streamed peak {peak} bytes");
    assert_eq!(streamed.1.tensors, N);

    // the full-buffer path, for contrast and for parity: every decoded linear kept until the end
    let (kept, peak_full) = peak_extra(|| {
        let mut s = VisionWeightStreamer::new();
        let mut kept: Vec<Vec<u16>> = Vec::with_capacity(N);
        for raw in (0..N).map(linear) {
            let raw = raw.unwrap();
            kept.push(s.decode(&raw).unwrap().fp16.to_vec());
        }
        kept
    });
    assert!(peak_full > 20 * peak, "full-buffer peak {peak_full} vs streamed {peak}");
    let full_digest = kept.iter().fold(0xcbf2_9ce4_8422_2325u64, |d, v| digest(v, d));
    assert_eq!(full_digest, streamed.0, "every streamed linear equals its full-buffer copy");
    eprintln!("stream of {N} linears: streamed peak {peak} B, full-buffer peak {peak_full} B");
}

#[test]
fn a_real_sized_vision_linear_decodes_inside_128_mib_and_matches_the_full_decode() {
    // a MiniCPM-V-sized MLP projection: 4608 outputs from 1152 inputs, 4 bits
    let bits = Bits::from_twice(8).unwrap();
    let t = synth_exl3(99, bits, 72, 288, Codebook::Inst3);
    let (fp16, peak) = peak_extra(|| streamed_one(&t, 4608, 1152));
    assert!(peak < 128 << 20, "peak {peak} bytes for one linear");
    assert_eq!(fp16, full_buffer_fp16(&t, 4608, 1152));
    eprintln!("one 4608 x 1152 EXL3 linear: peak {peak} B (output {} B)", fp16.len() * 2);
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Vision math against verbatim copies of the sources it replaces.

/// The Air-VL tower's erf, verbatim (`erf`, `erfc_tail`, `gelu_erf`).
mod air_vl_oracle {
    pub fn erf(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.abs() < 2.0 {
            // the series is odd in x: the sign travels in `term` and `sum`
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

    fn erfc_tail(x: f64) -> f64 {
        let mut e = x;
        for k in (1..=200).rev() {
            e = x + (k as f64 / 2.0) / e;
        }
        (-x * x).exp() / std::f64::consts::PI.sqrt() / e
    }

    pub fn gelu_erf(x: f32) -> f32 {
        (0.5 * x as f64 * (1.0 + erf(x as f64 / std::f64::consts::SQRT_2))) as f32
    }
}

/// The Ling-3.2 host reference's erf, verbatim (`erf_f64`).
mod ling32_oracle {
    pub fn erf_f64(x: f64) -> f64 {
        if x.abs() < 3.0 {
            let x2 = x * x;
            let mut t = x; // x^(2n+1) / n!
            let mut sum = 0.0f64;
            for n in 0..200u32 {
                let term = t / (2 * n + 1) as f64;
                sum += if n % 2 == 0 { term } else { -term };
                if term.abs() < 1e-18 {
                    break;
                }
                t *= x2 / (n + 1) as f64;
            }
            return sum * 2.0 / std::f64::consts::PI.sqrt();
        }
        let ax = x.abs();
        let mut f = ax;
        for k in (1..=60).rev() {
            f = ax + (k as f64 / 2.0) / f;
        }
        let erfc = (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * f);
        x.signum() * (1.0 - erfc)
    }
}

/// Inkling-2's erf, verbatim: Abramowitz and Stegun 7.1.26 (|error| < 1.5e-7).
mod inkling_oracle {
    pub fn erf(x: f64) -> f64 {
        let s = x.signum();
        let a = x.abs();
        let t = 1.0 / (1.0 + 0.327_591_1 * a);
        let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592) * t;
        s * (1.0 - poly * (-a * a).exp())
    }
}

/// The Air-VL YaRN inverse frequencies, verbatim: the `truncate` flag, no mscale.
struct Air502Yarn {
    factor: f64,
    original_max_position_embeddings: usize,
    beta_fast: f64,
    beta_slow: f64,
    truncate: bool,
}

fn air_vl_yarn(dim: usize, base: f64, y: &Air502Yarn) -> (Vec<f64>, f64) {
    use std::f64::consts::PI;
    let correction_dim =
        |rot: f64| dim as f64 * (y.original_max_position_embeddings as f64 / (rot * 2.0 * PI)).ln() / (2.0 * base.ln());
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
            let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let extrap = 1.0 - ramp;
            (1.0 / (y.factor * pos_freq)) * (1.0 - extrap) + (1.0 / pos_freq) * extrap
        })
        .collect();
    let attention = if y.factor <= 1.0 { 1.0 } else { 0.1 * y.factor.ln() + 1.0 };
    (inv, attention)
}

/// The Ling-3.2 YaRN inverse frequencies, verbatim: always truncates, with the mscale pair.
struct Ling32Yarn {
    factor: f64,
    original_max_position_embeddings: usize,
    beta_fast: f64,
    beta_slow: f64,
    mscale: Option<f64>,
    mscale_all_dim: Option<f64>,
}

fn ling32_get_mscale(factor: f64, mscale: f64) -> f64 {
    if factor <= 1.0 {
        1.0
    } else {
        0.1 * mscale * factor.ln() + 1.0
    }
}

fn ling32_yarn(dim: usize, base: f64, y: &Ling32Yarn) -> (Vec<f64>, f64) {
    let find_correction_dim = |rot: f64| {
        (dim as f64 * (y.original_max_position_embeddings as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln())
    };
    let low = find_correction_dim(y.beta_fast).floor().max(0.0);
    let high = find_correction_dim(y.beta_slow).ceil().min((dim - 1) as f64);
    let high = if low == high { high + 0.001 } else { high };
    let half = dim / 2;
    let inv = (0..half)
        .map(|i| {
            let pos_freq = base.powf((2 * i) as f64 / dim as f64);
            let extrap = 1.0 / pos_freq;
            let interp = 1.0 / (y.factor * pos_freq);
            let ramp = (((i as f64) - low) / (high - low)).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            interp * (1.0 - extrap_factor) + extrap * extrap_factor
        })
        .collect();
    let attention = match (y.mscale, y.mscale_all_dim) {
        (Some(m), Some(d)) if m != 0.0 && d != 0.0 => ling32_get_mscale(y.factor, m) / ling32_get_mscale(y.factor, d),
        _ => ling32_get_mscale(y.factor, 1.0),
    };
    (inv, attention)
}

/// The Air-VL `apply_video_rope` layout, verbatim.
fn air_vl_apply_video_rope(rows: &[Vec<f64>; 3], mrope_section: [usize; 3]) -> Vec<f64> {
    let [t, h, w] = mrope_section;
    let mut section = vec![t, h + w, t, h + w];
    section.reverse(); // [H+W, T, H+W, T]
    let mut out = Vec::with_capacity(64);
    let mut index = 0usize;
    for (i, &sec) in section.iter().enumerate() {
        if i % 2 == 0 {
            for j in 0..sec {
                let row = if j % 2 == 0 { 1 } else { 2 };
                out.push(rows[row][index]);
                index += 1;
            }
        } else {
            out.extend_from_slice(&rows[0][index..index + sec]);
            index += sec;
        }
    }
    out
}

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[test]
fn erf_is_the_air_vl_copy_bit_for_bit() {
    let mut xs: Vec<f64> = (-9216..=9216).map(|k| k as f64 / 1024.0).collect();
    xs.extend([
        0.0,
        -0.0,
        1e-300,
        -1e-300,
        1e-8,
        1.0,
        -1.0,
        1.999_999_9,
        2.0,
        -2.0,
        2.000_000_1,
        5.5,
        -5.5,
        6.0,
        26.0,
        27.0,
        -30.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MIN_POSITIVE,
    ]);
    for &x in &xs {
        assert!(
            same_bits(vision_math::erf(x), air_vl_oracle::erf(x)),
            "erf({x:e}): {:e} vs {:e}",
            vision_math::erf(x),
            air_vl_oracle::erf(x)
        );
    }
    let gs: Vec<f32> = (-4096..=4096).map(|k| k as f32 / 512.0).collect();
    for &x in &gs {
        assert_eq!(vision_math::gelu_erf(x).to_bits(), air_vl_oracle::gelu_erf(x).to_bits(), "gelu({x})");
    }
}

#[test]
fn erf_drift_against_the_other_two_copies_is_as_measured() {
    // the Ling-3.2 series to |x| = 3 agrees to about 1e-14 (6e-14 measured); Inkling's Abramowitz and Stegun 7.1.26 is within 1.5e-7
    let (mut worst_513, mut worst_ab) = (0f64, 0f64);
    for k in -6144..=6144 {
        let x = k as f64 / 1024.0;
        let ours = vision_math::erf(x);
        worst_513 = worst_513.max((ours - ling32_oracle::erf_f64(x)).abs());
        worst_ab = worst_ab.max((ours - inkling_oracle::erf(x)).abs());
    }
    eprintln!("erf drift: vs Ling-3.2 {worst_513:e}, vs Inkling A&S {worst_ab:e}");
    assert!(worst_513 < 1e-13, "vs Ling-3.2 {worst_513:e}");
    assert!(worst_ab < 1.5e-7, "vs Inkling A&S {worst_ab:e}");
}

#[test]
fn yarn_inv_freq_is_both_ropes_bit_for_bit() {
    let mut checked = 0usize;
    for dim in [32usize, 64, 128] {
        for base in [10_000.0f64, 500_000.0, 600_000.0] {
            for factor in [0.5f64, 1.0, 2.0, 4.0, 8.0, 32.0] {
                for orig in [4096usize, 8192, 32_768] {
                    for (beta_fast, beta_slow) in [(32.0f64, 1.0f64), (16.0, 4.0)] {
                        // Air-VL: the truncate flag, no mscale
                        for truncate in [true, false] {
                            let ours = vision_math::yarn_inv_freq(
                                dim,
                                base,
                                &YarnParams {
                                    factor,
                                    original_max_position_embeddings: orig,
                                    beta_fast,
                                    beta_slow,
                                    mscale: None,
                                    mscale_all_dim: None,
                                    truncate,
                                },
                            );
                            let theirs = air_vl_yarn(
                                dim,
                                base,
                                &Air502Yarn { factor, original_max_position_embeddings: orig, beta_fast, beta_slow, truncate },
                            );
                            assert_eq!(ours.0.len(), theirs.0.len());
                            for (a, b) in ours.0.iter().zip(&theirs.0) {
                                assert!(same_bits(*a, *b), "air-vl inv dim {dim} base {base} factor {factor}");
                            }
                            assert!(same_bits(ours.1, theirs.1), "air-vl attention dim {dim} factor {factor}");
                            checked += 1;
                        }
                        // Ling-3.2: always truncates, with the mscale pair (and without it)
                        for (mscale, mscale_all_dim) in
                            [(None, None), (Some(1.0), Some(0.0)), (Some(1.0), Some(1.0)), (Some(0.707), Some(1.0))]
                        {
                            let ours = vision_math::yarn_inv_freq(
                                dim,
                                base,
                                &YarnParams {
                                    factor,
                                    original_max_position_embeddings: orig,
                                    beta_fast,
                                    beta_slow,
                                    mscale,
                                    mscale_all_dim,
                                    truncate: true,
                                },
                            );
                            let theirs = ling32_yarn(
                                dim,
                                base,
                                &Ling32Yarn {
                                    factor,
                                    original_max_position_embeddings: orig,
                                    beta_fast,
                                    beta_slow,
                                    mscale,
                                    mscale_all_dim,
                                },
                            );
                            for (a, b) in ours.0.iter().zip(&theirs.0) {
                                assert!(
                                    same_bits(*a, *b),
                                    "ling-3.2 inv dim {dim} base {base} factor {factor} mscale {mscale:?}"
                                );
                            }
                            assert!(
                                same_bits(ours.1, theirs.1),
                                "ling-3.2 attention factor {factor} mscale {mscale:?}/{mscale_all_dim:?}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(checked, 3 * 3 * 6 * 3 * 2 * 6);
}

#[test]
fn mrope_pair_axes_is_the_blocked_layout_of_apply_video_rope() {
    for section in [[8usize, 12, 12], [4, 6, 6], [16, 8, 8], [3, 5, 2], [1, 1, 1]] {
        let s: usize = section.iter().sum();
        // row r holds the value r everywhere, so the rope's output entry is the axis it reads: T 0, H 1, W 2
        let rows: [Vec<f64>; 3] = [vec![0.0; 2 * s], vec![1.0; 2 * s], vec![2.0; 2 * s]];
        let out = air_vl_apply_video_rope(&rows, section);
        assert_eq!(out.len(), 2 * s);
        let axes = vision_math::mrope_pair_axes(section);
        assert_eq!(axes.len(), s);
        // the H and W pairs share one alternating block, so H and W have equal counts only when the sections are equal
        assert_eq!(axes.iter().filter(|a| **a == Axis::T).count(), section[0], "{section:?}");
        assert_eq!(axes.iter().filter(|a| **a != Axis::T).count(), section[1] + section[2], "{section:?}");
        if section[1] == section[2] {
            assert_eq!(axes.iter().filter(|a| **a == Axis::H).count(), section[1], "{section:?}");
        }
        for (i, &got) in out.iter().enumerate() {
            let want = match axes[i % s] {
                Axis::T => 0.0,
                Axis::H => 1.0,
                Axis::W => 2.0,
            };
            assert_eq!(got, want, "section {section:?}, entry {i}");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Preprocessing through the trait, and the cache key the server builds from it.

fn an_image(width: usize, height: usize) -> Rgb {
    Rgb { width, height, data: (0..width * height * 3).map(|i| (i * 31 % 256) as u8).collect() }
}

#[test]
fn inkling_preprocessing_runs_through_the_trait_and_keys_the_cache_by_its_identity() {
    let pp = Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 1024).unwrap();
    let dynpp: &dyn ImagePreprocessor = &pp;
    let img = an_image(81, 79);
    let plan = dynpp.plan(img.width, img.height).unwrap();
    assert_eq!((plan.canvas, plan.grid, plan.tokens), ((120, 80), (1, 4, 6), 6), "ceil(79/40) x ceil(81/40) cells");
    let out = dynpp.preprocess(&img).unwrap();
    assert_eq!(out.size, plan.canvas);
    assert_eq!(out.n_patches(), 4 * plan.tokens);
    assert_eq!(out.patches.len(), out.n_patches() * INKLING2_PATCH_DIM);

    // the server's key: the pixel hash of the padded canvas, mixed with the preprocessing key (`sched::image_content_hash`)
    let key = |p: &dyn ImagePreprocessor| {
        gb_sched::image_content_hash(out.pixel_hash, out.size.0 as u32, out.size.1 as u32, PreprocessKey::of(p).get())
    };
    let same = Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 1024).unwrap();
    assert_eq!(key(dynpp), key(&same), "an identical preprocessing shares the cache entry");
    let smaller_budget = Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 512).unwrap();
    assert_ne!(key(dynpp), key(&smaller_budget), "a different token budget is a different entry");
    let other_image = an_image(81, 80);
    let other = dynpp.preprocess(&other_image).unwrap();
    assert_ne!(other.pixel_hash, out.pixel_hash, "different pixels are a different hash");
}

#[test]
fn the_posemb_of_a_patch_grid_is_the_table_resampled_in_f64() {
    let side = INKLING2_POSEMB_SIDE;
    let dim = 4;
    // a table that is a per-entry constant over each row of the grid: the resampled rows stay constant along x
    let table: Vec<f32> = (0..side * side * dim).map(|k| ((k / dim) / side) as f32).collect();
    let (rows, cols) = (52usize, 40usize);
    let out = interpolate_posemb(&table, dim, rows, cols);
    assert_eq!(out.len(), rows * cols * dim);
    for y in [0usize, 17, 51] {
        let first = out[(y * cols) * dim];
        for x in 0..cols {
            assert_eq!(out[(y * cols + x) * dim], first, "row {y}, column {x}: the table is constant along x");
        }
    }
    // and it is monotone in y, as the table is
    let at = |y: usize| out[(y * cols) * dim];
    assert!((0..rows - 1).all(|y| at(y) <= at(y + 1)));
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Keys: the published FNV vectors through the crate's one helper.

#[test]
fn the_preprocess_key_is_fnv1a_of_the_identity() {
    let pp = Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 1024).unwrap();
    assert_eq!(PreprocessKey::of(&pp).get(), fnv1a64(pp.id().as_bytes()));
    assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
}
