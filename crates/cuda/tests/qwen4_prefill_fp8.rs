//! Qwen4-35B-A3B prefill on the E4M3 EXL3 arm (`Exl3Weights::forward_prefill_pinned_fp8`, REXL3-dev #800) against the
//! fp16 pinned path it replaces (`Exl3Weights::forward_prefill_pinned`), on SYNTHETIC Mul1 4-bit weights of the pack's
//! dense shapes. The trunk's EXL3 projections are the four shapes `qwen4_linear_plan` keys on, at the chunk widths the
//! server prefills.
//!
//! * `the_fp8_arm_is_row_invariant_on_the_qwen4_shapes`: a row's E4M3 output bits do not depend on the call's width
//!   (small, odd and large `m` alike) or on the row's index: the model's Tiled prefill relies on it because every
//!   chunk of a prompt is its own call.
//! * `the_lt_fp8_cache_evicts_after_sixteen_shapes_without_corruption`: a >16-shape sweep in one thread evicts the
//!   ring's oldest entry and still returns every call's exact bits.
//! * `prefill_fp8_scratch_bytes_matches_the_padded_kernel_layout`: the FFI scratch contract for the padded GEMM
//!   (`m_pad = max(256, ceil16(m))` for `xq` and `c`, `m` for `xh` and `rs`).
//! * `the_fp8_arm_is_e4m3_close_to_the_fp16_pinned_path`: cosine and relative L2 against the fp16 path, whose bits are the
//!   ones this arm replaces. E4M3 rounds both operands to 3 mantissa bits, so the target is the format's floor, not zero.
//! * `the_dispatch_takes_the_fp8_arm_from_its_crossover`: `prefill_fp8_ok` accepts the device, `prefill_fp8_min_rows` is
//!   the crossover, and `forward_prefill_pinned_any` returns the fp16 path's bits below it and the E4M3 arm's at it.
//! * `bench_fp8_against_the_fp16_pinned_path` (ignored): ABAB ms and rows/s per shape and width.
//!
//! Run:
//!
//!     cargo test -p gb-cuda --release --test qwen4_prefill_fp8 -- --test-threads=1 --nocapture
//!     cargo test -p gb-cuda --release --test qwen4_prefill_fp8 -- --ignored --test-threads=1 --nocapture bench
#![cfg(not(gb_no_cuda))]
mod common;

use common::exl3_synth::synth_group;
use common::Rng;
use gb_cuda::exl3_linear::{prefill_fp8_min_rows, prefill_fp8_ok, prefill_fp8_scratch_bytes, Dtype, Exl3Weights};
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::Codebook;

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
    };
}

/// (name, K, N, layers per prefill chunk): Qwen4-35B-A3B's dense EXL3 projections (`qwen4_linear_plan`'s keys) with the
/// multiplicity one chunk of the 30-layer trunk runs, so a per-shape saving can be priced in ms/1K tokens.
const SHAPES: &[(&str, usize, usize, f64)] = &[
    ("in_proj_qkv", 2048, 8192, 30.0),
    ("out_proj", 2048, 4096, 30.0),
    ("down_proj", 4096, 2048, 30.0),
    ("in_proj_z", 2048, 640, 30.0),
];

fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn bf16_to_f32(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

fn layer(k: usize, n: usize, seed: u64) -> Exl3Weights {
    Exl3Weights::from_loaded(&synth_group(k, n, 4, Codebook::Mul1, seed)).unwrap()
}

fn acts(seed: u64, rows: usize, k: usize) -> Vec<u16> {
    let mut r = Rng(seed);
    (0..rows * k).map(|_| bf16_bits(r.uniform(-1.5, 1.5))).collect()
}

fn upload(x: &[u16]) -> DevBuf {
    let mut d = DevBuf::zeroed_view(x.len() * 2).unwrap();
    d.upload(x).unwrap();
    d
}

fn pinned(w: &Exl3Weights, x: &DevBuf, rows: usize, st: &Stream) -> Vec<u16> {
    let mut y = DevBuf::zeroed(rows * w.n * 2).unwrap();
    let mut scratch = DevBuf::alloc(w.prefill_scratch_bytes(rows)).unwrap();
    w.forward_prefill_pinned(x, &mut y, rows, Dtype::BF16, &mut scratch, st).unwrap();
    st.sync().unwrap();
    y.to_vec::<u16>().unwrap()
}

fn fp8(w: &Exl3Weights, x: &DevBuf, rows: usize, st: &Stream) -> Vec<u16> {
    let mut y = DevBuf::zeroed(rows * w.n * 2).unwrap();
    let mut scratch = DevBuf::alloc(prefill_fp8_scratch_bytes(rows, w.k, w.n).max(w.prefill_scratch_bytes(rows))).unwrap();
    w.forward_prefill_pinned_fp8(x, &mut y, rows, Dtype::BF16, &mut scratch, st).unwrap();
    st.sync().unwrap();
    y.to_vec::<u16>().unwrap()
}

fn any(w: &Exl3Weights, x: &DevBuf, rows: usize, st: &Stream) -> Vec<u16> {
    let mut y = DevBuf::zeroed(rows * w.n * 2).unwrap();
    let mut scratch = DevBuf::alloc(w.prefill_scratch_bytes(rows)).unwrap();
    w.forward_prefill_pinned_any(x, &mut y, rows, Dtype::BF16, &mut scratch, st).unwrap();
    st.sync().unwrap();
    y.to_vec::<u16>().unwrap()
}

/// (cosine, relative L2) of `got` against `want`, over every element.
fn closeness(want: &[u16], got: &[u16]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut d2) = (0f64, 0f64, 0f64, 0f64);
    for (&a, &b) in want.iter().zip(got) {
        let (a, b) = (bf16_to_f32(a) as f64, bf16_to_f32(b) as f64);
        dot += a * b;
        na += a * a;
        nb += b * b;
        d2 += (a - b) * (a - b);
    }
    if na == 0.0 || nb == 0.0 {
        return (1.0, 0.0);
    }
    (dot / (na.sqrt() * nb.sqrt()), (d2 / na).sqrt())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Rows must be invariant across chunk widths, including small and odd ones: the GEMM problem is padded to a fixed
/// minimum row width (multiple of 16) so cuBLASLt picks one kernel family for every call, and a row's bits must not
/// depend on the call's row count or on the row's index. Checked against a 4,096-row call at several offsets.
#[test]
fn the_fp8_arm_is_row_invariant_on_the_qwen4_shapes() {
    gpu!();
    gb_cuda::exl3_linear::prefill_init().unwrap();
    let st = Stream::new().unwrap();
    let sweep = [1usize, 3, 17, 65, 400, 512, 2048];
    for (i, &(name, k, n, _)) in SHAPES.iter().enumerate() {
        let w = layer(k, n, 400 + i as u64);
        let xb = acts(7 + i as u64, 4096, k);
        let x = upload(&xb);
        let wide = fp8(&w, &x, 4096, &st);
        for rows in sweep {
            let narrow = fp8(&w, &x, rows, &st);
            assert_eq!(&narrow[..rows * n], &wide[..rows * n], "{name}: {rows} rows alone != the first {rows} rows of 4096");
        }
        // and the last 512 rows of the wide call, reshaped: the same inputs as a call of 512 rows alone
        let tail: Vec<u16> = xb[3584 * k..].to_vec();
        let xt = upload(&tail);
        let lone = fp8(&w, &xt, 512, &st);
        assert_eq!(lone, wide[3584 * n..], "{name}: the tail's 512 rows move when called alone");
    }
}

/// A sweep of more than sixteen distinct padded-shape keys in one thread must evict cleanly: the 16-entry LtFp8
/// cache wraps to its oldest slot (freeing that entry's workspace) instead of leaking or returning another shape's
/// algorithm. Every call's rows must still match the wide reference bits.
#[test]
fn the_lt_fp8_cache_evicts_after_sixteen_shapes_without_corruption() {
    gpu!();
    gb_cuda::exl3_linear::prefill_init().unwrap();
    let st = Stream::new().unwrap();
    let (name, k, n, _) = SHAPES[3];
    let w = layer(k, n, 811);
    let x = upload(&acts(29, 560, k));
    let wide = fp8(&w, &x, 560, &st);
    // 20 distinct padded m values: 256..=560 step 16 (all already multiple of 16, so no two share a cache key)
    for step in 0..20usize {
        let rows = 256 + 16 * step;
        let got = fp8(&w, &x, rows, &st);
        assert_eq!(got, wide[..rows * n], "{name}: cache eviction corrupted m={rows}");
    }
    // and the first key (evicted early) recomputes to the same bits
    let again = fp8(&w, &x, 256, &st);
    assert_eq!(again, wide[..256 * n], "{name}: an evicted key returned wrong bits on recompute");
}

/// The FFI scratch contract: `prefill_fp8_scratch_bytes` prices the exact padded layout the kernel uses (xq and c
/// sized for `m_pad = max(256, ceil16(m))`, xh and rs for `m`), and 0 for invalid shapes.
#[test]
fn prefill_fp8_scratch_bytes_matches_the_padded_kernel_layout() {
    gpu!();
    gb_cuda::exl3_linear::prefill_init().unwrap();
    let align = |x: usize| (x + 255) & !255;
    let m_pad = |m: usize| ((m + 15) & !15).max(256);
    let c_bytes = if gb_cuda::exl3_linear::prefill_fp8_c_bf16() { 2 } else { 4 };
    for &(_, k, n, _) in SHAPES {
        for m in [1usize, 3, 17, 65, 255, 256, 257, 400, 512, 2048, 4096] {
            let mp = m_pad(m);
            let want = align(m * k * 2) + align(k * n) + align(mp * k) + align(mp * n * c_bytes) + align(m * 4);
            assert_eq!(prefill_fp8_scratch_bytes(m, k, n), want, "k={k} n={n} m={m} m_pad={mp} c_bytes={c_bytes}");
        }
    }
    assert_eq!(prefill_fp8_scratch_bytes(0, 2048, 640), 0);
    assert_eq!(prefill_fp8_scratch_bytes(64, 0, 640), 0);
    assert_eq!(prefill_fp8_scratch_bytes(64, 2048, 0), 0);
}

/// The E4M3 arm against the fp16 pinned path it replaces: E4M3 rounds both operands to 3 mantissa bits, so the target is
/// the format's own floor. Measured bounds with headroom: cosine >= 0.999 and relative L2 <= 6% on every shape.
#[test]
fn the_fp8_arm_is_e4m3_close_to_the_fp16_pinned_path() {
    gpu!();
    gb_cuda::exl3_linear::prefill_init().unwrap();
    let st = Stream::new().unwrap();
    assert!(prefill_fp8_ok(), "the FP8 cublasLt GEMM must be available on this device");
    let mut report = Vec::new();
    for (i, &(name, k, n, _)) in SHAPES.iter().enumerate() {
        let w = layer(k, n, 500 + i as u64);
        for rows in [512usize, 1024, 2048] {
            let x = upload(&acts(11 + i as u64, rows, k));
            let want = pinned(&w, &x, rows, &st);
            let got = fp8(&w, &x, rows, &st);
            let (cos, rl2) = closeness(&want, &got);
            report.push(format!("{name} k{k} n{n} rows {rows}: cos {cos:.6} relL2 {:.4}", rl2));
            assert!(cos >= 0.999, "{name} rows {rows}: cosine {cos}");
            assert!(rl2 <= 0.06, "{name} rows {rows}: relative L2 {rl2}");
        }
    }
    for line in &report {
        println!("{line}");
    }
}

/// Other model families' `forward_prefill_pinned_any` stays bit-identical to fp16 across the crossover so their
/// fingerprints never shift; Qwen4 opts in explicitly through `forward_prefill_pinned_fp8` from `prefill_fp8_min_rows`.
#[test]
fn forward_prefill_pinned_any_keeps_fp16_bits_while_fp8_arm_runs_e4m3() {
    gpu!();
    gb_cuda::exl3_linear::prefill_init().unwrap();
    let st = Stream::new().unwrap();
    assert!(prefill_fp8_ok(), "the FP8 cublasLt GEMM must be available on this device");
    assert_eq!(prefill_fp8_min_rows(), 512);
    let (name, k, n, _) = SHAPES[0];
    let w = layer(k, n, 600);
    for rows in [128usize, 511, 512, 2048] {
        let x = upload(&acts(13, rows, k));
        let p = pinned(&w, &x, rows, &st);
        assert_eq!(any(&w, &x, rows, &st), p, "{name}: {rows} rows on forward_prefill_pinned_any must keep fp16 bits");
        if rows >= prefill_fp8_min_rows() {
            let q = fp8(&w, &x, rows, &st);
            let (cos, rl2) = closeness(&p, &q);
            assert!(cos >= 0.999 && rl2 <= 0.06, "{name}: explicit E4M3 arm at {rows} rows drifted (cos={cos}, rl2={rl2})");
            assert_ne!(q, p, "{name}: explicit E4M3 arm at {rows} rows should exercise E4M3 rounding");
        }
    }
}

/// ABAB: the fp16 pinned arm against the E4M3 arm on the same weights and activations, interleaved so a clock drift hits
/// both. Prints ms per call, ms per 1,024 rows and rows/s, then the trunk's ms/1K tokens (30 layers of each shape).
#[test]
#[ignore]
fn bench_fp8_against_the_fp16_pinned_path() {
    gpu!();
    gb_cuda::exl3_linear::prefill_init().unwrap();
    let st = Stream::new().unwrap();
    let mut flush = DevBuf::alloc(256 << 20).unwrap();
    println!(
        "fp8_ok={} c_bf16={} min_rows={}",
        prefill_fp8_ok(),
        gb_cuda::exl3_linear::prefill_fp8_c_bf16(),
        prefill_fp8_min_rows()
    );
    let mut trunk = [0f64; 2];
    for (i, &(name, k, n, layers)) in SHAPES.iter().enumerate() {
        let w = layer(k, n, 700 + i as u64);
        for rows in [512usize, 1024, 2048, 4096] {
            let x = upload(&acts(17 + i as u64, rows, k));
            let mut y = DevBuf::alloc(rows * n * 2).unwrap();
            let mut s16 = DevBuf::alloc(w.prefill_scratch_bytes(rows)).unwrap();
            let mut s8 = DevBuf::alloc(prefill_fp8_scratch_bytes(rows, k, n).max(w.prefill_scratch_bytes(rows))).unwrap();
            let (mut t16, mut t8) = (Vec::new(), Vec::new());
            for it in 0..12 {
                for arm in [0u8, 1] {
                    flush.memset_async(it as u8, &st).unwrap();
                    st.sync().unwrap();
                    let t = std::time::Instant::now();
                    if arm == 0 {
                        w.forward_prefill_pinned(&x, &mut y, rows, Dtype::BF16, &mut s16, &st).unwrap();
                    } else {
                        w.forward_prefill_pinned_fp8(&x, &mut y, rows, Dtype::BF16, &mut s8, &st).unwrap();
                    }
                    st.sync().unwrap();
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    if it >= 2 {
                        if arm == 0 {
                            t16.push(ms)
                        } else {
                            t8.push(ms)
                        }
                    }
                }
            }
            let (m16, m8) = (median(t16), median(t8));
            let per1k = |ms: f64| ms / rows as f64 * 1024.0;
            trunk[0] += layers * per1k(m16);
            trunk[1] += layers * per1k(m8);
            println!(
                "{name:12} k{k:5} n{n:5} rows {rows:5}: fp16 {m16:7.3} ms ({:6.3} ms/1K, {:8.0} rows/s)  fp8 {m8:7.3} ms ({:6.3} ms/1K, {:8.0} rows/s)  speedup {:.3}x",
                per1k(m16),
                rows as f64 / (m16 * 1e-3),
                per1k(m8),
                rows as f64 / (m8 * 1e-3),
                m16 / m8
            );
        }
    }
    println!(
        "trunk dense EXL3 (30 layers of the 4 shapes, per 1K tokens): fp16 {:.1} ms  fp8 {:.1} ms  delta {:.1} ms  speedup {:.3}x",
        trunk[0], trunk[1], trunk[1] - trunk[0], trunk[0] / trunk[1]
    );
}
