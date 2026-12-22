//! NemoChonk's routed experts (`src/nmc_moe.rs`; the fused first linear is `up_act_kernel` in `csrc/moe_prefill.cu`) on
//! synthetic experts of the model's shape: 768 -> 4096 -> 768, ten experts a row.
//!
//!     cargo test --release -p gb-cuda --test nmc_moe -- --test-threads=1
//!     cargo test --release -p gb-cuda --test nmc_moe bench_experts -- --ignored --nocapture
#![cfg(not(gb_no_cuda))]
mod common;

use common::exl3_synth::synth_group;
use common::*;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::nmc_ffn::{act, ActIn, ActMode};
use gb_cuda::nmc_moe::{Experts, Scratch};
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::Codebook;
use std::time::Instant;

const LATENT: usize = 768;
const HIDDEN: usize = 4096;
const TOPK: usize = 10;
const CLAMP: f32 = 16.0;

macro_rules! need_gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: not run");
            return;
        }
    };
}

fn dev<T: Copy>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}

/// fp32 to bf16 bits, round to nearest even (finite inputs).
fn bf(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn unit(r: &mut Rng) -> f32 {
    (r.next_u64() >> 40) as f32 / 16_777_216.0
}

/// `rows` latent rows as the layer sees them: bf16 values on an FP8-like spread of magnitudes.
fn random_z(r: &mut Rng, rows: usize) -> Vec<u16> {
    (0..rows * LATENT).map(|i| bf((unit(r) * 2.0 - 1.0) * [0.05f32, 0.5, 3.0][(i / LATENT) % 3])).collect()
}

/// Ten distinct experts a row; `hot` gives every row the same ten.
fn picks(r: &mut Rng, rows: usize, e: usize, hot: bool) -> Vec<i32> {
    let mut out = Vec::with_capacity(rows * TOPK);
    for _ in 0..rows {
        let mut all: Vec<i32> = (0..e as i32).collect();
        if !hot {
            for i in (1..all.len()).rev() {
                all.swap(i, (r.next_u64() % (i as u64 + 1)) as usize);
            }
        }
        out.extend_from_slice(&all[..TOPK]);
    }
    out
}

struct Layer {
    w1: Vec<Exl3Weights>,
    w2: Vec<Exl3Weights>,
}

fn layer(e: usize, bits1: usize, bits2: usize, cb: Codebook, seed: u64) -> Layer {
    let mk = |k, n, bits, tag: u64| -> Vec<Exl3Weights> {
        (0..e)
            .map(|x| Exl3Weights::from_loaded(&synth_group(k, n, bits, cb, seed * 1000 + tag * 100 + x as u64)).unwrap())
            .collect()
    };
    Layer { w1: mk(LATENT, HIDDEN, bits1, 1), w2: mk(HIDDEN, LATENT, bits2, 2) }
}

fn experts(l: &Layer) -> Experts {
    Experts::new(&l.w1.iter().collect::<Vec<_>>(), &l.w2.iter().collect::<Vec<_>>(), TOPK, CLAMP).unwrap()
}

fn run(x: &Experts, s: &mut Scratch, st: &Stream, z: &[u16], pick: &[i32]) -> Vec<f32> {
    let rows = pick.len() / TOPK;
    let mut y = DevBuf::zeroed(rows * TOPK * LATENT * 4).unwrap();
    x.run(&dev(z), Dtype::BF16, &dev(pick), rows, &mut y, s, st).unwrap();
    st.sync().unwrap();
    y.to_vec().unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn fnv(v: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in v.iter().flat_map(|x| x.to_bits().to_le_bytes()) {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

const SHAPES: [(usize, usize, Codebook); 3] = [(4, 4, Codebook::Mul1), (5, 4, Codebook::Mul1), (4, 5, Codebook::Mcg)];

/// The fused first linear equals the same steps as separate launches: the linear to fp32, the standalone activation kernel
/// (`nmc_ffn::act`, whose bits `tests/nmc_ffn.rs` pins against the host), the rotation, the second linear.
#[test]
fn fused_activation_equals_the_separate_launches_bit_for_bit() {
    need_gpu!();
    let st = Stream::new().unwrap();
    for (si, (b1, b2, cb)) in SHAPES.into_iter().enumerate() {
        let l = layer(24, b1, b2, cb, 11 + si as u64);
        let x = experts(&l);
        let mut s = Scratch::new(&x, 160).unwrap();
        let mut r = Rng(0x6e6d_0001 + si as u64);
        for (rows, hot) in [(1usize, false), (7, false), (40, true), (130, false)] {
            let z = random_z(&mut r, rows);
            let pick = picks(&mut r, rows, x.experts, hot);
            let fused = run(&x, &mut s, &st, &z, &pick);
            let p = rows * TOPK;
            let zp: Vec<u16> = (0..p).flat_map(|i| z[(i / TOPK) * LATENT..(i / TOPK + 1) * LATENT].to_vec()).collect();
            let (mut u, mut a) = (DevBuf::zeroed(p * HIDDEN * 4).unwrap(), DevBuf::zeroed(p * HIDDEN * 2).unwrap());
            let mut y = DevBuf::zeroed(p * LATENT * 4).unwrap();
            x.run_unfused(&dev(&zp), Dtype::BF16, &dev(&pick), rows, &mut u, &mut a, &mut y, &mut s, &st).unwrap();
            st.sync().unwrap();
            let want: Vec<f32> = y.to_vec().unwrap();
            assert!(want.iter().any(|v| *v != 0.0), "shape {si} rows {rows}: the reference is all zero");
            assert_eq!(bits(&fused), bits(&want), "shape {si} ({b1}, {b2} bits) rows {rows} hot {hot}");
        }
    }
}

/// A row's output does not depend on the rows beside it, on their number, or on how the experts' rows are grouped.
#[test]
fn rows_and_grouping_do_not_change_bits() {
    need_gpu!();
    let st = Stream::new().unwrap();
    for (si, (b1, b2, cb)) in SHAPES.into_iter().enumerate() {
        let l = layer(16, b1, b2, cb, 31 + si as u64);
        let x = experts(&l);
        let mut s = Scratch::new(&x, 300).unwrap();
        let mut r = Rng(0x6e6d_0002 + si as u64);
        for (rows, hot) in [(33usize, false), (70, true), (257, false)] {
            let z = random_z(&mut r, rows);
            let pick = picks(&mut r, rows, x.experts, hot);
            let all = run(&x, &mut s, &st, &z, &pick);
            let n = TOPK * LATENT;
            // one row at a time (the decode shape), then in uneven slices
            for t in (0..rows).step_by(if rows > 100 { 37 } else { 1 }) {
                let one = run(&x, &mut s, &st, &z[t * LATENT..(t + 1) * LATENT], &pick[t * TOPK..(t + 1) * TOPK]);
                assert_eq!(bits(&one), bits(&all[t * n..(t + 1) * n]), "shape {si} rows {rows} row {t} alone");
            }
            let mut t0 = 0;
            for len in [2usize, 5, 16, 17, 64, 200] {
                let t1 = (t0 + len).min(rows);
                if t1 == t0 {
                    break;
                }
                let part = run(&x, &mut s, &st, &z[t0 * LATENT..t1 * LATENT], &pick[t0 * TOPK..t1 * TOPK]);
                assert_eq!(bits(&part), bits(&all[t0 * n..t1 * n]), "shape {si} rows {rows} slice {t0}..{t1}");
                t0 = t1;
            }
        }
    }
}

/// Oracle: the engine's single-linear decode kernel for each linear (another kernel, another summation order), with the
/// standalone activation between them. The two orders differ in the last bits of the first linear's output, which can move a
/// value one step of the FP8 grid, so the comparison is numeric.
#[test]
fn chain_matches_the_single_linear_kernels_numerically() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let l = layer(12, 4, 4, Codebook::Mul1, 77);
    let x = experts(&l);
    let mut s = Scratch::new(&x, 8).unwrap();
    let mut r = Rng(0x6e6d_0003);
    let rows = 3;
    let z = random_z(&mut r, rows);
    let pick = picks(&mut r, rows, x.experts, false);
    let got = run(&x, &mut s, &st, &z, &pick);
    let mut want = Vec::with_capacity(got.len());
    for (p, e) in pick.iter().enumerate() {
        let (w1, w2) = (&l.w1[*e as usize], &l.w2[*e as usize]);
        let t = p / TOPK;
        let mut u = DevBuf::zeroed(HIDDEN * 4).unwrap();
        let mut ws = DevBuf::zeroed(w1.workspace_bytes(1)).unwrap();
        w1.forward(&dev(&z[t * LATENT..(t + 1) * LATENT]), &mut u, 1, Dtype::BF16, Dtype::F32, &mut ws, &st).unwrap();
        let mut a = DevBuf::zeroed(HIDDEN * 2).unwrap();
        act(&st, &u, ActIn::F32, &mut a, 1, HIDDEN, ActMode::expert(CLAMP)).unwrap();
        let mut y = DevBuf::zeroed(LATENT * 4).unwrap();
        let mut ws = DevBuf::zeroed(w2.workspace_bytes(1)).unwrap();
        w2.forward(&a, &mut y, 1, Dtype::BF16, Dtype::F32, &mut ws, &st).unwrap();
        st.sync().unwrap();
        want.extend(y.to_vec::<f32>().unwrap());
    }
    let (cos, rel) = cos_rel_rms(&got, &want);
    eprintln!("chain vs single-linear kernels: cos {cos:.7} rel {rel:.2e}");
    assert!(cos > 0.999 && rel < 5e-2, "cos {cos} rel {rel}");
}

/// The model's own count: 512 experts and the largest chunk (4,096 rows, 40,960 pairs, several items an expert). Rows
/// taken alone and in halves give the bits they have in the full chunk.
#[test]
fn a_full_chunk_over_every_expert_equals_its_rows_alone() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let l = layer(512, 4, 4, Codebook::Mul1, 55);
    let x = experts(&l);
    let rows = 4096;
    let mut s = Scratch::new(&x, rows).unwrap();
    let mut r = Rng(0x6e6d_0006);
    let z = random_z(&mut r, rows);
    let mut pick = picks(&mut r, rows, x.experts, false);
    // a hot expert on top of the random routing: every fourth row sends its first slot to expert 7 (many items of one expert)
    for t in (0..rows).step_by(4) {
        if !pick[t * TOPK + 1..(t + 1) * TOPK].contains(&7) {
            pick[t * TOPK] = 7;
        }
    }
    let all = run(&x, &mut s, &st, &z, &pick);
    assert!(s.items().unwrap() > x.experts, "the chunk must hold more than one item for some expert");
    let n = TOPK * LATENT;
    for t in (0..rows).step_by(151) {
        let one = run(&x, &mut s, &st, &z[t * LATENT..(t + 1) * LATENT], &pick[t * TOPK..(t + 1) * TOPK]);
        assert_eq!(bits(&one), bits(&all[t * n..(t + 1) * n]), "row {t} alone");
    }
    for (t0, t1) in [(0usize, 2048usize), (2048, 4096), (1000, 1100)] {
        let part = run(&x, &mut s, &st, &z[t0 * LATENT..t1 * LATENT], &pick[t0 * TOPK..t1 * TOPK]);
        assert_eq!(bits(&part), bits(&all[t0 * n..t1 * n]), "rows {t0}..{t1}");
    }
}

#[test]
fn shapes_the_kernels_cannot_run_are_refused() {
    need_gpu!();
    let l = layer(4, 4, 4, Codebook::Mul1, 5);
    let (w1, w2): (Vec<_>, Vec<_>) = (l.w1.iter().collect(), l.w2.iter().collect());
    assert!(Experts::new(&w1, &w2, 0, CLAMP).is_err());
    assert!(Experts::new(&w1, &w2, 17, CLAMP).is_err());
    assert!(Experts::new(&w1, &w2, TOPK, 0.0).is_err());
    assert!(Experts::new(&w1, &w2[..3], TOPK, CLAMP).is_err());
    assert!(Experts::new(&w2, &w1, TOPK, CLAMP).is_ok(), "a 4096 -> 768 -> 4096 pair is a valid shape");
    // one expert at another width
    let odd = Exl3Weights::from_loaded(&synth_group(LATENT, HIDDEN, 5, Codebook::Mul1, 9)).unwrap();
    let mut mixed = w1.clone();
    mixed[2] = &odd;
    assert!(Experts::new(&mixed, &w2, TOPK, CLAMP).is_err());
    // a scratch of another shape, and more rows than it holds
    let x = Experts::new(&w1, &w2, 4, CLAMP).unwrap();
    let mut s = Scratch::new(&x, 2).unwrap();
    let st = Stream::new().unwrap();
    let (z, pick) = (dev(&vec![0u16; 3 * LATENT]), dev(&vec![0i32; 3 * 4]));
    let mut y = DevBuf::zeroed(3 * 4 * LATENT * 4).unwrap();
    assert!(x.run(&z, Dtype::BF16, &pick, 3, &mut y, &mut s, &st).is_err());
    assert!(x.run(&z, Dtype::BF16, &pick, 0, &mut y, &mut s, &st).is_err());
    assert!(x.run(&z, Dtype::BF16, &pick, 2, &mut y, &mut s, &st).is_ok());
    st.sync().unwrap();
}

/// REXL3_GOLDEN_OUT=<file> cargo test --release -p gb-cuda --test nmc_moe golden_nmc_moe_hashes -- --ignored
#[test]
#[ignore]
fn golden_nmc_moe_hashes() {
    need_gpu!();
    let path = std::env::var("REXL3_GOLDEN_OUT").expect("REXL3_GOLDEN_OUT");
    let st = Stream::new().unwrap();
    let mut out = String::new();
    for (si, (b1, b2, cb)) in SHAPES.into_iter().enumerate() {
        let l = layer(20, b1, b2, cb, 900 + si as u64);
        let x = experts(&l);
        let mut s = Scratch::new(&x, 64).unwrap();
        let mut r = Rng(0x6e6d_0004 + si as u64);
        for rows in [1usize, 4, 33] {
            let z = random_z(&mut r, rows);
            let pick = picks(&mut r, rows, x.experts, false);
            out += &format!("shape {si} bits {b1} {b2} rows {rows} y {:016x}\n", fnv(&run(&x, &mut s, &st, &z, &pick)));
        }
    }
    std::fs::write(path, out).unwrap();
}

/// Time of the four launches against the bytes they must move (weights once an expert, plus the rows' traffic).
#[test]
#[ignore]
fn bench_experts() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let e = 512;
    for bits in [4usize, 5] {
        let l = layer(e, bits, bits, Codebook::Mul1, 400 + bits as u64);
        let x = experts(&l);
        let mut r = Rng(0x6e6d_0005);
        for rows in [1usize, 4, 8, 64, 256, 1024, 2048, 4096] {
            let mut s = Scratch::new(&x, rows).unwrap();
            let (z, pick) = (dev(&random_z(&mut r, rows)), dev(&picks(&mut r, rows, e, false)));
            let mut y = DevBuf::zeroed(rows * TOPK * LATENT * 4).unwrap();
            for _ in 0..3 {
                x.run(&z, Dtype::BF16, &pick, rows, &mut y, &mut s, &st).unwrap();
            }
            st.sync().unwrap();
            let mut times: Vec<f64> = (0..7)
                .map(|_| {
                    let t0 = Instant::now();
                    x.run(&z, Dtype::BF16, &pick, rows, &mut y, &mut s, &st).unwrap();
                    st.sync().unwrap();
                    t0.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            // an item (up to 64 rows of one expert) reads that expert's two matrices of LATENT * HIDDEN weights once
            let items = s.items().unwrap();
            let weight_bytes = items as f64 * 2.0 * (LATENT * HIDDEN) as f64 * bits as f64 / 8.0;
            let row_bytes = (rows * TOPK) as f64 * (LATENT * 2 + LATENT * 2 + HIDDEN * 2 * 2 + LATENT * 4) as f64;
            let roof = (weight_bytes + row_bytes) / 235e9 * 1e6;
            eprintln!(
                "{bits} bits {rows:5} row(s) {items:5} item(s): {:9.1} us ({:8.2} us a row); {:8.1} MB, {:8.1} us at 235 GB/s ({:3.0}% of the byte rate)",
                times[3],
                times[3] / rows as f64,
                (weight_bytes + row_bytes) / 1e6,
                roof,
                100.0 * roof / times[3]
            );
        }
    }
}
