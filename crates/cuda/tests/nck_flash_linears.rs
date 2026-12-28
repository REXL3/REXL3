//! The EXL3 linears of NemoChonk Flash in prompt calls (`csrc/exl3_big.cu`), each as one of two ranks holds it: whole, or the rank's column
//! strips with the reduction plan of the whole linear. Bands of strips against the default block order, and long calls against the
//! decode kernel's calls of up to 128 rows: the same bits.
//!
//!     cargo test --release -p gb-cuda --test nck_flash_linears -- --test-threads=1
//!     cargo test --release -p gb-cuda --test nck_flash_linears bench_ -- --ignored --nocapture     # alone on the GPU
#![cfg(not(gb_no_cuda))]
mod common;

use common::exl3_synth::synth_group;
use common::Rng;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::exl3_split::PlannedExl3;
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::Codebook;
use std::time::Instant;

const ROWS: usize = 4096;
const BF: Dtype = Dtype::BF16;

/// (what, k, whole n, whether a rank holds half of the columns, layers)
const LINEARS: [(&str, usize, usize, bool, usize); 14] = [
    ("gdp wq", 5632, 5120, true, 40),
    ("gdp wk", 5632, 15360, true, 40),
    ("gdp wv", 5632, 7680, true, 40),
    ("gdp gate", 5632, 2560, true, 40),
    ("gdp wo", 2560, 5632, false, 40),
    ("dsa wq", 5632, 8192, true, 12),
    ("dsa wk, wv", 5632, 256, false, 24),
    ("dsa wo", 8192, 5632, false, 12),
    ("dense w1", 5632, 22528, true, 4),
    ("dense w2", 22528, 5632, true, 4),
    ("shared w1", 5632, 7168, false, 36),
    ("shared w2", 7168, 5632, true, 36),
    ("latent down", 5632, 1536, false, 36),
    ("latent up", 1536, 5632, false, 36),
];

fn input(rows: usize, k: usize, seed: u64) -> DevBuf {
    let mut r = Rng(seed);
    // BF16 values of magnitude 2^-7 to 2, both signs
    let v: Vec<u64> = (0..(rows * k).div_ceil(4)).map(|_| r.next_u64() & 0x83ff_83ff_83ff_83ff | 0x3c00_3c00_3c00_3c00).collect();
    DevBuf::from_slice(&v).unwrap()
}

/// The strips rank `rank` of two holds, with the whole linear's plan.
fn held(w: &Exl3Weights, split: bool, rank: usize) -> PlannedExl3 {
    let strips = w.n / 128;
    let of = if split { (strips * rank / 2, strips * (rank + 1) / 2) } else { (0, strips) };
    w.select_strips_planned(&[of]).unwrap()
}

fn big(w: &PlannedExl3, x: &DevBuf, rows: usize, band: Option<usize>, st: &Stream) -> Vec<u16> {
    let mut ws = DevBuf::zeroed(w.big_workspace_bytes(rows)).unwrap();
    ws.memset_async(0xCD, st).unwrap();
    let mut y = DevBuf::zeroed(rows * w.w.n * 2).unwrap();
    y.memset_async(0xCD, st).unwrap();
    match band {
        None => w.forward_big(x, &mut y, rows, BF, BF, &mut ws, st).unwrap(),
        Some(b) => w.forward_big_banded(x, &mut y, rows, BF, BF, b, &mut ws, st).unwrap(),
    }
    st.sync().unwrap();
    y.to_vec().unwrap()
}

#[test]
fn bands_have_the_bits_of_the_default_order_and_of_small_calls() {
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    for (i, (what, k, n, split, _)) in LINEARS.into_iter().enumerate() {
        let x = input(ROWS, k, 0x4c49_0000 + i as u64);
        for bits in [5usize, 6, 8] {
            if bits == 8 && !what.starts_with("latent") {
                continue;
            }
            let whole =
                Exl3Weights::from_loaded(&synth_group(k, n, bits, Codebook::Mul1, 4000 + (10 * i + bits) as u64)).unwrap();
            for rank in 0..if split { 2 } else { 1 } {
                let w = held(&whole, split, rank);
                let (n, at) = (w.w.n, format!("{what} {bits} bits rank {rank} plan {:?}", w.plan));
                // the decode kernel, 128 rows a call
                let mut want: Vec<u16> = Vec::with_capacity(ROWS * n);
                let mut ws = DevBuf::zeroed(w.workspace_bytes(128)).unwrap();
                let mut y = DevBuf::zeroed(128 * n * 2).unwrap();
                for r in (0..ROWS).step_by(128) {
                    w.forward(&x.slice(r * k * 2, 128 * k * 2), &mut y, 128, BF, BF, &mut ws, &st).unwrap();
                    st.sync().unwrap();
                    want.extend(y.to_vec::<u16>().unwrap());
                }
                assert!(want.iter().any(|&v| v != 0) && want.iter().all(|v| v & 0x7f80 != 0x7f80), "{at}: degenerate output");
                for rows in [1usize, 4, 64, 128, 129, 512, ROWS] {
                    assert!(big(&w, &x, rows, None, &st) == want[..rows * n], "{at}: default order, {rows} rows");
                    for band in [4usize, 8, 16, 32] {
                        assert!(big(&w, &x, rows, Some(band), &st) == want[..rows * n], "{at}: bands of {band}, {rows} rows");
                    }
                }
                // a call that starts anywhere, against the same rows of the long one
                let part = big(&w, &x.slice(1000 * k * 2, 300 * k * 2), 300, Some(8), &st);
                assert!(part == want[1000 * n..1300 * n], "{at}: rows 1000 to 1300 alone");
                // and the slice's columns are the whole linear's
                if split {
                    let all = big(&held(&whole, false, 0), &x, 129, Some(8), &st);
                    let cut: Vec<u16> = all.chunks(2 * n).flat_map(|r| r[rank * n..(rank + 1) * n].to_vec()).collect();
                    assert!(cut == want[..129 * n], "{at}: the whole linear's columns");
                }
            }
        }
    }
}

/// us a row of a rank's linears by the strips a band (0: the default order), alternated, three rounds, each the median of 5 calls.
#[test]
#[ignore]
fn bench_prompt_linears() {
    if !device_available() {
        return;
    }
    const BANDS: [usize; 5] = [0, 4, 8, 16, 32];
    let st = Stream::new().unwrap();
    for (bits, counts) in [(5usize, &[129usize, 256, 512, 1024, 2048, ROWS][..]), (6, &[ROWS][..])] {
        let mut total = vec![[[0.0f64; BANDS.len()]; 3]; counts.len()];
        println!("linears at {bits} bits, us a row, bands {BANDS:?}, three rounds: what rows");
        for (i, (what, k, n, split, layers)) in LINEARS.into_iter().enumerate() {
            let whole = Exl3Weights::from_loaded(&synth_group(k, n, bits, Codebook::Mul1, 5000 + i as u64)).unwrap();
            let w = held(&whole, split, 0);
            drop(whole);
            let x = input(ROWS, k, 0x4c49_1000 + i as u64);
            let mut y = DevBuf::zeroed(ROWS * w.w.n * 2).unwrap();
            let mut ws = DevBuf::zeroed(w.big_workspace_bytes(ROWS)).unwrap();
            for (c, &rows) in counts.iter().enumerate() {
                print!("{what:<12} {rows:>4}");
                for round in &mut total[c] {
                    print!(" |");
                    for (sum, band) in round.iter_mut().zip(BANDS) {
                        let mut t: Vec<f64> = (0..6)
                            .map(|_| {
                                st.sync().unwrap();
                                let t = Instant::now();
                                w.forward_big_banded(&x, &mut y, rows, BF, BF, band, &mut ws, &st).unwrap();
                                st.sync().unwrap();
                                t.elapsed().as_secs_f64() * 1e6 / rows as f64
                            })
                            .skip(1)
                            .collect();
                        t.sort_by(f64::total_cmp);
                        *sum += t[2] * layers as f64;
                        print!(" {:>6.3}", t[2]);
                    }
                }
                println!();
            }
        }
        for (rows, t) in counts.iter().zip(&total) {
            println!("all layers {bits} bits {rows:>4} rows: {t:.1?}");
        }
    }
    let flop: usize = LINEARS.iter().map(|&(_, k, n, split, layers)| 2 * k * n * layers / if split { 2 } else { 1 }).sum();
    println!("{:.2} GFLOP a row", flop as f64 / 1e9);
}
