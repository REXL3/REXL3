//! NemoChonk's small BF16 linears (`nmc_ffn::bf16_rows`, the router's sums for any number of outputs) against the kernel that
//! takes one row a block (`mla_gated::bf16_linear_f32`): the same fp32 sums, bit for bit, at the shapes of both models, whole
//! and as one of two ranks holds them, and at every row count.
//!
//!     cargo test --release -p gb-cuda --test nck_bf16_rows
//!     cargo test --release -p gb-cuda --test nck_bf16_rows bench_ -- --ignored --nocapture     # alone on the GPU
#![cfg(not(gb_no_cuda))]
mod common;

use common::Rng;
use gb_cuda::gdp::UPDATES;
use gb_cuda::nck_dsa::ID;
use gb_cuda::nck_geom::Geom;
use gb_cuda::num::f32_to_bf16;
use gb_cuda::{device_available, ling_kda_proj_fused, mla_gated, nmc_ffn, DevBuf, Stream};
use std::time::Instant;

const MODELS: [(&str, Geom); 2] = [("Nano", Geom::NANO), ("Flash", Geom::FLASH)];
const ROWS: usize = 4096;
const CANARY: u32 = 0xCDCD_CDCD;

/// (what, outputs)
fn shapes(g: Geom) -> Vec<(&'static str, usize)> {
    let h = g.gdp_heads;
    vec![
        ("decay", h),
        ("decay, a rank", h / 2),
        ("beta", h * UPDATES),
        ("beta, a rank", h / 2 * UPDATES),
        ("index query", g.index_heads * ID),
        ("index key", ID),
        ("index head weights", g.index_heads),
    ]
}

/// Rows of a spread of magnitudes, so that another order of the sum shows in the low bits.
fn rows_of(r: &mut Rng, rows: usize, dim: usize) -> Vec<u16> {
    (0..rows)
        .flat_map(|t| {
            let m = [1.0f32, 0.05, 6.0, 300.0][t % 4];
            r.vec(dim, -m, m)
        })
        .map(f32_to_bf16)
        .collect()
}

fn weights(r: &mut Rng, n: usize, dim: usize) -> DevBuf {
    DevBuf::from_slice(&r.vec(n * dim, -0.08, 0.08).into_iter().map(f32_to_bf16).collect::<Vec<_>>()).unwrap()
}

/// The sums of a launch as bits; what lies behind them must be untouched.
fn sums(st: &Stream, rows: usize, n: usize, y: &mut DevBuf, launch: impl FnOnce(&mut DevBuf)) -> Vec<u32> {
    y.memset_async(0xCD, st).unwrap();
    launch(y);
    st.sync().unwrap();
    let mut v = y.to_vec::<u32>().unwrap();
    assert!(v[rows * n..].iter().all(|&b| b == CANARY), "{rows} rows of {n}: written past the end");
    v.truncate(rows * n);
    v
}

#[test]
fn bf16_rows_has_the_bits_of_the_one_row_kernel_at_every_shape_and_row_count() {
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    let mut r = Rng(0x6266_0001);
    for (model, g) in MODELS {
        let xh = rows_of(&mut r, ROWS, g.dim);
        let x = DevBuf::from_slice(&xh).unwrap();
        for (what, n) in shapes(g) {
            let w = weights(&mut r, n, g.dim);
            let mut y = DevBuf::zeroed((ROWS * n + 64) * 4).unwrap();
            let want = sums(&st, ROWS, n, &mut y, |y| mla_gated::bf16_linear_f32(&x, &w, y, ROWS, g.dim, n, &st).unwrap());
            assert!(want.iter().filter(|&&b| b != 0).count() > want.len() / 2, "{model} {what}: the sums are zeros");
            for m in (1..=17).chain([31, 32, 33, 127, 128, 129, 2047, 2048, ROWS]) {
                let got = sums(&st, m, n, &mut y, |y| nmc_ffn::bf16_rows(&st, &x, &w, y, m, g.dim, n).unwrap());
                let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                assert_eq!(bad, 0, "{model} {what} ({n} outputs), {m} rows: {bad} of {} sums differ", m * n);
            }
            // a row alone, from every place it can have in a block of eight
            for t in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 1021, ROWS - 1] {
                let one = DevBuf::from_slice(&xh[t * g.dim..(t + 1) * g.dim]).unwrap();
                let got = sums(&st, 1, n, &mut y, |y| nmc_ffn::bf16_rows(&st, &one, &w, y, 1, g.dim, n).unwrap());
                assert_eq!(got, want[t * n..(t + 1) * n], "{model} {what} ({n} outputs): row {t} alone");
            }
        }
    }
    let (x, w) = (DevBuf::zeroed(1024 * 2).unwrap(), DevBuf::zeroed(1024 * 2).unwrap());
    assert!(nmc_ffn::bf16_rows(&st, &x, &w, &mut DevBuf::zeroed(64).unwrap(), 1, 1024, 1).is_err(), "a width with no kernel");
}

#[test]
#[ignore]
fn bench_bf16_rows() {
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    let mut r = Rng(0x6266_0002);
    println!("bf16 linears, median us a launch of 31: one row a block | the shared one of a decode router | eight rows a block");
    for (model, g) in MODELS {
        let x = DevBuf::from_slice(&rows_of(&mut r, 2048, g.dim)).unwrap();
        for (what, n) in shapes(g) {
            let w = weights(&mut r, n, g.dim);
            let mut y = DevBuf::zeroed(2048 * n * 4).unwrap();
            for rows in [1usize, 2, 4, 8, 128, 2048] {
                let mut us = [0f64; 3];
                for (arm, us) in us.iter_mut().enumerate() {
                    let mut ts = Vec::new();
                    for i in 0..34 {
                        let t = Instant::now();
                        // a few launches a sample, so that the sync weighs little at one row
                        let reps = if rows < 128 { 16 } else { 1 };
                        for _ in 0..reps {
                            match arm {
                                0 => mla_gated::bf16_linear_f32(&x, &w, &mut y, rows, g.dim, n, &st).unwrap(),
                                1 => ling_kda_proj_fused::bf16_linear_f32(&x, &w, &mut y, rows, g.dim, n, &st).unwrap(),
                                _ => nmc_ffn::bf16_rows(&st, &x, &w, &mut y, rows, g.dim, n).unwrap(),
                            }
                        }
                        st.sync().unwrap();
                        if i >= 3 {
                            ts.push(t.elapsed().as_secs_f64() * 1e6 / reps as f64);
                        }
                    }
                    ts.sort_by(f64::total_cmp);
                    *us = ts[ts.len() / 2];
                }
                println!("{model:5} {what:18} n {n:4} rows {rows:4}: {:9.2} | {:9.2} | {:9.2}", us[0], us[1], us[2]);
            }
        }
    }
}
