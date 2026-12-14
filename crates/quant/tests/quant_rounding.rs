//! The quantizer's rounding (`core::ldlq::one_sided`) with buffer heights that do not divide the input width, and with
//! the cheaper trial encoder: every block rounds the input the recursion feeds it. GPU tests; `not run` without one.

mod common;

use common::{dense_prepared, device, off_block_max, uniform};
use gb_cuda::rt::DevBuf;
use gb_exl3::{tile_positions, Bits};
use gb_quant::core::dev::{download, Gpu, Mat};
use gb_quant::core::ldlq::one_sided;
use gb_quant::core::Options;
use gb_quant::exl3_trellis::{Encoded, Options as EncodeOptions};

fn bits(twice: u8) -> Bits {
    Bits::from_twice(twice).unwrap()
}

/// Rounds X with L, re-derives each block's input from the output, X_b + sum over r > b of L[r, b]^T (X_r - Q_r) in
/// fp64 on the host, encodes those inputs again with the same encoder, and counts the tiles whose states differ.
fn tiles_off_the_recursion(
    g: &mut Gpu,
    x: &[f32],
    lh: &[f32],
    k: usize,
    n: usize,
    buf_rows: usize,
    enc: &EncodeOptions,
) -> (usize, usize) {
    let twice = 8;
    let (q, st) =
        one_sided(g, &Mat::from_host(x, k, n).unwrap(), &Mat::from_host(lh, k, k).unwrap(), bits(twice), buf_rows, enc).unwrap();
    let qh = q.to_host(g).unwrap();
    let (tk, tn) = (k / 16, n / 16);
    let states = download::<i16>(g, &st, tk * tn * 256).unwrap();
    let mut u = vec![0f64; k * n];
    for c in 0..k {
        let row = &mut u[c * n..(c + 1) * n];
        for (j, v) in row.iter_mut().enumerate() {
            *v = x[c * n + j] as f64;
        }
        for r in (c / 16 + 1) * 16..k {
            let lrc = lh[r * k + c] as f64;
            if lrc != 0.0 {
                for (j, v) in row.iter_mut().enumerate() {
                    *v += lrc * (x[r * n + j] as f64 - qh[r * n + j] as f64);
                }
            }
        }
    }
    // every tile of the re-derived input in trellis order, one encode for all of them
    let (pr, pc) = tile_positions();
    let mut tiles = vec![0f32; tk * tn * 256];
    for t in 0..tk * tn {
        let (a, b) = (t / tn, t % tn);
        for p in 0..256 {
            tiles[t * 256 + p] = u[(16 * a + pr[p] as usize) * n + 16 * b + pc[p] as usize] as f32;
        }
    }
    let mut out = Encoded::alloc(tk * tn).unwrap();
    gb_quant::encode::encode_into(g, &DevBuf::from_slice(&tiles).unwrap(), tk * tn, bits(twice), enc, &mut out).unwrap();
    let again = download::<i16>(g, &out.states, tk * tn * 256).unwrap();
    let off = (0..tk * tn).filter(|t| again[t * 256..(t + 1) * 256] != states[t * 256..(t + 1) * 256]).count();
    (off, tk * tn)
}

#[test]
fn every_block_rounds_the_input_the_recursion_feeds_it() {
    let Some(mut g) = device() else { return };
    let (k, n) = (384, 256);
    let prep = dense_prepared(&g, 5, k, &Options::parity(4.0));
    let lh = prep.l.as_ref().unwrap().to_host(&g).unwrap();
    assert!(off_block_max(&lh, k) > 1e-2, "the factor must carry feedback");
    let x = uniform(17, k * n);
    let fast = Options { fast_sweep: true, ..Options::parity(4.0) }.encode_options();
    assert_ne!(k % 256, 0, "256-row buffers must leave a remainder span");
    for (buf_rows, enc, label) in [
        (256usize, EncodeOptions::default(), "remainder span"),
        (128, EncodeOptions::default(), "whole spans"),
        (256, fast, "fast sweep"),
    ] {
        let (off, total) = tiles_off_the_recursion(&mut g, &x, &lh, k, n, buf_rows, &enc);
        eprintln!("{label}: {off} of {total} tiles differ from a re-encode of the fp64 recursion input");
        assert!(off * 100 <= total, "{label}: {off} of {total} tiles off the recursion");
    }
    // the check sees a rounding without feedback: a zero factor is not the recursion with this factor
    let (off, total) = tiles_off_the_recursion(&mut g, &x, &vec![0f32; k * k], k, n, 128, &EncodeOptions::default());
    assert_eq!(off, 0, "a zero factor rounds its own input");
    let (q0, _) = one_sided(
        &mut g,
        &Mat::from_host(&x, k, n).unwrap(),
        &Mat::zeros(k, k).unwrap(),
        bits(8),
        128,
        &EncodeOptions::default(),
    )
    .unwrap();
    let (q1, _) =
        one_sided(&mut g, &Mat::from_host(&x, k, n).unwrap(), prep.l.as_ref().unwrap(), bits(8), 128, &EncodeOptions::default())
            .unwrap();
    let (a, b) = (q0.to_host(&g).unwrap(), q1.to_host(&g).unwrap());
    assert!(
        a.iter().zip(&b).filter(|(u, v)| u != v).count() > k * n / 4,
        "the feedback must change the rounding ({total} tiles)"
    );
}

#[test]
fn buffer_rows_must_be_a_positive_multiple_of_16() {
    let Some(mut g) = device() else { return };
    let x = Mat::zeros(128, 128).unwrap();
    let l = Mat::zeros(128, 128).unwrap();
    for bad in [0usize, 8, 24] {
        assert!(one_sided(&mut g, &x, &l, bits(4), bad, &EncodeOptions::default()).is_err(), "buf_rows {bad}");
    }
    assert!(one_sided(&mut g, &x, &l, bits(4), 48, &EncodeOptions::default()).is_ok());
}
