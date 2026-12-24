//! The Nemotron Decision kernels against their host twins, on a device.
//!
//! This is the gate of the family's three device components (`gb_model::families::nemotron_decision::DEVICE_COMPONENTS`):
//! `csrc/decision_glue.cu`, `csrc/decision_rope.cu`, `csrc/decision_attn.cu`, and `gb_bf16_linear` at this model's
//! shapes. Each kernel is compared with the host function the model's CPU reference forward is built from, so a pass
//! here plus the CPU tests of the forward is the device forward.
//!
//! What "equal" means, per kernel:
//! - embedding, RMSNorm, the activation quantizer, the output scale, the residual add, the gather and RoPE: **bit for
//!   bit** (the twin does the same fp32 operations in the same order);
//! - SwiGLU and attention: to a few units in the last place (the device's and the host's `expf` differ), and the
//!   device's own row invariance bit for bit;
//! - the tensor-core GEMM: to fp32 accumulation error against an f64 sum (the tensor cores' order is not the twin's),
//!   and row invariant bit for bit.
//!
//! GPU tests skip when there is no device; the file is empty in a stub build. A development GB10 run of this file
//! reported 6/6 against the host twins. That run is not a maintainer gate on this head, so the family's device
//! components stay out of `BUILT_COMPONENTS`. Re-run on the GB10:
//!
//!     cargo test -p gb-cuda --test decision_kernels -- --nocapture
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod common;

use common::Rng;
use gb_cuda::decision_glue::{self as glue, ActQuant};
use gb_cuda::{bf16_linear, decision_attn as attn, decision_rope as rope};
use gb_cuda::{device_available, DevBuf, Stream};

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
    };
}

fn dev<T: Copy>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}

fn zeros(bytes: usize) -> DevBuf {
    DevBuf::zeroed(bytes).unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The largest difference relative to `1 + |want|`.
fn worst(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(&g, &w)| ((g as f64 - w as f64).abs()) / (1.0 + (w as f64).abs())).fold(0.0, f64::max)
}

/// Activations with the spread a residual stream has: mostly small, a few large.
fn activations(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = rng.uniform(-1.0, 1.0);
            match i % 97 {
                0 => v * 400.0,
                1..=6 => v * 12.0,
                _ => v,
            }
        })
        .collect()
}

#[test]
fn the_glue_kernels_equal_their_host_twins_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(11);
    let (rows, hidden, vocab) = (37usize, 4096usize, 300usize);

    // embedding gather, with an id past the table (a zero row)
    let table: Vec<u16> = rng.vec(vocab * hidden, -2.0, 2.0).into_iter().map(gb_cuda::num::f32_to_bf16).collect();
    let mut ids: Vec<u32> = (0..rows as u32).map(|i| (i * 131 + 7) % vocab as u32).collect();
    ids[5] = vocab as u32 + 9;
    let mut h = zeros(rows * hidden * 4);
    glue::embed(&dev(&table), &dev(&ids), &mut h, rows, hidden, vocab, &st).unwrap();
    st.sync().unwrap();
    let h_host = glue::embed_host(&table, &ids, hidden);
    assert_eq!(bits(&h.to_vec::<f32>().unwrap()), bits(&h_host), "embedding");

    // RMSNorm
    let x = activations(&mut rng, rows * hidden);
    let gain = rng.vec(hidden, 0.2, 3.0);
    let mut normed = zeros(rows * hidden * 4);
    glue::rmsnorm(&dev(&x), &dev(&gain), &mut normed, rows, hidden, 1e-5, &st).unwrap();
    st.sync().unwrap();
    let normed_host = glue::rmsnorm_host(&x, &gain, hidden, 1e-5);
    assert_eq!(bits(&normed.to_vec::<f32>().unwrap()), bits(&normed_host), "RMSNorm");
    // row invariance: one row alone
    let mut one = zeros(hidden * 4);
    glue::rmsnorm(&dev(&x[3 * hidden..4 * hidden]), &dev(&gain), &mut one, 1, hidden, 1e-5, &st).unwrap();
    st.sync().unwrap();
    assert_eq!(bits(&one.to_vec::<f32>().unwrap()), bits(&normed_host[3 * hidden..4 * hidden]), "RMSNorm of one row");

    // the activation quantizer, in its three modes, at both projection input widths
    for cols in [4096usize, 14336] {
        let x = activations(&mut rng, 9 * cols);
        for how in [
            ActQuant::Plain,
            ActQuant::Fp8 { input_scale: 0.0173 },
            ActQuant::Nvfp4 { input_scale: 0.0291 },
            ActQuant::Nvfp4 { input_scale: 3.5 },
        ] {
            let mut q = zeros(9 * cols * 2);
            glue::act_quant(&dev(&x), &mut q, 9, cols, how, &st).unwrap();
            st.sync().unwrap();
            assert_eq!(q.to_vec::<u16>().unwrap(), glue::act_quant_host(&x, how), "act_quant {how:?} at {cols} columns");
        }
    }
    // a NaN stays a NaN
    let mut bad = vec![1.0f32; 32];
    bad[19] = f32::NAN;
    for how in [ActQuant::Plain, ActQuant::Fp8 { input_scale: 1.0 }, ActQuant::Nvfp4 { input_scale: 1.0 }] {
        let mut q = zeros(32 * 2);
        glue::act_quant(&dev(&bad), &mut q, 1, 32, how, &st).unwrap();
        st.sync().unwrap();
        let got = q.to_vec::<u16>().unwrap();
        assert_eq!(got[19] & 0x7c00, 0x7c00, "{how:?}: the NaN's exponent");
        assert_ne!(got[19] & 0x03ff, 0, "{how:?}: a NaN, not an infinity");
        assert_eq!(got[3] & 0x7c00 == 0x7c00, false, "{how:?}: the other block is finite");
    }

    // the output scale and the residual add
    let y = activations(&mut rng, rows * hidden);
    let mut scaled = dev(&y);
    glue::scale(&mut scaled, rows * hidden, 0.00317, &st).unwrap();
    let mut residual = dev(&x[..rows * hidden]);
    glue::axpy(&mut residual, &dev(&y), rows * hidden, 0.00317, &st).unwrap();
    st.sync().unwrap();
    let mut scaled_host = y.clone();
    glue::scale_host(&mut scaled_host, 0.00317);
    let mut residual_host = x[..rows * hidden].to_vec();
    glue::axpy_host(&mut residual_host, &y, 0.00317);
    assert_eq!(bits(&scaled.to_vec::<f32>().unwrap()), bits(&scaled_host), "scale");
    assert_eq!(bits(&residual.to_vec::<f32>().unwrap()), bits(&residual_host), "axpy");

    // the readout gather
    let idx: Vec<u32> = vec![36, 0, 17, 17, 5];
    let mut picked = zeros(idx.len() * hidden * 4);
    glue::gather(&dev(&y), &dev(&idx), &mut picked, rows, idx.len(), hidden, &st).unwrap();
    st.sync().unwrap();
    assert_eq!(bits(&picked.to_vec::<f32>().unwrap()), bits(&glue::gather_host(&y, &idx, hidden)), "gather");
}

#[test]
fn swiglu_matches_its_twin_to_the_last_place_of_expf() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(13);
    let n = 5 * 14336;
    let mut g: Vec<f32> = rng.vec(n, -12.0, 12.0);
    g[0] = 0.0;
    g[1] = 90.0;
    g[2] = -90.0;
    g[3] = -800.0;
    let u = rng.vec(n, -4.0, 4.0);
    let mut gd = dev(&g);
    glue::swiglu(&mut gd, &dev(&u), n, &st).unwrap();
    st.sync().unwrap();
    let got = gd.to_vec::<f32>().unwrap();
    let mut want = g.clone();
    glue::swiglu_host(&mut want, &u);
    assert!(got.iter().all(|v| v.is_finite()));
    let w = worst(&got, &want);
    assert!(w <= 2e-6, "SwiGLU differs from its twin by {w:e}");
    assert_eq!(got[0], 0.0);
    assert_eq!(got[3], 0.0 * u[3], "silu(-800) is -0, times u");
}

#[test]
fn rope_equals_its_twin_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(17);
    let (rows, table_rows) = (41usize, 300usize);
    let cos = rng.vec(table_rows * rope::HALF, -1.0, 1.0);
    let sin = rng.vec(table_rows * rope::HALF, -1.0, 1.0);
    // positions that restart, as a packed read's do, and a gain above 1 on the rows past a boundary
    let positions: Vec<i32> = (0..rows as i32).map(|r| if r < 20 { r } else { 20 + (r - 20) % 7 + 250 * (r % 2) }).collect();
    let gains: Vec<f32> = positions.iter().map(|&p| if p >= 250 { 1.0703125 } else { 1.0 }).collect();
    let q = activations(&mut rng, rows * attn::Q_ROW_ELEMS);
    let k = activations(&mut rng, rows * attn::KV_ROW_ELEMS);
    let (mut qd, mut kd) = (dev(&q), dev(&k));
    rope::rope(&mut qd, &mut kd, &dev(&positions), &dev(&gains), &dev(&cos), &dev(&sin), rows, table_rows, &st).unwrap();
    st.sync().unwrap();
    let (mut qh, mut kh) = (q.clone(), k.clone());
    rope::rope_host(&mut qh, attn::Q_HEADS, attn::HEAD_DIM, &positions, Some(&gains), &cos, &sin).unwrap();
    rope::rope_host(&mut kh, attn::KV_HEADS, attn::HEAD_DIM, &positions, None, &cos, &sin).unwrap();
    assert_eq!(bits(&qd.to_vec::<f32>().unwrap()), bits(&qh), "Q");
    assert_eq!(bits(&kd.to_vec::<f32>().unwrap()), bits(&kh), "K");
}

fn run_attention(q: &[f32], k: &[f32], v: &[f32], shared: usize, tail_start: &[u32], tail_end: &[u32], st: &Stream) -> Vec<f32> {
    let rows = tail_start.len();
    attn::check_ranges(rows, shared, tail_start, tail_end).unwrap();
    let mut out = zeros(rows * attn::Q_ROW_ELEMS * 4);
    attn::attention(&dev(q), &dev(k), &dev(v), &dev(tail_start), &dev(tail_end), &mut out, rows, shared, st).unwrap();
    st.sync().unwrap();
    out.to_vec::<f32>().unwrap()
}

#[test]
fn attention_matches_its_twin_in_both_layouts() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(19);
    // 61 rows: a key count that is not a multiple of the four-key tile, in either layout
    let rows = 61usize;
    let q = rng.vec(rows * attn::Q_ROW_ELEMS, -1.5, 1.5);
    let k = rng.vec(rows * attn::KV_ROW_ELEMS, -1.5, 1.5);
    let v = rng.vec(rows * attn::KV_ROW_ELEMS, -3.0, 3.0);
    let host = |shared: usize, a: &[u32], b: &[u32]| {
        attn::attention_host(&q, &k, &v, shared, a, b, attn::Q_HEADS, attn::KV_HEADS, attn::HEAD_DIM).unwrap()
    };

    // the accurate layout: every row reads every row
    let full = vec![rows as u32; rows];
    let got = run_attention(&q, &k, &v, rows, &full, &full, &st);
    assert!(got.iter().all(|x| x.is_finite()));
    let w = worst(&got, &host(rows, &full, &full));
    assert!(w <= 2e-5, "accurate layout: {w:e}");

    // the packed layout: a state of 23 rows, questions of 9, 17 and 12 rows
    let layout = [23usize, 9, 17, 12];
    let (mut a, mut b) = (vec![23u32; rows], vec![23u32; rows]);
    let mut at = 23;
    for len in &layout[1..] {
        for r in at..at + len {
            a[r] = at as u32;
            b[r] = (at + len) as u32;
        }
        at += len;
    }
    let packed = run_attention(&q, &k, &v, 23, &a, &b, &st);
    let w = worst(&packed, &host(23, &a, &b));
    assert!(w <= 2e-5, "packed layout: {w:e}");

    // the property the layout exists for, bit for bit on the device: a question packed third gets the output it gets
    // packed alone behind the same state, and the state's rows do not change with the questions behind them
    let (qw, kw) = (attn::Q_ROW_ELEMS, attn::KV_ROW_ELEMS);
    let third = 23 + 9 + 17;
    let cut = |x: &[f32], w: usize| [&x[..23 * w], &x[third * w..]].concat();
    let alone_rows = 23 + 12;
    let (mut a1, mut b1) = (vec![23u32; alone_rows], vec![23u32; alone_rows]);
    for r in 23..alone_rows {
        a1[r] = 23;
        b1[r] = alone_rows as u32;
    }
    let alone = run_attention(&cut(&q, qw), &cut(&k, kw), &cut(&v, kw), 23, &a1, &b1, &st);
    assert_eq!(bits(&alone[23 * qw..]), bits(&packed[third * qw..]), "the third question, packed alone");
    assert_eq!(bits(&alone[..23 * qw]), bits(&packed[..23 * qw]), "the state rows");
    // and a later question does not read an earlier one: changing the first question's K and V leaves the third's bits
    let (mut k2, mut v2) = (k.clone(), v.clone());
    for x in k2[23 * kw..32 * kw].iter_mut().chain(v2[23 * kw..32 * kw].iter_mut()) {
        *x = -*x + 0.25;
    }
    let moved = run_attention(&q, &k2, &v2, 23, &a, &b, &st);
    assert_eq!(bits(&moved[third * qw..]), bits(&packed[third * qw..]), "the third question read the first");
    assert_ne!(bits(&moved[23 * qw..32 * qw]), bits(&packed[23 * qw..32 * qw]), "the first question does read itself");
}

#[test]
fn a_peaked_score_does_not_overflow_the_online_softmax_on_the_device() {
    gpu!();
    let st = Stream::new().unwrap();
    let rows = 9usize;
    let mut q = vec![0.0f32; rows * attn::Q_ROW_ELEMS];
    let mut k = vec![0.0f32; rows * attn::KV_ROW_ELEMS];
    let v = Rng(23).vec(rows * attn::KV_ROW_ELEMS, -2.0, 2.0);
    // row 2 and key 6 agree in every dimension: one score far above the rest
    q[2 * attn::Q_ROW_ELEMS..3 * attn::Q_ROW_ELEMS].fill(30.0);
    k[6 * attn::KV_ROW_ELEMS..7 * attn::KV_ROW_ELEMS].fill(30.0);
    k[attn::KV_ROW_ELEMS..2 * attn::KV_ROW_ELEMS].fill(-30.0);
    let full = vec![rows as u32; rows];
    let got = run_attention(&q, &k, &v, rows, &full, &full, &st);
    assert!(got.iter().all(|x| x.is_finite()));
    // every query head of row 2 returns key 6's value for its KV head
    for h in 0..attn::Q_HEADS {
        let kv = h / (attn::Q_HEADS / attn::KV_HEADS);
        let out = &got[2 * attn::Q_ROW_ELEMS + h * attn::HEAD_DIM..2 * attn::Q_ROW_ELEMS + (h + 1) * attn::HEAD_DIM];
        let want = &v[6 * attn::KV_ROW_ELEMS + kv * attn::HEAD_DIM..6 * attn::KV_ROW_ELEMS + (kv + 1) * attn::HEAD_DIM];
        assert_eq!(bits(out), bits(want), "head {h}");
    }
}

/// The projections run on `gb_bf16_linear`, which other families serve with; these are this model's shapes and operands:
/// quantized fp16 activations, exactly representable weights, fp32 out.
#[test]
fn the_tensor_core_gemm_serves_this_models_shapes() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(29);
    // (output, input): k/v, q/o, gate/up, down and a slice of the head's 131,072 outputs
    for (n, k, how) in [
        (1024usize, 4096usize, ActQuant::Fp8 { input_scale: 0.021 }),
        (4096, 4096, ActQuant::Nvfp4 { input_scale: 0.017 }),
        (14336, 4096, ActQuant::Nvfp4 { input_scale: 0.013 }),
        (4096, 14336, ActQuant::Fp8 { input_scale: 0.05 }),
        (2048, 4096, ActQuant::Plain),
    ] {
        let m = 5usize;
        // weights on the checkpoint's grids: E4M3 values, or E2M1 values under an E4M3 block scale
        let w: Vec<u16> = (0..n * k)
            .map(|i| {
                let x = rng.uniform(-1.0, 1.0);
                let v = if i % 2 == 0 { glue::e4m3_rne(x * 30.0) } else { glue::e2m1_rne(x * 6.0) * 0.75 };
                gb_cuda::num::f32_to_bf16(v)
            })
            .collect();
        let x = activations(&mut rng, m * k);
        let mut q16 = zeros(m * k * 2);
        glue::act_quant(&dev(&x), &mut q16, m, k, how, &st).unwrap();
        let wd = dev(&w);
        let mut y = zeros(m * n * 4);
        bf16_linear::forward(&q16, &wd, &mut y, m, k, n, true, &st).unwrap();
        st.sync().unwrap();
        let got = y.to_vec::<f32>().unwrap();
        assert!(got.iter().all(|v| v.is_finite()), "[{n}, {k}] {how:?}");
        let want = glue::linear_host(&glue::act_quant_values(&x, how), &w, k, n);
        // fp32 accumulation over k products against an f64 sum: relative to the row's scale, not each output's
        let scale = want.iter().fold(0.0f32, |a, &v| a.max(v.abs())) as f64;
        let err = got.iter().zip(&want).map(|(&g, &w)| (g as f64 - w as f64).abs()).fold(0.0, f64::max);
        assert!(err <= 2e-5 * scale.max(1.0), "[{n}, {k}] {how:?}: {err:e} against a scale of {scale:e}");
        // row invariance, which lets a long read be cut into launches: the third row alone gives the same bits
        let mut one = zeros(n * 4);
        let third = q16.slice(2 * k * 2, k * 2);
        bf16_linear::forward(&third, &wd, &mut one, 1, k, n, true, &st).unwrap();
        st.sync().unwrap();
        assert_eq!(bits(&one.to_vec::<f32>().unwrap()), bits(&got[2 * n..3 * n]), "[{n}, {k}] {how:?}: one row alone");
    }
}
