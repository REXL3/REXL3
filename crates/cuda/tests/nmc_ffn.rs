//! NemoChonk feed-forward kernels (crates/cuda/csrc/nmc_ffn.cu): the router's logits and selection, the clamped squared
//! ReLU with its roundings, and the expert combine with the latent norm. The host reference bit for bit wherever no `exp`
//! or `tanh` is involved, numerically where one is; row invariance of every kernel bit for bit. Synthetic seeded inputs; no
//! pack needed.
#![cfg(not(gb_no_cuda))]

mod common;

use common::{cos_rel_rms, Rng};
use gb_cuda::nmc_ffn::reference;
use gb_cuda::nmc_ffn::*;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};
use std::time::Instant;

const EPS: f32 = 1e-5;
const SCALE: f32 = 3.16;
const CLAMP: f32 = 16.0;

macro_rules! need_gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
    };
}

fn bf(v: Vec<f32>) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}

fn dev<T: Copy>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}

fn dev_logits(st: &Stream, h: &[u16], gate: &DevBuf) -> Vec<f32> {
    let rows = h.len() / DIM;
    let mut out = DevBuf::zeroed(rows * EXPERTS * 4).unwrap();
    router_logits(st, &dev(h), gate, &mut out, rows).unwrap();
    st.sync().unwrap();
    out.to_vec::<f32>().unwrap()
}

fn dev_route(st: &Stream, logits: &[f32], bias: &[f32]) -> (Vec<i32>, Vec<f32>) {
    let rows = logits.len() / EXPERTS;
    let (mut pick, mut w) = (DevBuf::zeroed(rows * TOP_K * 4).unwrap(), DevBuf::zeroed(rows * TOP_K * 4).unwrap());
    route(st, &dev(logits), &dev(bias), SCALE, &mut pick, &mut w, rows).unwrap();
    st.sync().unwrap();
    (pick.to_vec::<i32>().unwrap(), w.to_vec::<f32>().unwrap())
}

fn dev_act_f32(st: &Stream, x: &[f32], width: usize, mode: ActMode) -> Vec<u16> {
    let rows = x.len() / width;
    let mut out = DevBuf::zeroed(x.len() * 2).unwrap();
    act(st, &dev(x), ActIn::F32, &mut out, rows, width, mode).unwrap();
    st.sync().unwrap();
    out.to_vec::<u16>().unwrap()
}

fn dev_combine(st: &Stream, y: &[f32], w: &[f32], norm: &[f32]) -> Vec<u16> {
    let rows = w.len() / TOP_K;
    let mut out = DevBuf::zeroed(rows * LATENT * 2).unwrap();
    combine_norm(st, &dev(y), &dev(w), &dev(norm), EPS, &mut out, rows).unwrap();
    st.sync().unwrap();
    out.to_vec::<u16>().unwrap()
}

/// Rows of a spread of magnitudes.
fn random_h(rng: &mut Rng, rows: usize) -> Vec<u16> {
    let mut v = Vec::with_capacity(rows * DIM);
    for t in 0..rows {
        let amp = [1.0f32, 0.05, 6.0, 30.0][t % 4];
        v.extend(bf(rng.vec(DIM, -amp, amp)));
    }
    v
}

#[test]
fn logits_match_host_reference_bit_for_bit_at_every_row_count() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x6e6d_6301);
    let gate_h = bf(rng.vec(EXPERTS * DIM, -0.08, 0.08));
    let gate = dev(&gate_h);
    // 19 rows: two full blocks of 8 and a part
    let h = random_h(&mut rng, 19);
    let all = dev_logits(&st, &h, &gate);
    let want = reference::router_logits(&h, &gate_h);
    assert_eq!(all.len(), want.len());
    for (i, (a, b)) in all.iter().zip(&want).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "row {} expert {}: device {a} host {b}", i / EXPERTS, i % EXPERTS);
    }
    // a row alone, and inside windows of other sizes, has the same bits
    for rows in [1usize, 2, 3, 7, 8, 9, 16, 17] {
        let got = dev_logits(&st, &h[..rows * DIM], &gate);
        assert!(got.iter().zip(&all).all(|(a, b)| a.to_bits() == b.to_bits()), "{rows} rows");
        let last = dev_logits(&st, &h[(rows - 1) * DIM..rows * DIM], &gate);
        assert!(last.iter().zip(&all[(rows - 1) * EXPERTS..]).all(|(a, b)| a.to_bits() == b.to_bits()), "row {rows} alone");
    }
}

#[test]
fn route_selects_as_the_host_and_weights_within_rounding() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x6e6d_6302);
    let rows = 33;
    let logits = rng.vec(rows * EXPERTS, -6.0, 6.0);
    let bias = rng.vec(EXPERTS, -0.05, 0.05);
    let (pick, w) = dev_route(&st, &logits, &bias);
    let mut compared = 0;
    for t in 0..rows {
        let l = &logits[t * EXPERTS..(t + 1) * EXPERTS];
        let (hp, hw) = reference::route(l, &bias, SCALE);
        // the host's exp may differ from the device's in the last place: compare the selection only where the first
        // eleven keys are further apart than that
        let mut keys: Vec<f32> = l.iter().zip(&bias).map(|(x, b)| reference::sigmoid(*x) + b).collect();
        keys.sort_by(|a, b| b.total_cmp(a));
        if keys.windows(2).take(TOP_K).any(|p| p[0] - p[1] < 1e-5) {
            continue;
        }
        compared += 1;
        assert_eq!(&pick[t * TOP_K..(t + 1) * TOP_K], &hp, "row {t}");
        for k in 0..TOP_K {
            let (a, b) = (w[t * TOP_K + k], hw[k]);
            assert!((a - b).abs() <= 4.0 * f32::EPSILON * b.abs(), "row {t} rank {k}: device {a} host {b}");
        }
        // the weights sum to the scale
        let sum: f32 = w[t * TOP_K..(t + 1) * TOP_K].iter().sum();
        assert!((sum - SCALE).abs() < 1e-5, "row {t}: weights sum to {sum}");
    }
    assert!(compared >= rows / 2, "only {compared} of {rows} rows had separated keys");
    // row invariance: a row alone
    for t in [0usize, 1, 16, 32] {
        let (p1, w1) = dev_route(&st, &logits[t * EXPERTS..(t + 1) * EXPERTS], &bias);
        assert_eq!(&p1[..], &pick[t * TOP_K..(t + 1) * TOP_K]);
        assert!(w1.iter().zip(&w[t * TOP_K..]).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn route_breaks_ties_to_the_lower_expert_and_selects_on_the_biased_key() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut logits = vec![0.5f32; 4 * EXPERTS];
    // every logit equal, no bias: experts 0..9 in order, equal weights
    let mut bias = vec![0f32; EXPERTS];
    let (p0, w0) = dev_route(&st, &logits[..EXPERTS], &bias);
    assert_eq!(p0, (0..10).collect::<Vec<i32>>());
    assert!(w0.iter().all(|w| w.to_bits() == w0[0].to_bits()));
    assert!((w0[0] - SCALE / 10.0).abs() < 1e-6);

    // equal logits; the bias lifts 300, then 511 and 31 equally (31 first), then the lowest ids
    bias[300] = 0.3;
    bias[511] = 0.2;
    bias[31] = 0.2;
    let (p1, w1) = dev_route(&st, &logits[..EXPERTS], &bias);
    assert_eq!(p1, [300, 31, 511, 0, 1, 2, 3, 4, 5, 6]);
    // the weights ignore the bias: all equal
    assert!(w1.iter().all(|w| w.to_bits() == w1[0].to_bits()));

    // a NaN logit sorts first; 77 has the largest logit; 5 and 400 tie exactly behind it
    let zero = vec![0f32; EXPERTS];
    let r2 = &mut logits[2 * EXPERTS..3 * EXPERTS];
    r2.fill(-1.0);
    r2[77] = 4.0;
    r2[5] = 2.0;
    r2[400] = 2.0;
    r2[200] = f32::NAN;
    let (p2, w2) = dev_route(&st, &logits[2 * EXPERTS..3 * EXPERTS], &zero);
    assert_eq!(p2, [200, 77, 5, 400, 0, 1, 2, 3, 4, 6]);
    assert!(w2.iter().all(|w| w.is_nan()), "a NaN sigmoid poisons the row's sum, as on the host");

    // logits so negative that every sigmoid is 0, and a negative bias on experts 0..9: experts 10..19 win
    let mut low = vec![0f32; EXPERTS];
    low[..10].fill(-0.25);
    logits[3 * EXPERTS..].fill(-200.0);
    let (p3, _) = dev_route(&st, &logits[3 * EXPERTS..], &low);
    assert_eq!(p3, (10..20).collect::<Vec<i32>>());

    // the four rows in one launch give the picks each gives alone
    let (pa, _) = dev_route(&st, &logits, &zero);
    assert_eq!(&pa[..TOP_K], &p0[..]);
    assert_eq!(&pa[2 * TOP_K..3 * TOP_K], &p2[..]);
    assert_eq!(&pa[3 * TOP_K..], &(0..10).collect::<Vec<i32>>()[..]);
    // and the host reference agrees on the constructed cases (equal logits give equal sigmoids on any libm)
    assert_eq!(&reference::route(&logits[..EXPERTS], &bias, SCALE).0[..], &p1[..]);
    assert_eq!(&reference::route(&logits[2 * EXPERTS..3 * EXPERTS], &zero, SCALE).0[..], &p2[..]);
    assert_eq!(&reference::route(&logits[3 * EXPERTS..], &low, SCALE).0[..], &p3[..]);
}

#[test]
fn rounding_steps_match_host_reference_bit_for_bit() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x6e6d_6303);
    let fp8_only = ActMode { pre_round: false, clamp: None, post_round: false, fp8: true };
    // every mode without the tanh, at the widths the model uses and at a small multiple of 32
    for (width, rows) in [(LATENT, 5usize), (4096, 3), (12288, 2), (96, 9)] {
        let mut x = Vec::with_capacity(rows * width);
        for t in 0..rows {
            let amp = [0.02f32, 1.0, 40.0, 3000.0, 1e-30][t % 5];
            x.extend(rng.vec(width, -amp, amp));
        }
        // edge blocks: zeros, one value in a block of zeros, exactly 448 and just past it, a negative zero, a value
        // near the largest bf16, the smallest normal, subnormals
        x[..64].fill(0.0);
        x[40] = -7.3;
        x[64] = 448.0;
        x[65] = 448.0 * 1.0001;
        x[70] = -0.0;
        x[96] = 3.0e38;
        x[97] = 1.0;
        x[128] = f32::MIN_POSITIVE;
        x[160] = 1e-40;
        // a block whose largest value is a subnormal: the scale rule's subnormal branch
        x[192..224].fill(0.0);
        x[200] = 1e-40;
        x[201] = -3e-41;
        for mode in [ActMode::Z, fp8_only, ActMode { pre_round: true, clamp: None, post_round: false, fp8: false }] {
            let got = dev_act_f32(&st, &x, width, mode);
            let want = reference::act(&x, mode);
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    a,
                    b,
                    "width {width} {mode:?} value {i} (x {}): device {} host {}",
                    x[i],
                    bf16_to_f32(*a),
                    bf16_to_f32(*b)
                );
            }
        }
        // a bf16 input, in place, is the fp32 path on the same values
        let xb = bf(x.clone());
        let wide: Vec<f32> = xb.iter().map(|v| bf16_to_f32(*v)).collect();
        let mut d = dev(&xb);
        act_in_place(&st, &mut d, rows, width, fp8_only).unwrap();
        st.sync().unwrap();
        assert_eq!(d.to_vec::<u16>().unwrap(), dev_act_f32(&st, &wide, width, fp8_only));
        assert_eq!(d.to_vec::<u16>().unwrap(), reference::act(&wide, fp8_only));
    }
}

#[test]
fn activation_matches_host_numerically_and_rows_do_not_change_bits() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x6e6d_6304);
    let (width, rows) = (4096usize, 12usize);
    let mut x = Vec::with_capacity(rows * width);
    for t in 0..rows {
        let amp = [0.5f32, 3.0, 20.0, 200.0][t % 4];
        x.extend(rng.vec(width, -amp, amp));
    }
    for mode in [ActMode::expert(CLAMP), ActMode::mlp(CLAMP), ActMode { fp8: false, ..ActMode::mlp(CLAMP) }] {
        let got = dev_act_f32(&st, &x, width, mode);
        let want = reference::act(&x, mode);
        // the device's tanh may differ from the host's in the last place, which can move a value one step of its grid:
        // nearly every value equal, none further than one E4M3 step (1/8 of its magnitude)
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        eprintln!("{mode:?}: {differ} of {} values differ from the host", got.len());
        assert!(differ * 1000 <= got.len(), "{mode:?}: {differ} of {} values differ from the host", got.len());
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            let (a, b) = (bf16_to_f32(*a), bf16_to_f32(*b));
            assert!((a - b).abs() <= b.abs() / 8.0 + 1e-30, "{mode:?} value {i} (x {}): device {a} host {b}", x[i]);
        }
        let g: Vec<f32> = got.iter().map(|v| bf16_to_f32(*v)).collect();
        let w: Vec<f32> = want.iter().map(|v| bf16_to_f32(*v)).collect();
        let (cos, rel) = cos_rel_rms(&g, &w);
        assert!(cos > 0.999_999 && rel < 1e-3, "{mode:?}: cos {cos} rel {rel}");
        // nothing negative, nothing above the clamp squared
        assert!(g.iter().all(|v| (0.0..=256.0).contains(v)), "{mode:?}");
        // rows alone and in a smaller window: the same bits
        for t in [0usize, 5, 11] {
            let one = dev_act_f32(&st, &x[t * width..(t + 1) * width], width, mode);
            assert_eq!(&one[..], &got[t * width..(t + 1) * width], "{mode:?} row {t} alone");
        }
        assert_eq!(&dev_act_f32(&st, &x[..7 * width], width, mode)[..], &got[..7 * width], "{mode:?} 7 rows");
    }
    // exact points of the activation: zero and negatives give 0, a large input saturates at 256, a NaN gives 0
    let mut edge = vec![0f32; 64];
    edge[..4].copy_from_slice(&[-5.0, 0.0, -0.0, f32::NEG_INFINITY]);
    edge[32..36].copy_from_slice(&[1e4, f32::INFINITY, 300.0, f32::NAN]);
    let y = dev_act_f32(&st, &edge, 64, ActMode::expert(CLAMP));
    assert!(y[..32].iter().all(|v| bf16_to_f32(*v) == 0.0));
    assert_eq!(y[32..36].iter().map(|v| bf16_to_f32(*v)).collect::<Vec<_>>(), [256.0, 256.0, 256.0, 0.0]);
}

/// Expert outputs, weights and a norm weight for `rows` tokens.
fn combine_case(rng: &mut Rng, rows: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut y = Vec::with_capacity(rows * TOP_K * LATENT);
    for t in 0..rows {
        let amp = [1.0f32, 0.01, 50.0, 2000.0][t % 4];
        y.extend(rng.vec(TOP_K * LATENT, -amp, amp));
    }
    let mut w = Vec::with_capacity(rows * TOP_K);
    for _ in 0..rows {
        let s = rng.vec(TOP_K, 0.05, 1.0);
        let sum: f32 = s.iter().sum();
        w.extend(s.iter().map(|x| x / sum * SCALE));
    }
    (y, w, rng.vec(LATENT, 0.2, 2.0))
}

#[test]
fn combine_matches_host_reference_bit_for_bit_and_rows_do_not_change_bits() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x6e6d_6305);
    let rows = 13;
    let (mut y, w, norm) = combine_case(&mut rng, rows);
    // a token whose experts all returned zeros: the norm divides by sqrt(eps) and writes zeros
    y[12 * TOP_K * LATENT..].fill(0.0);
    let got = dev_combine(&st, &y, &w, &norm);
    let row_y = |t: usize| &y[t * TOP_K * LATENT..(t + 1) * TOP_K * LATENT];
    for t in 0..rows {
        let want = reference::combine_norm(row_y(t), &w[t * TOP_K..(t + 1) * TOP_K], &norm, EPS);
        for (c, (a, b)) in got[t * LATENT..(t + 1) * LATENT].iter().zip(&want).enumerate() {
            assert_eq!(a, b, "row {t} value {c}: device {} host {}", bf16_to_f32(*a), bf16_to_f32(*b));
        }
    }
    assert!(got[12 * LATENT..].iter().all(|v| bf16_to_f32(*v) == 0.0));
    for t in [0usize, 6, 12] {
        let one = dev_combine(&st, row_y(t), &w[t * TOP_K..(t + 1) * TOP_K], &norm);
        assert_eq!(&one[..], &got[t * LATENT..(t + 1) * LATENT], "row {t} alone");
    }
}

#[test]
fn combine_and_logits_match_f64_formulas() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x6e6d_6306);
    let rows = 8;
    let (y, w, norm) = combine_case(&mut rng, rows);
    let got: Vec<f32> = dev_combine(&st, &y, &w, &norm).iter().map(|v| bf16_to_f32(*v)).collect();
    let mut want = Vec::with_capacity(rows * LATENT);
    for t in 0..rows {
        let z: Vec<f64> = (0..LATENT)
            .map(|c| (0..TOP_K).map(|k| y[(t * TOP_K + k) * LATENT + c] as f64 * w[t * TOP_K + k] as f64).sum())
            .collect();
        let var = z.iter().map(|v| v * v).sum::<f64>() / LATENT as f64;
        let r = 1.0 / (var + EPS as f64).sqrt();
        want.extend(z.iter().zip(&norm).map(|(v, n)| (v * r * *n as f64) as f32));
    }
    // twenty bf16 roundings in the sum and two after it, each about 2^-9 relative
    let (cos, rel) = cos_rel_rms(&got, &want);
    eprintln!("combine vs f64: cos {cos:.7} rel {rel:.2e}");
    assert!(cos > 0.9999 && rel < 1.5e-2, "cos {cos} rel {rel}");

    let gate_h = bf(rng.vec(EXPERTS * DIM, -0.08, 0.08));
    let h = random_h(&mut rng, 4);
    let got = dev_logits(&st, &h, &dev(&gate_h));
    let mut want = Vec::with_capacity(4 * EXPERTS);
    for row in h.chunks(DIM) {
        for g in gate_h.chunks(DIM) {
            want.push(row.iter().zip(g).map(|(a, b)| bf16_to_f32(*a) as f64 * bf16_to_f32(*b) as f64).sum::<f64>() as f32);
        }
    }
    let (cos, rel) = cos_rel_rms(&got, &want);
    eprintln!("logits vs f64: cos {cos:.9} rel {rel:.2e}");
    assert!(cos > 0.999_999_9 && rel < 1e-5, "cos {cos} rel {rel}");
}

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

fn h_u16(v: &[u16]) -> u64 {
    fnv64(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

fn h_u32(v: impl Iterator<Item = u32>) -> u64 {
    fnv64(&v.flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

/// Every kernel on seeded tensors, hashed.
///
/// REXL3_GOLDEN_OUT=<file> cargo test --release -p gb-cuda --test nmc_ffn golden_nmc_ffn_hashes -- --ignored
#[test]
#[ignore]
fn golden_nmc_ffn_hashes() {
    need_gpu!();
    let path = std::env::var("REXL3_GOLDEN_OUT").expect("REXL3_GOLDEN_OUT");
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x006e_6d63);
    let gate_h = bf(rng.vec(EXPERTS * DIM, -0.08, 0.08));
    let gate = dev(&gate_h);
    let bias = rng.vec(EXPERTS, -0.05, 0.05);
    let mut out = String::new();
    for (ci, rows) in [1usize, 4, 9, 33].into_iter().enumerate() {
        let h = random_h(&mut rng, rows);
        let logits = dev_logits(&st, &h, &gate);
        let (pick, w) = dev_route(&st, &logits, &bias);
        out += &format!(
            "case {ci} rows {rows} logits {:016x} pick {:016x} weights {:016x}\n",
            h_u32(logits.iter().map(|x| x.to_bits())),
            h_u32(pick.iter().map(|x| *x as u32)),
            h_u32(w.iter().map(|x| x.to_bits()))
        );
        let x = rng.vec(rows * 4096, -40.0, 40.0);
        out += &format!(
            "case {ci} rows {rows} act z {:016x} expert {:016x} mlp {:016x}\n",
            h_u16(&dev_act_f32(&st, &x[..rows * LATENT], LATENT, ActMode::Z)),
            h_u16(&dev_act_f32(&st, &x, 4096, ActMode::expert(CLAMP))),
            h_u16(&dev_act_f32(&st, &x, 4096, ActMode::mlp(CLAMP)))
        );
        let (y, _, norm) = combine_case(&mut rng, rows);
        out += &format!("case {ci} rows {rows} combine {:016x}\n", h_u16(&dev_combine(&st, &y, &w, &norm)));
    }
    std::fs::write(&path, out).unwrap();
}

fn median_us(st: &Stream, mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    st.sync().unwrap();
    let mut times: Vec<f64> = (0..7)
        .map(|_| {
            let t0 = Instant::now();
            f();
            st.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times[3]
}

/// Each kernel alone at the model's shapes against the bytes it moves at 235 GB/s, and the six launches an MoE layer adds
/// to its linears, over the model's 28 layers (a gate a layer, so no gate is in cache). Kernel time only, wall clock
/// around stream syncs, median of 7.
///
/// cargo test --release -p gb-cuda --test nmc_ffn bench_layer -- --ignored --nocapture
#[test]
#[ignore]
fn bench_layer() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x6e6d_63bb);
    let gates: Vec<DevBuf> = (0..28).map(|_| dev(&bf(rng.vec(EXPERTS * DIM, -0.08, 0.08)))).collect();
    let bias = dev(&rng.vec(EXPERTS, -0.05, 0.05));
    let norm = dev(&rng.vec(LATENT, 0.2, 2.0));
    for rows in [1usize, 4, 8, 64, 1024] {
        let h = dev(&random_h(&mut rng, rows));
        let mut logits = DevBuf::zeroed(rows * EXPERTS * 4).unwrap();
        let (mut pick, mut w) = (DevBuf::zeroed(rows * TOP_K * 4).unwrap(), DevBuf::zeroed(rows * TOP_K * 4).unwrap());
        let z = dev(&rng.vec(rows * LATENT, -4.0, 4.0));
        let mut z8 = DevBuf::zeroed(rows * LATENT * 2).unwrap();
        let a = dev(&rng.vec(rows * TOP_K * 4096, -4.0, 4.0));
        let mut a8 = DevBuf::zeroed(rows * TOP_K * 4096 * 2).unwrap();
        let s = dev(&rng.vec(rows * 4096, -4.0, 4.0));
        let mut s8 = DevBuf::zeroed(rows * 4096 * 2).unwrap();
        let y = dev(&rng.vec(rows * TOP_K * LATENT, -4.0, 4.0));
        let mut lat = DevBuf::zeroed(rows * LATENT * 2).unwrap();
        let report = |name: &str, us: f64, bytes: usize| {
            let roof = bytes as f64 / 235e9 * 1e6;
            eprintln!(
                "{rows:5} row(s) {name:12} {us:10.2} us ({:8.3} us a row); {:10.1} KB, {roof:9.2} us at 235 GB/s ({:3.0}% of the byte rate)",
                us / rows as f64,
                bytes as f64 / 1e3,
                100.0 * roof / us
            );
        };
        // bytes: the gate once a block of 8 rows and the rows once (their re-reads by the other experts stay in cache)
        let b_logits = rows.div_ceil(8) * EXPERTS * DIM * 2 + rows * DIM * 2 + rows * EXPERTS * 4;
        let b_route = rows * (EXPERTS * 4 + TOP_K * 8) + EXPERTS * 4;
        let b_act = |n: usize| n * 6; // an fp32 value read, a bf16 value written
        let b_combine = rows * (TOP_K * LATENT * 4 + TOP_K * 4 + LATENT * 2) + LATENT * 4;
        let t = median_us(&st, || router_logits(&st, &h, &gates[0], &mut logits, rows).unwrap());
        report("logits", t, b_logits);
        let t = median_us(&st, || route(&st, &logits, &bias, SCALE, &mut pick, &mut w, rows).unwrap());
        report("route", t, b_route);
        let t = median_us(&st, || act(&st, &z, ActIn::F32, &mut z8, rows, LATENT, ActMode::Z).unwrap());
        report("act z", t, b_act(rows * LATENT));
        let t = median_us(&st, || act(&st, &a, ActIn::F32, &mut a8, rows * TOP_K, 4096, ActMode::expert(CLAMP)).unwrap());
        report("act experts", t, b_act(rows * TOP_K * 4096));
        let t = median_us(&st, || act(&st, &s, ActIn::F32, &mut s8, rows, 4096, ActMode::mlp(CLAMP)).unwrap());
        report("act shared", t, b_act(rows * 4096));
        let t = median_us(&st, || combine_norm(&st, &y, &w, &norm, EPS, &mut lat, rows).unwrap());
        report("combine", t, b_combine);
        let t = median_us(&st, || {
            for g in &gates {
                router_logits(&st, &h, g, &mut logits, rows).unwrap();
                route(&st, &logits, &bias, SCALE, &mut pick, &mut w, rows).unwrap();
                act(&st, &z, ActIn::F32, &mut z8, rows, LATENT, ActMode::Z).unwrap();
                act(&st, &a, ActIn::F32, &mut a8, rows * TOP_K, 4096, ActMode::expert(CLAMP)).unwrap();
                act(&st, &s, ActIn::F32, &mut s8, rows, 4096, ActMode::mlp(CLAMP)).unwrap();
                combine_norm(&st, &y, &w, &norm, EPS, &mut lat, rows).unwrap();
            }
        });
        let bytes = 28 * (b_logits + b_route + b_act(rows * (LATENT + TOP_K * 4096 + 4096)) + b_combine);
        let roof = bytes as f64 / 235e9 * 1e6;
        eprintln!(
            "{rows:5} row(s) 28 layers, 168 launches: {t:.1} us ({:.2} us a launch, {:.2} us a row); {:.1} MB, {roof:.1} us at 235 GB/s ({:.0}% of the byte rate)",
            t / 168.0,
            t / rows as f64,
            bytes as f64 / 1e6,
            100.0 * roof / t
        );
    }
}
