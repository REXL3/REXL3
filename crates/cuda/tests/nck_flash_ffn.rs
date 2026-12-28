//! The NemoChonk kernels that are not a mixer, at Flash's sizes (width 5632, latent 1536): the wide residual, the router with
//! its bias in logit space, the activations without FP8, the combine, and the drafter's norms. The host reference bit for bit
//! where no exp or tanh is involved, and row invariance. Synthetic seeded inputs. (Nano's sizes: tests/wres.rs, nmc_ffn.rs.)
#![cfg(not(gb_no_cuda))]

mod common;

use common::Rng;
use gb_cuda::nck_geom::Geom;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16, round_bf16};
use gb_cuda::{device_available, nck_mtp, nmc_ffn, wres, DevBuf, Stream};
use nmc_ffn::{ActIn, ActMode, BiasSpace, EXPERTS, TOP_K};
use wres::{Factors, Read, Write, STREAMS};

const G: Geom = Geom::FLASH;
const D: usize = G.dim;
const LAT: usize = G.latent;
const EPS: f32 = 1e-5;
const SCALE: f32 = 3.16;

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
fn same16(what: &str, a: &[u16], b: &[u16]) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
    assert_eq!(n, 0, "{what}: {n} of {} differ", a.len());
}
fn same32(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let n = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert_eq!(n, 0, "{what}: {n} of {} differ", a.len());
}
/// Rows of a spread of magnitudes.
fn rows_of(rng: &mut Rng, rows: usize, width: usize) -> Vec<u16> {
    (0..rows).flat_map(|t| bf(rng.vec(width, -[1.0f32, 0.05, 6.0, 300.0][t % 4], [1.0f32, 0.05, 6.0, 300.0][t % 4]))).collect()
}

#[test]
fn wide_residual_matches_the_host_and_rows_do_not_change_bits() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4657_0001);
    let l3 = |r: &mut Rng| [r.uniform(-3.0, 3.0), r.uniform(-3.0, 3.0), r.uniform(-3.0, 3.0)];
    let f = [Factors::read(l3(&mut rng)), Factors::read(l3(&mut rng))];
    let (gain, retention) = (Factors::gain(l3(&mut rng)), Factors::retention(l3(&mut rng), 0.1));
    let nw = [rng.vec(D, 0.2, 2.0), rng.vec(D, 0.2, 2.0)];
    let rows = 9;
    let (s, u, e) = (rows_of(&mut rng, rows, STREAMS * D), rows_of(&mut rng, rows, D), rows_of(&mut rng, rows, D));
    let launch = |s: &[u16], w: Option<(&[u16], Option<&[u16]>)>, fp8: [bool; 2]| {
        let n = s.len() / (STREAMS * D);
        let mut sd = dev(s);
        let bufs = w.map(|(u, e)| (dev(u), e.map(dev)));
        let wr = bufs.as_ref().map(|(u, e)| Write { update: u, extra: e.as_ref(), gain, retention });
        let (w0, w1) = (dev(&nw[0]), dev(&nw[1]));
        let (mut y0, mut y1) = (DevBuf::zeroed(n * D * 2).unwrap(), DevBuf::zeroed(n * D * 2).unwrap());
        let mut rd = [
            Read { factor: f[0], weight: &w0, eps: EPS, fp8: fp8[0], out: &mut y0 },
            Read { factor: f[1], weight: &w1, eps: EPS, fp8: fp8[1], out: &mut y1 },
        ];
        wres::step_for(G, &st, &mut sd, n, wr.as_ref(), &mut rd).unwrap();
        st.sync().unwrap();
        [sd.to_vec::<u16>().unwrap(), y0.to_vec().unwrap(), y1.to_vec().unwrap()]
    };
    let host = |s: &[u16], w: Option<(&[u16], Option<&[u16]>)>, fp8: [bool; 2]| {
        let mut s = s.to_vec();
        if let Some((u, e)) = w {
            wres::reference::write_dim(D, &mut s, u, e, gain, retention);
        }
        let y0 = wres::reference::read(&s, f[0], &nw[0], EPS, fp8[0]);
        let y1 = wres::reference::read(&s, f[1], &nw[1], EPS, fp8[1]);
        [s, y0, y1]
    };
    for (name, w, fp8) in [
        ("two bf16 reads", None, [false, false]),
        ("write, bf16 reads", Some((&u[..], None)), [false, false]),
        ("write of two, one fp8 read", Some((&u[..], Some(&e[..]))), [false, true]),
    ] {
        let (got, want) = (launch(&s, w, fp8), host(&s, w, fp8));
        for (i, part) in ["streams", "read 0", "read 1"].iter().enumerate() {
            same16(&format!("{name}: {part}"), &got[i], &want[i]);
        }
        for t in [0usize, 5, 8] {
            let r = |v: &[u16], w: usize| v[t * w..(t + 1) * w].to_vec();
            let (us, es) = (r(&u, D), r(&e, D));
            let w1 = w.map(|(_, x)| (&us[..], x.map(|_| &es[..])));
            let one = launch(&r(&s, STREAMS * D), w1, fp8);
            same16(&format!("{name}: row {t} alone, streams"), &one[0], &r(&got[0], STREAMS * D));
            same16(&format!("{name}: row {t} alone, read 0"), &one[1], &r(&got[1], D));
            same16(&format!("{name}: row {t} alone, read 1"), &one[2], &r(&got[2], D));
        }
    }
    let mut filled = DevBuf::zeroed(rows * STREAMS * D * 2).unwrap();
    wres::fill_for(G, &st, &dev(&u), &mut filled, rows).unwrap();
    st.sync().unwrap();
    let got = filled.to_vec::<u16>().unwrap();
    for (t, row) in got.chunks(STREAMS * D).enumerate() {
        row.chunks(D).for_each(|s| same16("fill", s, &u[t * D..(t + 1) * D]));
    }
}

#[test]
fn router_logits_match_the_host_at_every_row_count() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4657_0002);
    let gate = bf(rng.vec(EXPERTS * D, -0.08, 0.08));
    let h = rows_of(&mut rng, 11, D);
    let gd = dev(&gate);
    let run = |h: &[u16]| {
        let n = h.len() / D;
        let mut out = DevBuf::zeroed(n * EXPERTS * 4).unwrap();
        nmc_ffn::router_logits_for(G, &st, &dev(h), &gd, &mut out, n).unwrap();
        st.sync().unwrap();
        out.to_vec::<f32>().unwrap()
    };
    let all = run(&h);
    same32("logits", &all, &nmc_ffn::reference::router_logits(&h, &gate));
    for n in [1usize, 7, 8, 9] {
        same32(&format!("{n} rows"), &run(&h[..n * D]), &all[..n * EXPERTS]);
        same32(&format!("row {n} alone"), &run(&h[n * D..(n + 1) * D]), &all[n * EXPERTS..(n + 1) * EXPERTS]);
    }
}

#[test]
fn the_logit_space_bias_picks_by_the_biased_logit_and_weighs_by_the_sigmoid() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4657_0003);
    let rows = 33;
    // logits far into the sigmoid's flat ends, where the two spaces order biased experts differently
    let logits = rng.vec(rows * EXPERTS, -9.0, 6.0);
    let bias = rng.vec(EXPERTS, -0.5, 0.5);
    let run = |space: BiasSpace, l: &[f32]| {
        let n = l.len() / EXPERTS;
        let (mut p, mut w) = (DevBuf::zeroed(n * TOP_K * 4).unwrap(), DevBuf::zeroed(n * TOP_K * 4).unwrap());
        nmc_ffn::route_in(space, &st, &dev(l), &dev(&bias), SCALE, &mut p, &mut w, n).unwrap();
        st.sync().unwrap();
        (p.to_vec::<i32>().unwrap(), w.to_vec::<f32>().unwrap())
    };
    let (pick, w) = run(BiasSpace::Logit, &logits);
    let (score_pick, _) = run(BiasSpace::Score, &logits);
    let mut apart = 0;
    for t in 0..rows {
        let r = t * TOP_K..(t + 1) * TOP_K;
        // the keys hold no exp, so the selection is the host's exactly
        let (hp, hw) = nmc_ffn::reference::route_in(BiasSpace::Logit, &logits[t * EXPERTS..(t + 1) * EXPERTS], &bias, SCALE);
        assert_eq!(&pick[r.clone()], &hp, "row {t}");
        for (a, b) in w[r.clone()].iter().zip(&hw) {
            assert!((a - b).abs() <= 4.0 * f32::EPSILON * b.abs(), "row {t}: weight {a} vs {b}");
        }
        apart += (pick[r.clone()] != score_pick[r]) as usize;
    }
    assert!(apart * 2 > rows, "the two bias spaces must disagree on most rows here: {apart} of {rows}");
    for t in [0usize, 17, 32] {
        let (p1, w1) = run(BiasSpace::Logit, &logits[t * EXPERTS..(t + 1) * EXPERTS]);
        assert_eq!(&p1[..], &pick[t * TOP_K..(t + 1) * TOP_K]);
        same32("weights of a row alone", &w1, &w[t * TOP_K..(t + 1) * TOP_K]);
    }
    // ties go to the lower expert, and a NaN logit sorts first
    let mut l = vec![-2.0f32; EXPERTS];
    let zero_bias_pick = |l: &[f32]| {
        let (mut p, mut w) = (DevBuf::zeroed(TOP_K * 4).unwrap(), DevBuf::zeroed(TOP_K * 4).unwrap());
        nmc_ffn::route_in(BiasSpace::Logit, &st, &dev(l), &dev(&[0f32; EXPERTS]), SCALE, &mut p, &mut w, 1).unwrap();
        st.sync().unwrap();
        p.to_vec::<i32>().unwrap()
    };
    (l[400], l[5], l[200]) = (3.0, 3.0, f32::NAN);
    assert_eq!(zero_bias_pick(&l), [200, 5, 400, 0, 1, 2, 3, 4, 6, 7]);
}

#[test]
fn activations_at_flash_widths() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4657_0004);
    let run = |x: &[f32], width: usize, mode: ActMode| {
        let mut out = DevBuf::zeroed(x.len() * 2).unwrap();
        nmc_ffn::act(&st, &dev(x), ActIn::F32, &mut out, x.len() / width, width, mode).unwrap();
        st.sync().unwrap();
        out.to_vec::<u16>().unwrap()
    };
    for (width, mode) in [
        (LAT, ActMode::Z),
        (G.expert_hidden, ActMode::expert(16.0)),
        (G.expert_hidden, ActMode::mlp_bf16(16.0)),
        (G.dense_hidden, ActMode::mlp_bf16(16.0)),
        (G.dense_hidden / 2, ActMode::mlp_bf16(16.0)),
    ] {
        let rows = 5;
        let x: Vec<f32> = (0..rows).flat_map(|t| rng.vec(width, -[0.5f32, 3.0, 20.0, 200.0][t % 4], 20.0)).collect();
        let (got, want) = (run(&x, width, mode), nmc_ffn::reference::act(&x, mode));
        let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        if mode.clamp.is_none() {
            assert_eq!(off, 0, "{mode:?} width {width}");
        }
        let mut at: Vec<(u32, u16, u16)> = (0..got.len())
            .filter(|&i| got[i] != want[i])
            .map(|i| (if mode.pre_round { round_bf16(x[i]) } else { x[i] }.to_bits(), got[i], want[i]))
            .collect();
        at.sort_unstable();
        at.dedup();
        eprintln!("{mode:?} width {width}: {off} differ, at {} distinct inputs:", at.len());
        at.iter().take(6).for_each(|(x, a, b)| eprintln!("  x {} device {a:#x} host {b:#x}", f32::from_bits(*x)));
        // the device's tanh may differ from the host's in the last fp32 places, which moves a value one step of the output's grid
        // when it lies on a rounding midpoint. bf16 inputs repeat, so such inputs are counted once each.
        assert!(at.len() <= 3, "{mode:?} width {width}: {} distinct inputs differ", at.len());
        for (a, b) in got.iter().zip(&want) {
            if mode.fp8 {
                let (a, b) = (bf16_to_f32(*a), bf16_to_f32(*b));
                assert!((a - b).abs() <= b.abs() / 8.0 + 1e-30, "{mode:?} width {width}: {a} vs {b}");
            } else {
                assert!((*a as i32 - *b as i32).abs() <= 1, "{mode:?} width {width}: {a:#x} vs {b:#x}");
            }
        }
        same16("a row alone", &run(&x[3 * width..4 * width], width, mode), &got[3 * width..4 * width]);
        if mode == ActMode::mlp_bf16(16.0) && width == G.dense_hidden {
            // the two column halves of a split w1 activate to the halves of the whole
            for h in 0..2 {
                let cols = |v: &[f32]| {
                    v.chunks(width).flat_map(|r| r[h * width / 2..(h + 1) * width / 2].to_vec()).collect::<Vec<f32>>()
                };
                let half: Vec<u16> = got.chunks(width).flat_map(|r| r[h * width / 2..(h + 1) * width / 2].to_vec()).collect();
                same16("a column half", &run(&cols(&x), width / 2, mode), &half);
            }
        }
    }
}

#[test]
fn combine_matches_the_host_and_rows_do_not_change_bits() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4657_0005);
    let rows = 7;
    let y: Vec<f32> = (0..rows).flat_map(|t| rng.vec(TOP_K * LAT, -[1.0f32, 0.01, 50.0, 2000.0][t % 4], 1.0)).collect();
    let (w, norm) = (rng.vec(rows * TOP_K, 0.05, 0.6), rng.vec(LAT, 0.2, 2.0));
    let run = |y: &[f32], w: &[f32]| {
        let n = w.len() / TOP_K;
        let mut out = DevBuf::zeroed(n * LAT * 2).unwrap();
        nmc_ffn::combine_norm_for(G, &st, &dev(y), &dev(w), &dev(&norm), EPS, &mut out, n).unwrap();
        st.sync().unwrap();
        out.to_vec::<u16>().unwrap()
    };
    let got = run(&y, &w);
    for t in 0..rows {
        let (yt, wt) = (&y[t * TOP_K * LAT..(t + 1) * TOP_K * LAT], &w[t * TOP_K..(t + 1) * TOP_K]);
        same16(&format!("row {t}"), &got[t * LAT..(t + 1) * LAT], &nmc_ffn::reference::combine_norm(yt, wt, &norm, EPS));
        same16(&format!("row {t} alone"), &run(yt, wt), &got[t * LAT..(t + 1) * LAT]);
    }
}

/// The drafter's norm in its three forms against the plain sequential one, at Nano's width too (that kernel has no golden).
#[test]
fn mtp_norms_match_the_host() {
    need_gpu!();
    for g in [Geom::NANO, G] {
        mtp_norms_at(g);
    }
}

fn mtp_norms_at(g: Geom) {
    let d = g.dim;
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4657_0006);
    let rows = 4;
    let [a, b, c] = [0; 3].map(|_| rows_of(&mut rng, rows, d));
    let w = rng.vec(d, 0.2, 2.0);
    let f = |v: &[u16]| v.iter().map(|&x| bf16_to_f32(x)).collect::<Vec<f32>>();
    let host = |x: &[f32]| -> Vec<u16> {
        x.chunks(d)
            .flat_map(|x| {
                let var = x.iter().fold(0f32, |s, v| s + v * v) / d as f32;
                let r = 1.0 / (var + EPS).sqrt();
                x.iter().zip(&w).map(|(v, w)| f32_to_bf16(round_bf16(v * r) * w)).collect::<Vec<u16>>()
            })
            .collect()
    };
    let (ad, bd, cd, wd) = (dev(&a), dev(&b), dev(&c), dev(&w));
    let run = |x: nck_mtp::NormIn| {
        let mut out = DevBuf::zeroed(rows * d * 2).unwrap();
        nck_mtp::norm_for(g, &st, x, &wd, EPS, &mut out, 0, d, rows).unwrap();
        st.sync().unwrap();
        out.to_vec::<u16>().unwrap()
    };
    let sum: Vec<f32> = f(&a).iter().zip(f(&b)).map(|(x, y)| x + y).collect();
    let mut rounded = DevBuf::zeroed(rows * d * 2).unwrap();
    same16("a", &run(nck_mtp::NormIn::Rows { a: &ad, stride: d, src: None }), &host(&f(&a)));
    let src = dev(&[2i32, 0, 3, 3]);
    let picked: Vec<f32> = [2usize, 0, 3, 3].iter().flat_map(|&r| f(&a[r * d..(r + 1) * d])).collect();
    same16("a[src]", &run(nck_mtp::NormIn::Rows { a: &ad, stride: d, src: Some((&src, rows)) }), &host(&picked));
    same16("a + b", &run(nck_mtp::NormIn::Sum { a: &ad, b: &bd, rounded: &mut rounded }), &host(&sum));
    same16("bf16(a + b)", &rounded.to_vec::<u16>().unwrap(), &bf(sum.clone()));
    let three: Vec<f32> = sum.iter().zip(f(&c)).map(|(x, y)| round_bf16(*x) + y).collect();
    same16("bf16(a + b) + c", &run(nck_mtp::NormIn::SumThenAdd { a: &ad, b: &bd, c: &cd }), &host(&three));
}

/// The BF16 projections of the mixers (decay 40, beta 120, indexer key 128, head weights 8, indexer query 1,024 outputs over
/// 5632 inputs): a row's sums at any row count, and a rank's part of the outputs, are the whole call's.
#[test]
fn bf16_projections_keep_rows_and_output_slices() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(0x4646_0009);
    let run = |x: &[u16], w: &[u16]| {
        let (rows, n) = (x.len() / D, w.len() / D);
        let mut y = DevBuf::zeroed(rows * n * 4).unwrap();
        gb_cuda::mla_gated::bf16_linear_f32(&dev(x), &dev(w), &mut y, rows, D, n, &st).unwrap();
        st.sync().unwrap();
        y.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
    };
    let rows = 130;
    let x = bf(r.vec(rows * D, -3.0, 3.0));
    for n in [8usize, 40, 120, 128, 1024] {
        let w = bf(r.vec(n * D, -0.3, 0.3));
        let all = run(&x, &w);
        assert!(all.iter().any(|b| b << 1 != 0));
        for (t0, t1) in [(0, 1), (129, 130), (3, 7), (0, 5), (1, 17), (2, 66)] {
            assert!(run(&x[t0 * D..t1 * D], &w) == all[t0 * n..t1 * n], "{n} outputs: rows {t0}..{t1}");
        }
        for (m, xs) in [(1usize, &x[..D]), (5, &x[..5 * D]), (rows, &x[..])] {
            for c0 in [0, n / 2] {
                let want: Vec<u32> = all.chunks(n).take(m).flat_map(|y| y[c0..c0 + n / 2].to_vec()).collect();
                assert!(run(xs, &w[c0 * D..(c0 + n / 2) * D]) == want, "{n} outputs: {m} rows, outputs {c0}..");
            }
        }
    }
}

#[test]
fn unbuilt_sizes_are_refused() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let odd = Geom { dim: 4096, latent: 1024, ..G };
    let (x, mut y) = (DevBuf::zeroed(1 << 20).unwrap(), DevBuf::zeroed(1 << 20).unwrap());
    assert!(wres::fill_for(odd, &st, &x, &mut y, 1).is_err());
    assert!(nmc_ffn::router_logits_for(odd, &st, &x, &x, &mut y, 1).is_err());
    assert!(nmc_ffn::combine_norm_for(odd, &st, &x, &x, &x, EPS, &mut y, 1).is_err());
}

/// FNV-1a of the values' bytes.
fn fnv<T: Copy>(v: &[T]) -> u64 {
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    b.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// The gate (`scripts/gpu_gate.sh`) names a file in REXL3_GOLDEN_OUT and compares it itself; run by hand, the test compares.
fn check_golden(name: &str, text: &str) {
    if let Ok(out) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&out, text).unwrap_or_else(|e| panic!("{out}: {e}"));
        return;
    }
    let (path, want) = common::golden::check_file(name, text);
    assert_eq!(text, want, "golden {}", path.display());
}

/// Regenerate: REXL3_GOLDEN_WRITE=1 cargo test --release -p gb-cuda --test nck_flash_ffn golden_nck_flash_ffn_hashes -- --ignored
#[test]
#[ignore]
fn golden_nck_flash_ffn_hashes() {
    need_gpu!();
    let mut text = String::new();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4657_7a00);
    let buf = |bytes: usize| DevBuf::zeroed(bytes).unwrap();
    let h16 = |b: &DevBuf| {
        st.sync().unwrap();
        fnv(&b.to_vec::<u16>().unwrap())
    };
    for rows in [1usize, 4, 33] {
        let (s, u) = (rows_of(&mut rng, rows, STREAMS * D), rows_of(&mut rng, rows, D));
        let l = [0.4f32, -1.1, 0.7];
        let (mut sd, ud, nw) = (dev(&s), dev(&u), dev(&rng.vec(D, 0.2, 2.0)));
        let (mut a, mut b) = (buf(rows * D * 2), buf(rows * D * 2));
        let wr = Write { update: &ud, extra: None, gain: Factors::gain(l), retention: Factors::retention(l, 0.1) };
        let mut rd = [
            Read { factor: Factors::read(l), weight: &nw, eps: EPS, fp8: false, out: &mut a },
            Read { factor: Factors::read([-0.3, 0.2, 1.0]), weight: &nw, eps: EPS, fp8: true, out: &mut b },
        ];
        wres::step_for(G, &st, &mut sd, rows, Some(&wr), &mut rd).unwrap();
        text += &format!("rows {rows} residual streams {:016x} bf16 read {:016x} fp8 read {:016x}\n", h16(&sd), h16(&a), h16(&b));

        let gate = dev(&bf(rng.vec(EXPERTS * D, -0.08, 0.08)));
        let mut logits = buf(rows * EXPERTS * 4);
        nmc_ffn::router_logits_for(G, &st, &ud, &gate, &mut logits, rows).unwrap();
        let bias = dev(&rng.vec(EXPERTS, -0.5, 0.5));
        let (mut pick, mut w) = (buf(rows * TOP_K * 4), buf(rows * TOP_K * 4));
        nmc_ffn::route_in(BiasSpace::Logit, &st, &logits, &bias, SCALE, &mut pick, &mut w, rows).unwrap();
        text += &format!("rows {rows} router logits {:016x} pick {:016x} weights {:016x}\n", h16(&logits), h16(&pick), h16(&w));

        let y = dev(&rng.vec(rows * TOP_K * LAT, -2.0, 2.0));
        let mut out = buf(rows * LAT * 2);
        nmc_ffn::combine_norm_for(G, &st, &y, &w, &dev(&rng.vec(LAT, 0.2, 2.0)), EPS, &mut out, rows).unwrap();
        text += &format!("rows {rows} combine {:016x}\n", h16(&out));

        nck_mtp::norm_for(G, &st, nck_mtp::NormIn::Rows { a: &ud, stride: D, src: None }, &nw, EPS, &mut a, 0, D, rows).unwrap();
        text += &format!("rows {rows} drafter norm {:016x}\n", h16(&a));
        for (width, mode) in [(G.dense_hidden, ActMode::mlp_bf16(16.0)), (G.expert_hidden, ActMode::expert(16.0))] {
            let mut out = buf(rows * width * 2);
            nmc_ffn::act(&st, &dev(&rng.vec(rows * width, -20.0, 20.0)), ActIn::F32, &mut out, rows, width, mode).unwrap();
            text += &format!("rows {rows} activation {width} fp8 {} {:016x}\n", mode.fp8, h16(&out));
        }
    }
    check_golden("golden_nck_flash_ffn.txt", &text);
}
