//! Wide-residual kernels (crates/cuda/csrc/wres.cu): the host reference bit for bit (writes, reads, the FP8 activation
//! rounding and its edge cases), a fused launch against separate launches, row invariance, and an f64 expression of the
//! read numerically. Synthetic seeded inputs; no pack needed.
#![cfg(not(gb_no_cuda))]

mod common;

use common::{cos_rel_rms, Rng};
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::wres::reference;
use gb_cuda::wres::*;
use gb_cuda::{device_available, DevBuf, Stream};
use std::time::Instant;

const EPS: f32 = 1e-5;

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

/// A sublayer's constants and tensors.
#[derive(Clone)]
struct Layer {
    read: [[f32; STREAMS]; 2],
    weight: [Vec<f32>; 2],
    gain: [f32; STREAMS],
    retention: [f32; STREAMS],
}

impl Layer {
    fn random(rng: &mut Rng) -> Self {
        let l3 = |rng: &mut Rng| [rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0)];
        Self {
            read: [Factors::read(l3(rng)), Factors::read(l3(rng))],
            weight: [rng.vec(DIM, 0.2, 2.0), rng.vec(DIM, 0.2, 2.0)],
            gain: Factors::gain(l3(rng)),
            retention: Factors::retention(l3(rng), 0.1),
        }
    }
}

/// Streams with a spread of magnitudes across rows (so the FP8 scales differ block to block and row to row).
fn random_streams(rng: &mut Rng, rows: usize) -> Vec<u16> {
    let mut v = Vec::with_capacity(rows * ROW_ELEMS);
    for t in 0..rows {
        let amp = [0.02f32, 1.0, 40.0, 3000.0][t % 4];
        v.extend(bf(rng.vec(ROW_ELEMS, -amp, amp)));
    }
    v
}

/// What one launch did, on the host: the streams and up to two outputs.
struct Out {
    streams: Vec<u16>,
    y: Vec<Vec<u16>>,
}

/// One device launch: `write` = (update, extra), `reads` = which of the layer's two reads, each with its fp8 flag.
fn launch(st: &Stream, l: &Layer, streams: &[u16], write: Option<(&[u16], Option<&[u16]>)>, reads: &[(usize, bool)]) -> Out {
    let rows = streams.len() / ROW_ELEMS;
    let mut sd = dev(streams);
    let bufs = write.map(|(u, e)| (dev(u), e.map(dev)));
    let w = bufs.as_ref().map(|(u, e)| Write { update: u, extra: e.as_ref(), gain: l.gain, retention: l.retention });
    let wd: Vec<DevBuf> = reads.iter().map(|&(k, _)| dev(&l.weight[k])).collect();
    let mut od: Vec<DevBuf> = reads.iter().map(|_| DevBuf::zeroed(rows * DIM * 2).unwrap()).collect();
    {
        let mut rd: Vec<Read> = reads
            .iter()
            .zip(&wd)
            .zip(od.iter_mut())
            .map(|((&(k, fp8), w), out)| Read { factor: l.read[k], weight: w, eps: EPS, fp8, out })
            .collect();
        step(st, &mut sd, rows, w.as_ref(), &mut rd).unwrap();
    }
    st.sync().unwrap();
    Out { streams: sd.to_vec::<u16>().unwrap(), y: od.iter().map(|o| o.to_vec::<u16>().unwrap()).collect() }
}

/// The same on the host reference.
fn host(l: &Layer, streams: &[u16], write: Option<(&[u16], Option<&[u16]>)>, reads: &[(usize, bool)]) -> Out {
    let mut s = streams.to_vec();
    if let Some((u, e)) = write {
        reference::write(&mut s, u, e, l.gain, l.retention);
    }
    let y = reads.iter().map(|&(k, fp8)| reference::read(&s, l.read[k], &l.weight[k], EPS, fp8)).collect();
    Out { streams: s, y }
}

fn assert_same(what: &str, got: &Out, want: &Out) {
    let diff = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    assert_eq!(got.streams.len(), want.streams.len());
    assert_eq!(diff(&got.streams, &want.streams), 0, "{what}: streams differ");
    assert_eq!(got.y.len(), want.y.len());
    for (k, (a, b)) in got.y.iter().zip(&want.y).enumerate() {
        assert_eq!(diff(a, b), 0, "{what}: read {k} differs in {} of {} values", diff(a, b), a.len());
    }
}

const SHAPES: [&[(usize, bool)]; 6] =
    [&[], &[(0, false)], &[(1, true)], &[(0, false), (1, true)], &[(0, true), (1, false)], &[(1, true), (0, true)]];

#[test]
fn step_matches_host_reference_bit_for_bit() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x7772_6501);
    for rows in [1usize, 3, 17] {
        let l = Layer::random(&mut rng);
        let s = random_streams(&mut rng, rows);
        let (u, e) = (bf(rng.vec(rows * DIM, -8.0, 8.0)), bf(rng.vec(rows * DIM, -8.0, 8.0)));
        for reads in SHAPES {
            for write in [None, Some((&u[..], None)), Some((&u[..], Some(&e[..])))] {
                if write.is_none() && reads.is_empty() {
                    continue;
                }
                let what = format!(
                    "rows {rows} reads {reads:?} write {} extra {}",
                    write.is_some(),
                    write.is_some_and(|w| w.1.is_some())
                );
                assert_same(&what, &launch(&st, &l, &s, write, reads), &host(&l, &s, write, reads));
            }
        }
    }
}

/// A read in the launch of a write takes the stored bf16 streams: the fused launch equals a write launch followed by read
/// launches, for one and two updates.
#[test]
fn fused_launch_equals_separate_launches_bit_for_bit() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x7772_6502);
    let rows = 9;
    let l = Layer::random(&mut rng);
    let s = random_streams(&mut rng, rows);
    let (u, e) = (bf(rng.vec(rows * DIM, -8.0, 8.0)), bf(rng.vec(rows * DIM, -8.0, 8.0)));
    for extra in [None, Some(&e[..])] {
        let fused = launch(&st, &l, &s, Some((&u, extra)), &[(0, true), (1, false)]);
        let written = launch(&st, &l, &s, Some((&u, extra)), &[]);
        let a = launch(&st, &l, &written.streams, None, &[(0, true)]);
        let b = launch(&st, &l, &written.streams, None, &[(1, false)]);
        assert_eq!(a.streams, written.streams, "a read does not write the streams");
        let separate = Out { streams: written.streams, y: vec![a.y[0].clone(), b.y[0].clone()] };
        assert_same(&format!("extra {}", extra.is_some()), &fused, &separate);
    }
}

/// Every row of a batch gets the bits it gets alone, at any row count.
#[test]
fn rows_do_not_change_bits() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x7772_6503);
    let n = 131;
    let l = Layer::random(&mut rng);
    let s = random_streams(&mut rng, n);
    let (u, e) = (bf(rng.vec(n * DIM, -8.0, 8.0)), bf(rng.vec(n * DIM, -8.0, 8.0)));
    let reads: &[(usize, bool)] = &[(0, true), (1, false)];
    let whole = launch(&st, &l, &s, Some((&u, Some(&e))), reads);
    let mut at = 0;
    for rows in [1usize, 1, 2, 3, 16, 17, 27, 64] {
        let (r0, r1) = (at, at + rows);
        at = r1;
        let part = launch(
            &st,
            &l,
            &s[r0 * ROW_ELEMS..r1 * ROW_ELEMS],
            Some((&u[r0 * DIM..r1 * DIM], Some(&e[r0 * DIM..r1 * DIM]))),
            reads,
        );
        assert_eq!(part.streams, whole.streams[r0 * ROW_ELEMS..r1 * ROW_ELEMS], "streams of rows {r0}..{r1}");
        for k in 0..2 {
            assert_eq!(part.y[k], whole.y[k][r0 * DIM..r1 * DIM], "read {k} of rows {r0}..{r1}");
        }
    }
    assert_eq!(at, n);
}

/// The FP8 activation rounding alone against the host rule, on blocks built to hit its discrete choices.
#[test]
fn act_quant_edge_cases_match_host_bit_for_bit() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x7772_6504);
    for width in [32usize, 768, 1024, 3072, 4096] {
        let rows = 5;
        let mut x = bf(rng.vec(rows * width, -6.0, 6.0));
        let mut block = |b: usize, f: &dyn Fn(usize) -> f32| {
            if (b + 1) * 32 <= x.len() {
                for i in 0..32 {
                    x[b * 32 + i] = f32_to_bf16(f(i));
                }
            }
        };
        block(0, &|_| 0.0); // an all-zero block
        block(1, &|i| if i == 5 { -448.0 } else { i as f32 }); // amax exactly 448: scale 1, integers up to 31 on the grid or tied
        block(2, &|i| if i == 31 { 896.0 } else { 17.0 + i as f32 }); // amax 448 * 2
        block(3, &|i| if i == 0 { 449.0 } else { 1.0625 }); // just past a power of two; ties at the new scale
        block(4, &|i| [1.0625, 1.1875, -1.0625, -1.1875, 432.0, 0.001953125, 0.0009765625, 0.0029296875][i % 8]); // ties, scale 1
        block(5, &|i| if i % 2 == 0 { 1.0e-38 } else { -3.0e-39 }); // tiny: the product amax / 448 is subnormal
        block(6, &|i| if i == 3 { 3.0e38 } else { -1.0e30 }); // huge
        block(7, &|i| if i == 9 { -0.0 } else { 0.0 }); // zeros of both signs
        block(8, &|i| (i as f32 - 15.5) * 1.0e-42); // subnormal inputs
        let mut d = dev(&x);
        act_quant(&st, &mut d, rows, width).unwrap();
        st.sync().unwrap();
        let got = d.to_vec::<u16>().unwrap();
        let mut want = x.clone();
        reference::act_quant(&mut want);
        let bad = got.iter().zip(&want).position(|(a, b)| a != b);
        assert!(
            bad.is_none(),
            "width {width}: value {:?} differs: in {:?} got {:?} want {:?}",
            bad,
            bad.map(|i| bf16_to_f32(x[i])),
            bad.map(|i| bf16_to_f32(got[i])),
            bad.map(|i| bf16_to_f32(want[i]))
        );
        let mut again = dev(&got);
        act_quant(&st, &mut again, rows, width).unwrap();
        st.sync().unwrap();
        assert_eq!(again.to_vec::<u16>().unwrap(), got, "width {width}: the rounding is idempotent");
    }
}

#[test]
fn fill_copies_the_row_into_three_streams() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x7772_6505);
    let rows = 6;
    let x = bf(rng.vec(rows * DIM, -4.0, 4.0));
    let mut s = DevBuf::zeroed(rows * ROW_ELEMS * 2).unwrap();
    fill(&st, &dev(&x), &mut s, rows).unwrap();
    st.sync().unwrap();
    let got = s.to_vec::<u16>().unwrap();
    for t in 0..rows {
        for k in 0..STREAMS {
            assert_eq!(got[t * ROW_ELEMS + k * DIM..t * ROW_ELEMS + (k + 1) * DIM], x[t * DIM..(t + 1) * DIM]);
        }
    }
}

/// The write and the read against the formulas in f64 with plain sums. Tolerances: the write and the read each end in one
/// bf16 rounding (relative 2^-9 at most a value), and the read's mix is rounded to bf16 before the norm.
#[test]
fn step_matches_f64_formulas() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x7772_6506);
    let rows = 8;
    let l = Layer::random(&mut rng);
    let s: Vec<u16> = bf(rng.vec(rows * ROW_ELEMS, -3.0, 3.0));
    let (u, e) = (bf(rng.vec(rows * DIM, -3.0, 3.0)), bf(rng.vec(rows * DIM, -3.0, 3.0)));
    let got = launch(&st, &l, &s, Some((&u, Some(&e))), &[(0, false)]);
    let f = |v: u16| bf16_to_f32(v) as f64;
    let (mut want_s, mut want_y) = (Vec::new(), Vec::new());
    for t in 0..rows {
        let mut x = vec![0f64; ROW_ELEMS];
        for k in 0..STREAMS {
            for c in 0..DIM {
                let upd = f(u[t * DIM + c]) + f(e[t * DIM + c]);
                x[k * DIM + c] = f(s[t * ROW_ELEMS + k * DIM + c]) * l.retention[k] as f64 + upd * l.gain[k] as f64;
            }
        }
        let m: Vec<f64> = (0..DIM).map(|c| (0..STREAMS).map(|k| l.read[0][k] as f64 * x[k * DIM + c]).sum()).collect();
        let r = 1.0 / (m.iter().map(|v| v * v).sum::<f64>() / DIM as f64 + EPS as f64).sqrt();
        want_y.extend(m.iter().zip(&l.weight[0]).map(|(m, w)| (m * r * *w as f64) as f32));
        want_s.extend(x.iter().map(|&v| v as f32));
    }
    let to_f = |v: &[u16]| v.iter().map(|&x| bf16_to_f32(x)).collect::<Vec<f32>>();
    let (cos_s, rel_s) = cos_rel_rms(&to_f(&got.streams), &want_s);
    let (cos_y, rel_y) = cos_rel_rms(&to_f(&got.y[0]), &want_y);
    eprintln!("write vs f64: cos {cos_s:.9} rel {rel_s:.3e} | read vs f64: cos {cos_y:.9} rel {rel_y:.3e}");
    assert!(cos_s > 0.999_99 && rel_s < 2e-3, "streams cos {cos_s} rel {rel_s}");
    assert!(cos_y > 0.999_98 && rel_y < 5e-3, "read cos {cos_y} rel {rel_y}");
}

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn h_u16(v: &[u16]) -> u64 {
    fnv64(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

/// Golden hashes of the wide-residual kernels on seeded synthetic inputs (no pack needed).
///
///     REXL3_GOLDEN_OUT=testdata/gpu/golden_wres.txt cargo test --release -p gb-cuda --test wres golden_wres_hashes -- --ignored
#[test]
#[ignore]
fn golden_wres_hashes() {
    need_gpu!();
    let path = std::env::var("REXL3_GOLDEN_OUT").expect("REXL3_GOLDEN_OUT");
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x0077_7265);
    let mut out = String::new();
    for (ci, rows) in [1usize, 4, 16, 33].into_iter().enumerate() {
        let l = Layer::random(&mut rng);
        let s = random_streams(&mut rng, rows);
        let (u, e) = (bf(rng.vec(rows * DIM, -8.0, 8.0)), bf(rng.vec(rows * DIM, -8.0, 8.0)));
        let a = launch(&st, &l, &s, None, &[(0, false), (1, true)]);
        let b = launch(&st, &l, &s, Some((&u, None)), &[(0, true)]);
        let c = launch(&st, &l, &s, Some((&u, Some(&e))), &[(1, false), (0, true)]);
        out += &format!("case {ci} rows {rows} reads a {:016x} b {:016x}\n", h_u16(&a.y[0]), h_u16(&a.y[1]));
        out += &format!("case {ci} rows {rows} write s {:016x} read c {:016x}\n", h_u16(&b.streams), h_u16(&b.y[0]));
        out += &format!(
            "case {ci} rows {rows} write2 s {:016x} reads {:016x} {:016x}\n",
            h_u16(&c.streams),
            h_u16(&c.y[0]),
            h_u16(&c.y[1])
        );
    }
    let mut x = dev(&bf(rng.vec(7 * 768, -50.0, 50.0)));
    act_quant(&st, &mut x, 7, 768).unwrap();
    st.sync().unwrap();
    out += &format!("act quant 7 x 768 {:016x}\n", h_u16(&x.to_vec::<u16>().unwrap()));
    std::fs::write(&path, out).unwrap();
}

/// A token's wide-residual work at the model's depth, and a prefill slice's. A block of the model costs three launches:
/// reads A and B; the mixer's write with read C; the feed-forward's write (here joined with the next block's reads A and
/// B, so 2 launches a block and 80 a token for 40 blocks). Kernel time only, wall clock around stream syncs.
///
/// cargo test --release -p gb-cuda --test wres bench_token -- --ignored --nocapture
#[test]
#[ignore]
fn bench_token() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x7772_6bbb);
    let l = Layer::random(&mut rng);
    let (w0, w1) = (dev(&l.weight[0]), dev(&l.weight[1]));
    for rows in [1usize, 4, 1024, 4096] {
        let mut s = dev(&bf(rng.vec(rows * ROW_ELEMS, -3.0, 3.0)));
        let (u, e) = (dev(&bf(rng.vec(rows * DIM, -0.01, 0.01))), dev(&bf(rng.vec(rows * DIM, -0.01, 0.01))));
        let mut ya = DevBuf::zeroed(rows * DIM * 2).unwrap();
        let mut yb = DevBuf::zeroed(rows * DIM * 2).unwrap();
        let mut token = |st: &Stream| {
            for _ in 0..40 {
                // the feed-forward's write of the previous block with this block's reads A and B
                let w = Write { update: &u, extra: Some(&e), gain: l.gain, retention: l.retention };
                let mut rd = [
                    Read { factor: l.read[0], weight: &w0, eps: EPS, fp8: false, out: &mut ya },
                    Read { factor: l.read[1], weight: &w1, eps: EPS, fp8: false, out: &mut yb },
                ];
                step(st, &mut s, rows, Some(&w), &mut rd).unwrap();
                // the mixer's write with read C
                let w = Write { update: &u, extra: None, gain: l.gain, retention: l.retention };
                let mut rd = [Read { factor: l.read[1], weight: &w1, eps: EPS, fp8: true, out: &mut ya }];
                step(st, &mut s, rows, Some(&w), &mut rd).unwrap();
            }
        };
        for _ in 0..3 {
            token(&st);
        }
        st.sync().unwrap();
        let mut times: Vec<f64> = (0..5)
            .map(|_| {
                let t0 = Instant::now();
                token(&st);
                st.sync().unwrap();
                t0.elapsed().as_secs_f64()
            })
            .collect();
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let t = times[2];
        // bytes a row: 80 writes (streams read and written, update read; 40 with a second update) and 120 reads written
        let bytes = rows as f64 * (80.0 * (2.0 * 18432.0 + 6144.0) + 40.0 * 6144.0 + 120.0 * 6144.0);
        eprintln!(
            "{rows} row(s), 40 blocks, 80 launches: {:.1} us ({:.2} us a launch, {:.3} us a row); bytes {:.1} MB, {:.1} us at 235 GB/s ({:.0}% of the byte rate)",
            t * 1e6,
            t * 1e6 / 80.0,
            t * 1e6 / rows as f64,
            bytes / 1e6,
            bytes / 235e9 * 1e6,
            bytes / 235e9 / t * 100.0
        );
    }
}
