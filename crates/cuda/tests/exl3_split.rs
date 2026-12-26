//! Exact tensor-parallel cuts of an EXL3 layer (`gb_cuda::exl3_split`, lane E GLM Phase 2 item 4), bit for bit against the full layer:
//!
//! * S1 column strips with the parent's plan: [`Exl3Weights::forward_strip`] (in place) and [`Exl3Weights::select_strips_planned`] (a
//!   copy) give the full layer's columns of those strips, on the decode path at 1-128 rows, and [`Exl3Weights::forward_big_strip`] /
//!   [`PlannedExl3::forward_big`] on the big path up to 2,048 rows; also for strips narrower than 64 strips (the shared expert's halves),
//!   where the strip's own shape would pick another plan;
//! * S2 K ranges: [`Exl3Weights::forward_split_partials`] of the ranges of a split of the parent's plan (halves, uneven, one split),
//!   gathered into `[sk][m][N]` and finished by [`Exl3Weights::finish_partials`], give the full forward bit for bit.
//!
//! Shapes: every GLM-5.3-Flash cut of the plan (KDA qkv / o_proj, MLA q_b / o_proj, the shared expert, lm_head vocab halves) at the
//! sc_4.10bpw widths (8 / 6 bits) and the 2.25bpw pack's (2-4 bits), and a K split of two (one split a rank).
//!
//!     cargo test --release -p gb-cuda --test exl3_split -- --test-threads=1 --nocapture
#![cfg(not(gb_no_cuda))]
mod common;

use common::*;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::checkpoint::{Group, LoadedGroup};
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_exl3::{Bits, Codebook};

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: not run");
            return;
        }
    };
}

fn normal(r: &mut Rng) -> f64 {
    let (a, b) = ((r.next_u64() >> 11) as f64 / (1u64 << 53) as f64, (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64);
    (-2.0 * a.max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

fn scale_vec(r: &mut Rng, n: usize, mag: f64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            f16_to_f64(f64_to_f16(
                (if r.next_u64() & 1 == 1 { -1.0 } else { 1.0 }) * mag * (0.5 + (r.next_u64() >> 40) as f64 / 16777216.0),
            ))
        })
        .collect()
}

fn synth(k: usize, n: usize, bits: usize, cb: Codebook, bias: bool, seed: u64) -> Exl3Weights {
    let mut r = Rng(seed);
    let words = (k / 16) * (n / 16) * 16 * bits;
    let trellis: Vec<i16> = (0..words).map(|_| r.next_u64() as i16).collect();
    let group = Group {
        prefix: "synthetic".into(),
        bits: Bits::from_twice(2 * bits as u8).unwrap(),
        codebook: cb,
        k,
        n,
        in_scales: "suh",
        out_scales: "svh",
        bias,
        files: vec![],
        bytes: 0,
    };
    let svh = scale_vec(&mut r, n, 1.0 / (k as f64).sqrt());
    let b = bias.then(|| scale_vec(&mut r, n, 0.5));
    let g = LoadedGroup { group, trellis, kt: k / 16, nt: n / 16, suh: scale_vec(&mut r, k, 1.0), svh, bias: b };
    Exl3Weights::from_loaded(&g).unwrap()
}

/// fp16 input rows.
fn input(r: &mut Rng, rows: usize, k: usize) -> Vec<u16> {
    (0..rows * k).map(|_| f64_to_f16(normal(r))).collect()
}

fn full_decode(w: &Exl3Weights, st: &Stream, x: &DevBuf, m: usize) -> Vec<f32> {
    let mut ws = DevBuf::zeroed(w.workspace_bytes(m).max(16)).unwrap();
    let mut y = DevBuf::zeroed(m * w.n * 4).unwrap();
    w.forward(x, &mut y, m, Dtype::F16, Dtype::F32, &mut ws, st).unwrap();
    st.sync().unwrap();
    y.to_vec().unwrap()
}

fn full_big(w: &Exl3Weights, st: &Stream, x: &DevBuf, m: usize) -> Vec<f32> {
    let mut ws = DevBuf::zeroed(w.big_workspace_bytes(m).max(16)).unwrap();
    let mut y = DevBuf::zeroed(m * w.n * 4).unwrap();
    w.forward_big(x, &mut y, m, Dtype::F16, Dtype::F32, &mut ws, st).unwrap();
    st.sync().unwrap();
    y.to_vec().unwrap()
}

/// The columns of strips `ranges` of `[m, n]` rows.
fn cols(y: &[f32], m: usize, n: usize, ranges: &[(usize, usize)]) -> Vec<f32> {
    let mut out = Vec::new();
    for r in 0..m {
        for &(lo, hi) in ranges {
            out.extend_from_slice(&y[r * n + lo * 128..r * n + hi * 128]);
        }
    }
    out
}

fn same(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()) {
        panic!("{what}: element {i} differs ({:e} vs {:e})", got[i], want[i]);
    }
}

const DECODE_ROWS: [usize; 10] = [1, 2, 7, 8, 16, 17, 33, 64, 65, 128];

/// S1 on the decode path: every strip range in place and as a planned copy equals the full layer's columns.
fn check_strips(w: &Exl3Weights, sets: &[Vec<(usize, usize)>], rows: &[usize], st: &Stream, seed: u64) -> usize {
    let (sk, wk) = w.plan().unwrap();
    let copies: Vec<_> = sets.iter().map(|s| w.select_strips_planned(s).unwrap()).collect();
    let mut r = Rng(seed);
    let mut n_checked = 0;
    for &m in rows {
        let xh = input(&mut r, m, w.k);
        let x = DevBuf::from_slice(&xh).unwrap();
        let full = full_decode(w, st, &x, m);
        for (si, set) in sets.iter().enumerate() {
            let want = cols(&full, m, w.n, set);
            // the planned copy
            let c = &copies[si];
            assert_eq!(c.plan, (sk, wk));
            let mut ws = DevBuf::zeroed(c.workspace_bytes(m).max(16)).unwrap();
            let mut y = DevBuf::zeroed(m * c.w.n * 4).unwrap();
            c.forward(&x, &mut y, m, Dtype::F16, Dtype::F32, &mut ws, st).unwrap();
            st.sync().unwrap();
            same(&format!("{}x{} {}-bit copy {set:?} at {m} rows", w.k, w.n, w.bits), &y.to_vec::<f32>().unwrap(), &want);
            // each range in place
            let mut got = vec![0f32; 0];
            let mut per: Vec<Vec<f32>> = Vec::new();
            for &(lo, hi) in set {
                let mut ws = DevBuf::zeroed(w.strip_workspace_bytes(hi - lo, m).max(16)).unwrap();
                let mut y = DevBuf::zeroed(m * (hi - lo) * 128 * 4).unwrap();
                w.forward_strip(lo, hi, &x, &mut y, m, Dtype::F16, Dtype::F32, &mut ws, st).unwrap();
                st.sync().unwrap();
                per.push(y.to_vec().unwrap());
            }
            for row in 0..m {
                for (j, &(lo, hi)) in set.iter().enumerate() {
                    let wd = (hi - lo) * 128;
                    got.extend_from_slice(&per[j][row * wd..(row + 1) * wd]);
                }
            }
            same(&format!("{}x{} {}-bit in place {set:?} at {m} rows", w.k, w.n, w.bits), &got, &want);
            n_checked += 1;
        }
    }
    n_checked
}

/// S2 on the decode path: the partials of each range gathered and finished equal the full forward.
fn check_splits(w: &Exl3Weights, cuts: &[Vec<(usize, usize)>], rows: &[usize], st: &Stream, seed: u64) -> usize {
    let (sk, _) = w.plan().unwrap();
    let mut r = Rng(seed);
    let mut n_checked = 0;
    for &m in rows {
        let xh = input(&mut r, m, w.k);
        let x = DevBuf::from_slice(&xh).unwrap();
        let full = full_decode(w, st, &x, m);
        for cut in cuts {
            let mut z = DevBuf::zeroed(sk * m * w.n * 4).unwrap();
            z.memset_async(0xCD, st).unwrap(); // every slot must be written by its range
            for &(s0, s1) in cut {
                let (k0, k1) = w.split_k_range(s0, s1).unwrap();
                let xr: Vec<u16> = (0..m).flat_map(|row| xh[row * w.k + k0..row * w.k + k1].to_vec()).collect();
                let xd = DevBuf::from_slice(&xr).unwrap();
                let mut ws = DevBuf::zeroed(w.split_partials_workspace_bytes(s0, s1, m).max(16)).unwrap();
                ws.memset_async(0xAB, st).unwrap();
                w.forward_split_partials(s0, s1, &xd, Dtype::F16, &mut z, s0 * m * w.n * 4, m, &mut ws, st).unwrap();
            }
            let mut y = DevBuf::zeroed(m * w.n * 4).unwrap();
            w.finish_partials(&z, m, &mut y, Dtype::F32, st).unwrap();
            st.sync().unwrap();
            same(
                &format!("{}x{} {}-bit (sk {sk}) K cut {cut:?} at {m} rows", w.k, w.n, w.bits),
                &y.to_vec::<f32>().unwrap(),
                &full,
            );
            n_checked += 1;
        }
    }
    n_checked
}

/// S1 on the big path: the strips in place and as a planned copy equal the full big forward's columns.
fn check_big_strips(w: &Exl3Weights, sets: &[Vec<(usize, usize)>], rows: &[usize], st: &Stream, seed: u64) -> usize {
    let copies: Vec<_> = sets.iter().map(|s| w.select_strips_planned(s).unwrap()).collect();
    let mut r = Rng(seed);
    let mut n_checked = 0;
    for &m in rows {
        let xh = input(&mut r, m, w.k);
        let x = DevBuf::from_slice(&xh).unwrap();
        let full = full_big(w, st, &x, m);
        for (si, set) in sets.iter().enumerate() {
            let want = cols(&full, m, w.n, set);
            let c = &copies[si];
            let mut ws = DevBuf::zeroed(c.big_workspace_bytes(m).max(16)).unwrap();
            let mut y = DevBuf::zeroed(m * c.w.n * 4).unwrap();
            c.forward_big(&x, &mut y, m, Dtype::F16, Dtype::F32, &mut ws, st).unwrap();
            st.sync().unwrap();
            same(&format!("{}x{} {}-bit big copy {set:?} at {m} rows", w.k, w.n, w.bits), &y.to_vec::<f32>().unwrap(), &want);
            if set.len() == 1 {
                let (lo, hi) = set[0];
                let mut ws = DevBuf::zeroed(w.big_workspace_bytes(m).max(16)).unwrap();
                let mut y = DevBuf::zeroed(m * (hi - lo) * 128 * 4).unwrap();
                w.forward_big_strip(lo, hi, &x, &mut y, m, Dtype::F16, Dtype::F32, &mut ws, st).unwrap();
                st.sync().unwrap();
                same(
                    &format!("{}x{} {}-bit big in place {set:?} at {m} rows", w.k, w.n, w.bits),
                    &y.to_vec::<f32>().unwrap(),
                    &want,
                );
            }
            n_checked += 1;
        }
    }
    n_checked
}

fn halves(strips: usize) -> Vec<Vec<(usize, usize)>> {
    vec![vec![(0, strips / 2)], vec![(strips / 2, strips)]]
}

/// KDA qkv `[q | k | v]` of 64 heads x 128: rank r's 32 heads are the strips (32 r .. 32 r + 32) of each third.
fn qkv_ranks(strips: usize) -> Vec<Vec<(usize, usize)>> {
    let t = strips / 3;
    (0..2).map(|r| (0..3).map(|j| (j * t + r * t / 2, j * t + (r + 1) * t / 2)).collect()).collect()
}

#[test]
fn column_strips_equal_the_full_layer_on_the_decode_path() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut total = 0;
    // (K, N, bits, what): sc_4.10bpw's widths and the 2.25bpw pack's
    for (i, &(k, n, bits, what)) in [
        (4096usize, 24576usize, 8usize, "KDA qkv"),
        (4096, 24576, 2, "KDA qkv 2.25bpw"),
        (1536, 16384, 8, "MLA q_b"),
        (1536, 16384, 4, "MLA q_b 2.25bpw"),
        (4096, 2048, 8, "shared gate/up (8 strips a half: another plan of its own)"),
        (4096, 2048, 3, "shared gate/up 2.25bpw"),
    ]
    .iter()
    .enumerate()
    {
        let w = synth(k, n, bits, Codebook::Mul1, false, 100 + i as u64);
        let mut sets = halves(n / 128);
        if what.starts_with("KDA qkv") {
            sets = qkv_ranks(n / 128);
        }
        sets.push(vec![(1, 3), (5, 6)]); // an odd selection
        let c = check_strips(&w, &sets, &DECODE_ROWS, &st, 200 + i as u64);
        eprintln!("{what} {k}x{n} {bits}-bit (plan {:?}): {c} strip cases bit-identical", w.plan().unwrap());
        total += c;
    }
    // lm_head vocab halves (6 bits, 1,210 strips): the head's rows only
    let w = synth(4096, 154880, 6, Codebook::Mul1, false, 300);
    let c = check_strips(&w, &halves(1210), &[1, 4, 8], &st, 301);
    eprintln!("lm_head 4096x154880 6-bit (plan {:?}): {c} strip cases bit-identical", w.plan().unwrap());
    total += c;
    // a bias, other codebooks
    for (i, cb) in [Codebook::Inst3, Codebook::Mcg].into_iter().enumerate() {
        let w = synth(4096, 2048, 4, cb, true, 400 + i as u64);
        total += check_strips(&w, &halves(16), &[1, 17, 128], &st, 410 + i as u64);
    }
    eprintln!("{total} strip cases bit-identical to the full layer's columns");
}

#[test]
fn k_split_partials_finish_to_the_full_layer() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut total = 0;
    for (i, &(k, n, bits, what)) in [
        (8192usize, 4096usize, 8usize, "KDA o_proj"),
        (8192, 4096, 3, "KDA o_proj 2.25bpw"),
        (16384, 4096, 8, "MLA o_proj"),
        (16384, 4096, 2, "MLA o_proj 2.25bpw"),
        (2048, 4096, 8, "shared down"),
        (2048, 4096, 2, "shared down 2.25bpw"),
        (1024, 2048, 4, "a K split of two (one split a rank)"),
    ]
    .iter()
    .enumerate()
    {
        let w = synth(k, n, bits, Codebook::Mul1, i % 2 == 1, 500 + i as u64);
        let (sk, _) = w.plan().unwrap();
        assert!(sk >= 2, "{what}: plan {:?} has no K split", w.plan());
        let mut cuts = vec![vec![(0, sk / 2), (sk / 2, sk)], vec![(0, 1), (1, sk)], vec![(0, sk)]];
        if sk > 2 {
            cuts.push((0..sk).map(|s| (s, s + 1)).collect()); // every split alone
        }
        let c = check_splits(&w, &cuts, &DECODE_ROWS, &st, 600 + i as u64);
        eprintln!("{what} {k}x{n} {bits}-bit (plan {:?}): {c} K-cut cases bit-identical", w.plan().unwrap());
        total += c;
    }
    eprintln!("{total} K-cut cases bit-identical to the full forward");
}

#[test]
fn column_strips_equal_the_full_layer_on_the_big_path() {
    gpu!();
    let st = Stream::new().unwrap();
    let rows = [1usize, 64, 129, 512, 2048];
    let mut total = 0;
    for (i, &(k, n, bits, what)) in [
        (4096usize, 24576usize, 8usize, "KDA qkv"),
        (4096, 24576, 2, "KDA qkv 2.25bpw"),
        (1536, 16384, 8, "MLA q_b"),
        (4096, 2048, 8, "shared gate/up"),
        (4096, 2048, 3, "shared gate/up 2.25bpw"),
    ]
    .iter()
    .enumerate()
    {
        let w = synth(k, n, bits, Codebook::Mul1, false, 700 + i as u64);
        let mut sets = halves(n / 128);
        if what.starts_with("KDA qkv") {
            sets.extend(qkv_ranks(n / 128));
        }
        let c = check_big_strips(&w, &sets, &rows, &st, 800 + i as u64);
        eprintln!("{what} {k}x{n} {bits}-bit (plan {:?}): {c} big-path strip cases bit-identical", w.plan().unwrap());
        total += c;
    }
    eprintln!("{total} big-path strip cases bit-identical to the full big forward's columns");
}

/// Lane E, the decode chain rot_in -> linear -> rot_out with and without the programmatic-dependent-launch attribute (`set_pdl`), in
/// captured graphs as a decode step runs: `pairs` pairs of layers (up then down, 1 row, 8 bits) replayed. `warm`: one pair of weights reused
/// (they stay in the L2); `cold`: a distinct pair each time (200 MB of weights, streamed from DRAM like a decode step's). Microseconds a
/// layer, and the last buffer asserted bit-equal between every run.
#[test]
#[ignore]
fn bench_pdl_chain() {
    use gb_cuda::graph::Graph;
    use gb_cuda::moe::EventTimer;
    gpu!();
    let st = Stream::new_nonblocking().unwrap();
    let t = EventTimer::new(2).unwrap();
    for &(k, n, bits, what) in [
        (4096usize, 12288usize, 8usize, "4096 <-> 12288"),
        (4096, 2048, 8, "4096 <-> 2048 (the shared expert's shape)"),
        (4096, 2048, 4, "4096 <-> 2048"),
    ]
    .iter()
    {
        for cold in [false, true] {
            let nw = if cold { 12 / (n / 2048).min(6) } else { 1 };
            let ups: Vec<Exl3Weights> = (0..nw).map(|i| synth(k, n, bits, Codebook::Mul1, false, 1000 + 2 * i as u64)).collect();
            let downs: Vec<Exl3Weights> =
                (0..nw).map(|i| synth(n, k, bits, Codebook::Mul1, false, 1001 + 2 * i as u64)).collect();
            let mut r = Rng(1002);
            let x0 = DevBuf::from_slice(&input(&mut r, 1, k)).unwrap();
            let ws_bytes = ups[0].workspace_bytes(1).max(downs[0].workspace_bytes(1)).max(16);
            let pairs = if cold { nw } else { 24 };
            let mut results: Vec<Vec<u16>> = Vec::new();
            let mut times = Vec::new();
            for on in [false, true, false, true] {
                gb_cuda::exl3_linear::set_pdl(on).unwrap();
                let mut a = DevBuf::zeroed(k * 2).unwrap();
                let mut mid = DevBuf::zeroed(n * 2).unwrap();
                let mut ws = DevBuf::zeroed(ws_bytes).unwrap();
                gb_cuda::rt::device_sync().unwrap(); // legacy-stream uploads and clears land before st reads them
                let g = Graph::capture(&st, || -> Result<(), gb_cuda::CudaError> {
                    let mut src = &x0;
                    for i in 0..pairs {
                        ups[i % nw].forward(src, &mut mid, 1, Dtype::F16, Dtype::F16, &mut ws, &st)?;
                        downs[i % nw].forward(&mid, &mut a, 1, Dtype::F16, Dtype::F16, &mut ws, &st)?;
                        src = &a;
                    }
                    Ok(())
                })
                .unwrap_or_else(|_| panic!("capture failed"));
                for _ in 0..3 {
                    g.launch(&st).unwrap();
                }
                st.sync().unwrap();
                let mut v = Vec::new();
                for _ in 0..40 {
                    t.record(0, &st).unwrap();
                    g.launch(&st).unwrap();
                    t.record(1, &st).unwrap();
                    st.sync().unwrap();
                    v.push(t.ms(0, 1).unwrap() as f64 * 1e3 / (2 * pairs) as f64);
                }
                v.sort_by(|x, y| x.partial_cmp(y).unwrap());
                times.push(v[v.len() / 2]);
                results.push(a.to_vec::<u16>().unwrap());
            }
            gb_cuda::exl3_linear::set_pdl(true).unwrap();
            for w in results.windows(2) {
                assert!(w[0] == w[1], "{what}: PDL changes the bits");
            }
            println!(
                "PDLCHAIN {what} {bits}-bit {}: off {:.2} / {:.2} us a layer, PDL on {:.2} / {:.2} us (bits identical) -> {:+.2} us a layer",
                if cold { "COLD (distinct weights)" } else { "warm" },
                times[0],
                times[2],
                times[1],
                times[3],
                (times[1] + times[3]) / 2.0 - (times[0] + times[2]) / 2.0
            );
        }
    }
}

/// The bytes a strip copy (`select_strips`) allocates are its parts: the kept columns' trellis (`k / 16` x `kept * 8` tiles of `16 * bits` words),
/// the whole fp16 `suh`, the kept columns' fp16 `svh`, and with a bias the kept columns of it. The bias-free sum is what GLM's planner charges
/// for the NextN drafter's restricted head (`families::glm::model::strip_copy_bytes`, a copy of the bias-free `lm_head`), at several widths and
/// strip sets.
#[test]
fn the_strip_copy_is_priced_to_the_byte() {
    gpu!();
    let parts = |k: usize, bits: usize, kept: usize, bias: bool| {
        (k / 16) * kept * 64 * bits * 4 + k * 2 + kept * 128 * 2 + if bias { kept * 128 * 2 } else { 0 }
    };
    let mut checked = 0;
    for (bits, bias) in [(2usize, false), (4, true), (6, false), (8, false), (8, true)] {
        let w = synth(256, 128 * 80, bits, Codebook::Mul1, bias, 900 + bits as u64);
        for set in [vec![(0usize, 64usize)], vec![(0, 40), (50, 74), (79, 80)], vec![(0, 80)]] {
            let kept: usize = set.iter().map(|&(lo, hi)| hi - lo).sum();
            let c = w.select_strips(&set).unwrap();
            assert_eq!(c.weight_bytes(), parts(w.k, w.bits, kept, bias), "{bits} bits, bias {bias}, {set:?}");
            checked += 1;
        }
    }
    eprintln!("a strip copy's weight_bytes == its parts in {checked} cases");
}

/// Plans for a card, by measurement: `gb_exl3_linear_ex` at every (K splits, warps a block) a shape admits (`plan_ok`: 64 splits at
/// most, four or eight warps, the K tiles divisible by their product), beside the plan the shape picks for itself (`plan_for`), at the
/// row counts a decode step and a verify window run. Times are event-timed over 20 calls after 5 warm-ups, launch and all. The share of
/// a card's read is arithmetic over the trellis bytes, printed when `REXL3_PLAN_SWEEP_READ_GBS` names a measured read bandwidth.
/// `REXL3_PLAN_SWEEP` is `k:n:bits:m,...`; the default is the Inkling-2-Mini attention projections at 6 bits, at 1 and 8 rows. A plan
/// that changes the K splits changes the reduction order: whatever this picks is scored against the oracle row before it ships.
/// `--ignored`.
#[test]
#[ignore]
fn bench_plan_sweep_decode() {
    gpu!();
    use gb_cuda::exl3_linear::decode_plan;
    use gb_cuda::moe::EventTimer;
    extern "C" {
        fn gb_exl3_linear_ex_workspace_bytes(m: i32, k: i32, n: i32, sk: i32, partials: i32) -> usize;
        #[allow(clippy::too_many_arguments)]
        fn gb_exl3_linear_ex(
            x: *const core::ffi::c_void,
            x_dtype: i32,
            trellis: *const core::ffi::c_void,
            stride_n: i32,
            suh: *const core::ffi::c_void,
            svh: *const core::ffi::c_void,
            bias: *const core::ffi::c_void,
            y: *mut core::ffi::c_void,
            y_dtype: i32,
            m: i32,
            k: i32,
            n: i32,
            bits: i32,
            codebook: i32,
            sk: i32,
            wk: i32,
            z: *mut core::ffi::c_void,
            workspace: *mut core::ffi::c_void,
            workspace_bytes: usize,
            stream: *mut core::ffi::c_void,
        ) -> i32;
    }
    let st = Stream::new().unwrap();
    let t = EventTimer::new(2).unwrap();
    let spec = std::env::var("REXL3_PLAN_SWEEP")
        .unwrap_or_else(|_| "2304:3072:6:1,2304:3072:6:8,2304:1024:6:1,2304:1024:6:8,3072:2304:6:1,3072:2304:6:8".to_string());
    let read_gbs: f64 = std::env::var("REXL3_PLAN_SWEEP_READ_GBS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.0);
    for item in spec.split(',') {
        let f: Vec<usize> = item.split(':').map(|v| v.trim().parse().expect("REXL3_PLAN_SWEEP is k:n:bits:m")).collect();
        let (k, n, bits, m) = (f[0], f[1], f[2], f[3]);
        assert!((1..=128).contains(&m), "the entry takes 1 to 128 rows");
        let w = synth(k, n, bits, Codebook::Mul1, false, 5);
        let (own_sk, own_wk) = decode_plan(k, n).unwrap();
        let buffer =
            |name: &str| w.buffers().into_iter().find(|(nm, _)| *nm == name).map(|(_, b)| b.ptr()).expect("a weight buffer");
        let (trellis, suh, svh) = (buffer("trellis"), buffer("suh"), buffer("svh"));
        let x = DevBuf::from_slice(&input(&mut Rng(7), m, k)).unwrap();
        let mut y = DevBuf::zeroed(m * n * 4).unwrap();
        let trellis_bytes = (k / 16) * (n / 16) * 16 * bits; // as `synth` sizes it
        let mut results: Vec<(f64, usize, usize)> = Vec::new();
        for wk in [4usize, 8] {
            for sk in 1..=64usize {
                if (k / 16) % (sk * wk) != 0 {
                    continue;
                }
                let ws_bytes = unsafe { gb_exl3_linear_ex_workspace_bytes(m as i32, k as i32, n as i32, sk as i32, 0) };
                let mut ws = DevBuf::zeroed(ws_bytes.max(16)).unwrap();
                let mut call = || {
                    unsafe {
                        gb_exl3_linear_ex(
                            x.ptr(),
                            Dtype::F16 as i32,
                            trellis,
                            n as i32,
                            suh,
                            svh,
                            core::ptr::null_mut(),
                            y.ptr(),
                            Dtype::F32 as i32,
                            m as i32,
                            k as i32,
                            n as i32,
                            bits as i32,
                            2, // the codebook's code: Mul1
                            sk as i32,
                            wk as i32,
                            core::ptr::null_mut(),
                            ws.ptr(),
                            ws_bytes,
                            st.raw(),
                        )
                    }
                };
                assert_eq!(call(), 0, "gb_exl3_linear_ex refused sk={sk} wk={wk} for {k}x{n} at {m} rows");
                st.sync().unwrap();
                for _ in 0..5 {
                    call();
                }
                st.sync().unwrap();
                t.record(0, &st).unwrap();
                for _ in 0..20 {
                    call();
                }
                t.record(1, &st).unwrap();
                st.sync().unwrap();
                results.push((t.ms(0, 1).unwrap() as f64 / 20.0, sk, wk));
            }
        }
        results.sort_by(|a, b| a.0.total_cmp(&b.0));
        let own_ms = results.iter().find(|(_, sk, wk)| *sk == own_sk && *wk == own_wk).map_or(f64::NAN, |r| r.0);
        let (best_ms, best_sk, best_wk) = results[0];
        let share = |ms: f64| {
            if read_gbs > 0.0 {
                format!(" ({:.0} % of a {read_gbs} GB/s read)", 100.0 * trellis_bytes as f64 / 1e9 / (ms / 1e3) / read_gbs)
            } else {
                String::new()
            }
        };
        println!(
            "plan {k}x{n} {bits}-bit m={m} ({trellis_bytes} bytes of trellis): own ({own_sk},{own_wk}) {own_ms:.4} ms{}; best ({best_sk},{best_wk}) {best_ms:.4} ms{}; {:.2}x; {} plans timed, the next three: {}",
            share(own_ms),
            share(best_ms),
            own_ms / best_ms,
            results.len(),
            results[1..4.min(results.len())].iter().map(|r| format!("({},{}) {:.4}", r.1, r.2, r.0)).collect::<Vec<_>>().join(" ")
        );
    }
}

/// The n-batch of the chain's rotation stages ([`gb_cuda::exl3_split::forward_batch`]) is the single-layer chain bit for bit:
/// five layers of one K (the widths of an Inkling-2-Mini visit's attention projections: q, k, v, rel, gate), each with its own
/// plan and partials, three of them reading the same input rows, at 1, 8 and 16 rows, fp16 and bf16 inputs and fp16, bf16 and fp32
/// outputs; above 16 rows the batch runs the multi-pass kernels and still matches bit for bit, and past [`BATCH_MAX_ROWS`]
/// it is refused.
#[test]
fn the_batched_rotation_chain_is_the_single_layer_chain_bit_for_bit() {
    gpu!();
    use gb_cuda::exl3_split::{batch_workspace_bytes, forward_batch, BATCH_MAX_ROWS};
    let st = Stream::new().unwrap();
    let shapes = [(2304usize, 3072usize), (2304, 1024), (2304, 1024), (2304, 2048), (2304, 128)];
    let layers: Vec<Exl3Weights> =
        shapes.iter().enumerate().map(|(i, &(k, n))| synth(k, n, 6, Codebook::Mul1, i % 2 == 0, 700 + i as u64)).collect();
    let refs: Vec<&Exl3Weights> = layers.iter().collect();
    let which = [0usize, 1, 2, 0, 0]; // q, rel and gate read the visit's h_a rows; k and v their own
    for &m in &[1usize, 8, BATCH_MAX_ROWS] {
        for (x_dtype, y_dtype) in [(Dtype::F16, Dtype::F16), (Dtype::BF16, Dtype::BF16), (Dtype::BF16, Dtype::F32)] {
            let mut r = Rng(90_000 + m as u64 + 10 * x_dtype as u64 + 100 * y_dtype as u64);
            let rows: Vec<Vec<u16>> = (0..3)
                .map(|_| {
                    (0..m * 2304)
                        .map(|_| match x_dtype {
                            Dtype::F16 => f64_to_f16(normal(&mut r)),
                            _ => (normal(&mut r) as f32).to_bits() as u16, // bf16: the fp32's upper half
                        })
                        .collect()
                })
                .collect();
            let xd: Vec<DevBuf> = rows.iter().map(|v| DevBuf::from_slice(v).unwrap()).collect();
            let xr: Vec<&DevBuf> = (0..5).map(|i| &xd[which[i]]).collect();
            let mut want: Vec<Vec<u8>> = Vec::new();
            for (i, w) in layers.iter().enumerate() {
                let mut ws = DevBuf::zeroed(w.workspace_bytes(m).max(16)).unwrap();
                let mut y = DevBuf::zeroed((m * w.n * y_dtype.size()).max(16)).unwrap();
                w.forward_any(&xd[which[i]], &mut y, m, x_dtype, y_dtype, &mut ws, &st).unwrap();
                st.sync().unwrap();
                want.push(y.to_vec::<u8>().unwrap());
            }
            let mut ys: Vec<DevBuf> =
                layers.iter().map(|w| DevBuf::zeroed((m * w.n * y_dtype.size()).max(16)).unwrap()).collect();
            let ws = DevBuf::zeroed(batch_workspace_bytes(&refs, m).max(16)).unwrap();
            // the decode kernels as one launch of their blocks, then one launch a layer: the same outputs either way
            let grouped: Vec<Vec<u8>> = {
                let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
                forward_batch(&refs, &xr, &mut yrefs, m, x_dtype, y_dtype, true, &ws, &st).unwrap();
                st.sync().unwrap();
                ys.iter().map(|y| y.to_vec::<u8>().unwrap()).collect()
            };
            {
                let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
                forward_batch(&refs, &xr, &mut yrefs, m, x_dtype, y_dtype, false, &ws, &st).unwrap();
                st.sync().unwrap();
            }
            for i in 0..5 {
                let got = ys[i].to_vec::<u8>().unwrap();
                let differ = got.iter().zip(&want[i]).filter(|(a, b)| a != b).count();
                let first: Vec<String> = got
                    .iter()
                    .zip(&want[i])
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .take(4)
                    .map(|(j, (a, b))| format!("@{j}: got {a:02x} want {b:02x}"))
                    .collect();
                assert!(
                    differ == 0 && got.len() == want[i].len() && grouped[i] == want[i],
                    "layer {i} ({}x{}) at m={m} dtypes {}->{}: {differ} of {} bytes differ from the single-layer chain (per-layer \
                     kernels; the grouped launch differs in {} bytes): {}",
                    layers[i].k,
                    layers[i].n,
                    x_dtype as i32,
                    y_dtype as i32,
                    got.len(),
                    grouped[i].iter().zip(&want[i]).filter(|(a, b)| a != b).count(),
                    first.join(", ")
                );
            }
        }
    }
    // the batch's domain: one row past BATCH_MAX_ROWS is refused by name, before any launch
    let mut r = Rng(5);
    let rows: Vec<u16> = (0..17 * 2304).map(|_| f64_to_f16(normal(&mut r))).collect();
    let x = DevBuf::from_slice(&rows).unwrap();
    let mut ys: Vec<DevBuf> = layers.iter().map(|w| DevBuf::zeroed((17 * w.n * 2).max(16)).unwrap()).collect();
    let ws = DevBuf::zeroed(batch_workspace_bytes(&refs, BATCH_MAX_ROWS + 1).max(16)).unwrap();
    let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
    let xr: Vec<&DevBuf> = (0..5).map(|_| &x).collect();
    assert!(forward_batch(&refs, &xr, &mut yrefs, BATCH_MAX_ROWS + 1, Dtype::F16, Dtype::F16, true, &ws, &st).is_err());
}

/// A batch of `sk == 1` layers reserves `z` and matches the single-layer chain bit for bit: `plan_for(128, 19968)` has one K split,
/// and the grouped/pre-rotated decode path writes `z` (`ZM = 1`) for `rotate_out_sk_n` even then. [`batch_workspace_bytes`] must
/// price each layer's `z` beside its rotated input so the regions never overlap (regression: with `z` omitted, layer 0's `z[0]`
/// overwrote layer 1's `xh`). The CPU pricing check is exact; the GPU check runs two `sk == 1` layers grouped and one launch a
/// layer against two individual `forward` calls at 1, 8 and 16 rows.
#[test]
fn a_batch_of_sk1_layers_reserves_z_and_matches_single_layers() {
    gpu!();
    use gb_cuda::exl3_split::{batch_workspace_bytes, forward_batch, BATCH_MAX_ROWS};
    let st = Stream::new().unwrap();
    let layers: Vec<Exl3Weights> = (0..2).map(|i| synth(128, 19968, 4, Codebook::Mul1, i % 2 == 0, 11_000 + i as u64)).collect();
    let refs: Vec<&Exl3Weights> = layers.iter().collect();
    for w in &layers {
        let (sk, _) = w.plan().unwrap();
        assert_eq!(sk, 1, "{}x{}: the regression shape must have sk == 1", w.k, w.n);
    }
    // CPU unit check: a layer's slot holds its rotated input (`xf`, 256-byte aligned) followed by its `z` partials even at sk == 1,
    // and each slot ends at or before the next one starts; the old pricing (the sum of `workspace_bytes`) omitted `z` entirely.
    for &m in &[1usize, 8, BATCH_MAX_ROWS] {
        let mut off = 0usize;
        for w in &layers {
            let xf = ((m + 15) / 16 * 16 * w.k * 2).div_ceil(256) * 256;
            let z = m * w.n * 4;
            let bytes = w.workspace_bytes(m).max(xf + z).div_ceil(256) * 256;
            assert!(bytes >= xf + z, "{m} rows: slot {bytes} bytes does not hold xf {xf} + z {z}");
            assert!(off + bytes <= batch_workspace_bytes(&refs, m), "slot overlaps the next layer's at {m} rows");
            off += bytes;
        }
        assert_eq!(batch_workspace_bytes(&refs, m), off, "batch_workspace_bytes at {m} rows");
        let old = layers.iter().map(|w| w.workspace_bytes(m).div_ceil(256) * 256).sum::<usize>();
        assert!(
            batch_workspace_bytes(&refs, m) > old,
            "batch_workspace_bytes at {m} rows ({}) must reserve z beyond the bare decode workspace ({old})",
            batch_workspace_bytes(&refs, m)
        );
    }
    // GPU differential: grouped and per-layer batches equal two individual forwards bit for bit.
    for &m in &[1usize, 8, BATCH_MAX_ROWS] {
        let mut r = Rng(11_100 + m as u64);
        let xh = input(&mut r, m, layers[0].k);
        let x = DevBuf::from_slice(&xh).unwrap();
        let mut want: Vec<Vec<u8>> = Vec::new();
        for w in &layers {
            let mut ws = DevBuf::zeroed(w.workspace_bytes(m).max(16)).unwrap();
            let mut y = DevBuf::zeroed((m * w.n * 2).max(16)).unwrap();
            w.forward(&x, &mut y, m, Dtype::F16, Dtype::F16, &mut ws, &st).unwrap();
            st.sync().unwrap();
            want.push(y.to_vec::<u8>().unwrap());
        }
        for grouped in [true, false] {
            let mut ys: Vec<DevBuf> = layers.iter().map(|w| DevBuf::zeroed((m * w.n * 2).max(16)).unwrap()).collect();
            let mut ws = DevBuf::zeroed(batch_workspace_bytes(&refs, m).max(16)).unwrap();
            ws.memset_async(0x5A, &st).unwrap(); // an unwritten or overrun region shows up as a poison byte
            let xr: Vec<&DevBuf> = (0..layers.len()).map(|_| &x).collect();
            let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
            forward_batch(&refs, &xr, &mut yrefs, m, Dtype::F16, Dtype::F16, grouped, &ws, &st).unwrap();
            st.sync().unwrap();
            for i in 0..layers.len() {
                assert_eq!(
                    ys[i].to_vec::<u8>().unwrap(),
                    want[i],
                    "layer {i} at {m} rows (grouped={grouped}) differs from the single-layer chain"
                );
            }
        }
    }
}

/// A batch of one layer (grid.z = 1) is the single-layer chain bit for bit, on every layer of the visit's five: the n-kernels
/// with one descriptor are their single-layer kernels.
#[test]
fn a_batch_of_one_layer_is_the_single_layer_chain_bit_for_bit() {
    gpu!();
    use gb_cuda::exl3_split::{batch_workspace_bytes, forward_batch};
    let st = Stream::new().unwrap();
    let shapes = [(2304usize, 3072usize), (2304, 1024), (2304, 1024), (2304, 2048), (2304, 128)];
    let layers: Vec<Exl3Weights> =
        shapes.iter().enumerate().map(|(i, &(k, n))| synth(k, n, 6, Codebook::Mul1, i % 2 == 0, 700 + i as u64)).collect();
    let m = 8usize;
    let mut r = Rng(90_001);
    let rows: Vec<Vec<u16>> = (0..3).map(|_| input(&mut r, m, 2304)).collect();
    let xd: Vec<DevBuf> = rows.iter().map(|v| DevBuf::from_slice(v).unwrap()).collect();
    let which = [0usize, 1, 2, 0, 0];
    for i in 0..5 {
        let w = &layers[i];
        let mut ws = DevBuf::zeroed(w.workspace_bytes(m).max(16)).unwrap();
        let mut y = DevBuf::zeroed(m * w.n * 2).unwrap();
        w.forward_any(&xd[which[i]], &mut y, m, Dtype::F16, Dtype::F16, &mut ws, &st).unwrap();
        st.sync().unwrap();
        let want = y.to_vec::<u8>().unwrap();
        let refs: Vec<&Exl3Weights> = vec![w];
        let xr: Vec<&DevBuf> = vec![&xd[which[i]]];
        let mut ys: Vec<DevBuf> = vec![DevBuf::zeroed((m * w.n * 2).max(16)).unwrap()];
        let ws2 = DevBuf::zeroed(batch_workspace_bytes(&refs, m).max(16)).unwrap();
        let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
        forward_batch(&refs, &xr, &mut yrefs, m, Dtype::F16, Dtype::F16, true, &ws2, &st).unwrap();
        st.sync().unwrap();
        assert_eq!(ys[0].to_vec::<u8>().unwrap(), want, "layer {i} ({}x{}) alone in a batch", w.k, w.n);
    }
}

/// [`forward_batch_plan`] at `sk == 1` takes the grouped in-kernel-finish path (`gb_exl3_linear_grouped_plan_pre`, ZM = 0: no `z`
/// partials, no `rotate_out_sk_n` launch) and matches [`Exl3Weights::forward_planned`] at `(1, 4)` bit for bit on every layer, at
/// 1, 8 and 16 rows and fp16 / bf16 / fp32 outputs (bias on and off).
#[test]
fn planned_batch_at_sk1_matches_forward_planned_bit_for_bit() {
    gpu!();
    use gb_cuda::exl3_split::{batch_workspace_bytes_planned, forward_batch_plan, BATCH_MAX_ROWS};
    let st = Stream::new().unwrap();
    let shapes = [(2304usize, 3072usize), (2304, 1024), (2304, 1024), (2304, 2048), (2304, 128)];
    let layers: Vec<Exl3Weights> =
        shapes.iter().enumerate().map(|(i, &(k, n))| synth(k, n, 6, Codebook::Mul1, i % 2 == 0, 21_000 + i as u64)).collect();
    let refs: Vec<&Exl3Weights> = layers.iter().collect();
    let which = [0usize, 1, 2, 0, 0];
    for &m in &[1usize, 8, BATCH_MAX_ROWS] {
        for (x_dtype, y_dtype) in [(Dtype::F16, Dtype::F16), (Dtype::BF16, Dtype::BF16), (Dtype::BF16, Dtype::F32)] {
            let xd: Vec<DevBuf> = (0..3usize).map(|j| input_typed(&mut Rng(21_100 + j as u64), m, 2304, x_dtype)).collect();
            let xr: Vec<&DevBuf> = (0..5).map(|i| &xd[which[i]]).collect();
            let mut want: Vec<Vec<u8>> = Vec::new();
            for (i, w) in layers.iter().enumerate() {
                let mut ws = DevBuf::zeroed(w.workspace_bytes(m).max(16)).unwrap();
                let mut y = DevBuf::zeroed((m * w.n * y_dtype.size()).max(16)).unwrap();
                w.forward_planned(&xd[which[i]], &mut y, m, x_dtype, y_dtype, 1, 4, &mut ws, &st).unwrap();
                st.sync().unwrap();
                want.push(y.to_vec::<u8>().unwrap());
            }
            let mut ys: Vec<DevBuf> =
                layers.iter().map(|w| DevBuf::zeroed((m * w.n * y_dtype.size()).max(16)).unwrap()).collect();
            let ws = DevBuf::zeroed(batch_workspace_bytes_planned(&refs, m, 1).max(16)).unwrap();
            let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
            forward_batch_plan(&refs, &xr, &mut yrefs, m, x_dtype, y_dtype, 1, 4, &ws, &st).unwrap();
            st.sync().unwrap();
            for i in 0..layers.len() {
                assert_eq!(
                    ys[i].to_vec::<u8>().unwrap(),
                    want[i],
                    "layer {i} ({}x{}) at m={m} {x_dtype:?}->{y_dtype:?}",
                    layers[i].k,
                    layers[i].n
                );
            }
        }
    }
}

/// [`forward_batch_plan`] at `sk > 1` takes the grouped path too (`gb_exl3_linear_grouped_plan_pre`, ZM = 1: every layer's
/// partials written in ONE grouped launch, then the one `gb_exl3_rotate_out_sk_n` finish) and matches
/// [`Exl3Weights::forward_planned`] at the same plan bit for bit on every layer, at 1 and 16 rows and fp16 / bf16 / fp32
/// outputs (bias on and off), for `wk = 4` and `wk = 8`.
#[test]
fn planned_batch_at_sk_gt_1_matches_forward_planned_bit_for_bit() {
    gpu!();
    use gb_cuda::exl3_split::{batch_workspace_bytes_planned, forward_batch_plan, BATCH_MAX_ROWS};
    let st = Stream::new().unwrap();
    let shapes = [(2304usize, 3072usize), (2304, 1024), (2304, 128)];
    let layers: Vec<Exl3Weights> =
        shapes.iter().enumerate().map(|(i, &(k, n))| synth(k, n, 6, Codebook::Mul1, i % 2 == 0, 22_000 + i as u64)).collect();
    let refs: Vec<&Exl3Weights> = layers.iter().collect();
    let which = [0usize, 1, 2];
    for &(sk, wk) in &[(4usize, 4usize), (18, 8)] {
        for &m in &[1usize, BATCH_MAX_ROWS] {
            for (x_dtype, y_dtype) in [(Dtype::F16, Dtype::F16), (Dtype::BF16, Dtype::BF16), (Dtype::BF16, Dtype::F32)] {
                let xd: Vec<DevBuf> = (0..3usize).map(|j| input_typed(&mut Rng(22_100 + j as u64), m, 2304, x_dtype)).collect();
                let xr: Vec<&DevBuf> = (0..3).map(|i| &xd[which[i]]).collect();
                let mut want: Vec<Vec<u8>> = Vec::new();
                for (i, w) in layers.iter().enumerate() {
                    let mut ws = DevBuf::zeroed(batch_workspace_bytes_planned(&[w], m, sk).max(16)).unwrap();
                    let mut y = DevBuf::zeroed((m * w.n * y_dtype.size()).max(16)).unwrap();
                    w.forward_planned(&xd[which[i]], &mut y, m, x_dtype, y_dtype, sk, wk, &mut ws, &st).unwrap();
                    st.sync().unwrap();
                    want.push(y.to_vec::<u8>().unwrap());
                }
                let mut ys: Vec<DevBuf> =
                    layers.iter().map(|w| DevBuf::zeroed((m * w.n * y_dtype.size()).max(16)).unwrap()).collect();
                let ws = DevBuf::zeroed(batch_workspace_bytes_planned(&refs, m, sk).max(16)).unwrap();
                let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
                forward_batch_plan(&refs, &xr, &mut yrefs, m, x_dtype, y_dtype, sk, wk, &ws, &st).unwrap();
                st.sync().unwrap();
                for i in 0..layers.len() {
                    assert_eq!(
                        ys[i].to_vec::<u8>().unwrap(),
                        want[i],
                        "layer {i} ({}x{}) at m={m} plan=({sk},{wk}) {x_dtype:?}->{y_dtype:?}",
                        layers[i].k,
                        layers[i].n
                    );
                }
            }
        }
    }
}

/// The cost of a decode step's attention projections (48 visits x five layers) one layer at a time against the batch, as a
/// captured graph (the engine's decode is graph-replayed, so launch latency is the graph node's), event-timed over ABBA arms:
/// the median of the paired ratios.     cargo test --release -p gb-cuda --test exl3_split bench_projection_batch -- --ignored --nocapture
#[test]
#[ignore]
fn bench_projection_batch() {
    use gb_cuda::exl3_split::{batch_workspace_bytes, forward_batch};
    use gb_cuda::graph::Graph;
    use gb_cuda::moe::EventTimer;
    gpu!();
    let st = Stream::new_nonblocking().unwrap();
    let shapes = [(2304usize, 3072usize), (2304, 1024), (2304, 1024), (2304, 2048), (2304, 128)];
    let layers: Vec<Exl3Weights> =
        shapes.iter().enumerate().map(|(i, &(k, n))| synth(k, n, 6, Codebook::Mul1, i % 2 == 0, 700 + i as u64)).collect();
    let refs: Vec<&Exl3Weights> = layers.iter().collect();
    let which = [0usize, 1, 2, 0, 0];
    let trellis_bytes: usize = layers.iter().map(|w| (w.k / 16) * (w.n / 16) * 16 * w.bits * 2).sum();
    for &m in &[1usize, 8] {
        let mut r = Rng(90_000 + m as u64);
        let rows: Vec<Vec<u16>> = (0..3).map(|_| input(&mut r, m, 2304)).collect();
        let xd: Vec<DevBuf> = rows.iter().map(|v| DevBuf::from_slice(v).unwrap()).collect();
        let xr: Vec<&DevBuf> = (0..5).map(|i| &xd[which[i]]).collect();
        let mut ys: Vec<DevBuf> = layers.iter().map(|w| DevBuf::zeroed((m * w.n * 2).max(16)).unwrap()).collect();
        let ws_one = layers.iter().map(|w| w.workspace_bytes(m)).max().unwrap().max(16);
        let ws_bytes = ws_one.max(batch_workspace_bytes(&refs, m)).max(16);
        let t = EventTimer::new(2).unwrap();
        let visits = 48usize;
        let mut times: Vec<(bool, f64)> = Vec::new();
        for batch in [false, true, true, false, false, true, true, false] {
            let ws = DevBuf::zeroed(ws_bytes).unwrap();
            let mut wss: Vec<DevBuf> = layers.iter().map(|w| DevBuf::zeroed(w.workspace_bytes(m).max(16)).unwrap()).collect();
            gb_cuda::rt::device_sync().unwrap(); // legacy-stream uploads and clears land before st reads them
            let g = Graph::capture(&st, || -> Result<(), gb_cuda::CudaError> {
                for _ in 0..visits {
                    if batch {
                        let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
                        forward_batch(&refs, &xr, &mut yrefs, m, Dtype::F16, Dtype::F16, true, &ws, &st)?;
                    } else {
                        for (i, w) in layers.iter().enumerate() {
                            w.forward(&xd[which[i]], &mut ys[i], m, Dtype::F16, Dtype::F16, &mut wss[i], &st)?;
                        }
                    }
                }
                Ok(())
            })
            .unwrap();
            for _ in 0..3 {
                g.launch(&st).unwrap();
            }
            st.sync().unwrap();
            t.record(0, &st).unwrap();
            for _ in 0..10 {
                g.launch(&st).unwrap();
            }
            t.record(1, &st).unwrap();
            st.sync().unwrap();
            times.push((batch, t.ms(0, 1).unwrap() as f64 / 10.0));
        }
        let med = |b: bool| {
            let mut v: Vec<f64> = times.iter().filter(|(x, _)| *x == b).map(|(_, t)| *t).collect();
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let (one, bat) = (med(false), med(true));
        println!(
            "projections x{visits} visits m={m} ({trellis_bytes} bytes of trellis a visit): one layer at a time {one:.3} ms ({:.1} us a visit, 15 launches), batch {bat:.3} ms ({:.1} us a visit, 7 launches): {:.2}x; arms {:?}",
            1000.0 * one / visits as f64, 1000.0 * bat / visits as f64, one / bat,
            times.iter().map(|(b, t)| format!("{}:{:.3}", if *b { "batch" } else { "one" }, t)).collect::<Vec<_>>()
        );
    }
}

// Serialize tests that toggle the process-global `gb_exl3_set_fused_rot_in` hook so parallel `cargo test` runs
// cannot interfere with each other.
static FUSE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct FusedRotInGuard {
    prev: i32,
    _lock: std::sync::MutexGuard<'static, ()>,
}
impl FusedRotInGuard {
    fn set(mode: i32) -> Self {
        let lock = FUSE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = gb_cuda::exl3_linear::set_fused_rot_in_mode(mode);
        Self { prev, _lock: lock }
    }
}
impl Drop for FusedRotInGuard {
    fn drop(&mut self) {
        gb_cuda::exl3_linear::set_fused_rot_in_mode(self.prev);
    }
}

fn synth_k2(k: usize, n: usize, k2: u8, cb: Codebook, bias: bool, seed: u64) -> Exl3Weights {
    let mut r = Rng(seed);
    let words = (k / 16) * (n / 16) * 8 * k2 as usize;
    let trellis: Vec<i16> = (0..words).map(|_| r.next_u64() as i16).collect();
    let group = Group {
        prefix: "synthetic_k2".into(),
        bits: Bits::from_twice(k2).unwrap(),
        codebook: cb,
        k,
        n,
        in_scales: "suh",
        out_scales: "svh",
        bias,
        files: vec![],
        bytes: 0,
    };
    let svh = scale_vec(&mut r, n, 1.0 / (k as f64).sqrt());
    let b = bias.then(|| scale_vec(&mut r, n, 0.5));
    let g = LoadedGroup { group, trellis, kt: k / 16, nt: n / 16, suh: scale_vec(&mut r, k, 1.0), svh, bias: b };
    Exl3Weights::from_loaded(&g).unwrap()
}

fn input_typed(r: &mut Rng, rows: usize, k: usize, dt: Dtype) -> DevBuf {
    match dt {
        Dtype::F16 => {
            let v: Vec<u16> = (0..rows * k).map(|_| f64_to_f16(normal(r))).collect();
            DevBuf::from_slice(&v).unwrap()
        }
        Dtype::BF16 => {
            let v: Vec<u16> = (0..rows * k).map(|_| ((normal(r) as f32).to_bits() >> 16) as u16).collect();
            DevBuf::from_slice(&v).unwrap()
        }
        Dtype::F32 => {
            let v: Vec<f32> = (0..rows * k).map(|_| normal(r) as f32).collect();
            DevBuf::from_slice(&v).unwrap()
        }
    }
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Inline `rot_in` fusion inside the one-pass decode `linear_kernel` must match the unfused `rot_in_kernel -> linear_kernel`
/// path bit-for-bit across row counts (1..=16 fused plus 17/32 unfused fallback), all input/output dtypes (F16/BF16/F32),
/// bias on/off, integer widths (2..=8) across all three codebooks, odd half-integer `k2` widths (3/5/7), SK == 1 and SK > 1,
/// WK == 4 and WK == 8, explicit `forward_planned`, `forward_strip`, and `zmode = 1` (`forward_split_partials`).
#[test]
fn fused_rot_in_is_bit_exact_with_unfused_across_widths_dtypes_and_paths() {
    gpu!();
    let st = Stream::new().unwrap();
    let _reset = FusedRotInGuard::set(0);

    // 1. All input/output dtypes, bias on/off, SK == 1 / SK > 1, WK == 4 / WK == 8, M = 1..=16 plus 17 and 32.
    let shapes = [
        (2048usize, 512usize, 4usize, Codebook::Mul1, false), // narrow SK > 1, WK = 4 (Qwen4 k/v/indexer)
        (2048, 8192, 4, Codebook::Mul1, true),                // wide SK == 1, WK = 8 with bias
        (4096, 2048, 6, Codebook::Mcg, true),                 // SK > 1, MCG codebook
        (2560, 6144, 8, Codebook::Inst3, false),              // 8-bit 3INST (Flash-Next z)
        (5120, 1024, 3, Codebook::Mul1, false),               // Qwen3.8 k/v shape
        (2048, 6656, 5, Codebook::Mul1, true),                // 5-bit coalesced shuffle + auto-fused rot_in at N = 6656
    ];
    let mut checked = 0usize;
    for (si, &(k, n, bits, cb, bias)) in shapes.iter().enumerate() {
        let w = synth(k, n, bits, cb, bias, 7000 + si as u64);
        for &(x_dt, y_dt) in
            [(Dtype::F16, Dtype::F16), (Dtype::BF16, Dtype::BF16), (Dtype::F32, Dtype::F32), (Dtype::BF16, Dtype::F32)].iter()
        {
            for &m in [1usize, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32].iter() {
                let mut r = Rng(8000 + (si as u64) * 97 + m as u64);
                let x = input_typed(&mut r, m, k, x_dt);
                let mut ws = DevBuf::zeroed(w.workspace_bytes(m).max(16)).unwrap();
                let mut y_unfused = DevBuf::zeroed(m * n * y_dt.size()).unwrap();
                let mut y_fused = DevBuf::zeroed(m * n * y_dt.size()).unwrap();
                let mut y_auto = DevBuf::zeroed(m * n * y_dt.size()).unwrap();

                gb_cuda::exl3_linear::set_fused_rot_in_mode(-1);
                w.forward(&x, &mut y_unfused, m, x_dt, y_dt, &mut ws, &st).unwrap();
                st.sync().unwrap();

                // Fill workspace with non-zero poison before fused call so any stray read of `xh` fails loudly.
                let poison = vec![0xA5u8; w.workspace_bytes(m).max(16)];
                let mut ws_fused = DevBuf::from_slice(&poison).unwrap();
                gb_cuda::exl3_linear::set_fused_rot_in_mode(1);
                w.forward(&x, &mut y_fused, m, x_dt, y_dt, &mut ws_fused, &st).unwrap();
                st.sync().unwrap();

                let mut ws_auto = DevBuf::from_slice(&poison).unwrap();
                gb_cuda::exl3_linear::set_fused_rot_in_mode(0);
                w.forward(&x, &mut y_auto, m, x_dt, y_dt, &mut ws_auto, &st).unwrap();
                st.sync().unwrap();

                let b_un: Vec<u8> = y_unfused.to_vec().unwrap();
                let b_fu: Vec<u8> = y_fused.to_vec().unwrap();
                let b_au: Vec<u8> = y_auto.to_vec().unwrap();
                assert_eq!(b_fu, b_un, "force-fused != unfused at ({k}x{n}, {bits}b {cb:?}, m={m}, {x_dt:?}->{y_dt:?})");
                assert_eq!(b_au, b_un, "auto != unfused at ({k}x{n}, {bits}b {cb:?}, m={m}, {x_dt:?}->{y_dt:?})");
                checked += 1;
            }
        }
    }

    // 2. Half-integer widths (k2 = 3, 5, 7 -> 1.5, 2.5, 3.5 bits, Mul1) via `forward_any` / `gb_exl3_linear_k2`.
    for &k2 in [3u8, 5, 7].iter() {
        let w = synth_k2(2048, 2048, k2, Codebook::Mul1, true, 9000 + k2 as u64);
        for &m in [1usize, 4, 8, 16].iter() {
            let mut r = Rng(9100 + k2 as u64 * 31 + m as u64);
            let x = input_typed(&mut r, m, 2048, Dtype::BF16);
            let mut ws = DevBuf::zeroed(w.workspace_bytes(m).max(16)).unwrap();
            let mut y_un = DevBuf::zeroed(m * 2048 * 2).unwrap();
            let mut y_fu = DevBuf::zeroed(m * 2048 * 2).unwrap();

            gb_cuda::exl3_linear::set_fused_rot_in_mode(-1);
            w.forward_any(&x, &mut y_un, m, Dtype::BF16, Dtype::BF16, &mut ws, &st).unwrap();
            st.sync().unwrap();

            gb_cuda::exl3_linear::set_fused_rot_in_mode(1);
            w.forward_any(&x, &mut y_fu, m, Dtype::BF16, Dtype::BF16, &mut ws, &st).unwrap();
            st.sync().unwrap();

            assert_eq!(y_fu.to_vec::<u16>().unwrap(), y_un.to_vec::<u16>().unwrap(), "k2={k2} m={m} mismatch");
            checked += 1;
        }
    }

    // 3. Explicit `forward_planned`, `forward_strip`, and `zmode = 1` (`forward_split_partials`) via `gb_exl3_linear_ex`.
    let w_ex = synth(2048, 8192, 4, Codebook::Mul1, true, 9500);
    let mut r = Rng(9501);
    for &m in [1usize, 5, 8, 16].iter() {
        let x = input_typed(&mut r, m, 2048, Dtype::F16);
        for &(sk, wk) in [(1usize, 8usize), (4, 4), (8, 4)].iter() {
            let ws_b = gb_cuda::exl3_linear::linear_workspace_bytes_planned(m, 2048, 8192, sk).max(16);
            let mut ws = DevBuf::zeroed(ws_b).unwrap();
            let mut y_un = DevBuf::zeroed(m * 8192 * 2).unwrap();
            let mut y_fu = DevBuf::zeroed(m * 8192 * 2).unwrap();
            gb_cuda::exl3_linear::set_fused_rot_in_mode(-1);
            w_ex.forward_planned(&x, &mut y_un, m, Dtype::F16, Dtype::F16, sk, wk, &mut ws, &st).unwrap();
            st.sync().unwrap();
            gb_cuda::exl3_linear::set_fused_rot_in_mode(1);
            w_ex.forward_planned(&x, &mut y_fu, m, Dtype::F16, Dtype::F16, sk, wk, &mut ws, &st).unwrap();
            st.sync().unwrap();
            assert_eq!(y_fu.to_vec::<u16>().unwrap(), y_un.to_vec::<u16>().unwrap(), "planned sk={sk} wk={wk} m={m}");
            checked += 1;
        }
        // Column strip (in-place parent stride: strips 16..48 = 32 * 128 = 4096 cols)
        let mut ws_s = DevBuf::zeroed(w_ex.workspace_bytes(m).max(16)).unwrap();
        let mut ys_un = DevBuf::zeroed(m * 4096 * 2).unwrap();
        let mut ys_fu = DevBuf::zeroed(m * 4096 * 2).unwrap();
        gb_cuda::exl3_linear::set_fused_rot_in_mode(-1);
        w_ex.forward_strip(16, 48, &x, &mut ys_un, m, Dtype::F16, Dtype::F16, &mut ws_s, &st).unwrap();
        st.sync().unwrap();
        gb_cuda::exl3_linear::set_fused_rot_in_mode(1);
        w_ex.forward_strip(16, 48, &x, &mut ys_fu, m, Dtype::F16, Dtype::F16, &mut ws_s, &st).unwrap();
        st.sync().unwrap();
        assert_eq!(ys_fu.to_vec::<u16>().unwrap(), ys_un.to_vec::<u16>().unwrap(), "strip m={m}");
        checked += 1;

        // K-range partials (`zmode = 1`)
        let (sk_p, _) = gb_cuda::exl3_linear::decode_plan(2048, 8192).unwrap();
        let ws_p = gb_cuda::exl3_linear::linear_workspace_bytes_planned(m, 2048, 8192, sk_p).max(16);
        let mut ws_z = DevBuf::zeroed(ws_p).unwrap();
        let mut z_un = DevBuf::zeroed(sk_p * m * 8192 * 4).unwrap();
        let mut z_fu = DevBuf::zeroed(sk_p * m * 8192 * 4).unwrap();
        gb_cuda::exl3_linear::set_fused_rot_in_mode(-1);
        w_ex.forward_split_partials(0, sk_p, &x, Dtype::F16, &mut z_un, 0, m, &mut ws_z, &st).unwrap();
        st.sync().unwrap();
        gb_cuda::exl3_linear::set_fused_rot_in_mode(1);
        w_ex.forward_split_partials(0, sk_p, &x, Dtype::F16, &mut z_fu, 0, m, &mut ws_z, &st).unwrap();
        st.sync().unwrap();
        assert_eq!(z_fu.to_vec::<u32>().unwrap(), z_un.to_vec::<u32>().unwrap(), "zmode partials m={m}");
        checked += 1;
    }

    eprintln!("fused_rot_in_is_bit_exact: {checked} cases, 0 bit diffs");
}

/// Fused inline `rot_in` must preserve exact row invariance: row `r` of any `m` in `1..=16` matches a solo `m = 1` call.
#[test]
fn fused_rot_in_preserves_row_invariance() {
    gpu!();
    let st = Stream::new().unwrap();
    let _reset = FusedRotInGuard::set(1);

    for &(k, n, bits) in [(2048usize, 512usize, 4usize), (2048, 4096, 6), (4096, 2048, 4)].iter() {
        let w = synth(k, n, bits, Codebook::Mul1, true, 9800 + n as u64);
        let mut r = Rng(9900 + k as u64);
        let x_all: Vec<u16> = input(&mut r, 16, k);
        let mut solo = Vec::with_capacity(16);
        let mut ws1 = DevBuf::zeroed(w.workspace_bytes(1).max(16)).unwrap();
        for row in 0..16 {
            let x1 = DevBuf::from_slice(&x_all[row * k..(row + 1) * k]).unwrap();
            let mut y1 = DevBuf::zeroed(n * 2).unwrap();
            w.forward(&x1, &mut y1, 1, Dtype::F16, Dtype::F16, &mut ws1, &st).unwrap();
            st.sync().unwrap();
            solo.push(y1.to_vec::<u16>().unwrap());
        }
        for &m in [2usize, 3, 7, 8, 15, 16].iter() {
            let xm = DevBuf::from_slice(&x_all[..m * k]).unwrap();
            let mut ym = DevBuf::zeroed(m * n * 2).unwrap();
            let mut wsm = DevBuf::zeroed(w.workspace_bytes(m).max(16)).unwrap();
            w.forward(&xm, &mut ym, m, Dtype::F16, Dtype::F16, &mut wsm, &st).unwrap();
            st.sync().unwrap();
            let got: Vec<u16> = ym.to_vec().unwrap();
            for row in 0..m {
                assert_eq!(&got[row * n..(row + 1) * n], &solo[row][..], "row {row} of m={m} ({k}x{n})");
            }
        }
    }
}

/// Interleaved ABAB benchmark of inline fused `rot_in` vs separate `rot_in_kernel -> linear_kernel` inside captured
/// CUDA graphs with distinct cold weights across representative decode shapes (`M = 1, 4, 8, 16`). Asserts identical
/// FNV-1a output digests between arms.
#[test]
#[ignore]
fn bench_fused_rot_in_ab() {
    use gb_cuda::graph::Graph;
    use gb_cuda::moe::EventTimer;
    gpu!();
    let st = Stream::new_nonblocking().unwrap();
    let t = EventTimer::new(2).unwrap();
    let _reset = FusedRotInGuard::set(0);

    let shapes = [
        (2048usize, 512usize, 5usize, "qwen4 2048x512 (k/v/qsa)"),
        (2048, 2048, 5, "qwen4 2048x2048 (o)"),
        (2048, 4096, 5, "qwen4 2048x4096 (q/z)"),
        (4096, 2048, 5, "qwen4 4096x2048 (o/out)"),
        (2048, 8192, 5, "qwen4 2048x8192 (qkv)"),
        (2560, 6144, 6, "flashnext 2560x6144 (z)"),
        (4096, 2048, 6, "glm 4096x2048 (shared)"),
        (5120, 1024, 4, "qwen3.8 5120x1024 (k/v)"),
    ];
    for &(k, n, bits, label) in shapes.iter() {
        let nw = 8usize;
        let ws_layers: Vec<Exl3Weights> = (0..nw).map(|i| synth(k, n, bits, Codebook::Mul1, false, 12000 + i as u64)).collect();
        for &(pdl_on, m) in [(false, 1usize), (false, 2), (false, 4), (false, 8), (true, 1), (true, 2), (true, 4)].iter() {
            gb_cuda::exl3_linear::set_pdl(pdl_on).unwrap();
            let mut r = Rng(13000 + (k as u64) + m as u64);
            let x = input_typed(&mut r, m, k, Dtype::BF16);
            let ws_bytes = ws_layers[0].workspace_bytes(m).max(16);
            let mut times: Vec<(i32, f64)> = Vec::new();
            let mut digests: Vec<u64> = Vec::new();
            for &mode in [-1i32, 0, 1, 1, 0, -1, -1, 0, 1].iter() {
                gb_cuda::exl3_linear::set_fused_rot_in_mode(mode);
                let mut y = DevBuf::zeroed(m * n * 2).unwrap();
                let mut ws = DevBuf::zeroed(ws_bytes).unwrap();
                gb_cuda::rt::device_sync().unwrap(); // legacy-stream uploads and clears land before st reads them
                let g = Graph::capture(&st, || -> Result<(), gb_cuda::CudaError> {
                    for w in &ws_layers {
                        w.forward(&x, &mut y, m, Dtype::BF16, Dtype::BF16, &mut ws, &st)?;
                    }
                    Ok(())
                })
                .unwrap();
                for _ in 0..3 {
                    g.launch(&st).unwrap();
                }
                st.sync().unwrap();
                let mut v = Vec::new();
                for _ in 0..30 {
                    t.record(0, &st).unwrap();
                    g.launch(&st).unwrap();
                    t.record(1, &st).unwrap();
                    st.sync().unwrap();
                    v.push(t.ms(0, 1).unwrap() as f64 * 1e3 / nw as f64);
                }
                v.sort_by(|a, b| a.total_cmp(b));
                times.push((mode, v[v.len() / 2]));
                digests.push(fnv1a_bytes(&y.to_vec::<u8>().unwrap()));
            }
            for w in digests.windows(2) {
                assert_eq!(w[0], w[1], "{label} pdl={pdl_on} m={m}: digest mismatch");
            }
            let med = |md: i32| {
                let mut v: Vec<f64> = times.iter().filter(|(x, _)| *x == md).map(|(_, s)| *s).collect();
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            };
            let (off, auto, force) = (med(-1), med(0), med(1));
            let pct_a = 100.0 * (auto - off) / off;
            let pct_f = 100.0 * (force - off) / off;
            let pdl_s = if pdl_on { "on " } else { "off" };
            println!(
                "FUSED_ROT_IN pdl={pdl_s} {label:28} m={m:2}: unfused {off:6.2} us | auto {auto:6.2} us ({pct_a:+5.1}%) | force {force:6.2} us ({pct_f:+5.1}%) | fnv1a={:016x}",
                digests[0]
            );
        }
    }
    gb_cuda::exl3_linear::set_pdl(false).unwrap();
}

/// [`forward_batch_plan`] at `(sk = 1, wk = 8)` takes the grouped in-kernel-finish path (`gb_exl3_linear_grouped_plan_pre`,
/// ZM = 0, `linear_grouped_kernel` with WK = 8) and must match [`Exl3Weights::forward_planned`] at `(1, 8)` bit for bit for
/// the 4/5/6-bit widths (K2 = 8, 10, 12), across 1, 8 and [`BATCH_MAX_ROWS`] rows and fp16 / bf16 / fp32 outputs.
#[test]
fn planned_batch_at_sk1_wk8_matches_forward_planned_bit_for_bit() {
    gpu!();
    use gb_cuda::exl3_linear::linear_workspace_bytes_planned;
    use gb_cuda::exl3_split::{batch_workspace_bytes_planned, forward_batch_plan, BATCH_MAX_ROWS};
    let st = Stream::new().unwrap();
    let shapes = [(2304usize, 3072usize), (2304, 1024), (2304, 128)];
    for &k2 in &[8u8, 10, 12] {
        let bits = k2 as usize / 2;
        let layers: Vec<Exl3Weights> = shapes
            .iter()
            .enumerate()
            .map(|(i, &(k, n))| synth(k, n, bits, Codebook::Mul1, i % 2 == 0, 0x53_0000 + k2 as u64 * 100 + i as u64))
            .collect();
        let refs: Vec<&Exl3Weights> = layers.iter().collect();
        for &m in &[1usize, 8, BATCH_MAX_ROWS] {
            for (x_dtype, y_dtype) in [(Dtype::F16, Dtype::F16), (Dtype::BF16, Dtype::BF16), (Dtype::BF16, Dtype::F32)] {
                let xd = input_typed(&mut Rng(0x53_1000 + k2 as u64 * 10 + m as u64), m, 2304, x_dtype);
                let xr: Vec<&DevBuf> = (0..layers.len()).map(|_| &xd).collect();
                let mut want: Vec<Vec<u8>> = Vec::new();
                for w in layers.iter() {
                    let mut ws = DevBuf::zeroed(linear_workspace_bytes_planned(m, w.k, w.n, 1).max(16)).unwrap();
                    let mut y = DevBuf::zeroed((m * w.n * y_dtype.size()).max(16)).unwrap();
                    w.forward_planned(&xd, &mut y, m, x_dtype, y_dtype, 1, 8, &mut ws, &st).unwrap();
                    st.sync().unwrap();
                    want.push(y.to_vec::<u8>().unwrap());
                }
                let mut ys: Vec<DevBuf> =
                    layers.iter().map(|w| DevBuf::zeroed((m * w.n * y_dtype.size()).max(16)).unwrap()).collect();
                let ws = DevBuf::zeroed(batch_workspace_bytes_planned(&refs, m, 1).max(16)).unwrap();
                let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
                forward_batch_plan(&refs, &xr, &mut yrefs, m, x_dtype, y_dtype, 1, 8, &ws, &st).unwrap();
                st.sync().unwrap();
                for i in 0..layers.len() {
                    assert_eq!(
                        ys[i].to_vec::<u8>().unwrap(),
                        want[i],
                        "k2={k2} layer {i} ({}x{}) at m={m} plan=(1,8) {x_dtype:?}->{y_dtype:?}",
                        layers[i].k,
                        layers[i].n
                    );
                }
            }
        }
    }
}

/// [`forward_batch_plan`] above 16 rows runs the grouped multi-pass kernels (`linear_grouped_kernel` with `NT = 2, 3, 4`
/// and the single kernel's `sweeps_of`), reading the batch's fragment-order rotation, for the Mul1 4/5/6-bit widths
/// (K2 = 8, 10, 12) at the Muse-Glimmer decode plans `(1, 8)`, `(4, 4)` and `(26, 4)`. It must match
/// [`Exl3Weights::forward_planned`] at the same plan bit for bit (0 byte diffs) on every layer at m = 30, 32, 48, 60 and
/// 64 rows, fp16 -> fp16 and bf16 -> bf16; one row past [`BATCH_MAX_ROWS`] is refused.
#[test]
fn planned_batch_above_sixteen_rows_matches_forward_planned_bit_for_bit() {
    gpu!();
    use gb_cuda::exl3_linear::linear_workspace_bytes_planned;
    use gb_cuda::exl3_split::{batch_workspace_bytes_planned, forward_batch_plan, BATCH_MAX_ROWS};
    let st = Stream::new().unwrap();
    assert_eq!(BATCH_MAX_ROWS, 64);
    let (k, n) = (6656usize, 256usize);
    for &k2 in &[8u8, 10, 12] {
        let bits = k2 as usize / 2;
        let layers: Vec<Exl3Weights> =
            (0..2).map(|i| synth(k, n, bits, Codebook::Mul1, i % 2 == 0, 0x54_0000 + k2 as u64 * 100 + i as u64)).collect();
        let refs: Vec<&Exl3Weights> = layers.iter().collect();
        for &(sk, wk) in &[(1usize, 8usize), (4, 4), (26, 4)] {
            for &m in &[30usize, 32, 48, 60, 64] {
                for (x_dtype, y_dtype) in [(Dtype::F16, Dtype::F16), (Dtype::BF16, Dtype::BF16)] {
                    let xd = input_typed(&mut Rng(0x54_1000 + k2 as u64 * 10 + m as u64), m, k, x_dtype);
                    let xr: Vec<&DevBuf> = (0..layers.len()).map(|_| &xd).collect();
                    let mut want: Vec<Vec<u8>> = Vec::new();
                    for w in layers.iter() {
                        let mut ws = DevBuf::zeroed(linear_workspace_bytes_planned(m, w.k, w.n, sk).max(16)).unwrap();
                        let mut y = DevBuf::zeroed((m * w.n * y_dtype.size()).max(16)).unwrap();
                        w.forward_planned(&xd, &mut y, m, x_dtype, y_dtype, sk, wk, &mut ws, &st).unwrap();
                        st.sync().unwrap();
                        want.push(y.to_vec::<u8>().unwrap());
                    }
                    let mut ys: Vec<DevBuf> =
                        layers.iter().map(|w| DevBuf::zeroed((m * w.n * y_dtype.size()).max(16)).unwrap()).collect();
                    let ws = DevBuf::zeroed(batch_workspace_bytes_planned(&refs, m, sk).max(16)).unwrap();
                    let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
                    forward_batch_plan(&refs, &xr, &mut yrefs, m, x_dtype, y_dtype, sk, wk, &ws, &st).unwrap();
                    st.sync().unwrap();
                    for i in 0..layers.len() {
                        assert_eq!(
                            ys[i].to_vec::<u8>().unwrap(),
                            want[i],
                            "k2={k2} layer {i} ({}x{}) at m={m} plan=({sk},{wk}) {x_dtype:?}->{y_dtype:?}",
                            layers[i].k,
                            layers[i].n
                        );
                    }
                }
            }
        }
    }
    // one row past BATCH_MAX_ROWS is refused before any launch
    let rl: Vec<Exl3Weights> = (0..2).map(|i| synth(k, n, 4, Codebook::Mul1, i % 2 == 0, 0x54_2000 + i as u64)).collect();
    let rr: Vec<&Exl3Weights> = rl.iter().collect();
    let xd = input_typed(&mut Rng(0x54_2000), BATCH_MAX_ROWS + 1, k, Dtype::F16);
    let mut ys: Vec<DevBuf> = (0..2).map(|_| DevBuf::zeroed(((BATCH_MAX_ROWS + 1) * n * 2).max(16)).unwrap()).collect();
    let ws = DevBuf::zeroed(batch_workspace_bytes_planned(&rr, BATCH_MAX_ROWS + 1, 1).max(16)).unwrap();
    let mut yrefs: Vec<&mut DevBuf> = ys.iter_mut().collect();
    let xr: Vec<&DevBuf> = (0..2).map(|_| &xd).collect();
    assert!(forward_batch_plan(&rr, &xr, &mut yrefs, BATCH_MAX_ROWS + 1, Dtype::F16, Dtype::F16, 1, 8, &ws, &st).is_err());
}

/// [`forward_pre`] above 16 rows on the two real Muse-Glimmer projection shapes that take the pre-rotated arm in the trunk:
/// `o_proj` (`k = 4096, n = 6656`, plan `(4, 4)`) and `down_proj` (`k = 19968, n = 6656`, plan `(2, 4)` at 5 bits). Plain
/// row-major input through the multi-pass kernel with `FRAG = false` must equal [`Exl3Weights::forward_planned`]
/// (fragment-order input, `FRAG = true`) bit for bit at rows 17..=64.
#[test]
fn forward_pre_real_projection_shapes_above_sixteen_rows_match_forward_planned() {
    gpu!();
    use gb_cuda::exl3_linear::linear_workspace_bytes_planned;
    use gb_cuda::exl3_split::{forward_pre, forward_pre_workspace_bytes};
    let st = Stream::new().unwrap();
    let shapes: [(usize, usize, usize, usize, usize); 2] = [(4, 4, 4096, 6656, 4), (2, 4, 19968, 6656, 5)];
    for (si, &(sk, wk, k, n, bits)) in shapes.iter().enumerate() {
        let w = synth(k, n, bits, Codebook::Mul1, true, 0x56_0000 + si as u64);
        let bufs = w.buffers();
        let suh = bufs.iter().find(|(name, _)| *name == "suh").unwrap().1;
        for m in [17usize, 18, 24, 31, 32, 33, 48, 49, 63, 64] {
            let xd = input_typed(&mut Rng(0x56_1000 + si as u64 * 100 + m as u64), m, k, Dtype::BF16);
            let mut ws_ref = DevBuf::zeroed(linear_workspace_bytes_planned(m, k, n, sk).max(16)).unwrap();
            let mut y_ref = DevBuf::zeroed((m * n * 2).max(16)).unwrap();
            w.forward_planned(&xd, &mut y_ref, m, Dtype::BF16, Dtype::BF16, sk, wk, &mut ws_ref, &st).unwrap();
            let mut ws = DevBuf::zeroed(forward_pre_workspace_bytes(m, k, n, sk).max(16)).unwrap();
            let mut y = DevBuf::zeroed((m * n * 2).max(16)).unwrap();
            unsafe {
                assert_eq!(gb_exl3_rotate_in(xd.ptr(), Dtype::BF16 as i32, suh.ptr(), ws.ptr(), m as i32, k as i32, st.raw()), 0);
            }
            forward_pre(&w, &mut y, m, Dtype::BF16, sk, wk, &ws, &st).unwrap();
            st.sync().unwrap();
            assert_eq!(y.to_vec::<u8>().unwrap(), y_ref.to_vec::<u8>().unwrap(), "shape ({k},{n}) plan=({sk},{wk}) m={m}");
        }
    }
}

/// [`forward_pre`] above 16 rows reads a plain row-major rotated input through the multi-pass kernel with `FRAG = false`
/// (rows 17..=64, every NT 2..4 / sweep count the plans select) and must match [`Exl3Weights::forward_planned`]
/// (fragment-order rotation, multi-pass kernel) bit for bit at the Muse-Glimmer widths (K2 = 8, 10, 12) and plans
/// `(1, 8)`, `(4, 4)`, `(26, 4)` for rows 17..=64.
#[test]
fn forward_pre_above_sixteen_rows_matches_forward_planned_bit_for_bit() {
    gpu!();
    use gb_cuda::exl3_linear::linear_workspace_bytes_planned;
    use gb_cuda::exl3_split::{forward_pre, forward_pre_workspace_bytes};
    let st = Stream::new().unwrap();
    let (k, n) = (6656usize, 256usize);
    let rows: Vec<usize> = (17..=64).collect();
    for &k2 in &[8u8, 10, 12] {
        let w = synth(k, n, k2 as usize / 2, Codebook::Mul1, true, 0x55_0000 + k2 as u64);
        let bufs = w.buffers();
        let suh = bufs.iter().find(|(name, _)| *name == "suh").unwrap().1;
        for &(sk, wk) in &[(1usize, 8usize), (4, 4), (26, 4)] {
            for &m in &rows {
                let xd = input_typed(&mut Rng(0x55_1000 + k2 as u64 * 10 + m as u64), m, k, Dtype::F16);
                let mut ws_ref = DevBuf::zeroed(linear_workspace_bytes_planned(m, k, n, sk).max(16)).unwrap();
                let mut y_ref = DevBuf::zeroed((m * n * 2).max(16)).unwrap();
                w.forward_planned(&xd, &mut y_ref, m, Dtype::F16, Dtype::F16, sk, wk, &mut ws_ref, &st).unwrap();
                let mut ws = DevBuf::zeroed(forward_pre_workspace_bytes(m, k, n, sk).max(16)).unwrap();
                let mut y = DevBuf::zeroed((m * n * 2).max(16)).unwrap();
                unsafe {
                    assert_eq!(
                        gb_exl3_rotate_in(xd.ptr(), Dtype::F16 as i32, suh.ptr(), ws.ptr(), m as i32, k as i32, st.raw()),
                        0
                    );
                }
                forward_pre(&w, &mut y, m, Dtype::F16, sk, wk, &ws, &st).unwrap();
                st.sync().unwrap();
                assert_eq!(y.to_vec::<u8>().unwrap(), y_ref.to_vec::<u8>().unwrap(), "k2={k2} m={m} plan=({sk},{wk})");
            }
        }
    }
}

extern "C" {
    fn gb_exl3_rotate_in(
        x: *const core::ffi::c_void,
        x_dtype: i32,
        suh: *const core::ffi::c_void,
        xh: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn gb_exl3_quant_rows_e4m3(
        x: *const core::ffi::c_void,
        xq: *mut core::ffi::c_void,
        rs: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn gb_exl3_rotate_in_quant_e4m3(
        x: *const core::ffi::c_void,
        x_dtype: i32,
        suh: *const core::ffi::c_void,
        xq: *mut core::ffi::c_void,
        rs: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn gb_exl3_swiglu_rot_in_quant_e4m3(
        gate: *const core::ffi::c_void,
        up: *const core::ffi::c_void,
        suh: *const core::ffi::c_void,
        xq: *mut core::ffi::c_void,
        rs: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

fn suh_vec(r: &mut Rng, k: usize) -> Vec<u16> {
    (0..k)
        .map(|_| {
            let mag = 0.5 + (r.next_u64() >> 40) as f64 / 16777216.0;
            f64_to_f16(if r.next_u64() & 1 == 1 { -mag } else { mag })
        })
        .collect()
}

fn bf16_vec(r: &mut Rng, n: usize, scale: f64) -> Vec<u16> {
    (0..n).map(|_| ((normal(r) * scale) as f32).to_bits().wrapping_shr(16) as u16).collect()
}

/// The fused smem-staged input kernel (`gb_exl3_rotate_in_quant_e4m3`) must write the exact E4M3 `x_q` bytes and f32
/// `x_scale` bits that `gb_exl3_rotate_in` followed by `gb_exl3_quant_rows_e4m3` writes, for the Muse-Glimmer `K` widths
/// (4096, 6656, 19968), 1..16 rows and all three input dtypes.
#[test]
fn fused_rotate_in_quant_e4m3_matches_unfused_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut checked = 0usize;
    for &k in &[4096usize, 6656, 19968] {
        for &m in &[1usize, 3, 8, 16] {
            for dt in [Dtype::F16, Dtype::BF16, Dtype::F32] {
                let mut r = Rng(0x50_0000 + k as u64 * 131 + m as u64 * 17 + dt as u64);
                let x = input_typed(&mut r, m, k, dt);
                let suh = DevBuf::from_slice(&suh_vec(&mut r, k)).unwrap();
                let mut xh = DevBuf::zeroed(m * k * 2).unwrap();
                let mut xq_ref = DevBuf::zeroed(m * k).unwrap();
                let mut rs_ref = DevBuf::zeroed(m * 4).unwrap();
                let mut xq_f = DevBuf::zeroed(m * k).unwrap();
                let mut rs_f = DevBuf::zeroed(m * 4).unwrap();
                unsafe {
                    assert_eq!(gb_exl3_rotate_in(x.ptr(), dt as i32, suh.ptr(), xh.ptr(), m as i32, k as i32, st.raw()), 0);
                    assert_eq!(gb_exl3_quant_rows_e4m3(xh.ptr(), xq_ref.ptr(), rs_ref.ptr(), m as i32, k as i32, st.raw()), 0);
                    assert_eq!(
                        gb_exl3_rotate_in_quant_e4m3(
                            x.ptr(),
                            dt as i32,
                            suh.ptr(),
                            xq_f.ptr(),
                            rs_f.ptr(),
                            m as i32,
                            k as i32,
                            st.raw()
                        ),
                        0
                    );
                }
                st.sync().unwrap();
                assert_eq!(xq_f.to_vec::<u8>().unwrap(), xq_ref.to_vec::<u8>().unwrap(), "x_q mismatch k={k} m={m} {dt:?}");
                assert_eq!(rs_f.to_vec::<u32>().unwrap(), rs_ref.to_vec::<u32>().unwrap(), "x_scale mismatch k={k} m={m} {dt:?}");
                checked += 1;
            }
        }
    }
    eprintln!("fused_rotate_in_quant_e4m3: {checked} cases, 0 bit diffs");
}

/// The fused SwiGLU + rotate + E4M3 kernel (`gb_exl3_swiglu_rot_in_quant_e4m3`) must write the exact `x_q` bytes and
/// `x_scale` bits that `glue::swiglu` -> `gb_exl3_rotate_in` -> `gb_exl3_quant_rows_e4m3` writes, on bf16 gate/up.
#[test]
fn fused_swiglu_rot_in_quant_e4m3_matches_unfused_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut checked = 0usize;
    for &k in &[4096usize, 6656, 19968] {
        for &m in &[1usize, 3, 8, 16] {
            let mut r = Rng(0x51_0000 + k as u64 * 131 + m as u64 * 17);
            let gate_bits = bf16_vec(&mut r, m * k, 3.0);
            let up_bits = bf16_vec(&mut r, m * k, 1.5);
            let gate = DevBuf::from_slice(&gate_bits).unwrap();
            let up = DevBuf::from_slice(&up_bits).unwrap();
            let suh = DevBuf::from_slice(&suh_vec(&mut r, k)).unwrap();
            let n = m * k;
            let mut act = DevBuf::zeroed(n * 2).unwrap();
            let mut xh = DevBuf::zeroed(n * 2).unwrap();
            let mut xq_ref = DevBuf::zeroed(n).unwrap();
            let mut rs_ref = DevBuf::zeroed(m * 4).unwrap();
            let mut xq_f = DevBuf::zeroed(n).unwrap();
            let mut rs_f = DevBuf::zeroed(m * 4).unwrap();
            unsafe {
                gb_cuda::glue::swiglu(gate.ptr(), up.ptr(), act.ptr(), n, &st).unwrap();
                assert_eq!(
                    gb_exl3_rotate_in(act.ptr(), Dtype::BF16 as i32, suh.ptr(), xh.ptr(), m as i32, k as i32, st.raw()),
                    0
                );
                assert_eq!(gb_exl3_quant_rows_e4m3(xh.ptr(), xq_ref.ptr(), rs_ref.ptr(), m as i32, k as i32, st.raw()), 0);
                assert_eq!(
                    gb_exl3_swiglu_rot_in_quant_e4m3(
                        gate.ptr(),
                        up.ptr(),
                        suh.ptr(),
                        xq_f.ptr(),
                        rs_f.ptr(),
                        m as i32,
                        k as i32,
                        st.raw()
                    ),
                    0
                );
            }
            st.sync().unwrap();
            assert_eq!(xq_f.to_vec::<u8>().unwrap(), xq_ref.to_vec::<u8>().unwrap(), "x_q mismatch k={k} m={m}");
            assert_eq!(rs_f.to_vec::<u32>().unwrap(), rs_ref.to_vec::<u32>().unwrap(), "x_scale mismatch k={k} m={m}");
            checked += 1;
        }
    }
    eprintln!("fused_swiglu_rot_in_quant_e4m3: {checked} cases, 0 bit diffs");
}

/// End to end: [`Exl3Weights::forward_prefill_pinned_fp8_swiglu`] must produce the same bytes as `glue::swiglu`
/// followed by [`Exl3Weights::forward_prefill_pinned_fp8`] on the materialized bf16 activation buffer.
#[test]
fn swiglu_fp8_prefill_matches_swiglu_then_prefill_bit_for_bit() {
    gpu!();
    if !gb_cuda::exl3_linear::prefill_fp8_ok() {
        eprintln!("no FP8 prefill on this device: not run");
        return;
    }
    use gb_cuda::exl3_linear::prefill_fp8_scratch_bytes;
    let st = Stream::new().unwrap();
    let (k, n) = (4096usize, 512usize);
    let w = synth(k, n, 4, Codebook::Mul1, true, 0x52_0000);
    let m = 256usize;
    let mut r = Rng(0x52_0100);
    let gate = DevBuf::from_slice(&bf16_vec(&mut r, m * k, 3.0)).unwrap();
    let up = DevBuf::from_slice(&bf16_vec(&mut r, m * k, 1.5)).unwrap();
    let mut act = DevBuf::zeroed(m * k * 2).unwrap();
    let mut y_ref = DevBuf::zeroed(m * n * 2).unwrap();
    let mut y_f = DevBuf::zeroed(m * n * 2).unwrap();
    let mut scratch = DevBuf::zeroed(prefill_fp8_scratch_bytes(m, k, n)).unwrap();
    unsafe {
        gb_cuda::glue::swiglu(gate.ptr(), up.ptr(), act.ptr(), m * k, &st).unwrap();
    }
    w.forward_prefill_pinned_fp8(&act, &mut y_ref, m, Dtype::BF16, &mut scratch, &st).unwrap();
    w.forward_prefill_pinned_fp8_swiglu(&gate, &up, &mut y_f, m, Dtype::BF16, &mut scratch, &st).unwrap();
    st.sync().unwrap();
    assert_eq!(y_f.to_vec::<u8>().unwrap(), y_ref.to_vec::<u8>().unwrap(), "swiglu fp8 prefill != swiglu + prefill");
}

/// The pipelined pair entry ([`Exl3Weights::forward_prefill_pinned_fp8_pair`]) must produce the same bytes as two
/// [`Exl3Weights::forward_prefill_pinned_fp8`] calls on the same input, at both a padded row count and one above the
/// `m_pad` multiple, with weight 1 unpacked on the auxiliary stream behind weight 0's GEMM.
#[test]
fn pipelined_fp8_pair_matches_two_separate_prefill_calls_bit_for_bit() {
    gpu!();
    if !gb_cuda::exl3_linear::prefill_fp8_ok() {
        eprintln!("no FP8 prefill on this device: not run");
        return;
    }
    use gb_cuda::exl3_linear::{prefill_fp8_pair_scratch_bytes, prefill_fp8_scratch_bytes};
    let st = Stream::new().unwrap();
    let aux = Stream::new_nonblocking().unwrap();
    let (k, n) = (4096usize, 512usize);
    let w0 = synth(k, n, 4, Codebook::Mul1, true, 0x57_0000);
    let w1 = synth(k, n, 4, Codebook::Mul1, false, 0x57_0100);
    for m in [256usize, 513] {
        let mut r = Rng(0x57_1000 + m as u64);
        let x = DevBuf::from_slice(&bf16_vec(&mut r, m * k, 2.0)).unwrap();
        let mut y0_ref = DevBuf::zeroed(m * n * 2).unwrap();
        let mut y1_ref = DevBuf::zeroed(m * n * 2).unwrap();
        let mut scratch = DevBuf::zeroed(prefill_fp8_scratch_bytes(m, k, n)).unwrap();
        w0.forward_prefill_pinned_fp8(&x, &mut y0_ref, m, Dtype::BF16, &mut scratch, &st).unwrap();
        w1.forward_prefill_pinned_fp8(&x, &mut y1_ref, m, Dtype::BF16, &mut scratch, &st).unwrap();
        let mut y0 = DevBuf::zeroed(m * n * 2).unwrap();
        let mut y1 = DevBuf::zeroed(m * n * 2).unwrap();
        let mut scratch_p = DevBuf::zeroed(prefill_fp8_pair_scratch_bytes(m, k, n)).unwrap();
        w0.forward_prefill_pinned_fp8_pair(&w1, &x, &mut y0, &mut y1, m, Dtype::BF16, &mut scratch_p, &st, &aux).unwrap();
        st.sync().unwrap();
        assert_eq!(y0.to_vec::<u8>().unwrap(), y0_ref.to_vec::<u8>().unwrap(), "pair row 0 m={m}");
        assert_eq!(y1.to_vec::<u8>().unwrap(), y1_ref.to_vec::<u8>().unwrap(), "pair row 1 m={m}");
    }
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gb_exl3_rotate_in_quant_e4m3_multi(
        x: *const core::ffi::c_void,
        x_dtype: i32,
        su0: *const core::ffi::c_void,
        su1: *const core::ffi::c_void,
        su2: *const core::ffi::c_void,
        su3: *const core::ffi::c_void,
        q0: *mut core::ffi::c_void,
        q1: *mut core::ffi::c_void,
        q2: *mut core::ffi::c_void,
        q3: *mut core::ffi::c_void,
        r0: *mut core::ffi::c_void,
        r1: *mut core::ffi::c_void,
        r2: *mut core::ffi::c_void,
        r3: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        n_out: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn gb_exl3_rotate_out_c(
        c: *const core::ffi::c_void,
        c_dtype: i32,
        svh: *const core::ffi::c_void,
        bias: *const core::ffi::c_void,
        y: *mut core::ffi::c_void,
        y_dtype: i32,
        m: i32,
        n: i32,
        sk: i32,
        rs: *const core::ffi::c_void,
        wscale: f32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn gb_exl3_rot_out_swiglu_rot_in_quant_e4m3(
        cg: *const core::ffi::c_void,
        cu: *const core::ffi::c_void,
        svhg: *const core::ffi::c_void,
        svhu: *const core::ffi::c_void,
        biasg: *const core::ffi::c_void,
        biasu: *const core::ffi::c_void,
        suhd: *const core::ffi::c_void,
        rsg: *const core::ffi::c_void,
        rsu: *const core::ffi::c_void,
        wsg: f32,
        wsu: f32,
        xq: *mut core::ffi::c_void,
        rs_d: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

/// P-2(c): `gb_exl3_rotate_in_quant_e4m3_multi` (N = 2 and N = 4 at K = 6656, rows 1/17/513/2048) must produce the exact
/// same E4M3 bytes and row-scale bits as N separate `gb_exl3_rotate_in_quant_e4m3` launches.
#[test]
fn gpu_rotate_in_multi_matches_single() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut checked = 0usize;
    for &n_out in &[2usize, 4] {
        for &m in &[1usize, 17, 513, 2048] {
            let k = 6656usize;
            let mut r = Rng(0x52_0000 + n_out as u64 * 131 + m as u64 * 17);
            let x_bits = bf16_vec(&mut r, m * k, 1.0);
            let x = DevBuf::from_slice(&x_bits).unwrap();
            let suh: Vec<DevBuf> = (0..n_out).map(|_| DevBuf::from_slice(&suh_vec(&mut r, k)).unwrap()).collect();
            let mut q_ref: Vec<DevBuf> = (0..n_out).map(|_| DevBuf::zeroed(m * k).unwrap()).collect();
            let mut rs_ref: Vec<DevBuf> = (0..n_out).map(|_| DevBuf::zeroed(m * 4).unwrap()).collect();
            let mut q_m: Vec<DevBuf> = (0..n_out).map(|_| DevBuf::zeroed(m * k).unwrap()).collect();
            let mut rs_m: Vec<DevBuf> = (0..n_out).map(|_| DevBuf::zeroed(m * 4).unwrap()).collect();
            let null = core::ptr::null_mut::<core::ffi::c_void>();
            let sp = |i: usize| if i < n_out { suh[i].ptr() } else { null };
            let qp = |i: usize| if i < n_out { q_m[i].ptr() } else { null };
            let rp = |i: usize| if i < n_out { rs_m[i].ptr() } else { null };
            unsafe {
                for o in 0..n_out {
                    assert_eq!(
                        gb_exl3_rotate_in_quant_e4m3(
                            x.ptr(),
                            Dtype::BF16 as i32,
                            suh[o].ptr(),
                            q_ref[o].ptr(),
                            rs_ref[o].ptr(),
                            m as i32,
                            k as i32,
                            st.raw()
                        ),
                        0
                    );
                }
                assert_eq!(
                    gb_exl3_rotate_in_quant_e4m3_multi(
                        x.ptr(),
                        Dtype::BF16 as i32,
                        sp(0),
                        sp(1),
                        sp(2),
                        sp(3),
                        qp(0),
                        qp(1),
                        qp(2),
                        qp(3),
                        rp(0),
                        rp(1),
                        rp(2),
                        rp(3),
                        m as i32,
                        k as i32,
                        n_out as i32,
                        st.raw()
                    ),
                    0
                );
            }
            st.sync().unwrap();
            for o in 0..n_out {
                let qm = q_m[o].to_vec::<u8>().unwrap();
                let qr = q_ref[o].to_vec::<u8>().unwrap();
                if qm != qr {
                    let d = qm.iter().zip(qr.iter()).filter(|(a, b)| a != b).count();
                    let first = qm.iter().zip(qr.iter()).position(|(a, b)| a != b).unwrap();
                    let rm = rs_m[o].to_vec::<u32>().unwrap();
                    let rr = rs_ref[o].to_vec::<u32>().unwrap();
                    panic!(
                        "multi xq mismatch n={n_out} m={m} o={o}: diff={d} first={first} qm={} qr={} rs_m={:?} rs_r={:?}",
                        qm[first],
                        qr[first],
                        &rm[..4.min(m)],
                        &rr[..4.min(m)]
                    );
                }
                assert_eq!(
                    rs_m[o].to_vec::<u32>().unwrap(),
                    rs_ref[o].to_vec::<u32>().unwrap(),
                    "multi rs mismatch n={n_out} m={m} o={o}"
                );
            }
            checked += 1;
        }
    }
    eprintln!("rotate_in_multi: {checked} cases, 0 bit diffs");
}

/// P-2(a): `gb_exl3_rot_out_swiglu_rot_in_quant_e4m3` (rows 1/17/513/2048, K = 19,968) must produce the exact same E4M3
/// bytes and row-scale bits as two `gb_exl3_rotate_out_c` (bf16 -> bf16, sk=1) calls followed by
/// `gb_exl3_swiglu_rot_in_quant_e4m3`.
#[test]
fn gpu_rot_out_swiglu_matches_unfused() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut checked = 0usize;
    for &k in &[19968usize] {
        for &m in &[1usize, 17, 513, 2048] {
            let mut r = Rng(0x53_0000 + k as u64 * 131 + m as u64 * 17);
            let cg = DevBuf::from_slice(&bf16_vec(&mut r, m * k, 2.0)).unwrap();
            let cu = DevBuf::from_slice(&bf16_vec(&mut r, m * k, 1.0)).unwrap();
            let svhg = DevBuf::from_slice(&suh_vec(&mut r, k)).unwrap();
            let svhu = DevBuf::from_slice(&suh_vec(&mut r, k)).unwrap();
            let suhd = DevBuf::from_slice(&suh_vec(&mut r, k)).unwrap();
            let rsg: Vec<f32> = (0..m).map(|_| 0.5 + (r.next_u64() % 1000) as f32 / 1000.0).collect();
            let rsu: Vec<f32> = (0..m).map(|_| 0.5 + (r.next_u64() % 1000) as f32 / 1000.0).collect();
            let rsg_b = DevBuf::from_slice(&rsg).unwrap();
            let rsu_b = DevBuf::from_slice(&rsu).unwrap();
            let (wsg, wsu) = (0.011f32, 0.023f32);
            let mut gate_y = DevBuf::zeroed(m * k * 2).unwrap();
            let mut up_y = DevBuf::zeroed(m * k * 2).unwrap();
            let mut xq_ref = DevBuf::zeroed(m * k).unwrap();
            let mut rs_ref = DevBuf::zeroed(m * 4).unwrap();
            let mut xq_f = DevBuf::zeroed(m * k).unwrap();
            let mut rs_f = DevBuf::zeroed(m * 4).unwrap();
            let null = core::ptr::null::<core::ffi::c_void>();
            unsafe {
                assert_eq!(
                    gb_exl3_rotate_out_c(
                        cg.ptr(),
                        Dtype::BF16 as i32,
                        svhg.ptr(),
                        null,
                        gate_y.ptr(),
                        Dtype::BF16 as i32,
                        m as i32,
                        k as i32,
                        1,
                        rsg_b.ptr(),
                        wsg,
                        st.raw()
                    ),
                    0
                );
                assert_eq!(
                    gb_exl3_rotate_out_c(
                        cu.ptr(),
                        Dtype::BF16 as i32,
                        svhu.ptr(),
                        null,
                        up_y.ptr(),
                        Dtype::BF16 as i32,
                        m as i32,
                        k as i32,
                        1,
                        rsu_b.ptr(),
                        wsu,
                        st.raw()
                    ),
                    0
                );
                assert_eq!(
                    gb_exl3_swiglu_rot_in_quant_e4m3(
                        gate_y.ptr(),
                        up_y.ptr(),
                        suhd.ptr(),
                        xq_ref.ptr(),
                        rs_ref.ptr(),
                        m as i32,
                        k as i32,
                        st.raw()
                    ),
                    0
                );
                assert_eq!(
                    gb_exl3_rot_out_swiglu_rot_in_quant_e4m3(
                        cg.ptr(),
                        cu.ptr(),
                        svhg.ptr(),
                        svhu.ptr(),
                        null,
                        null,
                        suhd.ptr(),
                        rsg_b.ptr(),
                        rsu_b.ptr(),
                        wsg,
                        wsu,
                        xq_f.ptr(),
                        rs_f.ptr(),
                        m as i32,
                        k as i32,
                        st.raw()
                    ),
                    0
                );
            }
            st.sync().unwrap();
            assert_eq!(xq_f.to_vec::<u8>().unwrap(), xq_ref.to_vec::<u8>().unwrap(), "rot_out_swiglu xq mismatch m={m}");
            assert_eq!(rs_f.to_vec::<u32>().unwrap(), rs_ref.to_vec::<u32>().unwrap(), "rot_out_swiglu rs mismatch m={m}");
            checked += 1;
        }
    }
    eprintln!("rot_out_swiglu: {checked} cases, 0 bit diffs");
}

/// Wave 5B: single-linear NVFP4 prefill vs the exact fp16 decode path (sanity check of the NVFP4 kernels).
#[test]
fn gpu_nvfp4_prefill_quality() {
    gpu!();
    if !gb_cuda::exl3_linear::prefill_nvfp4_ok() {
        eprintln!("no NVFP4 prefill on this device: not run");
        return;
    }
    use gb_cuda::exl3_linear::prefill_nvfp4_scratch_bytes;
    let st = Stream::new().unwrap();
    let (k, n) = (4096usize, 512usize);
    let w = synth(k, n, 4, Codebook::Mul1, true, 0x5b_0000);
    for &m in &[17usize, 113] {
        let mut r = Rng(0x5b_0100 + m as u64);
        let x = DevBuf::from_slice(&bf16_vec(&mut r, m * k, 1.0)).unwrap();
        let mut y_ref = DevBuf::zeroed(m * n * 4).unwrap();
        let mut ws = DevBuf::zeroed(w.workspace_bytes(m).max(16)).unwrap();
        w.forward(&x, &mut y_ref, m, Dtype::BF16, Dtype::F32, &mut ws, &st).unwrap();
        let mut y_nv = DevBuf::zeroed(m * n * 2).unwrap();
        let mut sc = DevBuf::zeroed(prefill_nvfp4_scratch_bytes(m, k, n)).unwrap();
        w.forward_prefill_pinned_nvfp4(&x, &mut y_nv, m, Dtype::BF16, &mut sc, &st).unwrap();
        st.sync().unwrap();
        let yref = y_ref.to_vec::<f32>().unwrap();
        let yb = y_nv.to_vec::<u16>().unwrap();
        let ygot: Vec<f32> = yb.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let (mut e2, mut r2) = (0f64, 0f64);
        for (a, b) in yref.iter().zip(&ygot) {
            let d = (*a as f64) - (*b as f64);
            e2 += d * d;
            r2 += (*a as f64) * (*a as f64);
        }
        let rl2 = (e2 / r2).sqrt();
        eprintln!("nvfp4 {k}x{n} m={m}: rel-L2 vs fp16 = {rl2:.5} sample ref={} got={}", yref[0], ygot[0]);
        assert!(rl2 < 0.20, "nvfp4 rel-L2 {rl2}");
    }
}

/// Wave 5B: the NVFP4 pipe (single call, multi-plane pre-quant, fused MLP) must match the single-linear NVFP4 arm
/// bit for bit; the resident NVFP4 shadow must match the streaming unpack bit for bit.
#[test]
fn gpu_nvfp4_pipe_and_shadow_match_single() {
    gpu!();
    if !gb_cuda::exl3_linear::prefill_nvfp4_ok() {
        eprintln!("no NVFP4 prefill on this device: not run");
        return;
    }
    use gb_cuda::exl3_linear::{
        prefill_fp8_pipe_reset, prefill_fp8_pipe_rotate_in_multi, prefill_fp8_pipe_scratch_bytes, prefill_nvfp4_scratch_bytes,
        prefill_nvfp4_shadow_clear, prefill_nvfp4_weight_bytes, prefill_set_nvfp4,
    };
    let st = Stream::new().unwrap();
    let aux = Stream::new_nonblocking().unwrap();
    let (k, n) = (4096usize, 512usize);
    let w = synth(k, n, 4, Codebook::Mul1, true, 0x5b_1000);
    let m = 113usize;
    let mut r = Rng(0x5b_1100);
    let x = DevBuf::from_slice(&bf16_vec(&mut r, m * k, 1.0)).unwrap();
    let mut y_ref = DevBuf::zeroed(m * n * 2).unwrap();
    let mut sc = DevBuf::zeroed(prefill_nvfp4_scratch_bytes(m, k, n)).unwrap();
    w.forward_prefill_pinned_nvfp4(&x, &mut y_ref, m, Dtype::BF16, &mut sc, &st).unwrap();
    let need = prefill_nvfp4_weight_bytes(k, n);
    let mut sh = DevBuf::zeroed(need).unwrap();
    w.shadow_add_nvfp4(&mut sh, 0, &st).unwrap();
    let mut y_sh = DevBuf::zeroed(m * n * 2).unwrap();
    let mut sc2 = DevBuf::zeroed(prefill_nvfp4_scratch_bytes(m, k, n)).unwrap();
    w.forward_prefill_pinned_nvfp4(&x, &mut y_sh, m, Dtype::BF16, &mut sc2, &st).unwrap();
    prefill_set_nvfp4(true).unwrap();
    let mut y_pipe = DevBuf::zeroed(m * n * 2).unwrap();
    let mut psc = DevBuf::zeroed(prefill_fp8_pipe_scratch_bytes(m, k, n, k * n, 0)).unwrap();
    prefill_fp8_pipe_reset(&mut psc, m, k, n, k * n, 0).unwrap();
    w.forward_prefill_pinned_fp8_pipe(None, Some(&x), None, &mut y_pipe, m, Dtype::BF16, &mut psc, &st, &aux).unwrap();
    st.sync().unwrap();
    let a = y_ref.to_vec::<u8>().unwrap();
    eprintln!("shadow bit-equal {}", a == y_sh.to_vec::<u8>().unwrap());
    eprintln!("pipe bit-equal {}", a == y_pipe.to_vec::<u8>().unwrap());
    let w2 = synth(k, n, 4, Codebook::Mul1, false, 0x5b_1200);
    let mut psc2 = DevBuf::zeroed(prefill_fp8_pipe_scratch_bytes(m, k, n, k * n, k)).unwrap();
    prefill_fp8_pipe_reset(&mut psc2, m, k, n, k * n, k).unwrap();
    prefill_fp8_pipe_rotate_in_multi(&x, Dtype::BF16, [Some(w.suh_buf()), Some(w2.suh_buf()), None, None], 2, &st).unwrap();
    let mut y0 = DevBuf::zeroed(m * n * 2).unwrap();
    let mut y1 = DevBuf::zeroed(m * n * 2).unwrap();
    w.forward_prefill_pinned_fp8_pipe_ex(None, Some(&x), None, &mut y0, m, Dtype::BF16, &mut psc2, &st, &aux, 0, 0).unwrap();
    w2.forward_prefill_pinned_fp8_pipe_ex(None, Some(&x), None, &mut y1, m, Dtype::BF16, &mut psc2, &st, &aux, 1, 0).unwrap();
    let mut y1_ref = DevBuf::zeroed(m * n * 2).unwrap();
    let mut sc3 = DevBuf::zeroed(prefill_nvfp4_scratch_bytes(m, k, n)).unwrap();
    w2.forward_prefill_pinned_nvfp4(&x, &mut y1_ref, m, Dtype::BF16, &mut sc3, &st).unwrap();
    st.sync().unwrap();
    eprintln!("multi0 bit-equal {}", a == y0.to_vec::<u8>().unwrap());
    eprintln!("multi1 bit-equal {}", y1_ref.to_vec::<u8>().unwrap() == y1.to_vec::<u8>().unwrap());
    let (nm, no) = (512usize, 4096usize);
    let wg = synth(k, nm, 4, Codebook::Mul1, true, 0x5b_1300);
    let wu = synth(k, nm, 4, Codebook::Mul1, true, 0x5b_1301);
    let wd = synth(nm, no, 4, Codebook::Mul1, true, 0x5b_1302);
    let mut psc3 = DevBuf::zeroed(prefill_fp8_pipe_scratch_bytes(m, k, k, k * no, k)).unwrap();
    prefill_fp8_pipe_reset(&mut psc3, m, k, k, k * no, k).unwrap();
    let mut yd = DevBuf::zeroed(m * no * 2).unwrap();
    wg.forward_prefill_pinned_fp8_pipe_mlp(&wu, &wd, &x, &mut yd, m, Dtype::BF16, None, &mut psc3, &st, &aux, false).unwrap();
    let mut yg = DevBuf::zeroed(m * nm * 2).unwrap();
    let mut yu = DevBuf::zeroed(m * nm * 2).unwrap();
    let mut sca = DevBuf::zeroed(prefill_nvfp4_scratch_bytes(m, k, nm)).unwrap();
    wg.forward_prefill_pinned_nvfp4(&x, &mut yg, m, Dtype::BF16, &mut sca, &st).unwrap();
    let mut scb = DevBuf::zeroed(prefill_nvfp4_scratch_bytes(m, k, nm)).unwrap();
    wu.forward_prefill_pinned_nvfp4(&x, &mut yu, m, Dtype::BF16, &mut scb, &st).unwrap();
    let mut act = DevBuf::zeroed(m * nm * 2).unwrap();
    unsafe {
        gb_cuda::glue::swiglu(yg.ptr(), yu.ptr(), act.ptr(), m * nm, &st).unwrap();
    }
    let mut yd_ref = DevBuf::zeroed(m * no * 2).unwrap();
    let mut scc = DevBuf::zeroed(prefill_nvfp4_scratch_bytes(m, nm, no)).unwrap();
    wd.forward_prefill_pinned_nvfp4(&act, &mut yd_ref, m, Dtype::BF16, &mut scc, &st).unwrap();
    st.sync().unwrap();
    eprintln!("mlp bit-equal {}", yd_ref.to_vec::<u8>().unwrap() == yd.to_vec::<u8>().unwrap());
    prefill_nvfp4_shadow_clear().unwrap();
    prefill_set_nvfp4(false).unwrap();
}
