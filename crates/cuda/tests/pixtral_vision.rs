//! The NemoChonk vision tower's own kernels (`csrc/pixtral_vision.cu`: the 2-D rotary, the attention, the gated product) against host references in f64,
//! on random inputs and on the q, k and v of the real tower, and the kernels it takes from other towers at its eps, width and values. Each deliberate
//! mistake of the tower's table (axes exchanged, one frequency set, pairs 64 apart, a causal mask, another eps, the exact GELU) is made in the host reference and
//! must fall outside the tolerance the kernel is held to.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod common;
#[path = "common/pixtral_ref.rs"]
mod pixtral_ref;

use common::Rng;
use gb_cuda::pixtral_vision::{self as pv, HEADS, HEAD_DIM, HIDDEN, INTER, PAIRS};
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::f16::{f16_to_f64, f64_to_f16};

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
    };
}

const ROW: usize = 3 * HIDDEN; // q | k | v
/// Patch grids of the tests: one cell, 224 x 224, 504 x 644 and 1540 x 1540 pixels.
const GRIDS: [(usize, usize); 4] = [(2, 2), (16, 16), (36, 46), (110, 110)];

fn h(v: f64) -> u16 {
    f64_to_f16(v)
}
fn f(b: u16) -> f64 {
    f16_to_f64(b)
}
/// The step of fp16 at magnitude `v`.
fn step(v: f64) -> f64 {
    2f64.powi((v.log2().floor() as i32).max(-14) - 10)
}
fn up<T: Copy>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}
/// fp16 bits as f32: a table, because the largest input here has 74 million values.
fn widen(v: &[u16]) -> Vec<f32> {
    let table: Vec<f32> = (0..=u16::MAX).map(|b| f16_to_f64(b) as f32).collect();
    v.iter().map(|&b| table[b as usize]).collect()
}
fn rel_l2(got: &[f64], want: &[f64]) -> f64 {
    let d: f64 = got.iter().zip(want).map(|(g, w)| (g - w) * (g - w)).sum();
    let n: f64 = want.iter().map(|w| w * w).sum();
    (d / n.max(1e-300)).sqrt()
}
/// `n` fp16 values in [-hi, hi), drawn in fp32 and rounded through a table of 4,096 levels (the draw is the slow part of the largest input).
fn random16(rng: &mut Rng, n: usize, hi: f64) -> Vec<u16> {
    let table: Vec<u16> = (0..4096).map(|i| h((i as f64 + 0.5) / 2048.0 * hi - hi)).collect();
    let mut out = Vec::with_capacity(n + 4);
    while out.len() < n {
        let r = rng.next_u64();
        out.extend((0..5).map(|k| table[(r >> (12 * k)) as usize & 4095]));
    }
    out.truncate(n);
    out
}

// ---------------------------------------------------------------------------------------------------------------- the host references

#[derive(Clone, Copy, PartialEq, Debug)]
enum RopeBug {
    None,
    AxesSwapped,
    OneFrequencySet,
    PairsHalfApart,
}

/// q or k of one patch, `[HIDDEN]`, turned for a patch at (`row`, `col`): the written-out specification, on purpose not `turn_angle`.
fn rope_host(x: &[f64], row: usize, col: usize, bug: RopeBug) -> Vec<f64> {
    let mut y = vec![0.0; HIDDEN];
    for head in 0..HEADS {
        for p in 0..64 {
            let first = p < 32;
            let i = match bug {
                RopeBug::OneFrequencySet => 2 * (p % 32),
                RopeBug::AxesSwapped if first => 2 * p + 1,
                RopeBug::AxesSwapped => 2 * (p - 32),
                _ if first => 2 * p,
                _ => 2 * (p - 32) + 1,
            };
            let at = if first == (bug != RopeBug::AxesSwapped) { row } else { col };
            let angle = at as f64 / 10000f64.powf(i as f64 / 64.0);
            let (a, b) = match bug {
                RopeBug::PairsHalfApart => (head * 128 + p, head * 128 + p + 64),
                _ => (head * 128 + 2 * p, head * 128 + 2 * p + 1),
            };
            y[a] = x[a] * angle.cos() - x[b] * angle.sin();
            y[b] = x[b] * angle.cos() + x[a] * angle.sin();
        }
    }
    y
}

/// `softmax(q k^T / sqrt(128)) v` in f64 for the rows `queries` of `qkv` (`[patches, 3 * HIDDEN]`), `[queries, HIDDEN]`.
fn attention_host(qkv: &[f32], queries: &[usize], causal: bool) -> Vec<f64> {
    let patches = qkv.len() / ROW;
    let one = |q: usize| -> Vec<f64> {
        let mut out = vec![0.0; HIDDEN];
        let keys = if causal { q + 1 } else { patches };
        let mut score = vec![0f64; keys];
        for head in 0..HEADS {
            let at = head * HEAD_DIM;
            let query = &qkv[q * ROW + at..][..HEAD_DIM];
            for (k, s) in score.iter_mut().enumerate() {
                let key = &qkv[k * ROW + HIDDEN + at..][..HEAD_DIM];
                *s = query.iter().zip(key).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() / (HEAD_DIM as f64).sqrt();
            }
            let top = score.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0.0;
            let sums = &mut out[at..at + HEAD_DIM];
            for (k, s) in score.iter().enumerate() {
                let w = (s - top).exp();
                total += w;
                for (o, &v) in sums.iter_mut().zip(&qkv[k * ROW + 2 * HIDDEN + at..][..HEAD_DIM]) {
                    *o += w * v as f64;
                }
            }
            sums.iter_mut().for_each(|o| *o /= total);
        }
        out
    };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let share = queries.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let parts: Vec<_> =
            queries.chunks(share).map(|c| s.spawn(move || c.iter().flat_map(|&q| one(q)).collect::<Vec<f64>>())).collect();
        parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
    })
}

/// Queries checked at `patches` patches: all of a small image, else the first and the last, both sides of the first block's edge (192 queries), and
/// others drawn at random.
fn checked_queries(patches: usize) -> Vec<usize> {
    if patches <= 256 {
        return (0..patches).collect();
    }
    let mut rng = Rng(patches as u64);
    let mut q = vec![0, 1, 15, 16, 191, 192, patches - 2, patches - 1];
    q.extend((0..120).map(|_| (rng.next_u64() % patches as u64) as usize));
    q
}

// ---------------------------------------------------------------------------------------------------------------- the references checked, on the CPU

#[test]
fn block_order_puts_the_four_patches_of_a_cell_together() {
    // a grid of 4 x 6 patches: 2 x 3 cells
    let at: Vec<(usize, usize)> = (0..24).map(|p| pv::patch_position(p, 6)).collect();
    assert_eq!(&at[..8], [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
    assert_eq!(&at[12..16], [(2, 0), (2, 1), (3, 0), (3, 1)]);
    let mut all = at.clone();
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 24);
}

#[test]
fn the_rotary_of_the_host_turns_each_axis_with_its_own_frequencies() {
    let mut rng = Rng(1);
    let x: Vec<f64> = rng.vec(HIDDEN, -2.0, 2.0).iter().map(|&v| v as f64).collect();
    assert_eq!(rope_host(&x, 0, 0, RopeBug::None), x, "the upper left patch does not turn");
    let head = 3 * HEAD_DIM;
    let turned = |row, col, p: usize| -> f64 {
        let y = rope_host(&x, row, col, RopeBug::None);
        let (a, b) = (x[head + 2 * p], x[head + 2 * p + 1]);
        let (c, d) = (y[head + 2 * p], y[head + 2 * p + 1]);
        assert!(((c * c + d * d) - (a * a + b * b)).abs() < 1e-12, "a turn keeps the pair's length");
        (a * d - b * c).atan2(a * c + b * d)
    };
    // written-out angles: pair 0 by the row itself, pair 1 by row / 10000^(2 / 64), pair 32 by column / 10000^(1 / 64), pair 63 by column / 10000^(63 / 64)
    assert!((turned(2, 9, 0) - 2.0).abs() < 1e-12);
    assert!((turned(2, 9, 1) - 2.0 / 1.333521432163324).abs() < 1e-12);
    assert!((turned(5, 1, 32) - 1.0 / 1.1547819846894583).abs() < 1e-12);
    assert!((turned(5, 7, 63) - 7.0 / 8659.643233600654).abs() < 1e-12);
    // the product of a turned q and a turned k depends on the difference of the positions only
    let y: Vec<f64> = rng.vec(HIDDEN, -2.0, 2.0).iter().map(|&v| v as f64).collect();
    let dot = |a: (usize, usize), b: (usize, usize)| -> f64 {
        let (p, q) = (rope_host(&x, a.0, a.1, RopeBug::None), rope_host(&y, b.0, b.1, RopeBug::None));
        p[..HEAD_DIM].iter().zip(&q).map(|(u, v)| u * v).sum()
    };
    assert!((dot((3, 4), (10, 6)) - dot((40, 20), (47, 22))).abs() < 1e-10);
    assert!((dot((3, 4), (10, 6)) - dot((3, 4), (10, 7))).abs() > 1e-2);
}

#[test]
fn the_table_the_kernel_reads_is_the_rotary_of_the_host() {
    let side = 110;
    let t = pv::turn_table(side);
    assert_eq!(t.len(), side * PAIRS * 2);
    let mut unit = vec![0.0; HIDDEN];
    (0..PAIRS).for_each(|p| unit[2 * p] = 1.0);
    for (row, col) in [(0, 0), (1, 0), (0, 1), (109, 3), (17, 109)] {
        let y = rope_host(&unit, row, col, RopeBug::None);
        for p in 0..PAIRS {
            let at = ((if p < 32 { row } else { col }) * PAIRS + p) * 2;
            assert!(
                (t[at] as f64 - y[2 * p]).abs() < 1e-7 && (t[at + 1] as f64 - y[2 * p + 1]).abs() < 1e-7,
                "({row}, {col}) pair {p}"
            );
        }
    }
}

#[test]
fn the_attention_of_the_host_is_a_weighted_mean_of_the_values() {
    let p = 7;
    let mut rng = Rng(2);
    let mut qkv = rng.vec(p * ROW, -1.0, 1.0);
    // a query of zeros weighs every key the same
    qkv[2 * ROW..2 * ROW + HIDDEN].fill(0.0);
    // query 4 of head 0 with key 5 scores 128 * 9 / sqrt(128) = 101.8 against at most 34 for the others: the value of key 5 comes out
    qkv[4 * ROW..4 * ROW + HEAD_DIM].fill(3.0);
    qkv[5 * ROW + HIDDEN..5 * ROW + HIDDEN + HEAD_DIM].fill(3.0);
    let y = attention_host(&qkv, &[2, 4], false);
    for c in [0, 700, 2047] {
        let mean = (0..p).map(|k| qkv[k * ROW + 2 * HIDDEN + c] as f64).sum::<f64>() / p as f64;
        assert!((y[c] - mean).abs() < 1e-9, "channel {c}");
    }
    for c in 0..HEAD_DIM {
        assert!((y[HIDDEN + c] - qkv[5 * ROW + 2 * HIDDEN + c] as f64).abs() < 1e-9);
    }
    // two keys by hand: scores a and b, weights 1 / (1 + e^(b - a)) and the rest
    let two = attention_host(&qkv[..2 * ROW], &[0], false);
    let s = |k: usize| (0..HEAD_DIM).map(|c| qkv[c] as f64 * qkv[k * ROW + HIDDEN + c] as f64).sum::<f64>() / 128f64.sqrt();
    let w = 1.0 / (1.0 + (s(1) - s(0)).exp());
    let want = w * qkv[2 * HIDDEN] as f64 + (1.0 - w) * qkv[ROW + 2 * HIDDEN] as f64;
    assert!((two[0] - want).abs() < 1e-12);
}

// ---------------------------------------------------------------------------------------------------------------- the kernels

fn run_rope(st: &Stream, qkv: &[u16], (rows, cols): (usize, usize)) -> Vec<u16> {
    let (mut d, turn) = (up(qkv), up(&pv::turn_table(rows.max(cols))));
    pv::rope(&mut d, &turn, rows, cols, st).unwrap();
    st.sync().unwrap();
    d.to_vec().unwrap()
}

fn run_attention(st: &Stream, qkv: &[u16]) -> Vec<u16> {
    let patches = qkv.len() / ROW;
    let mut out = DevBuf::from_slice(&vec![0x7e00u16; (patches + 1) * HIDDEN]).unwrap();
    pv::attention(&up(qkv), &mut out, patches, st).unwrap();
    st.sync().unwrap();
    let mut y: Vec<u16> = out.to_vec().unwrap();
    assert!(y[patches * HIDDEN..].iter().all(|&b| b == 0x7e00), "the attention wrote past its last row");
    y.truncate(patches * HIDDEN);
    y
}

#[test]
fn rope_turns_every_pair_within_two_steps_of_its_length() {
    gpu!();
    let st = Stream::new().unwrap();
    for (n, grid) in GRIDS.into_iter().chain([(2, 110), (110, 4)]).enumerate() {
        let patches = grid.0 * grid.1;
        let x = random16(&mut Rng(10 + n as u64), patches * ROW, 3.0);
        let y = run_rope(&st, &x, grid);
        // the largest deviation over the patches, in steps of the pair's length, from the reference and from each mistake
        let mut worst = [0f64; 4];
        let checked: Vec<usize> = if patches <= 1656 { (0..patches).collect() } else { checked_queries(patches) };
        for p in checked {
            let (row, col) = pv::patch_position(p, grid.1);
            assert_eq!(&y[p * ROW + 2 * HIDDEN..(p + 1) * ROW], &x[p * ROW + 2 * HIDDEN..(p + 1) * ROW], "patch {p}: v changed");
            for part in 0..2 {
                let at = p * ROW + part * HIDDEN;
                let input: Vec<f64> = x[at..at + HIDDEN].iter().map(|&b| f(b)).collect();
                for (m, bug) in [RopeBug::None, RopeBug::AxesSwapped, RopeBug::OneFrequencySet, RopeBug::PairsHalfApart]
                    .into_iter()
                    .enumerate()
                {
                    let want = rope_host(&input, row, col, bug);
                    for c in (0..HIDDEN).step_by(2) {
                        let length = input[c].hypot(input[c + 1]);
                        let off = (f(y[at + c]) - want[c]).abs().max((f(y[at + c + 1]) - want[c + 1]).abs());
                        worst[m] = worst[m].max(off / step(length));
                    }
                }
            }
        }
        eprintln!(
            "rope {grid:?}: {:.2} steps; axes swapped {:.0}, one frequency set {:.0}, pairs 64 apart {:.0}",
            worst[0], worst[1], worst[2], worst[3]
        );
        assert!(worst[0] <= 2.0, "{grid:?}: {} steps", worst[0]);
        assert!(worst[1..].iter().all(|&w| w > 20.0), "{grid:?}: a mistake is not seen: {worst:?}");
    }
}

#[test]
fn rope_of_a_patch_depends_on_its_position_only() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(20);
    let (small, large) = ((4, 6), (10, 14));
    let row = random16(&mut rng, ROW, 2.0);
    let fill = |n: usize| -> Vec<u16> { (0..n).flat_map(|_| row.clone()).collect() };
    let (a, b) = (run_rope(&st, &fill(24), small), run_rope(&st, &fill(140), large));
    for p in 0..24 {
        let at = pv::patch_position(p, small.1);
        let q = (0..140).find(|&q| pv::patch_position(q, large.1) == at).unwrap();
        assert_eq!(a[p * ROW..(p + 1) * ROW], b[q * ROW..(q + 1) * ROW], "patch at {at:?}");
    }
}

#[test]
fn attention_matches_the_host_and_gives_the_same_bits_twice() {
    gpu!();
    let st = Stream::new().unwrap();
    for (n, grid) in GRIDS.into_iter().enumerate() {
        let patches = grid.0 * grid.1;
        // q and k within +-2.4 give scores with a spread of 2: neither flat nor one key alone
        let x = random16(&mut Rng(30 + n as u64), patches * ROW, 2.4);
        let y = run_attention(&st, &x);
        assert!(y == run_attention(&st, &x), "{patches} patches: two runs differ");
        let queries = checked_queries(patches);
        let got: Vec<f64> = queries.iter().flat_map(|&q| y[q * HIDDEN..(q + 1) * HIDDEN].iter().map(|&b| f(b))).collect();
        let wide = widen(&x);
        let (err, causal) =
            (rel_l2(&got, &attention_host(&wide, &queries, false)), rel_l2(&got, &attention_host(&wide, &queries, true)));
        eprintln!("attention, {patches} patches: relative L2 {err:.2e}; against a causal mask {causal:.2e}");
        assert!(err < 2e-3, "{patches} patches: {err}");
        assert!(causal > 2e-2, "{patches} patches: a causal mask is not seen: {causal}");
    }
}

#[test]
fn attention_of_a_query_does_not_depend_on_the_queries_beside_it() {
    gpu!();
    let st = Stream::new().unwrap();
    // 457 patches: the last block and the last tile are partly filled. The queries change places, the keys and values stay
    let patches = 457usize;
    let x = random16(&mut Rng(40), patches * ROW, 2.4);
    let y = run_attention(&st, &x);
    let mut moved = x.clone();
    let from = |p: usize| (p * 100 + 31) % patches;
    for p in 0..patches {
        moved[p * ROW..p * ROW + HIDDEN].copy_from_slice(&x[from(p) * ROW..from(p) * ROW + HIDDEN]);
    }
    let z = run_attention(&st, &moved);
    for p in 0..patches {
        assert!(
            z[p * HIDDEN..(p + 1) * HIDDEN] == y[from(p) * HIDDEN..(from(p) + 1) * HIDDEN],
            "query {p}, before at {}",
            from(p)
        );
    }
}

/// q, k, v (after the rotation) and the attention's output of two layers of the real Nano tower: weights as peaked as the model's.
#[test]
fn attention_matches_the_reference_tower() {
    let Some(r) = pixtral_ref::open() else { return };
    gpu!();
    let st = Stream::new().unwrap();
    let grid = (16, 16);
    for layer in [0, 17] {
        let part = |name: &str| r.patches(&format!("nano.scene_224x224.layer.{layer:02}.{name}"), grid);
        let (q, k, v, want) = (part("q"), part("k"), part("v"), part("attention"));
        let mut qkv = Vec::with_capacity(256 * ROW);
        for p in 0..256 {
            for t in [&q, &k, &v] {
                qkv.extend(t[p * HIDDEN..(p + 1) * HIDDEN].iter().map(|&x| h(x as f64)));
            }
        }
        let got: Vec<f64> = run_attention(&st, &qkv).iter().map(|&b| f(b)).collect();
        let want: Vec<f64> = want.iter().map(|&x| x as f64).collect();
        let err = rel_l2(&got, &want);
        eprintln!("attention of layer {layer} of the reference: relative L2 {err:.2e}");
        assert!(err < 2e-3, "layer {layer}: {err}");
    }
}

fn fnv64(v: &[u16]) -> u64 {
    v.iter().flat_map(|b| b.to_le_bytes()).fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// Regenerate: REXL3_GOLDEN_WRITE=1 cargo test --release -p gb-cuda --test pixtral_vision golden_pixtral_vision_hashes -- --ignored
/// The gate: REXL3_GOLDEN_OUT=<file> with the same command writes the hashes to <file> instead of comparing them.
#[test]
#[ignore]
fn golden_pixtral_vision_hashes() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut text = String::new();
    for (n, grid) in [(2usize, 2usize), (16, 16), (22, 34), (36, 46)].into_iter().enumerate() {
        let x = random16(&mut Rng(50 + n as u64), grid.0 * grid.1 * ROW, 2.4);
        let turned = run_rope(&st, &x, grid);
        let y = run_attention(&st, &turned);
        text += &format!("grid {} x {} rope {:016x} attention {:016x}\n", grid.0, grid.1, fnv64(&turned), fnv64(&y));
    }
    let mut rng = Rng(59);
    let w = [0.4, 0.3].map(|top| up(&random16(&mut rng, INTER * HIDDEN, top)));
    for rows in [1usize, 130] {
        let mut y = DevBuf::zeroed(rows * INTER * 2).unwrap();
        pv::gated(&up(&random16(&mut rng, rows * HIDDEN, 1.2)), &w[0], &w[1], &mut y, rows, &st).unwrap();
        st.sync().unwrap();
        text += &format!("rows {rows} gated {:016x}\n", fnv64(&y.to_vec().unwrap()));
    }
    if let Ok(out) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&out, &text).unwrap_or_else(|e| panic!("{out}: {e}"));
        return;
    }
    let (path, want) = common::golden::check_file("golden_pixtral_vision.txt", &text);
    assert_eq!(text, want, "golden {}", path.display());
}

// ---------------------------------------------------------------------------------------------------------------- kernels of other towers, here

/// The RMS norm at the tower's width and eps on rows whose mean square is near the eps, where the eps decides the result.
#[test]
fn the_norm_adds_its_eps_inside_the_root() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(60);
    // mean squares of about 1e-7, 1e-6, 1e-5, 1e-4 and 1, and one row with a single large channel
    let sides = [5.5e-4f32, 1.7e-3, 5.5e-3, 1.7e-2, 1.7];
    let rows = sides.len() + 1;
    let mut x: Vec<f32> = sides.iter().flat_map(|&s| rng.vec(HIDDEN, -s, s)).collect();
    x.extend(rng.vec(HIDDEN, -0.1, 0.1));
    x[(rows - 1) * HIDDEN + 7] = 900.0;
    let w = rng.vec(HIDDEN, 0.2, 1.8);
    let mut y = DevBuf::zeroed(rows * HIDDEN * 2).unwrap();
    gb_cuda::dsv4_vision::rmsnorm(&up(&x), &up(&w), &mut y, rows, HIDDEN, 1e-5, &st).unwrap();
    st.sync().unwrap();
    let got: Vec<f64> = y.to_vec::<u16>().unwrap().iter().map(|&b| f(b)).collect();
    // the worst channel of a row in steps of fp16 at its value
    let worst = |r: usize, eps: f64| -> f64 {
        let row = &x[r * HIDDEN..(r + 1) * HIDDEN];
        let mean = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / HIDDEN as f64;
        let s = 1.0 / (mean + eps).sqrt();
        (0..HIDDEN)
            .map(|c| (row[c] as f64 * s * w[c] as f64, got[r * HIDDEN + c]))
            .map(|(a, b)| (a - b).abs() / step(a.abs().max(1e-4)))
            .fold(0.0, f64::max)
    };
    for r in 0..rows {
        assert!(worst(r, 1e-5) <= 1.0, "row {r}: {} steps", worst(r, 1e-5));
    }
    for eps in [0.0, 1e-6, 1e-3] {
        assert!(worst(2, eps) > 20.0, "eps {eps} is not seen: {}", worst(2, eps));
    }
}

/// `x . w[n]` of the host, in f64 from the fp16 operands, and the sum of the terms' magnitudes.
fn host_dot(x: &[u16], w: &[u16], n: usize) -> (f64, f64) {
    x.iter().zip(&w[n * HIDDEN..]).map(|(&a, &b)| f(a) * f(b)).fold((0.0, 0.0), |(s, m), t| (s + t, m + t.abs()))
}

/// The gated product against the host at every column of the first and last rows of a call, gates from below -40 to above 40; the same rows give the same
/// bits alone, in a short call and at another place of a long one, and nothing is written past the last row.
#[test]
fn the_gated_product_matches_the_host_and_a_row_does_not_see_its_neighbours() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(61);
    let (w1, w3) = (random16(&mut rng, INTER * HIDDEN, 0.6), random16(&mut rng, INTER * HIDDEN, 0.4));
    let (d1, d3) = (up(&w1), up(&w3));
    let run = |x: &[u16]| -> Vec<u16> {
        let rows = x.len() / HIDDEN;
        let mut y = up(&vec![0x1234u16; (rows + 1) * INTER]);
        pv::gated(&up(x), &d1, &d3, &mut y, rows, &st).unwrap();
        st.sync().unwrap();
        let mut y: Vec<u16> = y.to_vec().unwrap();
        assert!(y[rows * INTER..].iter().all(|&b| b == 0x1234), "written past row {rows}");
        y.truncate(rows * INTER);
        y
    };
    let rows = 2500; // more than one group of tiles, the last tile cut
    let x = random16(&mut rng, rows * HIDDEN, 1.5);
    let y = run(&x);
    // the worst case of all, the worst where fp16 has its full 11 bits, and there the most that a result is past half a step, in shares of the sums'
    // allowance: near the bottom of fp16 half a step is nearly the whole allowance, and a tie there says nothing about the sums
    let (mut all, mut normal, mut sums) = ((0f64, String::new()), (0f64, String::new()), (0f64, String::new()));
    let (mut low, mut high, mut in_normal) = (0f64, 0f64, 0usize);
    for r in [0, 1, 127, 128, 2047, 2048, rows - 1] {
        let xr = &x[r * HIDDEN..(r + 1) * HIDDEN];
        for n in 0..INTER {
            let ((g, gm), (u, um)) = (host_dot(xr, &w1, n), host_dot(xr, &w3, n));
            let s = 1.0 / (1.0 + (-g).exp());
            let (got, want) = (f(y[r * INTER + n]), g * s * u);
            // Half a step for the one rounding to fp16, and the rounding of the two fp32 sums carried through the product: a sum is made in 128 steps,
            // and rounding errors of either sign add up to sqrt(steps) * 2^-24 of the terms' magnitudes.
            let sum = 128f64.sqrt() * 2f64.powi(-24);
            let half = 0.5 * step(want.abs().max(1e-300));
            let of_sums = sum * (gm * ((s + g * s * (1.0 - s)) * u).abs() + um * (g * s).abs());
            let e = (got - want).abs();
            let mut keep = |top: &mut (f64, String), v: f64| {
                if v > top.0 {
                    let why = format!(
                        "gate {g:.4}, other {u:.4}: {got} for {want}, off by {e:.3e}, half a step {half:.3e}, sums {of_sums:.1e}"
                    );
                    *top = (v, why);
                }
            };
            keep(&mut all, e / (half + of_sums));
            if want.abs() >= 2f64.powi(-14) {
                keep(&mut normal, e / (half + of_sums));
                keep(&mut sums, (e - half) / of_sums);
                in_normal += 1;
            }
            (low, high) = (low.min(g), high.max(g));
        }
    }
    eprintln!("gated product: at most {:.3} of what the arithmetic allows ({}); gates from {low:.0} to {high:.0}", all.0, all.1);
    eprintln!("  in fp16's normal range ({in_normal} of {} results): at most {:.3} ({})", 7 * INTER, normal.0, normal.1);
    eprintln!("  there, past half a step by at most {:.3} of the sums' allowance ({})", sums.0, sums.1);
    assert!(all.0 <= 1.0 && low < -40.0 && high > 40.0, "{}, gates {low} to {high}", all.0);
    for (from, n) in [(0, 1), (127, 3), (1000, 130), (2499, 1)] {
        assert!(
            run(&x[from * HIDDEN..(from + n) * HIDDEN]) == y[from * INTER..(from + n) * INTER],
            "rows {from} to {}",
            from + n
        );
    }
}

/// The adapter's activation is the tanh form; the exact GELU is up to 5e-4 away.
#[test]
fn the_adapter_activation_is_the_tanh_form() {
    gpu!();
    let st = Stream::new().unwrap();
    let x: Vec<u16> = (0..4096).map(|i| h(i as f64 / 512.0 - 4.0)).collect();
    let mut d = up(&x);
    gb_cuda::vision::gelu_tanh(&mut d, x.len(), &st).unwrap();
    st.sync().unwrap();
    let got: Vec<f64> = d.to_vec::<u16>().unwrap().iter().map(|&b| f(b)).collect();
    // the normal distribution function by its series (|x| <= 4: 60 terms are enough for f64)
    let cdf = |x: f64| -> f64 {
        let (mut term, mut sum) = (x, x);
        for k in 1..60 {
            term *= x * x / (2 * k + 1) as f64;
            sum += term;
        }
        0.5 + sum * (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt()
    };
    let (mut tanh, mut exact) = (0f64, 0f64);
    for (&b, &g) in x.iter().zip(&got) {
        let v = f(b);
        let t = 0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh());
        tanh = tanh.max((g - t).abs() - step(t.abs().max(1e-4)));
        exact = exact.max((g - v * cdf(v)).abs());
    }
    eprintln!("gelu: past one step of the tanh form by {tanh:.1e}, from the exact form {exact:.1e}");
    assert!(tanh <= 1e-6, "{tanh}");
    assert!(exact > 3e-4, "the exact form is not told apart: {exact}");
}

// ---------------------------------------------------------------------------------------------------------------- speed

/// One layer of every kernel at three image sizes, printed and not asserted.
#[test]
#[ignore = "benchmark: cargo test --release -p gb-cuda --test pixtral_vision -- --ignored --nocapture bench_kernel_speed"]
fn bench_kernel_speed() {
    gpu!();
    let st = Stream::new().unwrap();
    for grid in [(36usize, 46usize), (74, 74), (110, 110)] {
        let patches = grid.0 * grid.1;
        let mut qkv = up(&random16(&mut Rng(70), patches * ROW, 2.4));
        let (turn, mut out) = (up(&pv::turn_table(110)), DevBuf::zeroed(patches * HIDDEN * 2).unwrap());
        let mut time = |run: &mut dyn FnMut(&mut DevBuf, &mut DevBuf)| -> f64 {
            let mut t: Vec<f64> = (0..12)
                .map(|_| {
                    let t0 = std::time::Instant::now();
                    run(&mut qkv, &mut out);
                    st.sync().unwrap();
                    t0.elapsed().as_secs_f64()
                })
                .skip(1)
                .collect();
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            t[t.len() / 2]
        };
        let rope = time(&mut |x, _| pv::rope(x, &turn, grid.0, grid.1, &st).unwrap());
        let attention = time(&mut |x, y| pv::attention(x, y, patches, &st).unwrap());
        let (w1, w3) = (up(&random16(&mut Rng(71), INTER * HIDDEN, 0.1)), up(&random16(&mut Rng(72), INTER * HIDDEN, 0.1)));
        let mut product = DevBuf::zeroed(patches * INTER * 2).unwrap();
        let gated = time(&mut |x, _| pv::gated(x, &w1, &w3, &mut product, patches, &st).unwrap());
        eprintln!(
            "{patches} patches: gated product {:.3} ms, {:.1} TFLOP/s",
            gated * 1e3,
            4.0 * (patches * INTER * HIDDEN) as f64 / gated / 1e12
        );
        let (bytes, flop) = ((patches * 4 * HIDDEN * 2) as f64, 4.0 * (patches * patches * HIDDEN) as f64);
        eprintln!(
            "{patches} patches: rope {:.3} ms, {:.0} GB/s; attention {:.3} ms, {:.1} TFLOP/s",
            rope * 1e3,
            bytes / rope / 1e9,
            attention * 1e3,
            flop / attention / 1e12
        );
    }
}
