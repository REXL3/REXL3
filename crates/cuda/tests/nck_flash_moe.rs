//! NemoChonk's routed experts (`src/nmc_moe.rs`) at Flash's shape, 1536 -> 7168 -> 1536, at two and three bits with the two linears'
//! widths mixed; and a rank's share of 512 experts: the ranks' pair buffers summed are the whole layer's, bit for bit.
//! (Nano's shape: tests/nmc_moe.rs.)
#![cfg(not(gb_no_cuda))]
mod common;

use common::exl3_synth::synth_group;
use common::*;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::moe_owned::ExpertOwnership;
use gb_cuda::nck_geom::Geom;
use gb_cuda::nmc_ffn::{act, combine_norm_for, ActIn, ActMode};
use gb_cuda::nmc_moe::{Experts, Scratch};
use gb_cuda::num::f32_to_bf16;
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::Codebook;

const G: Geom = Geom::FLASH;
const LATENT: usize = G.latent;
const HIDDEN: usize = G.expert_hidden;
const TOPK: usize = 10;
const CLAMP: f32 = 16.0;
const N: usize = TOPK * LATENT;
/// (bits of w1, bits of w2)
const WIDTHS: [(usize, usize); 4] = [(2, 2), (3, 2), (2, 3), (3, 3)];

macro_rules! need_gpu {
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
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
fn random_z(r: &mut Rng, rows: usize) -> Vec<u16> {
    (0..rows).flat_map(|t| r.vec(LATENT, -[0.05f32, 0.5, 3.0][t % 3], [0.05f32, 0.5, 3.0][t % 3])).map(f32_to_bf16).collect()
}
/// `TOPK` distinct experts of `lo..hi`.
fn row_picks(r: &mut Rng, lo: usize, hi: usize) -> Vec<i32> {
    let mut out: Vec<i32> = Vec::new();
    while out.len() < TOPK {
        let e = (lo + (r.next_u64() % (hi - lo) as u64) as usize) as i32;
        if !out.contains(&e) {
            out.push(e);
        }
    }
    out
}

fn weights(count: usize, k: usize, n: usize, bits: usize, seed: u64) -> Vec<Exl3Weights> {
    (0..count)
        .map(|x| Exl3Weights::from_loaded(&synth_group(k, n, bits, Codebook::Mul1, seed * 1000 + x as u64)).unwrap())
        .collect()
}

/// `y` starts as NaN: a pair nothing writes shows.
fn run(x: &Experts, s: &mut Scratch, st: &Stream, z: &[u16], pick: &[i32]) -> Vec<f32> {
    let rows = pick.len() / TOPK;
    let mut y = dev(&vec![f32::NAN; rows * N]);
    x.run(&dev(z), Dtype::BF16, &dev(pick), rows, &mut y, s, st).unwrap();
    st.sync().unwrap();
    y.to_vec().unwrap()
}

/// Every pair of widths: the fused first linear equals the separate launches; a row's bits do not depend on the rows beside it, on
/// either side of the planner switch at 64 rows; and the chain agrees with the engine's single-linear kernels numerically.
#[test]
fn two_and_three_bit_experts_at_flash_sizes() {
    need_gpu!();
    let st = Stream::new().unwrap();
    for (si, (b1, b2)) in WIDTHS.into_iter().enumerate() {
        let e = 14;
        let (w1, w2) = (weights(e, LATENT, HIDDEN, b1, 10 + si as u64), weights(e, HIDDEN, LATENT, b2, 20 + si as u64));
        let x = Experts::new(&w1.iter().collect::<Vec<_>>(), &w2.iter().collect::<Vec<_>>(), TOPK, CLAMP).unwrap();
        assert_eq!(x.bits(), (b1, b2));
        let mut s = Scratch::new(&x, 130).unwrap();
        let mut r = Rng(0x466d_0001 + si as u64);
        let rows = 130;
        let z = random_z(&mut r, rows);
        let pick: Vec<i32> = (0..rows).flat_map(|_| row_picks(&mut r, 0, e)).collect();
        let all = run(&x, &mut s, &st, &z, &pick);
        assert!(all.iter().all(|v| v.is_finite()) && all.iter().any(|v| *v != 0.0), "({b1}, {b2}) bits: output");
        let part =
            |s: &mut Scratch, t0: usize, t1: usize| run(&x, s, &st, &z[t0 * LATENT..t1 * LATENT], &pick[t0 * TOPK..t1 * TOPK]);
        for (t0, t1) in [(0, 1), (77, 78), (129, 130), (0, 4), (5, 38), (0, 64), (0, 65), (60, 130)] {
            assert_eq!(bits(&part(&mut s, t0, t1)), bits(&all[t0 * N..t1 * N]), "({b1}, {b2}) bits, rows {t0}..{t1}");
        }
        // the separate launches, on 5 rows
        let n = 5;
        let zp: Vec<u16> = (0..n * TOPK).flat_map(|p| z[p / TOPK * LATENT..(p / TOPK + 1) * LATENT].to_vec()).collect();
        let (mut u, mut a) = (DevBuf::zeroed(n * TOPK * HIDDEN * 4).unwrap(), DevBuf::zeroed(n * TOPK * HIDDEN * 2).unwrap());
        let mut y = DevBuf::zeroed(n * N * 4).unwrap();
        x.run_unfused(&dev(&zp), Dtype::BF16, &dev(&pick[..n * TOPK]), n, &mut u, &mut a, &mut y, &mut s, &st).unwrap();
        st.sync().unwrap();
        assert_eq!(bits(&y.to_vec().unwrap()), bits(&all[..n * N]), "({b1}, {b2}) bits: fused vs separate");
        // another kernel and another order of the sums: numeric
        let mut want = Vec::new();
        for &e in &pick[..TOPK] {
            let (w1, w2) = (&w1[e as usize], &w2[e as usize]);
            let (mut u, mut a) = (DevBuf::zeroed(HIDDEN * 4).unwrap(), DevBuf::zeroed(HIDDEN * 2).unwrap());
            let mut y = DevBuf::zeroed(LATENT * 4).unwrap();
            let (mut s1, mut s2) =
                (DevBuf::zeroed(w1.workspace_bytes(1)).unwrap(), DevBuf::zeroed(w2.workspace_bytes(1)).unwrap());
            w1.forward(&dev(&z[..LATENT]), &mut u, 1, Dtype::BF16, Dtype::F32, &mut s1, &st).unwrap();
            act(&st, &u, ActIn::F32, &mut a, 1, HIDDEN, ActMode::expert(CLAMP)).unwrap();
            w2.forward(&a, &mut y, 1, Dtype::BF16, Dtype::F32, &mut s2, &st).unwrap();
            st.sync().unwrap();
            want.extend(y.to_vec::<f32>().unwrap());
        }
        let (cos, rel) = cos_rel_rms(&all[..N], &want);
        eprintln!("({b1}, {b2}) bits vs single-linear kernels: cos {cos:.7} rel {rel:.2e}");
        assert!(cos > 0.999 && rel < 5e-2, "({b1}, {b2}) bits: cos {cos} rel {rel}");
    }
}

/// 512 experts on one node against two ranks of 256 whose pair buffers are added as the exchange adds them. Rows held wholly by
/// one rank, rows that straddle, a call with no pick for one rank, both planners. An unowned pair is exactly -0.0. The combine of
/// the sum is the whole layer's.
#[test]
fn two_ranks_of_256_experts_sum_to_the_whole_layer() {
    need_gpu!();
    let st = Stream::new().unwrap();
    // 17 distinct matrices repeated over the 512 experts: 256 is not a multiple of 17, so an expert's local index and its global
    // one name different weights
    const P: usize = 17;
    for (si, (b1, b2)) in [(3usize, 2usize), (2, 3)].into_iter().enumerate() {
        let (w1, w2) = (weights(P, LATENT, HIDDEN, b1, 40 + si as u64), weights(P, HIDDEN, LATENT, b2, 50 + si as u64));
        let refs = |ids: std::ops::Range<usize>| -> (Vec<&Exl3Weights>, Vec<&Exl3Weights>) {
            (ids.clone().map(|e| &w1[e % P]).collect(), ids.map(|e| &w2[e % P]).collect())
        };
        let (a, b) = refs(0..512);
        let whole = Experts::new(&a, &b, TOPK, CLAMP).unwrap();
        assert!(whole.ownership().is_none());
        // what the memory plan prices for a bank beside its weights
        assert_eq!(whole.own_bytes(), Experts::bytes_for(512, LATENT, HIDDEN));
        let max = 200;
        let mut sw = Scratch::new(&whole, max).unwrap();
        let mut ranks: Vec<(Experts, Scratch)> = (0..2)
            .map(|r| {
                let (a, b) = refs(r * 256..(r + 1) * 256);
                let own = ExpertOwnership::range(512, r, 2).unwrap();
                let x = Experts::new_owned(&a, &b, TOPK, CLAMP, own).unwrap();
                assert_eq!(x.own_bytes(), Experts::bytes_for(256, LATENT, HIDDEN));
                let s = Scratch::new(&x, max).unwrap();
                (x, s)
            })
            .collect();
        let mut r = Rng(0x466d_0101 + si as u64);
        let norm = r.vec(LATENT, 0.2, 2.0);
        // `who`: 0 or 1 = every pick on that rank, 2 = anywhere, 3 = rows of all three kinds in turn
        for (rows, who) in [(1usize, 2usize), (1, 0), (1, 1), (4, 3), (64, 3), (65, 3), (200, 3), (100, 1), (33, 0)] {
            let z = random_z(&mut r, rows);
            let pick: Vec<i32> = (0..rows)
                .flat_map(|t| match if who == 3 { t % 3 } else { who } {
                    0 => row_picks(&mut r, 0, 256),
                    1 => row_picks(&mut r, 256, 512),
                    _ => row_picks(&mut r, 0, 512),
                })
                .collect();
            let want = run(&whole, &mut sw, &st, &z, &pick);
            assert!(want.iter().all(|v| v.is_finite()), "the whole layer writes every pair");
            let y: Vec<Vec<f32>> = ranks.iter_mut().map(|(x, s)| run(x, s, &st, &z, &pick)).collect();
            for (p, &e) in pick.iter().enumerate() {
                let row = |v: &[f32]| bits(&v[p * LATENT..(p + 1) * LATENT]);
                let owner = e as usize / 256;
                assert_eq!(row(&y[owner]), row(&want), "rows {rows} who {who} pair {p} expert {e}: the owner's");
                assert!(row(&y[1 - owner]).iter().all(|b| *b == 0x8000_0000), "rows {rows} who {who} pair {p}: not -0.0");
            }
            let sum: Vec<f32> = y[0].iter().zip(&y[1]).map(|(a, b)| a + b).collect();
            assert_eq!(bits(&sum), bits(&want), "rows {rows} who {who}: the sum");
            let w = dev(&r.vec(rows * TOPK, 0.05, 0.6));
            let combine = |y: &[f32]| {
                let mut out = DevBuf::zeroed(rows * LATENT * 2).unwrap();
                combine_norm_for(G, &st, &dev(y), &w, &dev(&norm), 1e-5, &mut out, rows).unwrap();
                st.sync().unwrap();
                out.to_vec::<u16>().unwrap()
            };
            assert_eq!(combine(&sum), combine(&want), "rows {rows} who {who}: combined");
        }
    }
}

#[test]
fn an_ownership_that_does_not_fit_the_weights_is_refused() {
    need_gpu!();
    let (w1, w2) = (weights(4, LATENT, HIDDEN, 2, 60), weights(4, HIDDEN, LATENT, 2, 61));
    let (a, b): (Vec<_>, Vec<_>) = (w1.iter().collect(), w2.iter().collect());
    let own = |n: usize| ExpertOwnership::range(n, 0, 2).unwrap();
    assert!(Experts::new_owned(&a, &b, TOPK, CLAMP, own(10)).is_err(), "5 owned, 4 given");
    let x = Experts::new_owned(&a, &b, TOPK, CLAMP, own(8)).unwrap();
    assert_eq!(x.ownership().unwrap().owned(), [0, 1, 2, 3]);
    // a scratch made for a whole layer of the same shape has no room for the local picks
    let whole = Experts::new(&a, &b, TOPK, CLAMP).unwrap();
    let mut s = Scratch::new(&whole, 1).unwrap();
    let st = Stream::new().unwrap();
    let mut y = DevBuf::zeroed(N * 4).unwrap();
    let z = dev(&vec![0u16; LATENT]);
    assert!(x.run(&z, Dtype::BF16, &dev(&[0i32; TOPK]), 1, &mut y, &mut s, &st).is_err());
}

/// The model's own load: 512 experts and 4,096 rows (40,960 pairs), rows alone and in halves against the whole call, and the two
/// ranks' sum. About 6 GB of device memory: run through the GPU job script, not beside other work.
///
///     cargo test --release -p gb-cuda --test nck_flash_moe a_full_prompt_chunk -- --ignored
#[test]
#[ignore]
fn a_full_prompt_chunk_at_flash_sizes() {
    need_gpu!();
    const P: usize = 17;
    let st = Stream::new().unwrap();
    let (w1, w2) = (weights(P, LATENT, HIDDEN, 3, 70), weights(P, HIDDEN, LATENT, 2, 71));
    let rows = 4096;
    let mut r = Rng(0x466d_0201);
    let z = random_z(&mut r, rows);
    let pick: Vec<i32> =
        (0..rows).flat_map(|t| if t % 4 == 0 { row_picks(&mut r, 0, 12) } else { row_picks(&mut r, 0, 512) }).collect();
    let refs = |w: &'static [Exl3Weights], ids: std::ops::Range<usize>| ids.map(|e| &w[e % P]).collect::<Vec<_>>();
    let (w1, w2): (&'static [Exl3Weights], &'static [Exl3Weights]) = (Box::leak(w1.into()), Box::leak(w2.into()));
    let all = {
        let x = Experts::new(&refs(w1, 0..512), &refs(w2, 0..512), TOPK, CLAMP).unwrap();
        let mut s = Scratch::new(&x, rows).unwrap();
        let all = run(&x, &mut s, &st, &z, &pick);
        for (t0, t1) in [(0usize, 1usize), (4095, 4096), (0, 2048), (2048, 4096), (1000, 1100)] {
            let part = run(&x, &mut s, &st, &z[t0 * LATENT..t1 * LATENT], &pick[t0 * TOPK..t1 * TOPK]);
            assert_eq!(bits(&part), bits(&all[t0 * N..t1 * N]), "rows {t0}..{t1}");
        }
        all
    };
    let mut sum = vec![-0.0f32; all.len()];
    for k in 0..2 {
        let own = ExpertOwnership::range(512, k, 2).unwrap();
        let ids = k * 256..(k + 1) * 256;
        let x = Experts::new_owned(&refs(w1, ids.clone()), &refs(w2, ids), TOPK, CLAMP, own).unwrap();
        let mut s = Scratch::new(&x, rows).unwrap();
        sum.iter_mut().zip(run(&x, &mut s, &st, &z, &pick)).for_each(|(a, b)| *a += b);
    }
    assert_eq!(bits(&sum), bits(&all), "the two ranks' sum");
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

/// Regenerate: REXL3_GOLDEN_WRITE=1 cargo test --release -p gb-cuda --test nck_flash_moe golden_nck_flash_moe_hashes -- --ignored
#[test]
#[ignore]
fn golden_nck_flash_moe_hashes() {
    need_gpu!();
    let mut text = String::new();
    let st = Stream::new().unwrap();
    for (si, (b1, b2)) in WIDTHS.into_iter().enumerate() {
        const E: usize = 20;
        let (w1, w2) = (weights(E, LATENT, HIDDEN, b1, 80 + si as u64), weights(E, HIDDEN, LATENT, b2, 90 + si as u64));
        let (a, b): (Vec<_>, Vec<_>) = (w1.iter().collect(), w2.iter().collect());
        let whole = Experts::new(&a, &b, TOPK, CLAMP).unwrap();
        let rank = Experts::new_owned(&a[10..], &b[10..], TOPK, CLAMP, ExpertOwnership::range(E, 1, 2).unwrap()).unwrap();
        let (mut sw, mut sr) = (Scratch::new(&whole, 300).unwrap(), Scratch::new(&rank, 300).unwrap());
        let mut r = Rng(0x466d_7a00 + si as u64);
        for rows in [1usize, 4, 33, 300] {
            let z = random_z(&mut r, rows);
            let pick: Vec<i32> = (0..rows).flat_map(|_| row_picks(&mut r, 0, E)).collect();
            let (y, o) = (run(&whole, &mut sw, &st, &z, &pick), run(&rank, &mut sr, &st, &z, &pick));
            text += &format!("bits {b1} {b2} rows {rows} y {:016x} upper half's y {:016x}\n", fnv(&y), fnv(&o));
        }
    }
    check_golden("golden_nck_flash_moe.txt", &text);
}
