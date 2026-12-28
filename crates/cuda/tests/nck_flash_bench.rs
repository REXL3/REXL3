//! Kernel times at NemoChonk Flash's sizes, whole and one of two ranks: wall clock around stream syncs, median of the steps, kernels
//! only (no projections). Each step runs several layers back to back over their own caches or states, so one layer's data is not
//! served from the L2 to the next; the figure is a layer's share. Roofs are bytes over `NCK_BW_GBS` (default 235).
//!
//!     cargo test --release -p gb-cuda --test nck_flash_bench -- --ignored --nocapture --test-threads 1
#![cfg(not(gb_no_cuda))]
mod common;

use common::exl3_synth::synth_group;
use common::Rng;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::gdp::*;
use gb_cuda::moe_owned::ExpertOwnership;
use gb_cuda::nck_dsa::*;
use gb_cuda::nck_geom::Geom;
use gb_cuda::nmc_moe::{Experts, Scratch};
use gb_cuda::num::f32_to_bf16;
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::Codebook;
use std::time::Instant;

const LAYERS: usize = 8;

macro_rules! need_gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
    };
}

fn bw() -> f64 {
    std::env::var("NCK_BW_GBS").ok().and_then(|v| v.parse().ok()).unwrap_or(235.0)
}
fn dev<T: Copy>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}
fn bf(v: Vec<f32>) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}
/// Median microseconds of `n` steps after three warm ones.
fn med(st: &Stream, n: usize, mut f: impl FnMut()) -> f64 {
    let mut ts = Vec::new();
    for i in 0..n + 3 {
        st.sync().unwrap();
        let t0 = Instant::now();
        f();
        st.sync().unwrap();
        if i >= 3 {
            ts.push(t0.elapsed().as_secs_f64() * 1e6);
        }
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[n / 2]
}

#[test]
#[ignore]
fn bench_index() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4642_0001);
    let max = 1_048_576usize;
    let blocks = max / PAGE;
    let table = BlockTable::from_host(&(0..blocks as i32).collect::<Vec<_>>(), blocks).unwrap();
    // valid codes with small exponents, power-of-two scales
    let mut host: Vec<u8> =
        (0..blocks * IK_PAGE_BYTES / 8).flat_map(|_| (rng.next_u64() & 0xb7b7_b7b7_b7b7_b7b7).to_le_bytes()).collect();
    for page in host.chunks_mut(IK_PAGE_BYTES) {
        page[PAGE * ID..].chunks_mut(4).for_each(|c| c.copy_from_slice(&0.0625f32.to_le_bytes()));
    }
    let layers: Vec<DevBuf> = (0..LAYERS).map(|_| dev(&host)).collect();
    println!("indexer: heads depth rows  us_a_layer  us_a_row  one_scan_us");
    for g in [Geom::NANO, Geom::FLASH] {
        let ih = g.index_heads;
        let (q, w) = (dev(&bf(rng.vec(128 * ih * ID, -4.0, 4.0))), dev(&bf(rng.vec(128 * ih, -2.0, 2.0))));
        let (mut q8, mut wq) = (DevBuf::zeroed(128 * ih * ID).unwrap(), DevBuf::zeroed(128 * ih * 4).unwrap());
        iq_quant_for(g, &st, &q, ih * ID, &w, ih, &mut q8, &mut wq, 128).unwrap();
        for d in [8192usize, 32_768, 131_072, 262_144, max] {
            if d > 262_144 && g != Geom::FLASH {
                continue;
            }
            for rows in [1usize, 4, 8, 16, 128] {
                let r = Rows::from_host(&vec![0; rows], &((d - rows) as i32..d as i32).collect::<Vec<_>>()).unwrap();
                let mut ws = IndexWorkspace::new(rows, max).unwrap();
                let (mut out, mut cnt) = (DevBuf::zeroed(rows * TOPK * 4).unwrap(), DevBuf::zeroed(rows * 4).unwrap());
                let us = med(&st, 9, || {
                    for p in &layers {
                        index_for(g, &st, &q8, &wq, p, &table, &r, &mut ws, &mut out, &mut cnt).unwrap();
                    }
                }) / LAYERS as f64;
                println!("{ih} {d:>7} {rows:>4} {us:>10.1} {:>9.2} {:>8.1}", us / rows as f64, d as f64 * 132.0 / (bw() * 1e3));
            }
        }
    }
}

#[test]
#[ignore]
fn bench_attention() {
    attention_over(KvRows::Fp8);
}

/// The drafter's cache kept in BF16.
#[test]
#[ignore]
fn bench_bf16_attention() {
    attention_over(KvRows::Bf16);
}

fn attention_over(kind: KvRows) {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4642_0002);
    let n = 131_072usize;
    let table = BlockTable::from_host(&(0..(n / PAGE) as i32).collect::<Vec<_>>(), n / PAGE).unwrap();
    // FP8: valid codes and power-of-two scales; BF16: magnitudes 2^-7 to 2
    let (keep, set) = match kind {
        KvRows::Fp8 => (0x7777_7777_7777_7777u64, 0u64),
        KvRows::Bf16 => (0x83ff_83ff_83ff_83ff, 0x3c00_3c00_3c00_3c00),
    };
    let mut host: Vec<u8> = (0..n * kind.row_bytes() / 8).flat_map(|_| (rng.next_u64() & keep | set).to_le_bytes()).collect();
    if kind == KvRows::Fp8 {
        for row in host.chunks_mut(KV_ROW) {
            row[512..].chunks_mut(4).for_each(|c| c.copy_from_slice(&0.0625f32.to_le_bytes()));
        }
    }
    let layers: Vec<DevBuf> = (0..LAYERS).map(|_| dev(&host)).collect();
    println!("attention over {kind:?} rows: heads tile rows  us_a_layer  us_a_row  unique_rows_us");
    for rows in [1usize, 2, 4, 8, 16, 32, 128] {
        // 2,048 positions a row: one in 64 of the context, moved by the row
        let idx: Vec<i32> = (0..rows).flat_map(|r| (0..TOPK).map(move |i| (i * 64 + (r * 7) % 60) as i32)).collect();
        let mut uniq = idx.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let (idx, cnt) = (dev(&idx), dev(&vec![TOPK as i32; rows]));
        let r = Rows::from_host(&vec![0; rows], &((n - rows) as i32..n as i32).collect::<Vec<_>>()).unwrap();
        for heads in [32usize, 16] {
            let q = dev(&bf(rng.vec(rows * heads * HD, -2.0, 2.0)));
            let mut ws = AttnWorkspace::new_for(heads, rows).unwrap();
            let mut out = DevBuf::zeroed(rows * heads * HD * 2).unwrap();
            for tile in [AttnTile::Heads4, AttnTile::Heads16] {
                let w = heads * HD;
                let us = med(&st, 15, || {
                    for p in &layers {
                        attn_tiled(kind, heads, tile, &st, &q, w, p, &table, &r, &idx, &cnt, &mut ws, &mut out, w).unwrap();
                    }
                }) / LAYERS as f64;
                println!(
                    "{heads:>2} {tile:?} {rows:>4} {us:>10.1} {:>9.2} {:>8.1}",
                    us / rows as f64,
                    (uniq.len() * kind.row_bytes()) as f64 / (bw() * 1e3)
                );
            }
        }
    }
}

#[test]
#[ignore]
fn bench_gdp() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4642_0003);
    println!("gdp: heads rows what  us_a_layer");
    for g in [Gdp::FLASH.slice(20), Gdp::FLASH, Gdp::NANO] {
        let max = 4096usize;
        let h = g.heads;
        let (qkv, a, b) = (
            dev(&bf(rng.vec(max * g.conv_dim(), -3.0, 3.0))),
            dev(&bf(rng.vec(max * h, -3.0, 3.0))),
            dev(&bf(rng.vec(max * h * UPDATES, -3.0, 3.0))),
        );
        let (cw, al, dt) =
            (dev(&bf(rng.vec(g.conv_dim() * 4, -0.6, 0.6))), dev(&rng.vec(h, -1.5, 1.5)), dev(&rng.vec(h, -1.0, 1.0)));
        let x = PreInputs { qkv: &qkv, a: &a, b: &b };
        let w = PreWeights { conv_w: &cw, a_log: &al, dt_bias: &dt };
        let mut s = DevBuf::zeroed(LAYERS * g.s_slot_elems() * 4).unwrap();
        let mut conv = DevBuf::zeroed(LAYERS * g.conv_slot_elems() * 2).unwrap();
        let mut o = DevBuf::zeroed(max * g.out_dim() * 2).unwrap();
        for rows in [1usize, 4, 8, 16] {
            let bs: Vec<BatchBuf> = (0..LAYERS).map(|l| BatchBuf::with_pool_slots(&[rows], &[l], LAYERS).unwrap()).collect();
            let mut recs: Vec<Record> = (0..LAYERS).map(|_| g.record(rows).unwrap()).collect();
            let keep = dev(&[1i32]);
            let us = med(&st, 25, || {
                for l in 0..LAYERS {
                    g.pre(&st, &x, &w, &conv, &bs[l].view(), &mut recs[l]).unwrap();
                }
            });
            println!("{h} {rows:>4} pre {:>9.2}", us / LAYERS as f64);
            for tile in [WindowTile::Auto, WindowTile::Rows2, WindowTile::Rows4, WindowTile::Rows8] {
                let us = med(&st, 25, || {
                    for l in 0..LAYERS {
                        g.window_tiled(&st, &recs[l], &s, &bs[l].view(), &mut o, tile).unwrap();
                    }
                });
                println!("{h} {rows:>4} window {tile:?} {:>9.2}", us / LAYERS as f64);
            }
            let us = med(&st, 25, || {
                for l in 0..LAYERS {
                    g.commit(&st, &recs[l], &qkv, &mut s, &mut conv, &bs[l].view(), &keep).unwrap();
                }
            });
            println!("{h} {rows:>4} commit {:>9.2}", us / LAYERS as f64);
        }
        for rows in [1024usize, 2048, 4096] {
            let bs: Vec<BatchBuf> = (0..LAYERS).map(|l| BatchBuf::with_pool_slots(&[rows], &[l], LAYERS).unwrap()).collect();
            let mut ws = DevBuf::zeroed(g.prefill_workspace_bytes(rows)).unwrap();
            for tile in [ChainTile::Auto].into_iter().chain(ChainTile::ALL) {
                let us = med(&st, 5, || {
                    for b in &bs {
                        g.prefill_tiled(&st, &x, &w, &mut s, &mut conv, &b.view(), &mut ws, &mut o, tile).unwrap();
                    }
                });
                println!(
                    "{h} {rows:>4} prefill {tile:?} {:>9.1} ({:.3} us a row)",
                    us / LAYERS as f64,
                    us / (LAYERS * rows) as f64
                );
            }
        }
    }
}

/// 512 experts (3-bit w1, 2-bit w2; 64 distinct matrices of each, 0.4 GB, far past the L2), all of them on one node and 256 on a
/// rank, uniform picks.
#[test]
#[ignore]
fn bench_experts() {
    need_gpu!();
    const G: Geom = Geom::FLASH;
    const K: usize = 10;
    let st = Stream::new().unwrap();
    let make = |k, n, b, s: u64| -> Vec<Exl3Weights> {
        (0..64).map(|x| Exl3Weights::from_loaded(&synth_group(k, n, b, Codebook::Mul1, s + x)).unwrap()).collect()
    };
    let (w1, w2) = (make(G.latent, G.expert_hidden, 3, 1000), make(G.expert_hidden, G.latent, 2, 2000));
    let (a, b): (Vec<_>, Vec<_>) = ((0..512).map(|e| &w1[e % 64]).collect(), (0..512).map(|e| &w2[e % 64]).collect());
    let whole = Experts::new(&a, &b, K, 16.0).unwrap();
    let rank = Experts::new_owned(&a[..256], &b[..256], K, 16.0, ExpertOwnership::range(512, 0, 2).unwrap()).unwrap();
    let mut rng = Rng(0x4642_0004);
    println!("experts: bank rows items  us  us_a_row  roof_us");
    for rows in [1usize, 4, 8, 16, 1024, 2048, 4096] {
        let z = dev(&bf(rng.vec(rows * G.latent, -1.0, 1.0)));
        let mut pick: Vec<i32> = Vec::new();
        for _ in 0..rows {
            let mut p: Vec<i32> = Vec::new();
            while p.len() < K {
                let e = (rng.next_u64() % 512) as i32;
                if !p.contains(&e) {
                    p.push(e);
                }
            }
            pick.extend(p);
        }
        let pick = dev(&pick);
        let mut y = DevBuf::zeroed(rows * K * G.latent * 4).unwrap();
        for (name, x) in [("whole", &whole), ("rank ", &rank)] {
            // the model's scratch: one for every call of up to 128 rows
            let mut s = Scratch::new(x, rows.max(128)).unwrap();
            let us = med(&st, 9, || x.run(&z, Dtype::BF16, &pick, rows, &mut y, &mut s, &st).unwrap());
            let items = s.items().unwrap();
            let bytes = items as f64 * (G.latent * G.expert_hidden) as f64 * 5.0 / 8.0;
            println!("{name} {rows:>4} {items:>5} {us:>10.1} {:>9.2} {:>8.1}", us / rows as f64, bytes / (bw() * 1e3));
        }
    }
}
