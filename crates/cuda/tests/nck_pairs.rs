//! The expert products two NemoChonk ranks exchange (`gb_cuda::nck_pairs`): the golden of the packed products and of the combined rows,
//! with each rank's rows equal. Bit equality with the single-node combine: `nck_pairs`'s own tests.
#![cfg(not(gb_no_cuda))]

mod common;

use common::Rng;
use gb_cuda::nck_geom::Geom;
use gb_cuda::nck_pairs::{combine_norm, pack, places, Pairs};
use gb_cuda::nmc_ffn::TOP_K;
use gb_cuda::{device_available, DevBuf, Stream};

fn fnv(v: &[u16]) -> u64 {
    v.iter().flat_map(|x| x.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// Regenerate: REXL3_GOLDEN_WRITE=1 cargo test --release -p gb-cuda --test nck_pairs golden_nck_pairs_hashes -- --ignored
#[test]
#[ignore]
fn golden_nck_pairs_hashes() {
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4657_7a10);
    let mut text = String::new();
    for g in [Geom::NANO, Geom::FLASH] {
        for rows in [1usize, 4, 128, 129] {
            let n = rows * TOP_K;
            let pick: Vec<i32> = (0..n).map(|_| (rng.uniform(0.0, 512.0) as i32).min(511)).collect();
            let y = DevBuf::from_slice(&rng.vec(n * g.latent, -2.0, 2.0)).unwrap();
            let w = DevBuf::from_slice(&rng.vec(n, 0.0, 1.0)).unwrap();
            let norm = DevBuf::from_slice(&rng.vec(g.latent, 0.2, 2.0)).unwrap();
            let own = [0..256usize, 256..512];
            let mut at = vec![0u32; n];
            let (low, high) = places(&pick, &own[0], &mut at);
            let (dpick, at) = (DevBuf::from_slice(&pick).unwrap(), DevBuf::from_slice(&at).unwrap());
            // as the ranks call it: every pair in its own place to 128 rows, the owned pairs packed above
            let place = (rows > 128).then_some(&at);
            let mut sent =
                [low, high].map(|c| DevBuf::zeroed(if place.is_some() { c.max(1) } else { n } * g.latent * 2).unwrap());
            for (own, out) in own.iter().zip(sent.iter_mut()) {
                pack(&st, Pairs { latent: g.latent, pick: &dpick, own, place, rows }, &y, &w, out).unwrap();
            }
            let combined = [0usize, 1].map(|r| {
                let mut out = DevBuf::zeroed(rows * g.latent * 2).unwrap();
                let p = Pairs { latent: g.latent, pick: &dpick, own: &own[r], place, rows };
                combine_norm(&st, p, &sent[r], &sent[1 - r], &norm, 1e-5, &mut out).unwrap();
                st.sync().unwrap();
                out.to_vec::<u16>().unwrap()
            });
            assert!(combined[0] == combined[1], "latent {}, {rows} rows: the ranks differ", g.latent);
            let sent = sent.map(|b| fnv(&b.to_vec::<u16>().unwrap()));
            text += &format!(
                "latent {} rows {rows} products {:016x} {:016x} combined {:016x}\n",
                g.latent,
                sent[0],
                sent[1],
                fnv(&combined[0])
            );
        }
    }
    if let Ok(out) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&out, text).unwrap_or_else(|e| panic!("{out}: {e}"));
        return;
    }
    let (path, want) = common::golden::check_file("golden_nck_pairs.txt", &text);
    assert_eq!(text, want, "golden {}", path.display());
}
