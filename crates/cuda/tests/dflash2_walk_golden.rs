//! A golden hash of the DFlash2 selector walk's existing launches (`gb_dflash_selector_walk_keyed`, `_ragged`): tokens, scores and
//! margins, bit for bit, greedy and keyed, f32 and bf16 gates, on fixed random data. It uses only the walk's original API, so the same
//! file runs on a tree before and after a change to the walk kernel and the two hashes must agree (the proof that an additive change to
//! `walk_kernel` leaves every existing draft's walk unchanged). `REXL3_WALK_GOLDEN=<hex>` asserts the hash; unset, it is printed.
//!
//!     cargo test --release -p gb-cuda --test dflash2_walk_golden -- --nocapture
#![cfg(not(gb_no_cuda))]

use gb_cuda::dflash2::{selector_walk_keyed, selector_walk_ragged, GateDtype, WalkSampling};
use gb_cuda::{device_available, DevBuf, Stream};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn unif(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() as f64 / (1u64 << 53) as f64) as f32
    }
}

fn f16_bits(x: f32) -> u16 {
    half_round(x, true)
}
fn bf16_bits(x: f32) -> u16 {
    half_round(x, false)
}
// round-to-nearest-even conversions (inputs are small finite values)
fn half_round(x: f32, f16: bool) -> u16 {
    if !f16 {
        let b = x.to_bits();
        return ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16;
    }
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e <= 0 {
        return sign; // tiny values flush (the data stays away from them)
    }
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h = (*h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
}

#[test]
fn walk_hashes_of_the_existing_launches() {
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let st = Stream::new().unwrap();
    let (v, rank, rows, k, n_seq) = (4000usize, 256usize, 7usize, 16usize, 6usize);
    let mut r = Lcg(0x5eed_1234);
    let pc: Vec<u16> = (0..v * rank).map(|_| f16_bits(r.unif(-1.0, 1.0))).collect();
    let sc: Vec<u16> = (0..v * rank).map(|_| f16_bits(r.unif(-1.0, 1.0))).collect();
    let (dp, ds) = (DevBuf::from_slice(&pc).unwrap(), DevBuf::from_slice(&sc).unwrap());
    let mut ids: Vec<i32> = Vec::new();
    let mut vals: Vec<f32> = Vec::new();
    for _ in 0..n_seq * rows {
        let mut row: Vec<i32> = Vec::new();
        while row.len() < k {
            let c = (r.next() % v as u64) as i32;
            if !row.contains(&c) {
                row.push(c);
            }
        }
        let mut u: Vec<f32> = (0..k).map(|_| (r.unif(0.0, 8.0) * 4.0).round() / 4.0).collect();
        u.sort_by(|a, b| b.partial_cmp(a).unwrap());
        ids.extend(row);
        vals.extend(u);
    }
    let gate_f: Vec<f32> = (0..n_seq * rows * rank).map(|_| r.unif(-1.5, 1.5)).collect();
    let gate_b: Vec<u16> = gate_f.iter().map(|&g| bf16_bits(g)).collect();
    let anchors: Vec<i32> = (0..n_seq).map(|s| (s * 131 + 7) as i32).collect();
    let rec: Vec<WalkSampling> = (0..n_seq)
        .map(|s| WalkSampling {
            seed: 1000 + s as u64 * 7919,
            first_position: 40 + 977 * s as u64,
            temperature: [0.0, 0.6, 1.0, 1.3, 1.0, 0.8][s],
            top_p: [1.0, 0.95, 1.0, 0.8, 0.5, 1.0][s],
            min_p: [0.0, 0.0, 0.05, 0.0, 0.0, 0.1][s],
            keyed: (s > 0) as u32,
            pad: 0,
        })
        .collect();
    let (da, di, dv) =
        (DevBuf::from_slice(&anchors).unwrap(), DevBuf::from_slice(&ids).unwrap(), DevBuf::from_slice(&vals).unwrap());
    let (dgf, dgb, dr) =
        (DevBuf::from_slice(&gate_f).unwrap(), DevBuf::from_slice(&gate_b).unwrap(), DevBuf::from_slice(&rec).unwrap());
    // ragged: sequence s walks 1 + (s * 3) % 7 rows (packed)
    let wants: Vec<usize> = (0..n_seq).map(|s| 1 + (s * 3) % rows).collect();
    let mut off = vec![0i32];
    for &w in &wants {
        off.push(off.last().unwrap() + w as i32);
    }
    let total = *off.last().unwrap() as usize;
    let pack =
        |src: &[i32]| -> Vec<i32> { (0..n_seq).flat_map(|s| src[s * rows * k..(s * rows + wants[s]) * k].to_vec()).collect() };
    let rids = pack(&ids);
    let rvals: Vec<f32> = (0..n_seq).flat_map(|s| vals[s * rows * k..(s * rows + wants[s]) * k].to_vec()).collect();
    let rgf: Vec<f32> = (0..n_seq).flat_map(|s| gate_f[s * rows * rank..(s * rows + wants[s]) * rank].to_vec()).collect();
    let rgb: Vec<u16> = rgf.iter().map(|&g| bf16_bits(g)).collect();
    let (dri, drv, drgf, drgb, doff) = (
        DevBuf::from_slice(&rids).unwrap(),
        DevBuf::from_slice(&rvals).unwrap(),
        DevBuf::from_slice(&rgf).unwrap(),
        DevBuf::from_slice(&rgb).unwrap(),
        DevBuf::from_slice(&off).unwrap(),
    );
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (gd, uni_gate, rag_gate) in [(GateDtype::F32, &dgf, &drgf), (GateDtype::Bf16, &dgb, &drgb)] {
        for sampling in [None, Some(&dr)] {
            let mut out = DevBuf::zeroed(n_seq * rows * 4).unwrap();
            let mut conf = DevBuf::zeroed(n_seq * rows * 4).unwrap();
            selector_walk_keyed(
                &da,
                &di,
                &dv,
                uni_gate,
                gd,
                &dp,
                &ds,
                n_seq,
                rows,
                k,
                rank,
                &mut out,
                sampling,
                Some(&mut conf),
                &st,
            )
            .unwrap();
            let mut rout = DevBuf::zeroed(total * 4).unwrap();
            let mut rconf = DevBuf::zeroed(total * 4).unwrap();
            let mut rmar = DevBuf::zeroed(total * 4).unwrap();
            selector_walk_ragged(
                &da,
                &dri,
                &drv,
                rag_gate,
                gd,
                &dp,
                &ds,
                n_seq,
                total,
                k,
                rank,
                &mut rout,
                sampling,
                &doff,
                Some(&mut rconf),
                Some(&mut rmar),
                &st,
            )
            .unwrap();
            st.sync().unwrap();
            for b in [&out, &conf, &rout, &rconf, &rmar] {
                let x: Vec<u32> = b.to_vec().unwrap();
                fnv(&mut h, &x.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
            }
        }
    }
    let got = format!("{h:016x}");
    eprintln!("dflash2 walk golden hash = {got}");
    if let Ok(want) = std::env::var("REXL3_WALK_GOLDEN") {
        assert_eq!(got, want.trim(), "the walk's existing launches changed bits");
    }
}
