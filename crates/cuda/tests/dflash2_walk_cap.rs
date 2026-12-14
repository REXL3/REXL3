//! The selector walk with its score softcapped after the correction (`selector_walk_ragged_cap`, Inkling-2-Mini's DFlash2 selector:
//! `selector_softcap_mode: after_correction`): `cap == 0` is the existing launch bit for bit; with a cap the greedy walk picks what the
//! uncapped walk picks (the cap is monotone) and reports `cap * tanh(score / cap)`; a keyed walk draws as the target's sampler does over the
//! capped scores.
#![cfg(not(gb_no_cuda))]

use gb_cuda::dflash2::{selector_walk_ragged, selector_walk_ragged_cap, GateDtype, WalkSampling};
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
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e <= 0 {
        return sign;
    }
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

struct Case {
    da: DevBuf,
    di: DevBuf,
    dv: DevBuf,
    dg: DevBuf,
    dp: DevBuf,
    ds: DevBuf,
    doff: DevBuf,
    ids: Vec<i32>,
    vals: Vec<f32>,
    n_seq: usize,
    total: usize,
}

const K: usize = 16;
const RANK: usize = 256;

fn case(zero_gate: bool, unary_hi: f32) -> Case {
    let (v, rows, n_seq) = (3000usize, 7usize, 6usize);
    let mut r = Lcg(0xcafe_f00d);
    let pc: Vec<u16> = (0..v * RANK).map(|_| f16_bits(r.unif(-1.0, 1.0))).collect();
    let sc: Vec<u16> = (0..v * RANK).map(|_| f16_bits(r.unif(-1.0, 1.0))).collect();
    let total = n_seq * rows;
    let mut ids = Vec::new();
    let mut vals = Vec::new();
    for _ in 0..total {
        let mut row: Vec<i32> = Vec::new();
        while row.len() < K {
            let c = (r.next() % v as u64) as i32;
            if !row.contains(&c) {
                row.push(c);
            }
        }
        let mut u: Vec<f32> = (0..K).map(|_| r.unif(0.0, unary_hi)).collect();
        u.sort_by(|a, b| b.partial_cmp(a).unwrap());
        ids.extend(row);
        vals.extend(u);
    }
    let gate: Vec<f32> = (0..total * RANK).map(|_| if zero_gate { 0.0 } else { r.unif(-1.0, 1.0) }).collect();
    let off: Vec<i32> = (0..=n_seq).map(|s| (s * rows) as i32).collect();
    let anchors: Vec<i32> = (0..n_seq).map(|s| (s * 17 + 3) as i32).collect();
    Case {
        da: DevBuf::from_slice(&anchors).unwrap(),
        di: DevBuf::from_slice(&ids).unwrap(),
        dv: DevBuf::from_slice(&vals).unwrap(),
        dg: DevBuf::from_slice(&gate).unwrap(),
        dp: DevBuf::from_slice(&pc).unwrap(),
        ds: DevBuf::from_slice(&sc).unwrap(),
        doff: DevBuf::from_slice(&off).unwrap(),
        ids,
        vals,
        n_seq,
        total,
    }
}

fn walk(c: &Case, cap: Option<f32>, sampling: Option<&DevBuf>, st: &Stream) -> (Vec<i32>, Vec<f32>, Vec<f32>) {
    let mut out = DevBuf::zeroed(c.total * 4).unwrap();
    let mut conf = DevBuf::zeroed(c.total * 4).unwrap();
    let mut mar = DevBuf::zeroed(c.total * 4).unwrap();
    match cap {
        None => selector_walk_ragged(
            &c.da,
            &c.di,
            &c.dv,
            &c.dg,
            GateDtype::F32,
            &c.dp,
            &c.ds,
            c.n_seq,
            c.total,
            K,
            RANK,
            &mut out,
            sampling,
            &c.doff,
            Some(&mut conf),
            Some(&mut mar),
            st,
        ),
        Some(cap) => selector_walk_ragged_cap(
            &c.da,
            &c.di,
            &c.dv,
            &c.dg,
            GateDtype::F32,
            &c.dp,
            &c.ds,
            c.n_seq,
            c.total,
            K,
            RANK,
            &mut out,
            sampling,
            &c.doff,
            cap,
            Some(&mut conf),
            Some(&mut mar),
            st,
        ),
    }
    .unwrap();
    st.sync().unwrap();
    (out.to_vec().unwrap(), conf.to_vec().unwrap(), mar.to_vec().unwrap())
}

#[test]
fn cap_zero_is_the_existing_walk_bit_for_bit_and_a_cap_keeps_the_greedy_picks() {
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let st = Stream::new().unwrap();
    let c = case(false, 12.0);
    let plain = walk(&c, None, None, &st);
    let zero = walk(&c, Some(0.0), None, &st);
    assert_eq!(plain.0, zero.0);
    assert_eq!(plain.1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), zero.1.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    assert_eq!(plain.2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), zero.2.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    let capped = walk(&c, Some(30.0), None, &st);
    assert_eq!(plain.0, capped.0, "the cap is monotone: the same greedy picks");
    for (p, q) in plain.1.iter().zip(&capped.1) {
        let want = 30.0 * (*p as f64 / 30.0).tanh();
        assert!((want - *q as f64).abs() < 1e-4, "score {p}: capped {q}, want {want}");
    }
}

#[test]
fn a_keyed_capped_walk_draws_over_the_capped_scores() {
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let st = Stream::new().unwrap();
    // a zero gate: the score is the unary logit, so the capped score is cap * tanh(unary / cap), wide enough that the cap matters
    let c = case(true, 60.0);
    let settings: Vec<gb_sampling::Sampling> = (0..c.n_seq)
        .map(|s| gb_sampling::Sampling {
            seed: 77 + s as u64 * 1009,
            temperature: [1.0, 0.7, 1.3, 1.0, 2.0, 1.0][s],
            top_k: K,
            top_p: [1.0, 0.95, 0.9, 0.5, 1.0, 1.0][s],
            min_p: [0.0, 0.0, 0.0, 0.0, 0.0, 0.05][s],
        })
        .collect();
    let first: Vec<u64> = (0..c.n_seq).map(|s| 100 + 500 * s as u64).collect();
    let rec: Vec<WalkSampling> = settings
        .iter()
        .zip(&first)
        .map(|(s, &f)| WalkSampling {
            seed: s.seed,
            first_position: f,
            temperature: s.temperature,
            top_p: s.top_p,
            min_p: s.min_p,
            keyed: 1,
            pad: 0,
        })
        .collect();
    let dr = DevBuf::from_slice(&rec).unwrap();
    let (got, _, _) = walk(&c, Some(30.0), Some(&dr), &st);
    let rows = c.total / c.n_seq;
    let (mut same, mut n) = (0usize, 0usize);
    let ids_u: Vec<u32> = c.ids.iter().map(|&i| i as u32).collect();
    for s in 0..c.n_seq {
        for t in 0..rows {
            let at = (s * rows + t) * K;
            let capped: Vec<f32> = c.vals[at..at + K].iter().map(|&u| 30.0 * (u / 30.0).tanh()).collect();
            let want = gb_sampling::choose(&capped, &ids_u[at..at + K], first[s] + t as u64, &settings[s]);
            same += (got[s * rows + t] as u32 == want) as usize;
            n += 1;
        }
    }
    // the device's tanhf and the host's tanh may differ in the last place, which can move a draw that sits on a boundary
    assert!(same * 100 >= n * 97, "{same}/{n} keyed draws agree with the sampler over the capped scores");
    eprintln!("keyed capped walk: {same}/{n} draws equal the sampler's");
}
