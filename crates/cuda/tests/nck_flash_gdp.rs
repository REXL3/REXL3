//! The Gated DeltaProduct kernels at the other head counts they are built for: 40 heads with a bounded log decay (NemoChonk
//! Flash) and 20 of those heads (one of two ranks). The host reference, prefill == window + commit == serial decode at any
//! chunking, batch and tile invariance, the decay bound on both sides of it, and slice == whole for every output and state.
//! Synthetic seeded inputs; no pack needed. (24 heads: tests/gdp.rs.)
#![cfg(not(gb_no_cuda))]

mod common;

use common::{cos_rel_rms, Rng};
use gb_cuda::gdp::reference::{self, HostRecord};
use gb_cuda::gdp::*;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};

const EPS: f32 = 1e-5;
const HALF: Gdp = Gdp::FLASH.slice(20);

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

/// Heads `h0..h0 + g.heads` of rows laid out `[q | k | v]` over `all` heads, `per` values a channel.
fn cut_channels<T: Copy>(v: &[T], all: Gdp, g: Gdp, h0: usize, per: usize) -> Vec<T> {
    let mut out = Vec::new();
    for row in v.chunks(all.conv_dim() * per) {
        for (base, width) in [(0, KEY_DIM), (all.q_dim(), UPDATES * KEY_DIM), (all.q_dim() + all.k_dim(), UPDATES * VALUE_DIM)] {
            out.extend_from_slice(&row[(base + h0 * width) * per..(base + (h0 + g.heads) * width) * per]);
        }
    }
    out
}

/// Heads `h0..h0 + heads` of rows of `all` heads, `width` values a head.
fn cut<T: Copy>(v: &[T], all: usize, heads: usize, h0: usize, width: usize) -> Vec<T> {
    v.chunks(all * width).flat_map(|r| r[h0 * width..(h0 + heads) * width].iter().copied()).collect()
}

#[derive(Clone)]
struct Weights {
    conv_w: Vec<u16>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
}

impl Weights {
    /// `a_log` up to 4 puts log decays on both sides of -20.
    fn random(rng: &mut Rng, g: Gdp) -> Self {
        Self {
            conv_w: bf(rng.vec(g.conv_dim() * 4, -0.6, 0.6)),
            a_log: rng.vec(g.heads, -1.5, 4.0),
            dt_bias: rng.vec(g.heads, -1.0, 1.0),
        }
    }
    fn cut(&self, all: Gdp, g: Gdp, h0: usize) -> Self {
        // the taps of a channel are consecutive: one row of channels, 4 values each
        Self {
            conv_w: cut_channels(&self.conv_w, all, g, h0, 4),
            a_log: self.a_log[h0..h0 + g.heads].to_vec(),
            dt_bias: self.dt_bias[h0..h0 + g.heads].to_vec(),
        }
    }
}

#[derive(Clone)]
struct Inp {
    g: Gdp,
    qkv: Vec<u16>,
    a: Vec<u16>,
    b: Vec<u16>,
}

impl Inp {
    fn random(rng: &mut Rng, g: Gdp, rows: usize) -> Self {
        Self {
            g,
            qkv: bf(rng.vec(rows * g.conv_dim(), -3.0, 3.0)),
            a: bf(rng.vec(rows * g.heads, -3.0, 3.0)),
            b: bf(rng.vec(rows * g.heads * UPDATES, -3.0, 3.0)),
        }
    }
    fn rows(&self) -> usize {
        self.a.len() / self.g.heads
    }
    fn slice(&self, r0: usize, r1: usize) -> Inp {
        let (c, h) = (self.g.conv_dim(), self.g.heads);
        Inp {
            g: self.g,
            qkv: self.qkv[r0 * c..r1 * c].to_vec(),
            a: self.a[r0 * h..r1 * h].to_vec(),
            b: self.b[r0 * h * UPDATES..r1 * h * UPDATES].to_vec(),
        }
    }
    fn cut(&self, g: Gdp, h0: usize) -> Inp {
        Inp {
            g,
            qkv: cut_channels(&self.qkv, self.g, g, h0, 1),
            a: cut(&self.a, self.g.heads, g.heads, h0, 1),
            b: cut(&self.b, self.g.heads, g.heads, h0, UPDATES),
        }
    }
}

#[derive(Clone)]
struct Pools {
    s: Vec<f32>,
    conv: Vec<u16>,
}

impl Pools {
    fn random(rng: &mut Rng, g: Gdp, slots: usize) -> Self {
        Self { s: rng.vec(slots * g.s_slot_elems(), -0.4, 0.4), conv: bf(rng.vec(slots * g.conv_slot_elems(), -3.0, 3.0)) }
    }
    fn cut(&self, all: Gdp, g: Gdp, h0: usize) -> Self {
        Self { s: cut(&self.s, all.heads, g.heads, h0, VALUE_DIM * KEY_DIM), conv: cut_channels(&self.conv, all, g, h0, 1) }
    }
}

struct Ctx {
    st: Stream,
    g: Gdp,
    w: Weights,
    conv_w: DevBuf,
    a_log: DevBuf,
    dt_bias: DevBuf,
    s: DevBuf,
    conv: DevBuf,
    slots: usize,
}

/// What a window leaves: its record and outputs.
struct Win {
    rec: Record,
    qkv: DevBuf,
    o: Vec<u16>,
}

impl Ctx {
    fn new(g: Gdp, w: &Weights, p: &Pools) -> Self {
        Self {
            st: Stream::new().unwrap(),
            g,
            conv_w: dev(&w.conv_w),
            a_log: dev(&w.a_log),
            dt_bias: dev(&w.dt_bias),
            w: w.clone(),
            s: dev(&p.s),
            conv: dev(&p.conv),
            slots: p.s.len() / g.s_slot_elems(),
        }
    }
    fn pools(&self) -> Pools {
        Pools { s: self.s.to_vec().unwrap(), conv: self.conv.to_vec().unwrap() }
    }
    fn batch(&self, lens: &[usize], slots: &[usize]) -> BatchBuf {
        BatchBuf::with_pool_slots(lens, slots, self.slots).unwrap()
    }
    fn pre(&self, x: &Inp, batch: &BatchBuf) -> (Record, DevBuf) {
        let mut rec = self.g.record(x.rows()).unwrap();
        let (qkv, a, b) = (dev(&x.qkv), dev(&x.a), dev(&x.b));
        let w = PreWeights { conv_w: &self.conv_w, a_log: &self.a_log, dt_bias: &self.dt_bias };
        self.g.pre(&self.st, &PreInputs { qkv: &qkv, a: &a, b: &b }, &w, &self.conv, &batch.view(), &mut rec).unwrap();
        self.st.sync().unwrap();
        (rec, qkv)
    }
    fn window(&self, x: &Inp, lens: &[usize], slots: &[usize], tile: WindowTile) -> Win {
        let batch = self.batch(lens, slots);
        let (rec, qkv) = self.pre(x, &batch);
        let mut o = DevBuf::zeroed(x.rows() * self.g.out_dim() * 2).unwrap();
        self.g.window_tiled(&self.st, &rec, &self.s, &batch.view(), &mut o, tile).unwrap();
        self.st.sync().unwrap();
        Win { rec, qkv, o: o.to_vec().unwrap() }
    }
    fn commit(&mut self, w: &Win, lens: &[usize], slots: &[usize], keep: &[i32]) {
        let batch = self.batch(lens, slots);
        self.g.commit(&self.st, &w.rec, &w.qkv, &mut self.s, &mut self.conv, &batch.view(), &dev(keep)).unwrap();
        self.st.sync().unwrap();
    }
    fn prefill(&mut self, x: &Inp, lens: &[usize], slots: &[usize], tile: ChainTile) -> Vec<u16> {
        let batch = self.batch(lens, slots);
        let (qkv, a, b) = (dev(&x.qkv), dev(&x.a), dev(&x.b));
        let w = PreWeights { conv_w: &self.conv_w, a_log: &self.a_log, dt_bias: &self.dt_bias };
        let mut ws = DevBuf::zeroed(self.g.prefill_workspace_bytes(x.rows())).unwrap();
        let mut o = DevBuf::zeroed(x.rows() * self.g.out_dim() * 2).unwrap();
        let inp = PreInputs { qkv: &qkv, a: &a, b: &b };
        self.g.prefill_tiled(&self.st, &inp, &w, &mut self.s, &mut self.conv, &batch.view(), &mut ws, &mut o, tile).unwrap();
        self.st.sync().unwrap();
        o.to_vec().unwrap()
    }
    /// One row at a time: pre, window, commit(1).
    fn serial(&mut self, x: &Inp, slot: usize) -> Vec<u16> {
        let mut o = Vec::new();
        for t in 0..x.rows() {
            let w = self.window(&x.slice(t, t + 1), &[1], &[slot], WindowTile::Auto);
            o.extend(&w.o);
            self.commit(&w, &[1], &[slot], &[1]);
        }
        o
    }
}

fn out_norm_of(g: Gdp, o: &[u16], gate: &[u16], nw: &[f32]) -> Vec<u16> {
    let st = Stream::new().unwrap();
    let mut y = DevBuf::zeroed(o.len() * 2).unwrap();
    g.out_norm(&st, &dev(o), &dev(gate), &dev(nw), EPS, &mut y, o.len() / g.out_dim()).unwrap();
    st.sync().unwrap();
    y.to_vec().unwrap()
}

fn host_rec(r: &Record) -> HostRecord {
    HostRecord {
        q: r.q.to_vec().unwrap(),
        k: r.k.to_vec().unwrap(),
        v: r.v.to_vec().unwrap(),
        g: r.g_decay.to_vec().unwrap(),
        beta: r.beta.to_vec().unwrap(),
    }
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
fn same_pools(what: &str, a: &Pools, b: &Pools) {
    same32(&format!("{what}: S"), &a.s, &b.s);
    same16(&format!("{what}: conv"), &a.conv, &b.conv);
}
fn same_rec(what: &str, a: &HostRecord, b: &HostRecord) {
    same32(&format!("{what}: q"), &a.q, &b.q);
    same32(&format!("{what}: k"), &a.k, &b.k);
    same16(&format!("{what}: v"), &a.v, &b.v);
    same32(&format!("{what}: g"), &a.g, &b.g);
    same32(&format!("{what}: beta"), &a.beta, &b.beta);
}

/// The prep numerically (the host's exp may differ in the last place), then window and commit from the device's own record
/// bit for bit, and the conv history.
#[test]
fn prep_window_and_commit_match_the_host_reference() {
    need_gpu!();
    for (g, seed) in [(Gdp::FLASH, 0x4644_7001u64), (HALF, 0x4644_7002)] {
        let mut rng = Rng(seed);
        let (w, start) = (Weights::random(&mut rng, g), Pools::random(&mut rng, g, 2));
        let mut c = Ctx::new(g, &w, &start);
        let (n, keep) = (5usize, 3usize);
        let x = Inp::random(&mut rng, g, n);
        let win = c.window(&x, &[n], &[1], WindowTile::Auto);
        let rec = host_rec(&win.rec);
        let slot_conv = &start.conv[g.conv_slot_elems()..];
        let want = reference::pre_for(g, &x.qkv, &x.a, &x.b, &c.w.conv_w, &c.w.a_log, &c.w.dt_bias, slot_conv);
        for (name, a, b) in [("q", &rec.q, &want.q), ("k", &rec.k, &want.k), ("beta", &rec.beta, &want.beta)] {
            let (cos, rel) = cos_rel_rms(a, b);
            assert!(cos > 0.999_999 && rel < 1e-6, "{} heads {name}: cos {cos} rel {rel}", g.heads);
        }
        // a decay's relative error is the absolute error of its exponent, at most 20 here: 20 * a few 2^-24
        for (i, (a, b)) in rec.g.iter().zip(&want.g).enumerate() {
            assert!((a - b).abs() <= 1e-5 * b, "{} heads: decay {i}: {a} vs {b}", g.heads);
        }
        let far = rec.v.iter().zip(&want.v).filter(|(&a, &b)| (a as i32 - b as i32).abs() > 1).count();
        let off = rec.v.iter().zip(&want.v).filter(|(a, b)| a != b).count();
        assert!(far == 0 && off * 1000 < rec.v.len(), "{} heads: v {off} differ, {far} far", g.heads);
        same_pools("the window leaves the pools alone", &c.pools(), &start);

        c.commit(&win, &[n], &[1], &[keep as i32]);
        let after = c.pools();
        let mut s = start.s[g.s_slot_elems()..].to_vec();
        for t in 0..n {
            let o = reference::token_for(g, &mut s, &rec, t);
            same16(&format!("{} heads row {t}: o", g.heads), &win.o[t * g.out_dim()..(t + 1) * g.out_dim()], &o);
            if t + 1 == keep {
                same32("committed S", &after.s[g.s_slot_elems()..], &s);
            }
        }
        same32("the other slot's S", &after.s[..g.s_slot_elems()], &start.s[..g.s_slot_elems()]);
        same16("conv", &after.conv[g.conv_slot_elems()..], &reference::conv_commit(slot_conv, &x.qkv, keep));
    }
}

/// The decay bound, in the prep and through the prefill: heads whose log decay is under -20 take exp(-20), the others the
/// bits they have without a bound. Both kinds must occur.
#[test]
fn the_decay_bound_holds_in_prep_and_prefill() {
    need_gpu!();
    let g = Gdp::FLASH;
    let free = Gdp { decay_floor: None, ..g };
    let mut rng = Rng(0x4644_7003);
    let (w, start) = (Weights::random(&mut rng, g), Pools::random(&mut rng, g, 1));
    let n = 6;
    let x = Inp::random(&mut rng, g, n);
    let run = |g: Gdp| host_rec(&Ctx::new(g, &w, &start).window(&x, &[n], &[0], WindowTile::Auto).rec);
    let (bounded, unbounded) = (run(g), run(free));
    let floor = (-20f32).exp();
    let (mut at, mut above) = (0, 0);
    for (i, (b, u)) in bounded.g.iter().zip(&unbounded.g).enumerate() {
        let h = i % g.heads;
        let ld = -(w.a_log[h].exp()) * (bf16_to_f32(x.a[i]) + w.dt_bias[h]).exp().ln_1p();
        if ld < -20.01 {
            at += 1;
            assert!((b / floor - 1.0).abs() < 1e-6 && *u < *b, "row head {i}: log decay {ld}: {b} (unbounded {u})");
        } else if ld > -19.99 {
            above += 1;
            assert_eq!(b.to_bits(), u.to_bits(), "row head {i}: log decay {ld}");
        }
    }
    eprintln!("log decays under the bound: {at}, over it: {above}");
    assert!(at >= 10 && above >= 10, "both sides of the bound must occur: {at} under, {above} over");
    // the prefill runs the same bounded prep: equal to the bounded serial run, not to the unbounded one where a state
    // outlives exp(-20) (S * 2e-9 is lost under the updates, so compare with v = 0 rows: zero inputs keep S * g alone)
    let mut quiet = x.clone();
    quiet.qkv.iter_mut().for_each(|v| *v = 0);
    let zero_conv = Pools { s: start.s.clone(), conv: vec![0; start.conv.len()] };
    let one = quiet.slice(0, 1);
    let pf = |g: Gdp| {
        let mut c = Ctx::new(g, &w, &zero_conv);
        c.prefill(&one, &[1], &[0], ChainTile::Auto);
        c.pools()
    };
    let (sb, su) = (pf(g), pf(free));
    let mut c = Ctx::new(g, &w, &zero_conv);
    c.serial(&one, 0);
    same_pools("bounded prefill vs bounded serial", &sb, &c.pools());
    assert!(sb.s.iter().zip(&su.s).any(|(a, b)| a.to_bits() != b.to_bits()), "the bound does not reach the prefill's state");
}

/// Prefill at any chunking and tile, and a window with a commit, equal serial decode bit for bit.
#[test]
fn prefill_and_windows_equal_serial_decode_bit_for_bit() {
    need_gpu!();
    for (g, seed) in [(Gdp::FLASH, 0x4644_7004u64), (HALF, 0x4644_7005)] {
        let mut rng = Rng(seed);
        let (w, start) = (Weights::random(&mut rng, g), Pools::random(&mut rng, g, 2));
        let rows = 37;
        let x = Inp::random(&mut rng, g, rows);
        let mut c = Ctx::new(g, &w, &start);
        let o = c.serial(&x, 1);
        let end = c.pools();
        let cuts: [&[usize]; 4] = [&[37], &[2, 1, 16, 17, 1], &[16, 16, 5], &[1, 36]];
        for (i, chunks) in cuts.iter().enumerate() {
            for tile in ChainTile::ALL.into_iter().chain([ChainTile::Auto]) {
                let mut c = Ctx::new(g, &w, &start);
                let (mut got, mut r0) = (Vec::new(), 0);
                for &n in *chunks {
                    got.extend(c.prefill(&x.slice(r0, r0 + n), &[n], &[1], tile));
                    r0 += n;
                }
                let what = format!("{} heads, cut {i}, {tile:?}", g.heads);
                same16(&format!("{what}: o"), &got, &o);
                same_pools(&what, &c.pools(), &end);
            }
        }
        // windows of 4 rows, every tile, all rows kept
        for tile in [WindowTile::Auto, WindowTile::Rows2, WindowTile::Rows4, WindowTile::Rows8] {
            let mut c = Ctx::new(g, &w, &start);
            let mut got = Vec::new();
            for r0 in (0..rows).step_by(4) {
                let n = 4.min(rows - r0);
                let win = c.window(&x.slice(r0, r0 + n), &[n], &[1], tile);
                got.extend(&win.o);
                c.commit(&win, &[n], &[1], &[n as i32]);
            }
            same16(&format!("{} heads windows {tile:?}: o", g.heads), &got, &o);
            same_pools(&format!("{} heads windows {tile:?}", g.heads), &c.pools(), &end);
        }
    }
}

/// Five sequences in one launch (the prefill's other tile) and one alone: the same bits. The owed commit folded into the
/// next window equals commit, then window.
#[test]
fn batches_and_the_owed_fold_do_not_change_bits() {
    need_gpu!();
    for (g, seed) in [(Gdp::FLASH, 0x4644_7006u64), (HALF, 0x4644_7007)] {
        let mut rng = Rng(seed);
        let (w, start) = (Weights::random(&mut rng, g), Pools::random(&mut rng, g, 5));
        let (lens, slots) = ([3usize, 7, 1, 18, 2], [4usize, 2, 0, 1, 3]);
        let x = Inp::random(&mut rng, g, lens.iter().sum());
        let mut all = Ctx::new(g, &w, &start);
        let o = all.prefill(&x, &lens, &slots, ChainTile::Auto);
        let win = Ctx::new(g, &w, &start).window(&x, &lens, &slots, WindowTile::Auto);
        same16("window == prefill over a batch", &win.o, &o);
        let (after, sl, cl) = (all.pools(), g.s_slot_elems(), g.conv_slot_elems());
        let mut r0 = 0;
        for i in 0..lens.len() {
            let (r1, s) = (r0 + lens[i], slots[i]);
            let one = Pools { s: start.s[s * sl..(s + 1) * sl].to_vec(), conv: start.conv[s * cl..(s + 1) * cl].to_vec() };
            let mut c = Ctx::new(g, &w, &one);
            let alone = c.prefill(&x.slice(r0, r1), &[lens[i]], &[0], ChainTile::Auto);
            same16(&format!("seq {i}: o"), &o[r0 * g.out_dim()..r1 * g.out_dim()], &alone);
            let got = Pools { s: after.s[s * sl..(s + 1) * sl].to_vec(), conv: after.conv[s * cl..(s + 1) * cl].to_vec() };
            same_pools(&format!("seq {i}"), &got, &c.pools());
            r0 = r1;
        }
        // owed fold: round one keeps [2, 5, 0], round two runs the same three sequences
        let (l1, l2, sl3, keep) = ([3usize, 5, 2], [2usize, 0, 4], [1usize, 0, 2], [2i32, 5, 0]);
        let (x1, x2) = (Inp::random(&mut rng, g, 10), Inp::random(&mut rng, g, 6));
        let mut a = Ctx::new(g, &w, &start);
        let w1 = a.window(&x1, &l1, &sl3, WindowTile::Auto);
        a.commit(&w1, &l1, &sl3, &keep);
        let w2 = a.window(&x2, &l2, &sl3, WindowTile::Auto);
        let mut b = Ctx::new(g, &w, &start);
        let v1 = b.window(&x1, &l1, &sl3, WindowTile::Auto);
        let (b1, b2) = (b.batch(&l1, &sl3), b.batch(&l2, &sl3));
        g.commit_conv(&b.st, &v1.qkv, &mut b.conv, &b1.view(), &dev(&keep)).unwrap();
        let (rec2, _q) = b.pre(&x2, &b2);
        let (row0, len, kd) = (dev(&[0i32, 3, 8]), dev(&[3i32, 5, 2]), dev(&keep));
        let owed = Owed { rec: &v1.rec, row0: &row0, len: &len, keep: &kd };
        let mut o2 = DevBuf::zeroed(6 * g.out_dim() * 2).unwrap();
        g.window_owed(&b.st, &rec2, &owed, &mut b.s, &b2.view(), &mut o2).unwrap();
        b.st.sync().unwrap();
        same16("owed fold: o", &o2.to_vec::<u16>().unwrap(), &w2.o);
        same_pools("owed fold", &b.pools(), &a.pools());
    }
}

/// Heads 0..20 and 20..40 run as calls of 20 heads: record, window outputs, committed state and history, prefill outputs and
/// state, and the output norm are the 40-head call's, bit for bit.
#[test]
fn twenty_heads_have_the_bits_of_the_forty_head_call() {
    need_gpu!();
    let all = Gdp::FLASH;
    let mut rng = Rng(0x4644_7008);
    let (w, start) = (Weights::random(&mut rng, all), Pools::random(&mut rng, all, 2));
    let (lens, slots, keep) = ([19usize, 4], [1usize, 0], [18i32, 1]);
    let x = Inp::random(&mut rng, all, 23);
    let mut whole = Ctx::new(all, &w, &start);
    let win = whole.window(&x, &lens, &slots, WindowTile::Auto);
    let rec = host_rec(&win.rec);
    whole.commit(&win, &lens, &slots, &keep);
    let committed = whole.pools();
    let mut wp = Ctx::new(all, &w, &start);
    let pf_o = wp.prefill(&x, &lens, &slots, ChainTile::Auto);
    let pf = wp.pools();
    let gate = bf(rng.vec(23 * all.out_dim(), -3.0, 3.0));
    let nw = rng.vec(all.out_dim(), 0.2, 2.0);
    let y = out_norm_of(all, &win.o, &gate, &nw);
    for h0 in [0usize, 20] {
        let half = |v: &[u16]| cut(v, all.heads, HALF.heads, h0, VALUE_DIM);
        let mut c = Ctx::new(HALF, &w.cut(all, HALF, h0), &start.cut(all, HALF, h0));
        let hx = x.cut(HALF, h0);
        let hw = c.window(&hx, &lens, &slots, WindowTile::Auto);
        same_rec(&format!("heads {h0}.."), &host_rec(&hw.rec), &rec.heads_of(all.heads, h0, HALF.heads));
        same16(&format!("heads {h0}..: window o"), &hw.o, &half(&win.o));
        c.commit(&hw, &lens, &slots, &keep);
        same_pools(&format!("heads {h0}..: committed"), &c.pools(), &committed.cut(all, HALF, h0));
        let mut p = Ctx::new(HALF, &w.cut(all, HALF, h0), &start.cut(all, HALF, h0));
        let o = p.prefill(&hx, &lens, &slots, ChainTile::Auto);
        same16(&format!("heads {h0}..: prefill o"), &o, &half(&pf_o));
        same_pools(&format!("heads {h0}..: prefill"), &p.pools(), &pf.cut(all, HALF, h0));
        let hy = out_norm_of(HALF, &hw.o, &half(&gate), &nw[h0 * VALUE_DIM..(h0 + HALF.heads) * VALUE_DIM]);
        same16(&format!("heads {h0}..: out_norm"), &hy, &half(&y));
    }
    // the output norm against the host (its exp may differ in the last place: at most one bf16 step, rarely), rows alone
    let want = reference::out_norm(&win.o, &gate, &nw, EPS);
    let off = y.iter().zip(&want).filter(|(a, b)| a != b).count();
    let far = y.iter().zip(&want).filter(|(&a, &b)| (a as i32 - b as i32).abs() > 1).count();
    assert!(far == 0 && off * 200 < y.len(), "out_norm: {off} of {} differ, {far} by more than a step", y.len());
    let od = all.out_dim();
    same16("out_norm row 22 alone", &out_norm_of(all, &win.o[22 * od..], &gate[22 * od..], &nw), &y[22 * od..]);
}

/// A head count no kernel is built for is an error, not another shape's launch.
#[test]
fn an_unbuilt_head_count_is_refused() {
    need_gpu!();
    let g = Gdp::FLASH.slice(32);
    let mut rng = Rng(1);
    let (w, start) = (Weights::random(&mut rng, g), Pools::random(&mut rng, g, 1));
    let c = Ctx::new(g, &w, &start);
    let batch = c.batch(&[1], &[0]);
    let rec = g.record(1).unwrap();
    let mut o = DevBuf::zeroed(g.out_dim() * 2).unwrap();
    assert!(g.window(&c.st, &rec, &c.s, &batch.view(), &mut o).is_err());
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

/// Regenerate: REXL3_GOLDEN_WRITE=1 cargo test --release -p gb-cuda --test nck_flash_gdp golden_nck_flash_gdp_hashes -- --ignored
#[test]
#[ignore]
fn golden_nck_flash_gdp_hashes() {
    need_gpu!();
    let mut text = String::new();
    for g in [Gdp::FLASH, HALF] {
        let h = g.heads;
        let mut rng = Rng(0x4644_7a00 + h as u64);
        let (w, start) = (Weights::random(&mut rng, g), Pools::random(&mut rng, g, 4));
        let cases: [(&[usize], &[usize], &[i32]); 4] = [
            (&[1], &[2], &[1]),
            (&[4], &[0], &[3]),
            (&[8, 3, 1], &[3, 1, 0], &[2, 3, 0]),
            (&[5, 16, 2, 7], &[0, 2, 1, 3], &[5, 1, 2, 7]),
        ];
        for (lens, slots, keep) in cases {
            let mut c = Ctx::new(g, &w, &start);
            let win = c.window(&Inp::random(&mut rng, g, lens.iter().sum()), lens, slots, WindowTile::Auto);
            let r = host_rec(&win.rec);
            text += &format!("heads {h} window {lens:?} q {:016x} k {:016x} v {:016x}", fnv(&r.q), fnv(&r.k), fnv(&r.v));
            text += &format!(" g {:016x} beta {:016x} o {:016x}\n", fnv(&r.g), fnv(&r.beta), fnv(&win.o));
            c.commit(&win, lens, slots, keep);
            let p = c.pools();
            text += &format!("heads {h} commit {keep:?} s {:016x} conv {:016x}\n", fnv(&p.s), fnv(&p.conv));
        }
        let x = Inp::random(&mut rng, g, 300);
        for (lens, slots) in [(&[300usize][..], &[1usize][..]), (&[173, 127], &[2, 0])] {
            let mut c = Ctx::new(g, &w, &start);
            let o = c.prefill(&x, lens, slots, ChainTile::Auto);
            let p = c.pools();
            text += &format!("heads {h} prefill {lens:?} o {:016x} s {:016x} conv {:016x}\n", fnv(&o), fnv(&p.s), fnv(&p.conv));
        }
        let rows = 5;
        let (o, gate) = (bf(rng.vec(rows * g.out_dim(), -2.0, 2.0)), bf(rng.vec(rows * g.out_dim(), -3.0, 3.0)));
        text += &format!("heads {h} out norm {:016x}\n", fnv(&out_norm_of(g, &o, &gate, &rng.vec(g.out_dim(), 0.2, 2.0))));
    }
    check_golden("golden_nck_flash_gdp.txt", &text);
}
