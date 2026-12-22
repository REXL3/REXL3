//! Gated DeltaProduct kernels (crates/cuda/csrc/gdp.cu): the host reference bit for bit, an f64 expression of the formulas
//! numerically, and the bit-identity gates: window + commit == serial decode, prefill == serial decode at any chunking,
//! batch and tile invariance, the owed-commit fold. Synthetic seeded inputs; no pack needed.
#![cfg(not(gb_no_cuda))]

mod common;

use common::{cos_rel_rms, Rng};
use gb_cuda::gdp::reference::{self, HostRecord};
use gb_cuda::gdp::*;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};
use std::time::Instant;

const H: usize = HEADS;
const C: usize = CONV_DIM;
const EPS: f32 = 1e-5;

macro_rules! need_gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
    };
}

// ------------------------------------------------------------------------------------------------ host data

fn bf(v: Vec<f32>) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}

#[derive(Clone)]
struct Weights {
    conv_w: Vec<u16>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
}

impl Weights {
    fn random(rng: &mut Rng) -> Self {
        Self { conv_w: bf(rng.vec(C * 4, -0.6, 0.6)), a_log: rng.vec(H, -1.5, 1.5), dt_bias: rng.vec(H, -1.0, 1.0) }
    }
}

#[derive(Clone, Default)]
struct Inp {
    qkv: Vec<u16>,
    a: Vec<u16>,
    b: Vec<u16>,
}

impl Inp {
    fn random(rng: &mut Rng, rows: usize) -> Self {
        Self {
            qkv: bf(rng.vec(rows * C, -3.0, 3.0)),
            a: bf(rng.vec(rows * H, -3.0, 3.0)),
            b: bf(rng.vec(rows * H * UPDATES, -3.0, 3.0)),
        }
    }
    fn rows(&self) -> usize {
        self.a.len() / H
    }
    fn slice(&self, r0: usize, r1: usize) -> Inp {
        Inp {
            qkv: self.qkv[r0 * C..r1 * C].to_vec(),
            a: self.a[r0 * H..r1 * H].to_vec(),
            b: self.b[r0 * H * UPDATES..r1 * H * UPDATES].to_vec(),
        }
    }
    fn concat(parts: &[Inp]) -> Inp {
        let mut o = Inp::default();
        for p in parts {
            o.qkv.extend(&p.qkv);
            o.a.extend(&p.a);
            o.b.extend(&p.b);
        }
        o
    }
}

/// Host copy of both pools.
#[derive(Clone, PartialEq)]
struct HostPools {
    s: Vec<f32>,
    conv: Vec<u16>,
}

impl HostPools {
    fn random(rng: &mut Rng, slots: usize) -> Self {
        Self { s: rng.vec(slots * S_SLOT_ELEMS, -0.4, 0.4), conv: bf(rng.vec(slots * CONV_SLOT_ELEMS, -3.0, 3.0)) }
    }
    fn zeros(slots: usize) -> Self {
        Self { s: vec![0.0; slots * S_SLOT_ELEMS], conv: vec![0; slots * CONV_SLOT_ELEMS] }
    }
    fn slot_s(&self, slot: usize) -> &[f32] {
        &self.s[slot * S_SLOT_ELEMS..(slot + 1) * S_SLOT_ELEMS]
    }
    fn slot_conv(&self, slot: usize) -> &[u16] {
        &self.conv[slot * CONV_SLOT_ELEMS..(slot + 1) * CONV_SLOT_ELEMS]
    }
}

struct DevPools {
    s: DevBuf,
    conv: DevBuf,
}

impl DevPools {
    fn new(h: &HostPools) -> Self {
        Self { s: DevBuf::from_slice(&h.s).unwrap(), conv: DevBuf::from_slice(&h.conv).unwrap() }
    }
    fn host(&self) -> HostPools {
        HostPools { s: self.s.to_vec().unwrap(), conv: self.conv.to_vec().unwrap() }
    }
}

struct Ctx {
    st: Stream,
    w: Weights,
    conv_w: DevBuf,
    a_log: DevBuf,
    dt_bias: DevBuf,
}

impl Ctx {
    fn new(w: Weights) -> Self {
        Self {
            st: Stream::new().unwrap(),
            conv_w: DevBuf::from_slice(&w.conv_w).unwrap(),
            a_log: DevBuf::from_slice(&w.a_log).unwrap(),
            dt_bias: DevBuf::from_slice(&w.dt_bias).unwrap(),
            w,
        }
    }
    fn weights(&self) -> PreWeights<'_> {
        PreWeights { conv_w: &self.conv_w, a_log: &self.a_log, dt_bias: &self.dt_bias }
    }
}

struct DevInp {
    qkv: DevBuf,
    a: DevBuf,
    b: DevBuf,
}

impl DevInp {
    fn new(i: &Inp) -> Self {
        Self {
            qkv: DevBuf::from_slice(&i.qkv).unwrap(),
            a: DevBuf::from_slice(&i.a).unwrap(),
            b: DevBuf::from_slice(&i.b).unwrap(),
        }
    }
    fn view(&self) -> PreInputs<'_> {
        PreInputs { qkv: &self.qkv, a: &self.a, b: &self.b }
    }
}

fn dev_i32(v: &[i32]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}

/// pre + window of a whole batch; keeps the device record so a commit can follow.
struct Run {
    x: DevInp,
    batch: BatchBuf,
    rec: Record,
    o: DevBuf,
}

fn run_pre_window(ctx: &Ctx, inp: &Inp, lens: &[usize], slots: &[usize], pools: &DevPools, tile: WindowTile) -> Run {
    let n_slots = pools.s.bytes() / (S_SLOT_ELEMS * 4);
    let batch = BatchBuf::with_pool_slots(lens, slots, n_slots).unwrap();
    assert_eq!(batch.view().rows, inp.rows());
    let x = DevInp::new(inp);
    let rows = batch.view().rows;
    let mut rec = Record::alloc(rows).unwrap();
    pre(&ctx.st, &x.view(), &ctx.weights(), &pools.conv, &batch.view(), &mut rec).unwrap();
    let mut o = DevBuf::zeroed(rows * OUT_DIM * 2).unwrap();
    window_tiled(&ctx.st, &rec, &pools.s, &batch.view(), &mut o, tile).unwrap();
    ctx.st.sync().unwrap();
    Run { x, batch, rec, o }
}

fn host_rec_of(rec: &Record, n: usize) -> HostRecord {
    HostRecord {
        q: rec.q.to_vec::<f32>().unwrap()[..n * Q_DIM].to_vec(),
        k: rec.k.to_vec::<f32>().unwrap()[..n * K_DIM].to_vec(),
        v: rec.v.to_vec::<u16>().unwrap()[..n * V_DIM].to_vec(),
        g: rec.g_decay.to_vec::<f32>().unwrap()[..n * H].to_vec(),
        beta: rec.beta.to_vec::<f32>().unwrap()[..n * H * UPDATES].to_vec(),
    }
}

impl Run {
    fn host_rec(&self) -> HostRecord {
        host_rec_of(&self.rec, self.batch.view().rows)
    }
    fn host_o(&self) -> Vec<u16> {
        self.o.to_vec::<u16>().unwrap()[..self.batch.view().rows * OUT_DIM].to_vec()
    }
    fn commit(&self, ctx: &Ctx, keep: &[i32], pools: &mut DevPools) {
        let k = dev_i32(keep);
        commit(&ctx.st, &self.rec, &self.x.qkv, &mut pools.s, &mut pools.conv, &self.batch.view(), &k).unwrap();
        ctx.st.sync().unwrap();
    }
}

fn assert_bits_eq<T: PartialEq + Copy + std::fmt::Debug>(what: &str, got: &[T], want: &[T]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        let n = (0..got.len()).filter(|&i| got[i] != want[i]).count();
        panic!("{what}: {n} of {} differ, first at {i}: {:?} vs {:?}", got.len(), got[i], want[i]);
    }
}

fn assert_f32_bits_eq(what: &str, got: &[f32], want: &[f32]) {
    let g: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
    let w: Vec<u32> = want.iter().map(|x| x.to_bits()).collect();
    assert_bits_eq(what, &g, &w);
}

fn assert_rec_bits_eq(what: &str, got: &HostRecord, want: &HostRecord) {
    assert_f32_bits_eq(&format!("{what}: q"), &got.q, &want.q);
    assert_f32_bits_eq(&format!("{what}: k"), &got.k, &want.k);
    assert_bits_eq(&format!("{what}: v"), &got.v, &want.v);
    assert_f32_bits_eq(&format!("{what}: g"), &got.g, &want.g);
    assert_f32_bits_eq(&format!("{what}: beta"), &got.beta, &want.beta);
}

fn assert_pools_bits_eq(what: &str, got: &HostPools, want: &HostPools) {
    assert_f32_bits_eq(&format!("{what}: S"), &got.s, &want.s);
    assert_bits_eq(&format!("{what}: conv"), &got.conv, &want.conv);
}

fn bf_to_f32(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&x| bf16_to_f32(x)).collect()
}

// ------------------------------------------------------------------------------------------------ serial decode: the reference path

struct Serial {
    o: Vec<u16>,
    pools: HostPools,
}

/// One row at a time: pre, window, commit(keep = 1). This is what a decode step runs, and what every other path must equal.
fn run_serial(ctx: &Ctx, inp: &Inp, slot: usize, start: &HostPools) -> Serial {
    let mut pools = DevPools::new(start);
    let mut o = Vec::new();
    for t in 0..inp.rows() {
        let run = run_pre_window(ctx, &inp.slice(t, t + 1), &[1], &[slot], &pools, WindowTile::Auto);
        o.extend(run.host_o());
        run.commit(ctx, &[1], &mut pools);
    }
    Serial { o, pools: pools.host() }
}

fn run_prefill(ctx: &Ctx, inp: &Inp, lens: &[usize], slots: &[usize], pools: &mut DevPools, tile: ChainTile) -> Vec<u16> {
    let n_slots = pools.s.bytes() / (S_SLOT_ELEMS * 4);
    let batch = BatchBuf::with_pool_slots(lens, slots, n_slots).unwrap();
    let rows = batch.view().rows;
    assert_eq!(rows, inp.rows());
    let x = DevInp::new(inp);
    let mut ws = DevBuf::zeroed(prefill_workspace_bytes(rows)).unwrap();
    let mut o = DevBuf::zeroed(rows * OUT_DIM * 2).unwrap();
    prefill_tiled(&ctx.st, &x.view(), &ctx.weights(), &mut pools.s, &mut pools.conv, &batch.view(), &mut ws, &mut o, tile)
        .unwrap();
    ctx.st.sync().unwrap();
    o.to_vec::<u16>().unwrap()[..rows * OUT_DIM].to_vec()
}

// ------------------------------------------------------------------------------------------------ oracles

/// The prep kernel against the host reference. The host's exp and ln_1p may differ from the device's in the last place, so
/// the comparison is numeric: relative RMS 1e-6 on the fp32 parts, and bf16 values that differ by at most one step.
#[test]
fn pre_matches_host_reference() {
    need_gpu!();
    let mut rng = Rng(0x6764_7001);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let rows = 7;
    let inp = Inp::random(&mut rng, rows);
    let start = HostPools::random(&mut rng, 2);
    let pools = DevPools::new(&start);
    let got = run_pre_window(&ctx, &inp, &[rows], &[1], &pools, WindowTile::Auto).host_rec();
    let want = reference::pre(&inp.qkv, &inp.a, &inp.b, &ctx.w.conv_w, &ctx.w.a_log, &ctx.w.dt_bias, start.slot_conv(1));
    for (name, g, w) in [("q", &got.q, &want.q), ("k", &got.k, &want.k), ("g", &got.g, &want.g), ("beta", &got.beta, &want.beta)]
    {
        let (cos, rel) = cos_rel_rms(g, w);
        assert!(cos > 0.999_999 && rel < 1e-6, "{name}: cos {cos} rel {rel}");
    }
    // v is a bf16 rounding of the SiLU: a last-place difference in exp can move a value by one bf16 step, rarely
    let off = got.v.iter().zip(&want.v).filter(|(a, b)| a != b).count();
    let far = got.v.iter().zip(&want.v).filter(|(&a, &b)| (a as i32 - b as i32).abs() > 1).count();
    eprintln!("pre vs host reference: {off} of {} bf16 v values differ by one step", got.v.len());
    assert!(far == 0 && off * 1000 < got.v.len(), "v: {off} of {} differ, {far} by more than one step", got.v.len());
}

/// From the device's own record, the host reference gives the window outputs and the committed state bit for bit.
#[test]
fn window_and_commit_match_host_reference_bit_for_bit() {
    need_gpu!();
    let mut rng = Rng(0x6764_7002);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let (lens, slots, keep) = ([5usize, 1, 3], [2usize, 0, 1], [3i32, 1, 0]);
    let inp = Inp::random(&mut rng, lens.iter().sum());
    let start = HostPools::random(&mut rng, 3);
    let mut pools = DevPools::new(&start);
    let run = run_pre_window(&ctx, &inp, &lens, &slots, &pools, WindowTile::Auto);
    let (rec, o) = (run.host_rec(), run.host_o());
    assert_pools_bits_eq("the window leaves the pools alone", &pools.host(), &start);
    run.commit(&ctx, &keep, &mut pools);
    let after = pools.host();
    let mut row0 = 0;
    for i in 0..lens.len() {
        let mut s = start.slot_s(slots[i]).to_vec();
        for t in 0..lens[i] {
            let want = reference::token(&mut s, &rec, row0 + t);
            assert_bits_eq(&format!("seq {i} row {t}: o"), &o[(row0 + t) * OUT_DIM..(row0 + t + 1) * OUT_DIM], &want);
            if t + 1 == keep[i] as usize {
                assert_f32_bits_eq(&format!("seq {i}: committed S"), after.slot_s(slots[i]), &s);
            }
        }
        if keep[i] == 0 {
            assert_f32_bits_eq(&format!("seq {i}: untouched S"), after.slot_s(slots[i]), start.slot_s(slots[i]));
        }
        let want_conv = reference::conv_commit(start.slot_conv(slots[i]), &inp.qkv[row0 * C..], keep[i] as usize);
        assert_bits_eq(&format!("seq {i}: conv"), after.slot_conv(slots[i]), &want_conv);
        row0 += lens[i];
    }
}

/// A record in f64: q `[rows, 24, 128]`, k `[rows, 24, 3, 128]`, v `[rows, 24, 3, 64]`, g `[rows, 24]`, beta `[rows, 24, 3]`.
struct Rec64 {
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    g: Vec<f64>,
    beta: Vec<f64>,
}

/// The prep in f64 from the raw projections, with plain left-to-right sums (one bf16 rounding of the SiLU, as defined).
fn f64_pre(inp: &Inp, w: &Weights, conv_state: &[u16]) -> Rec64 {
    let rows = inp.rows();
    let x = |tt: isize, ch: usize| -> f64 {
        (if tt >= 0 { bf16_to_f32(inp.qkv[tt as usize * C + ch]) } else { bf16_to_f32(conv_state[(3 + tt) as usize * C + ch]) })
            as f64
    };
    let mut r = Rec64 { q: vec![], k: vec![], v: vec![], g: vec![], beta: vec![] };
    for t in 0..rows {
        let c: Vec<f64> = (0..C)
            .map(|ch| {
                let acc: f64 =
                    (0..4).map(|j| x(t as isize - 3 + j as isize, ch) * bf16_to_f32(w.conv_w[ch * 4 + j]) as f64).sum();
                bf16_to_f32(f32_to_bf16((acc / (1.0 + (-acc).exp())) as f32)) as f64
            })
            .collect();
        for u in 0..(Q_DIM + K_DIM) / KEY_DIM {
            let seg = &c[u * KEY_DIM..(u + 1) * KEY_DIM];
            let n = (seg.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
            if u < H {
                r.q.extend(seg.iter().map(|x| x / n / (KEY_DIM as f64).sqrt()));
            } else {
                r.k.extend(seg.iter().map(|x| x / n));
            }
        }
        r.v.extend(&c[Q_DIM + K_DIM..]);
        for h in 0..H {
            let av = bf16_to_f32(inp.a[t * H + h]) as f64 + w.dt_bias[h] as f64;
            r.g.push((-(w.a_log[h] as f64).exp() * if av > 20.0 { av } else { av.exp().ln_1p() }).exp());
            for j in 0..UPDATES {
                r.beta.push(1.0 / (1.0 + (-(bf16_to_f32(inp.b[(t * H + h) * UPDATES + j]) as f64)).exp()));
            }
        }
    }
    r
}

/// The recurrence in f64 with plain left-to-right sums: independent of the kernels' reduction tree and of fp32. Returns
/// (o `[rows, 1536]` unrounded, S after the last row).
fn f64_recurrence(rec: &Rec64, s0: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let rows = rec.g.len() / H;
    let mut s: Vec<f64> = s0.iter().map(|&x| x as f64).collect();
    let mut o = vec![0f32; rows * OUT_DIM];
    for t in 0..rows {
        for h in 0..H {
            let rh = t * H + h;
            let q = &rec.q[rh * KEY_DIM..(rh + 1) * KEY_DIM];
            for r in 0..VALUE_DIM {
                let row = &mut s[(h * VALUE_DIM + r) * KEY_DIM..(h * VALUE_DIM + r + 1) * KEY_DIM];
                row.iter_mut().for_each(|x| *x *= rec.g[rh]);
                for j in 0..UPDATES {
                    let k = &rec.k[(rh * UPDATES + j) * KEY_DIM..(rh * UPDATES + j + 1) * KEY_DIM];
                    let e = (rec.v[(rh * UPDATES + j) * VALUE_DIM + r] - row.iter().zip(k).map(|(a, b)| a * b).sum::<f64>())
                        * rec.beta[rh * UPDATES + j];
                    row.iter_mut().zip(k).for_each(|(a, b)| *a += e * b);
                }
                o[t * OUT_DIM + h * VALUE_DIM + r] = row.iter().zip(q).map(|(a, b)| a * b).sum::<f64>() as f32;
            }
        }
    }
    (o, s.iter().map(|&x| x as f32).collect())
}

/// The core against the formulas in f64, for the state after 24 rows and every output, in two arms (tolerances and what
/// sets them are at the assertions). Both the decode path and the prefill are compared.
#[test]
fn core_matches_f64_formulas() {
    need_gpu!();
    let mut rng = Rng(0x6764_7003);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let rows = 24;
    let inp = Inp::random(&mut rng, rows);
    let start = HostPools::random(&mut rng, 1);

    let mut pools = DevPools::new(&start);
    let run = run_pre_window(&ctx, &inp, &[rows], &[0], &pools, WindowTile::Auto);
    run.commit(&ctx, &[rows as i32], &mut pools);
    let (dec_o, dec_s) = (bf_to_f32(&run.host_o()), pools.host().s);
    let mut pools = DevPools::new(&start);
    let pf_o = bf_to_f32(&run_prefill(&ctx, &inp, &[rows], &[0], &mut pools, ChainTile::Auto));
    let pf_s = pools.host().s;

    let dev = run.host_rec();
    let up = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
    let from_device = Rec64 {
        q: up(&dev.q),
        k: up(&dev.k),
        v: dev.v.iter().map(|&x| bf16_to_f32(x) as f64).collect(),
        g: up(&dev.g),
        beta: up(&dev.beta),
    };
    let all64 = f64_pre(&inp, &ctx.w, &start.conv);
    let moved = all64.v.iter().zip(&from_device.v).filter(|(a, b)| a != b).count();
    let g_rel = all64.g.iter().zip(&from_device.g).map(|(a, b)| ((a - b) / a).abs()).fold(0f64, f64::max);
    eprintln!(
        "prep, device vs f64: {moved} of {} bf16 v values on another step; largest relative decay difference {g_rel:.2e}",
        all64.v.len()
    );

    // Arm 1, the recurrence alone: f64 with plain sums from the device's own record (its fp32 q, k, decay and beta). What
    // fp32 and the reduction tree cost over 24 rows: measured 7e-8 relative RMS on the state; bound 1e-6.
    // Arm 2, everything in f64 from the raw projections. The arithmetic computes the gates in fp32, and a decay
    // exp(-exp(A_log) * softplus(..)) turns the absolute fp32 error of its exponent into a relative error (printed above,
    // about 1e-6) that has the same sign on every row of a head and so adds up over rows; a few SiLU outputs also land on
    // the neighbouring bf16 step. Measured 3e-5 on the state; bound 1e-4.
    for (arm, rec, s_tol) in [("f64 recurrence from the device record", &from_device, 1e-6), ("all f64", &all64, 1e-4)] {
        let (want_o, want_s) = f64_recurrence(rec, &start.s);
        for (path, o, s) in [("decode", &dec_o, &dec_s), ("prefill", &pf_o, &pf_s)] {
            let (cos_o, rel_o) = cos_rel_rms(o, &want_o);
            let (cos_s, rel_s) = cos_rel_rms(s, &want_s);
            eprintln!("{path} vs {arm} over {rows} rows: o cos {cos_o:.9} rel {rel_o:.3e} | S cos {cos_s:.12} rel {rel_s:.3e}");
            // the output carries one bf16 rounding
            assert!(cos_o > 0.999_99 && rel_o < 4e-3, "{path} vs {arm}: o cos {cos_o} rel {rel_o}");
            assert!(rel_s < s_tol, "{path} vs {arm}: S cos {cos_s} rel {rel_s}");
        }
    }
}

// ------------------------------------------------------------------------------------------------ bit identity: decode

/// A verify window of n rows followed by a commit of the first m equals m serial decode steps (outputs of all n rows equal
/// the serial outputs; the window itself never changes the pools: a rejected suffix leaves no trace).
#[test]
fn window_and_commit_equal_serial_decode_bit_for_bit() {
    need_gpu!();
    let mut rng = Rng(0x6764_7004);
    let ctx = Ctx::new(Weights::random(&mut rng));
    for (n, keeps) in [(1usize, vec![1usize]), (4, vec![0, 1, 3, 4]), (9, vec![2, 9])] {
        let inp = Inp::random(&mut rng, n);
        let start = HostPools::random(&mut rng, 2);
        let serial_all = run_serial(&ctx, &inp, 1, &start);
        for m in keeps {
            let mut pools = DevPools::new(&start);
            let run = run_pre_window(&ctx, &inp, &[n], &[1], &pools, WindowTile::Auto);
            assert_bits_eq(&format!("window {n}: o"), &run.host_o(), &serial_all.o);
            assert_pools_bits_eq(&format!("window {n}: pools untouched"), &pools.host(), &start);
            run.commit(&ctx, &[m as i32], &mut pools);
            let serial_m = run_serial(&ctx, &inp.slice(0, m), 1, &start);
            assert_pools_bits_eq(&format!("window {n} keep {m}"), &pools.host(), &serial_m.pools);
        }
    }
}

/// A sequence's bits do not depend on what else is in the launch, on its position in it, on its slot, or on the window tile.
#[test]
fn batching_and_tiles_do_not_change_bits() {
    need_gpu!();
    let mut rng = Rng(0x6764_7005);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let lens = [5usize, 16, 1, 7, 2];
    let slots = [3usize, 0, 4, 1, 2];
    let keep = [5i32, 3, 1, 0, 2];
    let parts: Vec<Inp> = lens.iter().map(|&l| Inp::random(&mut rng, l)).collect();
    let start = HostPools::random(&mut rng, 5);
    // each sequence alone, in slot 0 of a one-slot pool
    let alone: Vec<(HostRecord, Vec<u16>, HostPools)> = (0..lens.len())
        .map(|i| {
            let one = HostPools { s: start.slot_s(slots[i]).to_vec(), conv: start.slot_conv(slots[i]).to_vec() };
            let mut pools = DevPools::new(&one);
            let run = run_pre_window(&ctx, &parts[i], &[lens[i]], &[0], &pools, WindowTile::Auto);
            run.commit(&ctx, &[keep[i]], &mut pools);
            (run.host_rec(), run.host_o(), pools.host())
        })
        .collect();
    let all = Inp::concat(&parts);
    for tile in [WindowTile::Auto, WindowTile::Rows2, WindowTile::Rows4, WindowTile::Rows8] {
        let mut pools = DevPools::new(&start);
        let run = run_pre_window(&ctx, &all, &lens, &slots, &pools, tile);
        let (rec, o) = (run.host_rec(), run.host_o());
        run.commit(&ctx, &keep, &mut pools);
        let after = pools.host();
        let mut row0 = 0;
        for i in 0..lens.len() {
            let (r0, r1) = (row0, row0 + lens[i]);
            let part = HostRecord {
                q: rec.q[r0 * Q_DIM..r1 * Q_DIM].to_vec(),
                k: rec.k[r0 * K_DIM..r1 * K_DIM].to_vec(),
                v: rec.v[r0 * V_DIM..r1 * V_DIM].to_vec(),
                g: rec.g[r0 * H..r1 * H].to_vec(),
                beta: rec.beta[r0 * H * UPDATES..r1 * H * UPDATES].to_vec(),
            };
            assert_rec_bits_eq(&format!("{tile:?} seq {i}: record"), &part, &alone[i].0);
            assert_bits_eq(&format!("{tile:?} seq {i}: o"), &o[r0 * OUT_DIM..r1 * OUT_DIM], &alone[i].1);
            assert_f32_bits_eq(&format!("{tile:?} seq {i}: S"), after.slot_s(slots[i]), &alone[i].2.s);
            assert_bits_eq(&format!("{tile:?} seq {i}: conv"), after.slot_conv(slots[i]), &alone[i].2.conv);
            row0 = r1;
        }
    }
}

/// The conv history after a commit of every possible keep, against the host expression.
#[test]
fn conv_commit_for_every_keep() {
    need_gpu!();
    let mut rng = Rng(0x6764_7006);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let n = 6;
    let inp = Inp::random(&mut rng, n);
    let start = HostPools::random(&mut rng, 1);
    for keep in 0..=n + 1 {
        let mut pools = DevPools::new(&start);
        let run = run_pre_window(&ctx, &inp, &[n], &[0], &pools, WindowTile::Auto);
        run.commit(&ctx, &[keep as i32], &mut pools);
        let want = reference::conv_commit(&start.conv, &inp.qkv, keep.min(n));
        assert_bits_eq(&format!("keep {keep}"), &pools.host().conv, &want);
    }
}

/// The commit folded into the next window (one read and one write of S a round) equals commit, then window.
#[test]
fn owed_commit_fold_equals_commit_then_window_bit_for_bit() {
    need_gpu!();
    owed_fold_case(0x6764_7007, [6, 4, 5], [3, 6, 1], [4, 0, 5]);
}

/// A sequence with no rows this round still gets the commit it is owed (an early return on the empty window would drop
/// it and the state would diverge from commit-then-window without a sign), with a neighbour that has rows and one that
/// owes nothing; and a count past the previous window's rows (99 of 5), or a negative one, is clamped as `commit_state`
/// clamps it instead of reading past the record.
#[test]
fn owed_commit_survives_an_empty_window_and_is_clamped_to_its_rows() {
    need_gpu!();
    owed_fold_case(0x6764_700b, [6, 4, 5], [3, 0, 2], [4, 3, 99]);
    owed_fold_case(0x6764_700c, [6, 4, 5], [0, 0, 1], [6, 0, 2]);
    owed_fold_case(0x6764_700d, [2, 7, 3], [0, 5, 0], [2, -3, 1]);
}

/// The second round need not hold the first round's sequences, nor in its order: each owed entry describes its own
/// sequence. Round one runs sequences A, B, C; round two runs C and A (B has left), C with no rows. Equal to committing
/// A and C of round one and running the plain window. Then the bounds: a count past the rows the record holds from
/// `row0` is cut to the record, and a `row0` outside the record replays nothing.
#[test]
fn owed_commit_follows_its_sequence_when_the_batch_changes() {
    need_gpu!();
    let mut rng = Rng(0x6764_700e);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let (lens1, slots1, keep1) = ([6usize, 4, 5], [1usize, 2, 0], [4i32, 0, 5]);
    let (lens2, slots2) = ([0usize, 3], [0usize, 1]); // C then A
    let (inp1, inp2) = (Inp::random(&mut rng, 15), Inp::random(&mut rng, 3));
    let start = HostPools::random(&mut rng, 3);
    // arm A: window, commit (B keeps nothing), window
    let mut pa = DevPools::new(&start);
    let w1 = run_pre_window(&ctx, &inp1, &lens1, &slots1, &pa, WindowTile::Auto);
    w1.commit(&ctx, &keep1, &mut pa);
    let committed = pa.host();
    let w2 = run_pre_window(&ctx, &inp2, &lens2, &slots2, &pa, WindowTile::Auto);
    // arm B: the conv commit, then the second window replays what C and A are owed from their own rows of round one:
    // C was sequence 2 (rows 10..15), A sequence 0 (rows 0..6)
    let round_two = |row0: [i32; 2], len: [i32; 2], keep: [i32; 2]| {
        let mut p = DevPools::new(&start);
        let v1 = run_pre_window(&ctx, &inp1, &lens1, &slots1, &p, WindowTile::Auto);
        commit_conv(&ctx.st, &v1.x.qkv, &mut p.conv, &v1.batch.view(), &dev_i32(&keep1)).unwrap();
        let batch2 = BatchBuf::with_pool_slots(&lens2, &slots2, 3).unwrap();
        let x2 = DevInp::new(&inp2);
        let mut rec2 = Record::alloc(batch2.view().rows).unwrap();
        pre(&ctx.st, &x2.view(), &ctx.weights(), &p.conv, &batch2.view(), &mut rec2).unwrap();
        let mut o2 = DevBuf::zeroed(batch2.view().rows * OUT_DIM * 2).unwrap();
        let (r0, ln, kd) = (dev_i32(&row0), dev_i32(&len), dev_i32(&keep));
        let owed = Owed { rec: &v1.rec, row0: &r0, len: &ln, keep: &kd };
        window_owed(&ctx.st, &rec2, &owed, &mut p.s, &batch2.view(), &mut o2).unwrap();
        ctx.st.sync().unwrap();
        (o2.to_vec::<u16>().unwrap()[..batch2.view().rows * OUT_DIM].to_vec(), p.host())
    };
    let (o, pools) = round_two([10, 0], [5, 6], [keep1[2], keep1[0]]);
    assert_bits_eq("second window: o", &o, &w2.host_o());
    assert_pools_bits_eq("pools after the fold", &pools, &committed);
    // C claims 99 of 99 rows from row 10 of a 15-row record: the 5 rows the record holds, which is what it kept above
    let (o, pools) = round_two([10, 0], [99, 6], [99, keep1[0]]);
    assert_bits_eq("cut to the record: o", &o, &w2.host_o());
    assert_pools_bits_eq("cut to the record: pools", &pools, &committed);
    // a row0 outside the record (negative, or past its end) replays nothing: C's and A's states stay as they started
    let (_, pools) = round_two([15, -4], [5, 6], [5, 4]);
    assert_f32_bits_eq("C's state: nothing replayed", pools.slot_s(0), start.slot_s(0));
    assert_f32_bits_eq("A's state: nothing replayed", pools.slot_s(1), start.slot_s(1));
    assert_f32_bits_eq("B's state: untouched", pools.slot_s(2), start.slot_s(2));
}

fn owed_fold_case(seed: u64, lens1: [usize; 3], lens2: [usize; 3], keep: [i32; 3]) {
    let mut rng = Rng(seed);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let slots = [1usize, 2, 0];
    let (inp1, inp2) = (Inp::random(&mut rng, lens1.iter().sum()), Inp::random(&mut rng, lens2.iter().sum()));
    let start = HostPools::random(&mut rng, 3);
    // arm A: window, commit, window
    let mut pa = DevPools::new(&start);
    let w1 = run_pre_window(&ctx, &inp1, &lens1, &slots, &pa, WindowTile::Auto);
    w1.commit(&ctx, &keep, &mut pa);
    let committed = pa.host();
    let w2 = run_pre_window(&ctx, &inp2, &lens2, &slots, &pa, WindowTile::Auto);
    // arm B: window, conv commit only (the next pre reads it), then the second window replays the owed rows itself
    let mut pb = DevPools::new(&start);
    let v1 = run_pre_window(&ctx, &inp1, &lens1, &slots, &pb, WindowTile::Auto);
    let kd = dev_i32(&keep);
    commit_conv(&ctx.st, &v1.x.qkv, &mut pb.conv, &v1.batch.view(), &kd).unwrap();
    let batch2 = BatchBuf::with_pool_slots(&lens2, &slots, 3).unwrap();
    let x2 = DevInp::new(&inp2);
    let mut rec2 = Record::alloc(batch2.view().rows).unwrap();
    pre(&ctx.st, &x2.view(), &ctx.weights(), &pb.conv, &batch2.view(), &mut rec2).unwrap();
    let mut o2 = DevBuf::zeroed(batch2.view().rows * OUT_DIM * 2).unwrap();
    let mut row0 = vec![0i32; lens1.len()];
    for i in 1..lens1.len() {
        row0[i] = row0[i - 1] + lens1[i - 1] as i32;
    }
    let (r0, ln) = (dev_i32(&row0), dev_i32(&lens1.map(|l| l as i32)));
    let owed = Owed { rec: &v1.rec, row0: &r0, len: &ln, keep: &kd };
    window_owed(&ctx.st, &rec2, &owed, &mut pb.s, &batch2.view(), &mut o2).unwrap();
    ctx.st.sync().unwrap();
    assert_bits_eq("second window: o", &o2.to_vec::<u16>().unwrap()[..batch2.view().rows * OUT_DIM], &w2.host_o());
    assert_pools_bits_eq("pools after the fold", &pb.host(), &committed);
}

// ------------------------------------------------------------------------------------------------ bit identity: prefill

/// THE prefill gate: a prefill, cut into calls anywhere (cuts of 1 and 2 rows included, so the conv history spans earlier
/// calls), with either chain tile, from a nonzero state, leaves the outputs, the state and the conv history that serial
/// decode leaves, bit for bit.
#[test]
fn prefill_equals_serial_decode_at_any_chunking_bit_for_bit() {
    need_gpu!();
    let mut rng = Rng(0x6764_7008);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let rows = 53; // more than three stagings of 16 rows, not a multiple of one
    let inp = Inp::random(&mut rng, rows);
    for (name, start) in [("random state", HostPools::random(&mut rng, 2)), ("fresh state", HostPools::zeros(2))] {
        let serial = run_serial(&ctx, &inp, 1, &start);
        let cuts: [&[usize]; 7] =
            [&[53], &[1; 53], &[2, 1, 2, 1, 3, 16, 17, 1, 10], &[16, 16, 16, 5], &[52, 1], &[1, 52], &[15, 17, 21]];
        for chunks in cuts {
            assert_eq!(chunks.iter().sum::<usize>(), rows);
            for tile in ChainTile::ALL {
                let mut pools = DevPools::new(&start);
                let mut o = Vec::new();
                let mut r0 = 0;
                for &c in chunks {
                    o.extend(run_prefill(&ctx, &inp.slice(r0, r0 + c), &[c], &[1], &mut pools, tile));
                    r0 += c;
                }
                let what = format!("{name}, {tile:?}, {} chunks (first {})", chunks.len(), chunks[0]);
                assert_bits_eq(&format!("{what}: o"), &o, &serial.o);
                assert_pools_bits_eq(&what, &pools.host(), &serial.pools);
            }
        }
    }
}

/// Batched prefill: several sequences in one launch (both sides of the tile switch at 4 sequences), each equal to its own
/// serial decode; and a sequence's later chunk batched with other sequences' first chunks.
#[test]
fn prefill_batches_equal_serial_decode_bit_for_bit() {
    need_gpu!();
    let mut rng = Rng(0x6764_7009);
    let ctx = Ctx::new(Weights::random(&mut rng));
    for (lens, slots) in [(vec![19usize, 4], vec![1usize, 0]), (vec![7, 33, 1, 18, 2], vec![4, 2, 0, 1, 3])] {
        let parts: Vec<Inp> = lens.iter().map(|&l| Inp::random(&mut rng, l)).collect();
        let start = HostPools::random(&mut rng, lens.len());
        let serial: Vec<Serial> = (0..lens.len()).map(|i| run_serial(&ctx, &parts[i], slots[i], &start)).collect();
        // whole sequences in one launch
        let mut pools = DevPools::new(&start);
        let o = run_prefill(&ctx, &Inp::concat(&parts), &lens, &slots, &mut pools, ChainTile::Auto);
        let after = pools.host();
        let mut row0 = 0;
        for i in 0..lens.len() {
            assert_bits_eq(&format!("batch seq {i}: o"), &o[row0 * OUT_DIM..(row0 + lens[i]) * OUT_DIM], &serial[i].o);
            assert_f32_bits_eq(&format!("batch seq {i}: S"), after.slot_s(slots[i]), serial[i].pools.slot_s(slots[i]));
            assert_bits_eq(&format!("batch seq {i}: conv"), after.slot_conv(slots[i]), serial[i].pools.slot_conv(slots[i]));
            row0 += lens[i];
        }
        // two launches, every sequence cut at a different place (a 1-row sequence is whole in the first)
        let cut: Vec<usize> = lens.iter().enumerate().map(|(i, &l)| (1 + i * 2).min(l)).collect();
        let mut pools = DevPools::new(&start);
        let first: Vec<Inp> = (0..lens.len()).map(|i| parts[i].slice(0, cut[i])).collect();
        let o1 = run_prefill(&ctx, &Inp::concat(&first), &cut, &slots, &mut pools, ChainTile::Auto);
        let rest: Vec<usize> = (0..lens.len()).map(|i| lens[i] - cut[i]).collect();
        let second: Vec<Inp> = (0..lens.len()).map(|i| parts[i].slice(cut[i], lens[i])).collect();
        let o2 = run_prefill(&ctx, &Inp::concat(&second), &rest, &slots, &mut pools, ChainTile::Auto);
        let after = pools.host();
        let (mut a, mut b) = (0, 0);
        for i in 0..lens.len() {
            let mut got = o1[a * OUT_DIM..(a + cut[i]) * OUT_DIM].to_vec();
            got.extend(&o2[b * OUT_DIM..(b + rest[i]) * OUT_DIM]);
            assert_bits_eq(&format!("cut seq {i}: o"), &got, &serial[i].o);
            assert_f32_bits_eq(&format!("cut seq {i}: S"), after.slot_s(slots[i]), serial[i].pools.slot_s(slots[i]));
            assert_bits_eq(&format!("cut seq {i}: conv"), after.slot_conv(slots[i]), serial[i].pools.slot_conv(slots[i]));
            a += cut[i];
            b += rest[i];
        }
    }
}

/// The hand-off a request makes: prefill the prompt, then verify windows with partial accepts, then serial steps. Every
/// output equals the all-serial run of the accepted rows, and so do the pools at the end.
#[test]
fn prefill_then_windows_with_rollback_equal_serial_decode_bit_for_bit() {
    need_gpu!();
    let mut rng = Rng(0x6764_700a);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let start = HostPools::zeros(1);
    let prompt = Inp::random(&mut rng, 21);
    // three windows of 4 rows; 2, 0 and 4 of them accepted. The rejected rows are never seen again.
    let windows: Vec<(Inp, usize)> = [2usize, 0, 4].iter().map(|&k| (Inp::random(&mut rng, 4), k)).collect();
    let tail = Inp::random(&mut rng, 3);
    let mut accepted = vec![prompt.clone()];
    accepted.extend(windows.iter().map(|(w, k)| w.slice(0, *k)));
    accepted.push(tail.clone());
    let serial = run_serial(&ctx, &Inp::concat(&accepted), 0, &start);

    let mut pools = DevPools::new(&start);
    let mut o = run_prefill(&ctx, &prompt.slice(0, 8), &[8], &[0], &mut pools, ChainTile::Auto);
    o.extend(run_prefill(&ctx, &prompt.slice(8, 21), &[13], &[0], &mut pools, ChainTile::Auto));
    for (w, k) in &windows {
        let run = run_pre_window(&ctx, w, &[4], &[0], &pools, WindowTile::Auto);
        o.extend(&run.host_o()[..k * OUT_DIM]);
        run.commit(&ctx, &[*k as i32], &mut pools);
    }
    for t in 0..tail.rows() {
        let run = run_pre_window(&ctx, &tail.slice(t, t + 1), &[1], &[0], &pools, WindowTile::Auto);
        o.extend(run.host_o());
        run.commit(&ctx, &[1], &mut pools);
    }
    assert_bits_eq("o of the accepted rows", &o, &serial.o);
    assert_pools_bits_eq("pools at the end", &pools.host(), &serial.pools);
}

// ------------------------------------------------------------------------------------------------ output gate norm

/// The gate + group norm against the host reference (numeric: the SiLU's exp), and row-local: a row's bits do not depend
/// on the other rows of the launch.
#[test]
fn out_norm_matches_host_reference_and_is_row_local() {
    need_gpu!();
    let mut rng = Rng(0x6764_700b);
    let st = Stream::new().unwrap();
    let rows = 9;
    let (o, gate) = (bf(rng.vec(rows * OUT_DIM, -2.0, 2.0)), bf(rng.vec(rows * OUT_DIM, -4.0, 4.0)));
    let w = rng.vec(OUT_DIM, 0.5, 1.5);
    let wd = DevBuf::from_slice(&w).unwrap();
    let run = |o: &[u16], gate: &[u16]| -> Vec<u16> {
        let n = o.len() / OUT_DIM;
        let (od, gd) = (DevBuf::from_slice(o).unwrap(), DevBuf::from_slice(gate).unwrap());
        let mut y = DevBuf::zeroed(n * OUT_DIM * 2).unwrap();
        out_norm(&st, &od, &gd, &wd, EPS, &mut y, n).unwrap();
        st.sync().unwrap();
        y.to_vec::<u16>().unwrap()[..n * OUT_DIM].to_vec()
    };
    let got = run(&o, &gate);
    let want = reference::out_norm(&o, &gate, &w, EPS);
    let far = got.iter().zip(&want).filter(|(&a, &b)| (a as i32 - b as i32).abs() > 1).count();
    let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert!(
        far == 0 && off * 100 < got.len(),
        "{off} of {} differ from the host reference, {far} by more than one bf16 step",
        got.len()
    );
    for r in [0, 4, 8] {
        let alone = run(&o[r * OUT_DIM..(r + 1) * OUT_DIM], &gate[r * OUT_DIM..(r + 1) * OUT_DIM]);
        assert_bits_eq(&format!("row {r} alone"), &alone, &got[r * OUT_DIM..(r + 1) * OUT_DIM]);
    }
    // a zero row stays zero (eps keeps the norm finite)
    let zero = run(&vec![0u16; OUT_DIM], &gate[..OUT_DIM]);
    assert!(zero.iter().all(|&x| x & 0x7fff == 0));
}

// ------------------------------------------------------------------------------------------------ golden hashes

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn h_u16(v: &[u16]) -> u64 {
    fnv64(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

fn h_f32(v: &[f32]) -> u64 {
    fnv64(&v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect::<Vec<u8>>())
}

/// Golden hashes of the GDP kernels on seeded synthetic inputs (no pack needed): the window's record and output and the
/// committed pools for several window widths and batch shapes, the owed-commit fold, prefills (whole, in parts, batched)
/// and the output norm. A change that must keep every bit diffs this file against one written by the old build.
///
///     REXL3_GOLDEN_OUT=testdata/gpu/golden_gdp.txt cargo test --release -p gb-cuda --test gdp golden_gdp_hashes -- --ignored
#[test]
#[ignore]
fn golden_gdp_hashes() {
    need_gpu!();
    let path = std::env::var("REXL3_GOLDEN_OUT").expect("REXL3_GOLDEN_OUT");
    let mut rng = Rng(0x0067_6470);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let mut out = String::new();
    let cases: [(&[usize], &[usize], &[i32]); 6] = [
        (&[1], &[2], &[1]),
        (&[4], &[0], &[3]),
        (&[8], &[1], &[8]),
        (&[16], &[3], &[5]),
        (&[8, 3, 1], &[3, 1, 0], &[2, 3, 0]),
        (&[5, 16, 2, 7], &[0, 2, 1, 3], &[5, 1, 2, 7]),
    ];
    for (ci, (lens, slots, keep)) in cases.iter().enumerate() {
        let inp = Inp::random(&mut rng, lens.iter().sum());
        let start = HostPools::random(&mut rng, 4);
        let mut pools = DevPools::new(&start);
        let run = run_pre_window(&ctx, &inp, lens, slots, &pools, WindowTile::Auto);
        let rec = run.host_rec();
        out += &format!(
            "window case {ci} lens {lens:?} q {:016x} k {:016x} v {:016x} g {:016x} beta {:016x} o {:016x}\n",
            h_f32(&rec.q),
            h_f32(&rec.k),
            h_u16(&rec.v),
            h_f32(&rec.g),
            h_f32(&rec.beta),
            h_u16(&run.host_o())
        );
        run.commit(&ctx, keep, &mut pools);
        let h = pools.host();
        out += &format!("commit case {ci} keep {keep:?} s {:016x} conv {:016x}\n", h_f32(&h.s), h_u16(&h.conv));
    }
    {
        let start = HostPools::random(&mut rng, 3);
        let inp = Inp::random(&mut rng, 40);
        let mut pools = DevPools::new(&start);
        let o = run_prefill(&ctx, &inp, &[40], &[1], &mut pools, ChainTile::Auto);
        let h = pools.host();
        out += &format!("prefill whole o {:016x} s {:016x} conv {:016x}\n", h_u16(&o), h_f32(&h.s), h_u16(&h.conv));
        let mut pools = DevPools::new(&start);
        let mut o = run_prefill(&ctx, &inp.slice(0, 17), &[17], &[1], &mut pools, ChainTile::Auto);
        o.extend(run_prefill(&ctx, &inp.slice(17, 40), &[23], &[1], &mut pools, ChainTile::Auto));
        out += &format!("prefill parts o {:016x}\n", h_u16(&o));
        let mut pools = DevPools::new(&start);
        let o = run_prefill(&ctx, &inp, &[13, 27], &[2, 0], &mut pools, ChainTile::Auto);
        let h = pools.host();
        out += &format!("prefill two o {:016x} s {:016x} conv {:016x}\n", h_u16(&o), h_f32(&h.s), h_u16(&h.conv));
    }
    {
        let st = &ctx.st;
        let (o, gate) = (bf(rng.vec(5 * OUT_DIM, -2.0, 2.0)), bf(rng.vec(5 * OUT_DIM, -4.0, 4.0)));
        let (od, gd) = (DevBuf::from_slice(&o).unwrap(), DevBuf::from_slice(&gate).unwrap());
        let wd = DevBuf::from_slice(&rng.vec(OUT_DIM, 0.5, 1.5)).unwrap();
        let mut y = DevBuf::zeroed(5 * OUT_DIM * 2).unwrap();
        out_norm(st, &od, &gd, &wd, EPS, &mut y, 5).unwrap();
        st.sync().unwrap();
        out += &format!("out norm y {:016x}\n", h_u16(&y.to_vec::<u16>().unwrap()[..5 * OUT_DIM]));
    }
    std::fs::write(path, out).unwrap();
}

// ------------------------------------------------------------------------------------------------ benchmarks

fn timed(st: &Stream, iters: usize, mut f: impl FnMut(usize)) -> f64 {
    for i in 0..3 {
        f(i);
    }
    st.sync().unwrap();
    let t0 = Instant::now();
    for i in 0..iters {
        f(i);
    }
    st.sync().unwrap();
    t0.elapsed().as_secs_f64() / iters as f64
}

/// The GDP core at the model's depth: 32 layers, each with its own slot and its own record, so the working set (32 states,
/// 25 MiB) does not sit in cache as one layer's would. Decode: pre + window with the owed commit + conv commit, one row.
/// Prefill: 4096 rows, both chain tiles. Kernel time only (no projections), wall clock around stream syncs.
///
/// cargo test --release -p gb-cuda --test gdp bench_32_layers -- --ignored --nocapture
#[test]
#[ignore]
fn bench_32_layers() {
    need_gpu!();
    const LAYERS: usize = 32;
    let mut rng = Rng(0x6764_7bbb);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let st = &ctx.st;
    let start = HostPools::random(&mut rng, LAYERS);

    // decode, 1 row and a verify window of 4 rows
    for rows in [1usize, 4] {
        let inp = Inp::random(&mut rng, rows);
        let x = DevInp::new(&inp);
        let batches: Vec<BatchBuf> = (0..LAYERS).map(|l| BatchBuf::with_pool_slots(&[rows], &[l], LAYERS).unwrap()).collect();
        let mut pools = DevPools::new(&start);
        let mut recs: Vec<Record> = (0..LAYERS).map(|_| Record::alloc(rows).unwrap()).collect();
        let mut prev: Vec<Record> = (0..LAYERS).map(|_| Record::alloc(rows).unwrap()).collect();
        let mut o = DevBuf::zeroed(rows * OUT_DIM * 2).unwrap();
        let (row0, owed_len, keep) = (dev_i32(&[0]), dev_i32(&[1]), dev_i32(&[1]));
        for l in 0..LAYERS {
            pre(st, &x.view(), &ctx.weights(), &pools.conv, &batches[l].view(), &mut prev[l]).unwrap();
        }
        let pre_s = timed(st, 50, |_| {
            for l in 0..LAYERS {
                pre(st, &x.view(), &ctx.weights(), &pools.conv, &batches[l].view(), &mut recs[l]).unwrap();
            }
        });
        for tile in [WindowTile::Rows2, WindowTile::Rows4, WindowTile::Rows8] {
            let s = timed(st, 50, |_| {
                for l in 0..LAYERS {
                    window_tiled(st, &recs[l], &pools.s, &batches[l].view(), &mut o, tile).unwrap();
                }
            });
            eprintln!(
                "decode {rows} row(s), {LAYERS} layers | window {tile:?}: {:.1} us ({:.2} us/layer)",
                s * 1e6,
                s * 1e6 / LAYERS as f64
            );
        }
        let owed_s = timed(st, 50, |_| {
            for l in 0..LAYERS {
                let owed = Owed { rec: &prev[l], row0: &row0, len: &owed_len, keep: &keep };
                window_owed(st, &recs[l], &owed, &mut pools.s, &batches[l].view(), &mut o).unwrap();
            }
        });
        let commit_s = timed(st, 50, |_| {
            for l in 0..LAYERS {
                commit_state(st, &recs[l], &mut pools.s, &batches[l].view(), &keep).unwrap();
            }
        });
        let conv_s = timed(st, 50, |_| {
            for l in 0..LAYERS {
                commit_conv(st, &x.qkv, &mut pools.conv, &batches[l].view(), &keep).unwrap();
            }
        });
        let full_s = timed(st, 50, |_| {
            for l in 0..LAYERS {
                pre(st, &x.view(), &ctx.weights(), &pools.conv, &batches[l].view(), &mut recs[l]).unwrap();
                let owed = Owed { rec: &prev[l], row0: &row0, len: &owed_len, keep: &keep };
                window_owed(st, &recs[l], &owed, &mut pools.s, &batches[l].view(), &mut o).unwrap();
                commit_conv(st, &x.qkv, &mut pools.conv, &batches[l].view(), &keep).unwrap();
            }
        });
        eprintln!(
            "decode {rows} row(s), {LAYERS} layers | pre {:.1} us | window+owed commit {:.1} us | commit_state {:.1} us | commit_conv {:.1} us | pre + window_owed + commit_conv {:.1} us ({:.2} us/layer)",
            pre_s * 1e6,
            owed_s * 1e6,
            commit_s * 1e6,
            conv_s * 1e6,
            full_s * 1e6,
            full_s * 1e6 / LAYERS as f64
        );
    }

    // prefill
    for rows in [1024usize, 4096] {
        let inp = Inp::random(&mut rng, rows);
        let x = DevInp::new(&inp);
        let batches: Vec<BatchBuf> = (0..LAYERS).map(|l| BatchBuf::with_pool_slots(&[rows], &[l], LAYERS).unwrap()).collect();
        let mut pools = DevPools::new(&start);
        let mut ws = DevBuf::zeroed(prefill_workspace_bytes(rows)).unwrap();
        let mut o = DevBuf::zeroed(rows * OUT_DIM * 2).unwrap();
        let mut rec = Record::alloc(rows).unwrap();
        let pre_s = timed(st, 3, |_| {
            for b in &batches {
                pre(st, &x.view(), &ctx.weights(), &pools.conv, &b.view(), &mut rec).unwrap();
            }
        });
        for tile in ChainTile::ALL {
            let s = timed(st, 3, |_| {
                for b in &batches {
                    prefill_tiled(st, &x.view(), &ctx.weights(), &mut pools.s, &mut pools.conv, &b.view(), &mut ws, &mut o, tile)
                        .unwrap();
                }
            });
            eprintln!(
                "prefill {rows} rows, {LAYERS} layers, {tile:?}: {:.2} ms ({:.3} ms/layer, {:.0} rows/s through all layers) | of which pre {:.2} ms | workspace {:.1} MiB",
                s * 1e3,
                s * 1e3 / LAYERS as f64,
                rows as f64 / s,
                pre_s * 1e3,
                prefill_workspace_bytes(rows) as f64 / (1 << 20) as f64
            );
        }
    }
}

/// One GDP layer's prefill at depth, the way the engine runs it (4096-row slices, one after another on one state): 4096,
/// 32768 and 262144 rows, for every chain tile, split into the prep and the chain + conv commit; and one 32768-row call
/// (the time does not depend on the slicing). Then the same with 64-row slices, whose record stays in cache. The same
/// random rows are reused for every slice: the kernels' time does not depend on the values. Kernel time only (no
/// projections), wall clock around stream syncs, median of 3.
///
/// cargo test --release -p gb-cuda --test gdp bench_prefill_depth -- --ignored --nocapture
#[test]
#[ignore]
fn bench_prefill_depth() {
    need_gpu!();
    // 64-row slices keep the whole record in cache: the difference to 4096-row slices is what memory traffic costs
    for slice in [4096usize, 64] {
        prefill_depth_at(slice);
    }
}

fn prefill_depth_at(slice: usize) {
    let mut rng = Rng(0x6764_7ddd);
    let ctx = Ctx::new(Weights::random(&mut rng));
    let st = &ctx.st;
    let inp = Inp::random(&mut rng, slice);
    let x = DevInp::new(&inp);
    let batch = BatchBuf::new(&[slice], &[0]).unwrap();
    let mut pools = DevPools::new(&HostPools::random(&mut rng, 1));
    let mut ws = DevBuf::zeroed(prefill_workspace_bytes(slice)).unwrap();
    let mut o = DevBuf::zeroed(slice * OUT_DIM * 2).unwrap();
    let mut rec = Record::alloc(slice).unwrap();
    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let pre_s = median(
        (0..5)
            .map(|_| {
                st.sync().unwrap();
                let t0 = Instant::now();
                pre(st, &x.view(), &ctx.weights(), &pools.conv, &batch.view(), &mut rec).unwrap();
                st.sync().unwrap();
                t0.elapsed().as_secs_f64()
            })
            .collect(),
    );
    eprintln!("prep of {slice} rows: {:.3} ms", pre_s * 1e3);
    for tile in ChainTile::ALL {
        let mut line = format!("{tile:?}:");
        for total in [4096usize, 32768, 262144] {
            let s = median(
                (0..3)
                    .map(|_| {
                        st.sync().unwrap();
                        let t0 = Instant::now();
                        for _ in 0..total / slice {
                            prefill_tiled(
                                st,
                                &x.view(),
                                &ctx.weights(),
                                &mut pools.s,
                                &mut pools.conv,
                                &batch.view(),
                                &mut ws,
                                &mut o,
                                tile,
                            )
                            .unwrap();
                        }
                        st.sync().unwrap();
                        t0.elapsed().as_secs_f64()
                    })
                    .collect(),
            );
            line += &format!(
                " {total} rows {:.2} ms ({:.3} us/row; chain + conv commit {:.3} us/row);",
                s * 1e3,
                s * 1e6 / total as f64,
                (s / (total / slice) as f64 - pre_s) * 1e6 / slice as f64
            );
        }
        eprintln!("{line}");
    }
    // one call of 32768 rows
    let big = 32768usize;
    let reps = big / slice;
    let cat = Inp::concat(&vec![inp.clone(); reps]);
    let xb = DevInp::new(&cat);
    let bb = BatchBuf::new(&[big], &[0]).unwrap();
    let mut wsb = DevBuf::zeroed(prefill_workspace_bytes(big)).unwrap();
    let mut ob = DevBuf::zeroed(big * OUT_DIM * 2).unwrap();
    for tile in [ChainTile::Rows32T8, ChainTile::Rows64] {
        let s = median(
            (0..3)
                .map(|_| {
                    st.sync().unwrap();
                    let t0 = Instant::now();
                    prefill_tiled(
                        st,
                        &xb.view(),
                        &ctx.weights(),
                        &mut pools.s,
                        &mut pools.conv,
                        &bb.view(),
                        &mut wsb,
                        &mut ob,
                        tile,
                    )
                    .unwrap();
                    st.sync().unwrap();
                    t0.elapsed().as_secs_f64()
                })
                .collect(),
        );
        eprintln!(
            "{tile:?}: one call of {big} rows {:.2} ms ({:.3} us/row), workspace {:.2} GiB",
            s * 1e3,
            s * 1e6 / big as f64,
            prefill_workspace_bytes(big) as f64 / (1u64 << 30) as f64
        );
    }
    let finite = pools.host().s.iter().all(|x| x.is_finite());
    eprintln!("state finite after the runs: {finite}");
}
