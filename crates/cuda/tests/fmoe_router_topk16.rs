//! FrostMoE decode router at `rows x (top_k + 1)` entries, up to and past its shared-memory capacity.
//!
//! `route_kernel` (csrc/fmoe.cu) keeps six per-entry arrays in static shared memory, each `ROUTE_EMAX = 64 * 11 + 64 = 768` entries,
//! and indexes them by `row * (top_k + 1) + k`. A route past that capacity runs `route_spill_kernel` instead, which keeps the same six
//! arrays in the workspace's spill region. Before the spill route existed, a top-16 model with a shared expert (17 entries a row)
//! indexed past the arrays from 46 rows (46 x 17 = 782) and returned wrong picks or faulted. The shapes that ship today stop at
//! 64 x 11 = 704.
//!
//! Each case runs `fmoe::forward` on a small synthetic layer, reads the route the kernel left at the head of the workspace
//! (the `Route` layout of csrc/fmoe.cu) and compares every row's picks and weights with a host router in f64: top-k by (logit DESC,
//! index ASC), weights = softmax over the picked logits, the shared expert last with sigmoid(gate). Cases at or below 768 entries
//! and past it must match alike, and a canary after the workspace is checked too. The spilled route is also compared bit for bit
//! with the shared-memory route in `fmoe_route_spill.rs`.
//!
//! The decode entry refuses more than 64 rows, so the 128-row cases run `fmoe::prefill`, whose router writes straight into
//! argument-sized workspace tables (mirrored here from `p_layout`).
//!
//! `cargo test --release -p gb-cuda --test fmoe_router_topk16 -- --nocapture`. The refusals that need no device at all are in
//! `moe_launcher_limits.rs`.
#![cfg(not(gb_no_cuda))]
mod common;
use common::{exl3_synth::synth_group, Rng};
use gb_cuda::{fmoe, fn_moe, DevBuf, Stream};
use gb_exl3::f16::f64_to_f16;
use gb_exl3::Codebook;

const H: usize = 256;
const I: usize = 128;
const NE: usize = 64;
const KC: usize = 2;
const BITS: usize = 4;
const CANARY: usize = 4096;
const CANARY_BYTE: u8 = 0xA5;
/// `ROUTE_EMAX` of csrc/fmoe.cu.
const ROUTE_EMAX: usize = 64 * 11 + 64;
/// `PT` of csrc/fmoe.cu (tokens a prefill tile), for the mirror of `p_layout`.
const PREFILL_PT: usize = 80;

fn gpu() -> Option<Stream> {
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return None;
    }
    gb_cuda::rt::init_context().ok()?;
    Stream::new().ok()
}
fn bf(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn bff(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// A synthetic packed layer: `NE` routed experts and the shared one, every matrix `BITS` bits.
struct Layer {
    _keep: Vec<DevBuf>,
    tab: [DevBuf; 9],
    kt: DevBuf,
}
impl Layer {
    fn new() -> Self {
        let mut keep = Vec::new();
        let mut tables = Vec::new();
        for p in 0..3 {
            let (k, n) = if p == 2 { (I, H) } else { (H, I) };
            let groups: Vec<_> =
                (0..NE + 1).map(|e| synth_group(k, n, BITS, Codebook::Mul1, 0x7016 + (p * 1000 + e) as u64)).collect();
            for kind in 0..3 {
                let mut ptrs = Vec::new();
                for g in &groups {
                    let b = match kind {
                        0 => DevBuf::from_slice(&g.trellis).unwrap(),
                        1 => DevBuf::from_slice(&g.suh.iter().map(|x| f64_to_f16(*x)).collect::<Vec<_>>()).unwrap(),
                        _ => DevBuf::from_slice(&g.svh.iter().map(|x| f64_to_f16(*x)).collect::<Vec<_>>()).unwrap(),
                    };
                    ptrs.push(b.ptr() as u64);
                    keep.push(b);
                }
                tables.push(DevBuf::from_slice(&ptrs).unwrap());
            }
        }
        let kt = DevBuf::from_slice(&vec![(2 * BITS) as i32; (NE + 1) * 3]).unwrap();
        Layer { _keep: keep, tab: tables.try_into().ok().unwrap(), kt }
    }
    fn tables(&self) -> fn_moe::ExpertTables<'_> {
        let a = &self.tab;
        fn_moe::ExpertTables {
            g_t: &a[0],
            g_su: &a[1],
            g_sv: &a[2],
            u_t: &a[3],
            u_su: &a[4],
            u_sv: &a[5],
            d_t: &a[6],
            d_su: &a[7],
            d_sv: &a[8],
            ktab: &self.kt,
        }
    }
}

struct Inputs {
    x: Vec<u16>,
    logits: Vec<u16>,
    sg: Vec<u16>,
}
fn inputs(rows: usize) -> Inputs {
    let mut r = Rng(0x16_0045_0046);
    Inputs {
        x: (0..rows * H).map(|_| bf(r.uniform(-0.2, 0.2))).collect(),
        logits: (0..rows * NE).map(|_| bf(r.uniform(-2., 2.))).collect(),
        sg: (0..rows).map(|_| bf(r.uniform(-1., 1.))).collect(),
    }
}

/// The host router in f64: per row `top_k` (expert, weight) pairs in pick order, then (NE, sigmoid(gate)).
fn host_route(inp: &Inputs, t: usize, top_k: usize) -> Vec<(usize, f64)> {
    let mut want = Vec::with_capacity(t * (top_k + 1));
    for row in 0..t {
        let l: Vec<f64> = (0..NE).map(|e| f64::from(bff(inp.logits[row * NE + e]))).collect();
        let mut idx: Vec<usize> = (0..NE).collect();
        idx.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap().then(a.cmp(&b)));
        let top = l[idx[0]];
        let den: f64 = idx[..top_k].iter().map(|&i| (l[i] - top).exp()).sum();
        want.extend(idx[..top_k].iter().map(|&i| (i, (l[i] - top).exp() / den)));
        want.push((NE, 1. / (1. + (-f64::from(bff(inp.sg[row]))).exp())));
    }
    want
}

/// What a comparison of a device route with the host route found.
#[derive(Default, Debug)]
struct Diff {
    structure: Vec<String>,
    picks: usize,
    weights: usize,
    rows: Vec<usize>,
}
impl Diff {
    fn clean(&self) -> bool {
        self.structure.is_empty() && self.picks == 0 && self.weights == 0
    }
}
fn compare(got: &[(i64, f32)], want: &[(usize, f64)], kt: usize, d: &mut Diff) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let pick = g.0 != w.0 as i64;
        let weight = !((f64::from(g.1) - w.1).abs() < 5e-6);
        d.picks += pick as usize;
        d.weights += weight as usize;
        if (pick || weight) && d.rows.last() != Some(&(i / kt)) {
            d.rows.push(i / kt);
        }
    }
}
fn workspace_with_canary(bytes: usize) -> DevBuf {
    let mut host = vec![0u8; bytes + CANARY];
    host[bytes..].fill(CANARY_BYTE);
    DevBuf::from_slice(&host).unwrap()
}
fn canary_intact(ws: &DevBuf, bytes: usize) -> bool {
    let mut tail = vec![0u8; CANARY];
    ws.download_range(bytes, &mut tail).unwrap();
    tail.iter().all(|b| *b == CANARY_BYTE)
}

/// One `fmoe::forward` call of `t` rows at `top_k`, its route compared with the host's.
fn decode_once(layer: &Layer, inp: &Inputs, t: usize, top_k: usize, st: &Stream) -> Diff {
    let kt = top_k + 1;
    let (e, emax) = (t * kt, 64 * kt);
    let x = DevBuf::from_slice(&inp.x[..t * H]).unwrap();
    let logits = DevBuf::from_slice(&inp.logits[..t * NE]).unwrap();
    let sg = DevBuf::from_slice(&inp.sg[..t]).unwrap();
    let shape = fmoe::Shape { t, ne: NE, top_k, h: H, i: I, kc: KC, max_tokens: 64 };
    let bytes = fmoe::workspace_bytes(64, top_k, H, I, KC);
    assert!(bytes >= (4 + 6 * emax) * 4, "workspace of {bytes} bytes is smaller than its route");
    let mut ws = workspace_with_canary(bytes);
    let mut out = DevBuf::zeroed(t * H * 2).unwrap();
    let mut d = Diff::default();
    let launched = fmoe::forward(
        &x,
        &logits,
        fmoe::LogitsDtype::Bf16,
        &sg,
        &layer.tables(),
        &mut out,
        shape,
        None,
        fmoe::SwigluLimit::default(),
        &mut ws,
        st,
    );
    if let Err(err) = launched {
        d.structure.push(format!("forward refused or failed at launch: {err:?}"));
        return d;
    }
    if let Err(err) = st.sync() {
        d.structure.push(format!("CUDA error at sync (a kernel faulted): {err:?}"));
        return d;
    }
    // Route (csrc/fmoe.cu `route_view`): hdr[4] | g_exp | g_ntok | g_off | s_tok | s_w (f32) | e_slot, each [emax] 32-bit words.
    let mut words = vec![0i32; 4 + 6 * emax];
    ws.download_range(0, &mut words).unwrap();
    let (hdr, body) = words.split_at(4);
    let part = |n: usize| &body[n * emax..(n + 1) * emax];
    let (g_exp, g_ntok, g_off, s_tok, s_w, e_slot) = (part(0), part(1), part(2), part(3), part(4), part(5));
    let groups = hdr[0];
    if hdr[1] != e as i32 || hdr[2] != t as i32 || hdr[3] != kt as i32 {
        d.structure.push(format!("header {hdr:?}, want entries {e}, rows {t}, entries a row {kt}"));
    }
    if groups < 1 || groups as usize > e {
        d.structure.push(format!("{groups} groups for {e} entries"));
    }
    let groups = groups.clamp(0, emax as i32) as usize;
    let mut seen = vec![false; e];
    let mut got = Vec::with_capacity(e);
    let (mut bad_slot, mut bad_tok, mut no_group) = (0usize, 0usize, 0usize);
    for i in 0..e {
        let slot = e_slot[i];
        if slot < 0 || slot as usize >= e || std::mem::replace(&mut seen[slot as usize], true) {
            bad_slot += 1;
            got.push((-1, f32::NAN));
            continue;
        }
        let slot = slot as usize;
        bad_tok += (s_tok[slot] != (i / kt) as i32) as usize;
        let group = (0..groups).find(|&g| {
            let (off, n) = (g_off[g], g_ntok[g]);
            (1..=8).contains(&n) && off >= 0 && slot as i32 >= off && (slot as i32) < off + n
        });
        no_group += group.is_none() as usize;
        got.push((group.map_or(-1, |g| i64::from(g_exp[g])), f32::from_bits(s_w[slot] as u32)));
    }
    if bad_slot + bad_tok + no_group > 0 {
        d.structure.push(format!(
            "{bad_slot} entries with an out-of-range or repeated slot, {bad_tok} slots naming the wrong row, {no_group} slots in no group"
        ));
    }
    if !canary_intact(&ws, bytes) {
        d.structure.push("the canary after the workspace changed".into());
    }
    compare(&got, &host_route(inp, t, top_k), kt, &mut d);
    d
}

/// Three independent calls (an overrun here is a race between warps, so one clean call proves little), every one reported.
fn decode_case(t: usize, top_k: usize) {
    let Some(st) = gpu() else { return };
    let layer = Layer::new();
    let inp = inputs(64);
    let e = t * (top_k + 1);
    let mut failed = 0;
    for rep in 0..3 {
        let d = decode_once(&layer, &inp, t, top_k, &st);
        eprintln!(
            "decode rows {t} top_k {top_k} entries {e} (capacity {ROUTE_EMAX}) call {rep}: {} wrong picks, {} wrong weights, rows affected {} (first {:?}), structure {:?}",
            d.picks,
            d.weights,
            d.rows.len(),
            d.rows.first(),
            d.structure
        );
        failed += !d.clean() as usize;
        // a faulted kernel leaves the context unusable: nothing more can run in this process
        assert!(
            !d.structure.iter().any(|s| s.contains("CUDA error")),
            "decode at rows {t}, top_k {top_k} ({e} entries, shared-memory capacity {ROUTE_EMAX}) faulted a kernel on call {rep}: {:?}",
            d.structure
        );
    }
    assert_eq!(
        failed, 0,
        "decode route at rows {t}, top_k {top_k} ({e} entries, shared-memory capacity {ROUTE_EMAX}) differs from the host route in {failed} of 3 calls"
    );
}

fn al256(v: usize) -> usize {
    (v + 255) & !255
}

/// One `fmoe::prefill` call of `t` rows at `top_k` (workspace for `t` rows), its route tables compared with the host's.
fn prefill_case(t: usize, top_k: usize) {
    let Some(st) = gpu() else { return };
    let layer = Layer::new();
    let inp = inputs(t);
    let kt = top_k + 1;
    let (e, nex) = (t * kt, NE + 1);
    let x = DevBuf::from_slice(&inp.x).unwrap();
    let logits = DevBuf::from_slice(&inp.logits).unwrap();
    let sg = DevBuf::from_slice(&inp.sg).unwrap();
    let shape = fmoe::Shape { t, ne: NE, top_k, h: H, i: I, kc: KC, max_tokens: t };
    let bytes = fmoe::prefill_workspace_bytes(t, top_k, NE, H, I);
    // `p_layout` of csrc/fmoe.cu: hdr | cnt, cur, eoff [nex] | t_exp, t_p0, t_n [tiles] | ent_exp [e] | ent_w [e] | ..., parts 256-aligned.
    let tiles = e.min(e.div_ceil(PREFILL_PT) + nex);
    let ent_exp_at = al256(16) + 3 * al256(nex * 4) + 3 * al256(tiles * 4);
    let ent_w_at = ent_exp_at + al256(e * 4);
    assert!(bytes >= ent_w_at + e * 4, "prefill workspace of {bytes} bytes is smaller than its route tables");
    let mut ws = workspace_with_canary(bytes);
    let mut out = DevBuf::zeroed(t * H * 2).unwrap();
    fmoe::prefill(
        &x,
        &logits,
        fmoe::LogitsDtype::Bf16,
        &sg,
        &layer.tables(),
        &mut out,
        shape,
        None,
        fmoe::SwigluLimit::default(),
        &mut ws,
        &st,
    )
    .unwrap();
    st.sync().unwrap();
    let (mut sel, mut wts) = (vec![0i32; e], vec![0f32; e]);
    ws.download_range(ent_exp_at, &mut sel).unwrap();
    ws.download_range(ent_w_at, &mut wts).unwrap();
    let got: Vec<(i64, f32)> = sel.iter().zip(&wts).map(|(s, w)| (i64::from(*s), *w)).collect();
    let mut d = Diff::default();
    compare(&got, &host_route(&inp, t, top_k), kt, &mut d);
    if !canary_intact(&ws, bytes) {
        d.structure.push("the canary after the workspace changed".into());
    }
    eprintln!(
        "prefill rows {t} top_k {top_k} entries {e}: {} wrong picks, {} wrong weights, rows affected {}, structure {:?}",
        d.picks,
        d.weights,
        d.rows.len(),
        d.structure
    );
    assert!(d.clean(), "prefill route at rows {t}, top_k {top_k} differs from the host route");
}

// Controls: shapes at or below 768 entries.
#[test]
fn decode_top5_rows64_384_entries() {
    decode_case(64, 5);
}
#[test]
fn decode_top6_rows64_448_entries() {
    decode_case(64, 6);
}
#[test]
fn decode_top11_rows64_768_entries() {
    decode_case(64, 11);
}
#[test]
fn decode_top12_rows59_767_entries() {
    decode_case(59, 12);
}
#[test]
fn decode_top16_rows45_765_entries() {
    decode_case(45, 16);
}
// Past the capacity: the route spills to the workspace (route_spill_kernel) and must match the host router like the cases above.
#[test]
fn decode_top12_rows60_780_entries_spills() {
    decode_case(60, 12);
}
#[test]
fn decode_top16_rows46_782_entries_spills() {
    decode_case(46, 16);
}
#[test]
fn decode_top16_rows64_1088_entries_spills() {
    decode_case(64, 16);
}

/// The decode entry takes at most 64 rows: 128 is refused before any launch, whatever the workspace was sized for.
#[test]
fn decode_rows128_is_refused() {
    let Some(st) = gpu() else { return };
    let layer = Layer::new();
    let inp = inputs(128);
    for top_k in [5usize, 16] {
        let x = DevBuf::from_slice(&inp.x).unwrap();
        let logits = DevBuf::from_slice(&inp.logits).unwrap();
        let sg = DevBuf::from_slice(&inp.sg).unwrap();
        let shape = fmoe::Shape { t: 128, ne: NE, top_k, h: H, i: I, kc: KC, max_tokens: 128 };
        let mut ws = fmoe::workspace(128, top_k, H, I, KC).unwrap();
        let mut out = DevBuf::zeroed(128 * H * 2).unwrap();
        let r = fmoe::forward(
            &x,
            &logits,
            fmoe::LogitsDtype::Bf16,
            &sg,
            &layer.tables(),
            &mut out,
            shape,
            None,
            fmoe::SwigluLimit::default(),
            &mut ws,
            &st,
        );
        eprintln!("decode rows 128 top_k {top_k}: {r:?}");
        assert_eq!(r.err().map(|e| e.0), Some(1), "128 decode rows at top_k {top_k} must be refused as an invalid value");
    }
}

#[test]
fn prefill_top5_rows128() {
    prefill_case(128, 5);
}
#[test]
fn prefill_top16_rows45() {
    prefill_case(45, 16);
}
#[test]
fn prefill_top16_rows46() {
    prefill_case(46, 16);
}
#[test]
fn prefill_top16_rows64() {
    prefill_case(64, 16);
}
#[test]
fn prefill_top16_rows128_2176_entries() {
    prefill_case(128, 16);
}
