//! Spilled decode routes: a route past the shared-memory capacity runs over the workspace's spill region, bit for bit.
//!
//! `fmoe_run` (csrc/fmoe.cu) routes a call whose `rows x (top_k + shared)` entries exceed `ROUTE_EMAX` (768) with
//! `route_spill_kernel`: the same softmax and group-limited routers, with the six per-entry arrays in the workspace's spill region
//! instead of static shared memory. Each case is a call of 780 to 1,088 entries (`fmoe::routes_in_spill`), run three times on the
//! device and checked three ways:
//! * the route structure is valid (the header, every entry's slot, every slot in a group) and the canary after the workspace is intact;
//! * the spilled route and output agree bit for bit with the same rows routed by the shared-memory kernels, in calls of at most
//!   `768 / (top_k + 1)` rows each (the reference is the shared-memory path itself, not a host computation);
//! * the softmax route also matches the f64 host router (picks exact, weights within 5e-6), as `fmoe_router_topk16.rs` does.
//!
//! `cargo test --release -p gb-cuda --test fmoe_route_spill -- --nocapture`
#![cfg(not(gb_no_cuda))]
mod common;
use common::{exl3_synth::synth_group, Rng};
use gb_cuda::{fmoe, fn_moe, DevBuf, Stream};
use gb_exl3::f16::f64_to_f16;
use gb_exl3::Codebook;

const H: usize = 256;
const I: usize = 128;
const KC: usize = 2;
const BITS: usize = 4;
const MAX_TOKENS: usize = 64;
const CANARY: usize = 4096;
const CANARY_BYTE: u8 = 0xA5;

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

/// The router of a case: the legacy top-k softmax over 64 experts, or the group-limited noaux_tc router over 128 experts in
/// two groups of 64, one group selected.
#[derive(Clone, Copy, Debug)]
enum Router {
    Softmax,
    Group,
}

impl Router {
    fn experts(self) -> usize {
        match self {
            Router::Softmax => 64,
            Router::Group => 128,
        }
    }
}

/// A synthetic packed layer over `ne` routed experts and the shared one, every matrix `BITS` bits (as `fmoe_router_topk16.rs`).
struct Layer {
    _keep: Vec<DevBuf>,
    tab: [DevBuf; 9],
    kt: DevBuf,
}

impl Layer {
    fn new(ne: usize) -> Self {
        let mut keep = Vec::new();
        let mut tables = Vec::new();
        for p in 0..3 {
            let (k, n) = if p == 2 { (I, H) } else { (H, I) };
            let groups: Vec<_> =
                (0..ne + 1).map(|e| synth_group(k, n, BITS, Codebook::Mul1, 0x5917 + (p * 1000 + e) as u64)).collect();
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
        let kt = DevBuf::from_slice(&vec![(2 * BITS) as i32; (ne + 1) * 3]).unwrap();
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

/// Activations, router logits, shared-gate logits and group biases for `rows` rows, generated once so every call sees the same data.
struct Inputs {
    x: Vec<u16>,
    logits: Vec<u16>,
    sg: Vec<u16>,
    bias: Vec<f32>,
}

fn inputs(rows: usize, ne: usize) -> Inputs {
    let mut r = Rng(0x5917_0F0E_0D0C);
    Inputs {
        x: (0..rows * H).map(|_| bf(r.uniform(-0.2, 0.2))).collect(),
        logits: (0..rows * ne).map(|_| bf(r.uniform(-2., 2.))).collect(),
        sg: (0..rows).map(|_| bf(r.uniform(-1., 1.))).collect(),
        bias: (0..ne).map(|_| r.uniform(-0.5, 0.5)).collect(),
    }
}

/// The host softmax router in f64 (as `fmoe_router_topk16.rs`): per row `top_k` (expert, weight) pairs in pick order, then (ne, sigmoid(gate)).
fn host_softmax(inp: &Inputs, ne: usize, t: usize, top_k: usize) -> Vec<(usize, f64)> {
    let mut want = Vec::with_capacity(t * (top_k + 1));
    for row in 0..t {
        let l: Vec<f64> = (0..ne).map(|e| f64::from(bff(inp.logits[row * ne + e]))).collect();
        let mut idx: Vec<usize> = (0..ne).collect();
        idx.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap().then(a.cmp(&b)));
        let top = l[idx[0]];
        let den: f64 = idx[..top_k].iter().map(|&i| (l[i] - top).exp()).sum();
        want.extend(idx[..top_k].iter().map(|&i| (i, (l[i] - top).exp() / den)));
        want.push((ne, 1. / (1. + (-f64::from(bff(inp.sg[row]))).exp())));
    }
    want
}

/// What one `fmoe::forward` call left: the route entry by entry (`top_k + 1` a row, row-major) as (expert, weight bits), the
/// output as bf16 bits, and what the structure and canary checks found.
#[derive(Default)]
struct Launch {
    entries: Vec<(i64, u32)>,
    out: Vec<u16>,
    structure: Vec<String>,
    canary_ok: bool,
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

/// One `fmoe::forward` call over `rows` of the inputs, with the workspace sized for `MAX_TOKENS` rows as the launchers take it.
fn launch(
    layer: &Layer,
    inp: &Inputs,
    rows: std::ops::Range<usize>,
    ne: usize,
    top_k: usize,
    router: Router,
    st: &Stream,
) -> Launch {
    let (row0, t) = (rows.start, rows.len());
    let kt = top_k + 1;
    let e = t * kt;
    let emax = MAX_TOKENS * kt;
    let mut got = Launch::default();
    let x = DevBuf::from_slice(&inp.x[row0 * H..(row0 + t) * H]).unwrap();
    let logits = DevBuf::from_slice(&inp.logits[row0 * ne..(row0 + t) * ne]).unwrap();
    let sg = DevBuf::from_slice(&inp.sg[row0..row0 + t]).unwrap();
    let bias = match router {
        Router::Softmax => None,
        Router::Group => Some(DevBuf::from_slice(&inp.bias[..]).unwrap()),
    };
    let gr = bias.as_ref().map(|b| fmoe::GroupRoute { expert_bias: Some(b), n_group: 2, topk_group: 1, scale: 1.0 });
    let shape = fmoe::Shape { t, ne, top_k, h: H, i: I, kc: KC, max_tokens: MAX_TOKENS };
    let bytes = fmoe::workspace_bytes(MAX_TOKENS, top_k, H, I, KC);
    let mut ws = workspace_with_canary(bytes);
    let mut out = DevBuf::zeroed(t * H * 2).unwrap();
    if let Err(err) = fmoe::forward(
        &x,
        &logits,
        fmoe::LogitsDtype::Bf16,
        &sg,
        &layer.tables(),
        &mut out,
        shape,
        gr,
        fmoe::SwigluLimit::default(),
        &mut ws,
        st,
    ) {
        got.structure.push(format!("forward refused or failed at launch: {err:?}"));
        return got;
    }
    if let Err(err) = st.sync() {
        got.structure.push(format!("CUDA error at sync (a kernel faulted): {err:?}"));
        return got;
    }
    // the route the kernel left at the head of the workspace (`route_view` of csrc/fmoe.cu): hdr[4] | g_exp | g_ntok | g_off |
    // s_tok | s_w (f32) | e_slot, each [emax] 32-bit words
    let mut words = vec![0i32; 4 + 6 * emax];
    ws.download_range(0, &mut words).unwrap();
    let (hdr, body) = words.split_at(4);
    let part = |n: usize| &body[n * emax..(n + 1) * emax];
    let (g_exp, g_ntok, g_off, s_tok, s_w, e_slot) = (part(0), part(1), part(2), part(3), part(4), part(5));
    let groups = hdr[0];
    if hdr[1] != e as i32 || hdr[2] != t as i32 || hdr[3] != kt as i32 {
        got.structure.push(format!("header {hdr:?}, want entries {e}, rows {t}, entries a row {kt}"));
    }
    if groups < 1 || groups as usize > e {
        got.structure.push(format!("{groups} groups for {e} entries"));
    }
    let groups = groups.clamp(0, emax as i32) as usize;
    let mut seen = vec![false; e];
    let (mut bad_slot, mut bad_tok, mut no_group) = (0usize, 0usize, 0usize);
    for i in 0..e {
        let slot = e_slot[i];
        if slot < 0 || slot as usize >= e || std::mem::replace(&mut seen[slot as usize], true) {
            bad_slot += 1;
            got.entries.push((-1, f32::NAN.to_bits()));
            continue;
        }
        let slot = slot as usize;
        bad_tok += (s_tok[slot] != (i / kt) as i32) as usize;
        let group = (0..groups).find(|&g| {
            let (off, n) = (g_off[g], g_ntok[g]);
            (1..=8).contains(&n) && off >= 0 && slot as i32 >= off && (slot as i32) < off + n
        });
        no_group += group.is_none() as usize;
        got.entries.push((group.map_or(-1, |g| i64::from(g_exp[g])), s_w[slot] as u32));
    }
    if bad_slot + bad_tok + no_group > 0 {
        got.structure.push(format!(
            "{bad_slot} entries with an out-of-range or repeated slot, {bad_tok} slots naming the wrong row, {no_group} slots in no group"
        ));
    }
    got.canary_ok = canary_intact(&ws, bytes);
    got.out = vec![0u16; t * H];
    out.download(&mut got.out).unwrap();
    got
}

/// One spilled case: `t` rows at `top_k` over `router`, checked against the shared-memory route of the same rows.
fn spill_case(t: usize, top_k: usize, router: Router) {
    let Some(st) = gpu() else { return };
    let ne = router.experts();
    let kt = top_k + 1;
    let e = t * kt;
    assert!(fmoe::routes_in_spill(t, top_k), "{t} rows at top-{top_k} is {e} entries, not past the shared-memory capacity");
    let chunk = fmoe::ROUTE_SMEM_ENTRIES / kt;
    assert!(!fmoe::routes_in_spill(chunk, top_k), "a reference call of {chunk} rows must route in shared memory");
    let layer = Layer::new(ne);
    let inp = inputs(t, ne);

    // the reference: the same rows in calls the shared-memory kernels take, concatenated in row order
    let mut want_entries = Vec::with_capacity(e);
    let mut want_out = Vec::with_capacity(t * H);
    let mut calls = 0usize;
    for row0 in (0..t).step_by(chunk) {
        let n = chunk.min(t - row0);
        let r = launch(&layer, &inp, row0..row0 + n, ne, top_k, router, &st);
        assert!(
            r.structure.is_empty() && r.canary_ok,
            "shared-memory reference at rows {row0}.. ({router:?}, top-{top_k}): {:?}",
            r.structure
        );
        want_entries.extend(r.entries);
        want_out.extend(r.out);
        calls += 1;
    }
    assert_eq!(want_entries.len(), e, "the reference calls cover every entry");

    let host = matches!(router, Router::Softmax).then(|| host_softmax(&inp, ne, t, top_k));
    for rep in 0..3 {
        let got = launch(&layer, &inp, 0..t, ne, top_k, router, &st);
        assert!(got.structure.is_empty(), "spilled route, {t} rows x top-{top_k} ({router:?}), call {rep}: {:?}", got.structure);
        assert!(got.canary_ok, "the canary after the workspace changed: {t} rows x top-{top_k} ({router:?}), call {rep}");
        let route_diff = got.entries.iter().zip(&want_entries).filter(|(a, b)| a != b).count();
        let out_diff = got.out.iter().zip(&want_out).filter(|(a, b)| a != b).count();
        let (mut picks, mut weights) = (0usize, 0usize);
        if let Some(host) = &host {
            for (g, w) in got.entries.iter().zip(host.iter()) {
                picks += (g.0 != w.0 as i64) as usize;
                weights += !((f64::from(f32::from_bits(g.1)) - w.1).abs() < 5e-6) as usize;
            }
        }
        eprintln!(
            "spilled route {t} rows x top-{top_k} = {e} entries ({router:?}), call {rep}: {route_diff} route entries and {out_diff} \
             output values differ from {calls} shared-memory calls; host router: {picks} picks and {weights} weights off"
        );
        assert_eq!(
            route_diff, 0,
            "{t} rows x top-{top_k} ({router:?}), call {rep}: spilled route entries differ from the shared-memory route"
        );
        assert_eq!(
            out_diff, 0,
            "{t} rows x top-{top_k} ({router:?}), call {rep}: spilled output differs from the shared-memory output"
        );
        assert_eq!(
            (picks, weights),
            (0, 0),
            "{t} rows x top-{top_k} (softmax), call {rep}: the route differs from the host router"
        );
    }
}

// Softmax router: the shapes the shared-memory kernels overran (top-12 and top-16 past 768 entries).
#[test]
fn softmax_rows60_top12_780_entries() {
    spill_case(60, 12, Router::Softmax);
}

#[test]
fn softmax_rows46_top16_782_entries() {
    spill_case(46, 16, Router::Softmax);
}

#[test]
fn softmax_rows48_top16_816_entries() {
    spill_case(48, 16, Router::Softmax);
}

#[test]
fn softmax_rows64_top12_832_entries() {
    spill_case(64, 12, Router::Softmax);
}

#[test]
fn softmax_rows64_top16_1088_entries() {
    spill_case(64, 16, Router::Softmax);
}

// Group router: 128 experts in two groups of 64, one group selected.
#[test]
fn group_rows60_top12_780_entries() {
    spill_case(60, 12, Router::Group);
}

#[test]
fn group_rows46_top16_782_entries() {
    spill_case(46, 16, Router::Group);
}

#[test]
fn group_rows64_top16_1088_entries() {
    spill_case(64, 16, Router::Group);
}
