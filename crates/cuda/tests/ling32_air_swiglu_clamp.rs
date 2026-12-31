//! The Ling-3.2-Air (`BailingMoeV3MLP`) post-SiLU SwiGLU clamp of the Ling MoE kernels (`gb_cuda::ling_fmoe`), both branches:
//! hidden 2560, expert intermediate 768, 8 routed experts of 64 + the shared expert, top-8 group-limited router (n_group 8,
//! topk_group 4, scale 2.5), `moe_kc(2560) = 5`.
//!
//! `post_silu = 0` is the Ling-3.1 pre-SiLU expression (`gate = min(gate, L)`, `up = clamp(up, -L, L)`, `out = silu(gate) * up`);
//! `post_silu = 1` is Ling-3.2's (`gate = min(silu(gate), L)`, `up = clamp(up, -L, L)`, `out = gate * up`). The clamp limit here is
//! 4.0 (the value of Ling-3.2-Air's `expert_swiglu_limit_list` from layer 35) and it binds for this seed: each kernel's output is
//! compared with the clamped host reference (close) and with the unclamped one (far), for the decode kernel
//! (`ling_fmoe::forward`) and the prefill kernel (`ling_fmoe::prefill_with_epilogue`) alike.
//!
//! GPU tests skip when there is no device.
#![cfg(not(gb_no_cuda))]
mod common;

const H: usize = 2560;
const I: usize = 768;
const NE: usize = 512;
const TK: usize = 8;
/// `alloc::moe_kc(2560)`: 2560 / 128 = 20 blocks, 5 divides 20.
const KC: usize = 5;
const N_GROUP: usize = 8;
const TOPK_GROUP: usize = 4;
const SCALE: f32 = 2.5;
/// Ling-3.2-Air's routed expert SwiGLU limit from layer 35 on.
const LIMIT: f32 = 4.0;
const SEED_STRIDE: usize = 1000;

use common::Rng;
use gb_cuda::{fmoe, ling_fmoe, DevBuf, Stream};
use gb_exl3::checkpoint::{Group, LoadedGroup};
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_exl3::{Bits, Codebook};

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
fn dl<T: Copy + Default>(v: &DevBuf, st: &Stream) -> Vec<T> {
    st.sync().unwrap();
    v.to_vec().unwrap()
}
fn f16(v: f64) -> u16 {
    f64_to_f16(v)
}

/// The K2 (twice the bits) of each projection's shared trellis: gate 2, up 3, down 4 (the group route needs NE / n_group == 64, so
/// the expert count is the real Ling-3.2-Air 512; the experts differ by their scales, which keeps the host fixture small).
const K2: [usize; 3] = [2, 3, 4];

const E: usize = NE + 1;

/// One shared packed trellis (the three projections' weights differ only by their per-expert scales).
struct Trellis {
    words: Vec<i16>,
    k: usize,
    n: usize,
    kt: usize,
    nt: usize,
    bits: Bits,
}

/// A deterministic random packed trellis at a half-integer K2 (K2 = 2 * bits; the tile's i16 words are 8 * K2).
fn synth_trellis(k: usize, n: usize, k2: usize, cb: Codebook, seed: u64) -> Trellis {
    let mut r = Rng(seed);
    let words = (k / 16) * (n / 16) * 8 * k2;
    Trellis {
        words: (0..words).map(|_| r.next_u64() as i16).collect(),
        k,
        n,
        kt: k / 16,
        nt: n / 16,
        bits: Bits::from_twice(k2 as u8).unwrap(),
    }
}

struct Owned {
    keep: Vec<DevBuf>,
    tab: [DevBuf; 9],
    kt: DevBuf,
    trel: [Trellis; 3],
    /// Per projection, per expert (the shared expert is entry NE): the input and output sign-vector scales.
    suh: [Vec<Vec<f64>>; 3],
    svh: [Vec<Vec<f64>>; 3],
}

impl Owned {
    fn new() -> Self {
        let shapes = [(H, I), (H, I), (I, H)];
        let trel = std::array::from_fn(|p| synth_trellis(shapes[p].0, shapes[p].1, K2[p], Codebook::Mul1, 0x3132 + p as u64));
        let mut r = Rng(0x51e31_0);
        let scale = |r: &mut Rng, len: usize, base: f64| -> Vec<f64> {
            (0..len)
                .map(|_| {
                    f16_to_f64(f64_to_f16(
                        (if r.next_u64() & 1 == 1 { -base } else { base }) * (0.5 + (r.next_u64() >> 40) as f64 / 16777216.0),
                    ))
                })
                .collect()
        };
        let suh: [Vec<Vec<f64>>; 3] = std::array::from_fn(|p| (0..E).map(|_| scale(&mut r, shapes[p].0, 8.0)).collect());
        let svh: [Vec<Vec<f64>>; 3] = std::array::from_fn(|p| {
            let inv = 1.25 / (shapes[p].0 as f64).sqrt();
            (0..E).map(|_| scale(&mut r, shapes[p].1, inv)).collect()
        });
        let mut keep = Vec::new();
        let mut tables: Vec<DevBuf> = Vec::new();
        // one device copy of each trellis, referenced by every expert's pointer-table entry
        let trel_d: Vec<DevBuf> = trel.iter().map(|tr| DevBuf::from_slice(&tr.words).unwrap()).collect();
        for p in 0..3 {
            for kind in 0..3 {
                let mut ptrs = Vec::with_capacity(E);
                for e in 0..E {
                    let ptr = match kind {
                        0 => trel_d[p].ptr() as u64,
                        1 => {
                            let b = DevBuf::from_slice(&suh[p][e].iter().map(|x| f16(*x)).collect::<Vec<_>>()).unwrap();
                            let p = b.ptr() as u64;
                            keep.push(b);
                            p
                        }
                        _ => {
                            let b = DevBuf::from_slice(&svh[p][e].iter().map(|x| f16(*x)).collect::<Vec<_>>()).unwrap();
                            let p = b.ptr() as u64;
                            keep.push(b);
                            p
                        }
                    };
                    ptrs.push(ptr);
                }
                tables.push(DevBuf::from_slice(&ptrs).unwrap());
            }
        }
        // the shared trellis buffers stay alive for the lifetime of the tables that point at them
        keep.extend(trel_d);
        let tab: [DevBuf; 9] = tables.try_into().ok().unwrap();
        let kt: Vec<i32> = (0..E * 3).map(|i| K2[i % 3] as i32).collect();
        let kt = DevBuf::from_slice(&kt).unwrap();
        Owned { keep, tab, kt, trel, suh, svh }
    }
    fn tables(&self) -> gb_cuda::fn_moe::ExpertTables<'_> {
        let a = &self.tab;
        gb_cuda::fn_moe::ExpertTables {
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
    bias: Vec<f32>,
}

/// The field of an extreme token scale so the projected gate/up values regularly exceed the 4.0 clamp.
fn inputs() -> Inputs {
    let mut r = Rng(0x51e32);
    Inputs {
        x: (0..96 * H).map(|_| bf(r.uniform(-2.0, 2.0))).collect(),
        logits: (0..96 * NE).map(|_| bf(r.uniform(-2.0, 2.0))).collect(),
        sg: (0..96).map(|_| bf(r.uniform(-1.0, 1.0))).collect(),
        bias: (0..NE).map(|_| r.uniform(-0.5, 0.5)).collect(),
    }
}

/// The router on the CPU in the kernel's exact semantics: per group the top-2 biased scores summed, the top-k groups by
/// (value DESC, index ASC), top-k over the masked biased scores by (value DESC, index ASC), weights = the unbiased
/// sigmoid scores of the selection divided by their sum + 1e-20 and scaled.
fn cpu_route_group(
    logits: &[f32],
    bias: &[f32],
    tk: usize,
    n_group: usize,
    topk_group: usize,
    scale: f32,
) -> (Vec<usize>, Vec<f64>) {
    let ne = logits.len();
    let glen = ne / n_group;
    let mut sc = vec![0f32; ne];
    let mut sb = vec![0f32; ne];
    for e in 0..ne {
        sc[e] = 1.0 / (1.0 + (-logits[e]).exp());
        sb[e] = sc[e] + bias[e];
    }
    let mut gsum = vec![0f32; n_group];
    for g in 0..n_group {
        let (mut t1, mut t2) = (f32::MIN, f32::MIN);
        for j in 0..glen {
            let v = sb[g * glen + j];
            if v > t1 {
                t2 = t1;
                t1 = v;
            } else if v > t2 {
                t2 = v;
            }
        }
        gsum[g] = t1 + t2;
    }
    let mut order: Vec<usize> = (0..n_group).collect();
    order.sort_by(|&a, &b| gsum[b].partial_cmp(&gsum[a]).unwrap().then(a.cmp(&b)));
    let sel_g: std::collections::HashSet<usize> = order[..topk_group].iter().copied().collect();
    let mut masked = vec![f32::NEG_INFINITY; ne];
    for e in 0..ne {
        if sel_g.contains(&(e / glen)) {
            masked[e] = sb[e];
        }
    }
    let mut all: Vec<usize> = (0..ne).collect();
    all.sort_by(|&a, &b| masked[b].partial_cmp(&masked[a]).unwrap().then(a.cmp(&b)));
    let sel: Vec<usize> = all[..tk].to_vec();
    let den: f64 = sel.iter().map(|&i| sc[i] as f64).sum::<f64>() + 1e-20;
    let w = sel.iter().map(|&i| sc[i] as f64 / den * scale as f64).collect();
    (sel, w)
}

fn cpu_projection(o: &Owned, proj: usize, expert: usize, x: &[f64]) -> Vec<f64> {
    let tr = &o.trel[proj];
    let cb = gb_exl3::codebook(Codebook::Mul1);
    gb_exl3::forward(x, 1, &tr.words, tr.kt, tr.nt, tr.bits, &cb, &o.suh[proj][expert], &o.svh[proj][expert], None)
}

/// One row's MoE output on the host with the kernel's arithmetic: the SwiGLU activation is rounded to f16 (the kernel stores
/// the rotated activations in `half`), the projections run on the unpacked weights, and the expert outputs are weighted and
/// summed in f32. `post_silu` selects the Ling-3.2 activation (silu before the limit); a limit `<= 0` disables the clamp.
/// `routed` and `shared` are the two lists the pack carries per layer (`SwigluLimit`), never one number for both.
fn cpu_row(
    o: &Owned,
    inp: &Inputs,
    sel: &[usize],
    rw: &[f64],
    shared_w: f64,
    routed: f32,
    shared: f32,
    post_silu: bool,
) -> Vec<f32> {
    let x = inp.x[..H].iter().map(|v| bff(*v) as f64).collect::<Vec<_>>();
    let mut total = vec![0f32; H];
    for slot in 0..TK + 1 {
        let e = if slot < TK { sel[slot] } else { NE };
        let w = if slot < TK { rw[slot] } else { shared_w };
        // the routed experts take `expert_swiglu_limit_list[layer]`, the shared expert `share_expert_swiglu_limit_list[layer]`
        let limit = if slot < TK { routed } else { shared };
        let gate = cpu_projection(o, 0, e, &x);
        let up = cpu_projection(o, 1, e, &x);
        let act = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let (mut g, mut u) = (g, u);
                let l = f64::from(limit);
                let a = if post_silu {
                    // Ling-3.2: gate = min(silu(gate), L), up = clamp(up, -L, L), out = gate * up
                    let mut sl = g / (1.0 + (-g).exp());
                    if l > 0.0 {
                        sl = sl.min(l);
                        u = u.max(-l).min(l);
                    }
                    sl * u
                } else {
                    if l > 0.0 {
                        g = g.min(l);
                        u = u.max(-l).min(l);
                    }
                    g / (1.0 + (-g).exp()) * u
                };
                f16_to_f64(f64_to_f16(a))
            })
            .collect::<Vec<_>>();
        let down = cpu_projection(o, 2, e, &act);
        for j in 0..H {
            total[j] += (down[j] as f32) * w as f32;
        }
    }
    total
}

/// Decode (`t <= 64`) and prefill (`t` up to 96) of the same rows at `post_silu` and the pack's `(routed, shared)` limits:
/// (decode, prefill).
fn run(o: &Owned, inp: &Inputs, t: usize, limits: (f32, f32), post_silu: bool, st: &Stream) -> (Vec<u16>, Vec<u16>) {
    let x = DevBuf::from_slice(&inp.x[..t * H]).unwrap();
    let logits = DevBuf::from_slice(&inp.logits[..t * NE]).unwrap();
    let sg = DevBuf::from_slice(&inp.sg[..t]).unwrap();
    let bias = DevBuf::from_slice(&inp.bias).unwrap();
    let gr = fmoe::GroupRoute { expert_bias: Some(&bias), n_group: N_GROUP, topk_group: TOPK_GROUP, scale: SCALE };
    let limits = fmoe::SwigluLimit { routed: limits.0, shared: limits.1 };
    let shape = fmoe::Shape { t, ne: NE, top_k: TK, h: H, i: I, kc: KC, max_tokens: 96 };
    let mut decode = DevBuf::zeroed(1).unwrap();
    if t <= 64 {
        decode = DevBuf::zeroed(t * H * 2).unwrap();
        let mut ws = DevBuf::zeroed(ling_fmoe::workspace_bytes(96, TK, H, I, KC)).unwrap();
        ling_fmoe::forward(
            &x,
            &logits,
            fmoe::LogitsDtype::Bf16,
            &sg,
            &o.tables(),
            &mut decode,
            shape,
            Some(gr),
            limits,
            post_silu,
            &mut ws,
            st,
        )
        .unwrap();
    }
    let mut prefill = DevBuf::zeroed(t * H * 2).unwrap();
    let mut pws = DevBuf::zeroed(ling_fmoe::prefill_workspace_bytes(96, TK, NE, H, I)).unwrap();
    ling_fmoe::prefill_with_epilogue(
        &x,
        &logits,
        fmoe::LogitsDtype::Bf16,
        Some(&sg),
        &o.tables(),
        &mut prefill,
        shape,
        Some(gr),
        limits,
        post_silu,
        &mut pws,
        st,
        None,
    )
    .unwrap();
    (dl(&decode, st), dl(&prefill, st))
}

fn rel(got: &[u16], want: &[f32]) -> f64 {
    let (e, n) = got
        .iter()
        .zip(want)
        .fold((0f64, 0f64), |(e, n), (&a, &b)| (e + (f64::from(bff(a) - b)).powi(2), n + (f64::from(b)).powi(2)));
    (e / n.max(1e-30)).sqrt()
}

/// The pack's own `(expert_swiglu_limit_list, share_expert_swiglu_limit_list)` pairs of `testdata/ling32_air/config.json`:
/// layers 0-33 carry none (0 means no clamp), layer 34 routes with no clamp and clamps its shared expert at 5, layers 35-39
/// use 4 / 5 and layers 40-41 4 / 7. The routed and the shared list are different for every layer past 33, so a kernel that
/// fed one limit to both lists is caught here.
const PACK_LIMITS: [(f32, f32); 4] = [(0.0, 0.0), (0.0, 5.0), (4.0, 5.0), (4.0, 7.0)];

/// The agreement the kernels keep with the host reference (rel-L2 of one row): every term of the chain is the reference's own
/// arithmetic (f16-rounded SwiGLU activations, the same unpacked projections), so the residual is the bf16 rounding of the
/// output and the reduction order. It is tight on purpose: the two activation branches differ by about 2% where the limit
/// binds, so a 3% bar would let an inverted `post_silu` through.
const CLOSE: f64 = 0.01;

/// The rows of a `got` buffer against the reference of `want` and of the *other* activation branch, and of the same branch with
/// the routed and shared limits swapped.
fn compare_row(got: &[u16], want: &[f32], other: &[f32], swapped: &[f32]) -> (f64, f64, f64) {
    (rel(got, want), rel(got, other), rel(got, swapped))
}

/// Both Ling SwiGLU activation branches on the Ling-3.2-Air shape (H 2560, I 768, 512 experts, top-8, KC 5), decode and
/// prefill, at every limit pair the pack carries.
///
/// Each row is compared with three host references: the branch it ran (`close`), the other branch (`inverted`) and the same
/// branch with the routed and shared limits swapped (`swapped`). The kernel must match the first better than either of the
/// others — an inverted `post_silu` flag or one limit feeding both lists makes the two errors equal, and the strict comparisons
/// fail — and the clamped reference must be closer than the unclamped one where the limit binds. A call of t rows equals the
/// first t rows of a longer one (row invariance).
#[test]
#[ignore]
fn ling32_air_post_silu_swiglu_clamp_both_kernels() {
    let Some(st) = gpu() else { return };
    let o = Owned::new();
    let inp = inputs();
    for post_silu in [true, false] {
        for (routed, shared) in PACK_LIMITS {
            // 8 rows: the prefill baseline; the decode kernel caps T at 64
            let (decode, prefill) = run(&o, &inp, 8, (routed, shared), post_silu, &st);
            for (name, got, rows) in [("decode", decode.as_slice(), 8usize), ("prefill", prefill.as_slice(), 8)] {
                for r in 0..rows {
                    let lr: Vec<f32> = (0..NE).map(|e| bff(inp.logits[r * NE + e])).collect();
                    let (sel, w) = cpu_route_group(&lr, &inp.bias, TK, N_GROUP, TOPK_GROUP, SCALE);
                    let inp_r = Inputs {
                        x: inp.x[r * H..(r + 1) * H].to_vec(),
                        logits: Vec::new(),
                        sg: inp.sg[r..r + 1].to_vec(),
                        bias: Vec::new(),
                    };
                    let sw = 1.0 / (1.0 + (-bff(inp.sg[r])).exp()) as f64;
                    let want = cpu_row(&o, &inp_r, &sel, &w, sw, routed, shared, post_silu);
                    let other = cpu_row(&o, &inp_r, &sel, &w, sw, routed, shared, !post_silu);
                    let swapped = cpu_row(&o, &inp_r, &sel, &w, sw, shared, routed, post_silu);
                    let unclamped = cpu_row(&o, &inp_r, &sel, &w, sw, 0.0, 0.0, post_silu);
                    let row = &got[r * H..(r + 1) * H];
                    let (e_c, e_i, e_s) = compare_row(row, &want, &other, &swapped);
                    eprintln!(
                        "post_silu={post_silu} limits=({routed},{shared}) {name} row {r}: close {e_c:.5}, \
                         other-branch {e_i:.5}, swapped-limits {e_s:.5}"
                    );
                    assert!(e_c < CLOSE, "post_silu={post_silu} limits=({routed},{shared}) {name} row {r}: rel_l2 {e_c}");
                    // `post_silu` inverts the activation where the (routed) limit binds: the kernel must be nearer this branch
                    if routed > 0.0 {
                        assert!(
                            e_i > e_c * 2.0,
                            "post_silu={post_silu} limits=({routed},{shared}) {name} row {r}: the other branch is as close \
                             ({e_i:.5} vs {e_c:.5}), so an inverted `post_silu` would pass"
                        );
                    }
                    // the routed and the shared list are different numbers: fed to one list, the swapped reference is exact
                    if routed != shared {
                        assert!(
                            e_s > e_c * 1.5,
                            "post_silu={post_silu} limits=({routed},{shared}) {name} row {r}: swapping the routed and shared \
                             limits is as close ({e_s:.5} vs {e_c:.5}), so one limit cannot be feeding both lists"
                        );
                    }
                    if routed > 0.0 || shared > 0.0 {
                        let e_u = rel(row, &unclamped);
                        assert!(
                            e_u > e_c * 2.0,
                            "post_silu={post_silu} limits=({routed},{shared}) {name} row {r}: the limit does not bind \
                             (unclamped rel_l2 {e_u:.5})"
                        );
                    }
                }
            }
        }
        // row invariance: the 80-row prefill's first 8 rows are the 8-row prefill's rows, bit for bit
        let (_, prefill) = run(&o, &inp, 8, (LIMIT, LIMIT), post_silu, &st);
        let (_, prefill80) = run(&o, &inp, 80, (LIMIT, LIMIT), post_silu, &st);
        assert_eq!(
            &prefill80[..8 * H],
            &prefill[..8 * H],
            "post_silu={post_silu}: prefill row invariance (8 rows vs the first 8 of 80)"
        );
        // decode row invariance: a one-row call is the first row of the 8-row call
        let (decode, _) = run(&o, &inp, 8, (LIMIT, LIMIT), post_silu, &st);
        let (one, _) = run(&o, &inp, 1, (LIMIT, LIMIT), post_silu, &st);
        assert_eq!(&one[..H], &decode[..H], "post_silu={post_silu}: decode row invariance (1 row vs row 0 of 8)");
    }
    // the two activation branches are different functions when the clamp binds: their outputs differ
    let (d_post, _) = run(&o, &inp, 8, (LIMIT, LIMIT), true, &st);
    let (d_pre, _) = run(&o, &inp, 8, (LIMIT, LIMIT), false, &st);
    let neq = d_post.iter().zip(&d_pre).filter(|(a, b)| a != b).count();
    eprintln!("post_silu branches differ on {neq} of {} decode elements at limit {LIMIT}", d_post.len());
    assert!(
        neq > d_post.len() / 5,
        "the post-SiLU and pre-SiLU branches barely differ ({neq} of {}); the seed does not exercise the clamp",
        d_post.len()
    );
}

/// The router weight matrix that makes the drafter-side router GEMV exact on the host reference: row `e` is the `e`-th unit
/// column (`logits[r][e] = x[r][e]`, every other term zero, so any accumulation order is exact).
fn identity_router() -> Vec<u16> {
    let mut r = vec![0u16; NE * H];
    for e in 0..NE {
        r[e * H + e] = bf(1.0);
    }
    r
}

/// The logits that [`identity_router`] produces for `t` rows, exactly as `bf16_linear_f32` computes them (`x[r][e]`).
fn identity_logits(inp: &Inputs, t: usize) -> Vec<f32> {
    (0..t * NE).map(|i| bff(inp.x[(i / NE) * H + i % NE])).collect()
}

/// The model's decode path: `ling_fmoe::forward_with_router` computes the logits from the router matrix itself and runs the
/// route, instead of taking logits the caller computed (`ling_fmoe::forward`, which the other tests pin). At the Air width the
/// router GEMV is the unfused `bf16_linear_f32` path, and the result must be the bits of `forward` on the same logits, on both
/// activation branches and with different routed and shared limits.
#[test]
#[ignore]
fn ling32_air_forward_with_router_decodes_the_same_moe() {
    let Some(st) = gpu() else { return };
    let o = Owned::new();
    let inp = inputs();
    let router = DevBuf::from_slice(&identity_router()).unwrap();
    let bias = DevBuf::from_slice(&inp.bias).unwrap();
    for t in [1usize, 4, 8] {
        for post_silu in [true, false] {
            for (routed, shared) in [(4.0f32, 4.0f32), (0.0, 5.0), (4.0, 7.0)] {
                let x = DevBuf::from_slice(&inp.x[..t * H]).unwrap();
                let sg = DevBuf::from_slice(&inp.sg[..t]).unwrap();
                let logits = DevBuf::from_slice(&identity_logits(&inp, t)).unwrap();
                let gr = fmoe::GroupRoute { expert_bias: Some(&bias), n_group: N_GROUP, topk_group: TOPK_GROUP, scale: SCALE };
                let shape = fmoe::Shape { t, ne: NE, top_k: TK, h: H, i: I, kc: KC, max_tokens: 96 };
                let limits = fmoe::SwigluLimit { routed, shared };
                // the reference: `forward` on the same logits the router GEMV produces
                let mut want = DevBuf::zeroed(t * H * 2).unwrap();
                let mut ws = DevBuf::zeroed(ling_fmoe::workspace_bytes(96, TK, H, I, KC)).unwrap();
                ling_fmoe::forward(
                    &x,
                    &logits,
                    fmoe::LogitsDtype::F32,
                    &sg,
                    &o.tables(),
                    &mut want,
                    shape,
                    Some(gr),
                    limits,
                    post_silu,
                    &mut ws,
                    &st,
                )
                .unwrap();
                // the model's route: logits written by the router GEMV into the same buffer
                let mut got = DevBuf::zeroed(t * H * 2).unwrap();
                let mut router_logits = DevBuf::zeroed(t * NE * 4).unwrap();
                let mut rws = DevBuf::zeroed(ling_fmoe::workspace_bytes(96, TK, H, I, KC)).unwrap();
                ling_fmoe::forward_with_router(
                    &x,
                    &router,
                    &mut router_logits,
                    fmoe::LogitsDtype::F32,
                    &sg,
                    &o.tables(),
                    &mut got,
                    shape,
                    Some(gr),
                    limits,
                    post_silu,
                    &mut rws,
                    &st,
                    None,
                )
                .unwrap();
                let (a, b) = (dl::<u16>(&got, &st), dl::<u16>(&want, &st));
                let neq = a.iter().zip(&b).filter(|(p, q)| p != q).count();
                // and the CPU reference of the same rows, so the pair is not merely self-consistent
                let mut worst = 0f64;
                for r in 0..t {
                    let lr: Vec<f32> = (0..NE).map(|e| bff(inp.x[r * H + e])).collect();
                    let (sel, w) = cpu_route_group(&lr, &inp.bias, TK, N_GROUP, TOPK_GROUP, SCALE);
                    let inp_r = Inputs {
                        x: inp.x[r * H..(r + 1) * H].to_vec(),
                        logits: Vec::new(),
                        sg: inp.sg[r..r + 1].to_vec(),
                        bias: Vec::new(),
                    };
                    let sw = 1.0 / (1.0 + (-bff(inp.sg[r])).exp()) as f64;
                    worst = worst.max(rel(&a[r * H..(r + 1) * H], &cpu_row(&o, &inp_r, &sel, &w, sw, routed, shared, post_silu)));
                }
                eprintln!(
                    "forward_with_router t={t} post_silu={post_silu} limits=({routed},{shared}): {neq} of {} bits differ from \
                     forward, row rel_l2 {worst:.5}",
                    a.len()
                );
                assert_eq!(neq, 0, "t={t} post_silu={post_silu}: the router path is not the bits of `forward`");
                assert!(worst < CLOSE, "t={t} post_silu={post_silu}: rows rel_l2 {worst}");
            }
        }
    }
}

fn fnv(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= *b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

fn hash_u16(v: &[u16]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for x in v {
        fnv(&mut h, &x.to_le_bytes());
    }
    h
}

/// The committed goldens of the Ling-3.2-Air SwiGLU clamp shape: the decode and prefill outputs of the 8-row call at both
/// activation branches (`post_silu` 1 and 0) with the 4.0 limit. One line per case, `name hash` (FNV-1a 64 over the bf16 bits).
fn golden_lines() -> String {
    let st = Stream::new().unwrap();
    let o = Owned::new();
    let inp = inputs();
    let mut out = String::new();
    for post_silu in [true, false] {
        let (decode, prefill) = run(&o, &inp, 8, (LIMIT, LIMIT), post_silu, &st);
        out.push_str(&format!("decode post_silu={} t=8 {}\n", post_silu as u8, format!("{:016x}", hash_u16(&decode))));
        out.push_str(&format!("prefill post_silu={} t=8 {}\n", post_silu as u8, format!("{:016x}", hash_u16(&prefill))));
    }
    out
}

/// `REXL3_GOLDEN_OUT=<file>` writes the golden lines instead of comparing (the gate's regeneration entry).
#[test]
#[ignore]
fn golden_ling32_air_swiglu_clamp_hashes() {
    let Some(_st) = gpu() else { return };
    let Ok(path) = std::env::var("REXL3_GOLDEN_OUT") else {
        return eprintln!("REXL3_GOLDEN_OUT not set: skipping");
    };
    let out = golden_lines();
    eprint!("{out}");
    std::fs::write(path, out).unwrap();
}

/// The committed golden of the built arch (`testdata/gpu/golden_ling32_air_swiglu_clamp.txt`; another arch under its own folder)
/// still holds: the decode and prefill bits of the Air clamp shape are pins, not tolerances. `REXL3_GOLDEN_WRITE=1` writes the
/// built arch's file instead.
#[test]
#[ignore]
fn golden_ling32_air_swiglu_clamp_matches_committed() {
    let Some(_st) = gpu() else { return };
    let got = golden_lines();
    let (_, want) = common::golden::check_file("golden_ling32_air_swiglu_clamp.txt", &got);
    if got != want {
        let diff: Vec<String> =
            got.lines().zip(want.lines()).filter(|(a, b)| a != b).map(|(a, b)| format!("  got  {a}\n  want {b}")).collect();
        panic!(
            "golden_ling32_air_swiglu_clamp.txt differs in {} lines (first 6):\n{}",
            diff.len(),
            diff.iter().take(6).cloned().collect::<Vec<_>>().join("\n")
        );
    }
}
