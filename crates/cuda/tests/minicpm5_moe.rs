//! MiniCPM5-MoE's pre-routed grouped EXL3 decode, fp32 combine, additive shared expert, prefill composition,
//! row invariance, mixed widths, EXL3 shape pins, oracle-shaped routing vectors, and a pinned golden hash.
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments)]
mod common;

use common::exl3_synth::synth_group;
use common::Rng;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::minicpm5_moe as m5;
use gb_cuda::moe::{SharedExpert, SharedScratch};
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::checkpoint::LoadedGroup;
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_exl3::Codebook;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
    };
}

fn up<T: Copy>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}
fn dl<T: Copy + Default>(b: &DevBuf, st: &Stream) -> Vec<T> {
    st.sync().unwrap();
    b.to_vec().unwrap()
}
fn bf(v: f32) -> u16 {
    gb_cuda::num::f32_to_bf16(v)
}
fn bff(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}
fn bits32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
fn normalish(r: &mut Rng) -> f32 {
    (0..4).map(|_| r.uniform(-1.0, 1.0)).sum::<f32>() * 0.5
}

struct SynthLayer {
    dims: gb_cuda::moe::MoeDims,
    host: [Vec<LoadedGroup>; 3],
    layer: m5::ExpertLayer,
    shared_host: [LoadedGroup; 3],
    shared: SharedExpert,
}

// The fixture is immutable after construction: device weight buffers are only read by kernels, host LoadedGroups only by the
// dense reference, and every test allocates its own stream/scratch/output. That makes concurrent read-only use sound here;
// DevBuf conservatively is not Sync because a raw device pointer cannot express that immutability.
struct SharedFixture(SynthLayer);
unsafe impl Send for SharedFixture {}
unsafe impl Sync for SharedFixture {}

fn synth_expert_layer(dims: gb_cuda::moe::MoeDims, bits_of: impl Fn(usize, usize) -> usize, seed: u64) -> SynthLayer {
    let e = dims.experts;
    let host = std::array::from_fn(|p| {
        (0..e)
            .map(|x| {
                synth_group(
                    if p == 2 { dims.inter } else { dims.hidden },
                    if p == 2 { dims.hidden } else { dims.inter },
                    bits_of(p, x),
                    Codebook::Mul1,
                    seed + (p * 1_000_000 + x) as u64,
                )
            })
            .collect::<Vec<_>>()
    });
    let experts = (0..e)
        .map(|x| m5::RoutedExpert {
            gate: Exl3Weights::from_loaded(&host[0][x]).unwrap(),
            up: Exl3Weights::from_loaded(&host[1][x]).unwrap(),
            down: Exl3Weights::from_loaded(&host[2][x]).unwrap(),
        })
        .collect::<Vec<_>>();
    let layer = m5::ExpertLayer::new(experts, dims).unwrap();
    let shared_host = std::array::from_fn(|p| {
        synth_group(
            if p == 2 { dims.inter } else { dims.hidden },
            if p == 2 { dims.hidden } else { dims.inter },
            bits_of(p, e + 7),
            Codebook::Mul1,
            seed + 77_000_000 + p as u64,
        )
    });
    let shared = SharedExpert::new(
        Exl3Weights::from_loaded(&shared_host[0]).unwrap(),
        Exl3Weights::from_loaded(&shared_host[1]).unwrap(),
        Exl3Weights::from_loaded(&shared_host[2]).unwrap(),
        0.0,
    )
    .unwrap();
    SynthLayer { dims, host, layer, shared_host, shared }
}

fn full_layer() -> &'static SynthLayer {
    static L: OnceLock<SharedFixture> = OnceLock::new();
    &L.get_or_init(|| SharedFixture(synth_expert_layer(m5::DIMS, |_, _| 4, 0x5eed_0001))).0
}

fn mixed_layer() -> &'static SynthLayer {
    static L: OnceLock<SharedFixture> = OnceLock::new();
    let dims = gb_cuda::moe::MoeDims { hidden: 512, inter: 256, experts: 32, topk: 8, scale: 3.66, limit: 0.0 };
    &L.get_or_init(|| {
        SharedFixture(synth_expert_layer(
            dims,
            |p, e| {
                if p == 2 {
                    1 + (e * 5 + 2) % 8
                } else {
                    1 + (e * 5) % 8
                }
            },
            0x5eed_0002,
        ))
    })
    .0
}

fn cpu_projection(g: &LoadedGroup, x: &[f64]) -> Vec<f64> {
    let cb = gb_exl3::codebook(g.group.codebook);
    gb_exl3::forward(x, 1, &g.trellis, g.kt, g.nt, g.group.bits, &cb, &g.suh, &g.svh, None)
}

fn cpu_expert(fx: &SynthLayer, x: &[f64], e: usize) -> Vec<f64> {
    let gate = cpu_projection(&fx.host[0][e], x);
    let up = cpu_projection(&fx.host[1][e], x);
    // The device pipeline rounds the SwiGLU output to fp16 before down. Keeping that rounding in the otherwise dense
    // dequantized reference isolates the numerical comparison from an intentional intermediate-format difference.
    let act = gate
        .iter()
        .zip(up)
        .map(|(g, u)| {
            let a = (g / (1.0 + (-g).exp())) * u;
            f16_to_f64(f64_to_f16(a))
        })
        .collect::<Vec<_>>();
    cpu_projection(&fx.host[2][e], &act)
}

fn cpu_shared(fx: &SynthLayer, x: &[f64]) -> Vec<f64> {
    let gate = cpu_projection(&fx.shared_host[0], x);
    let up = cpu_projection(&fx.shared_host[1], x);
    let act = gate
        .iter()
        .zip(up)
        .map(|(g, u)| {
            let a = (g / (1.0 + (-g).exp())) * u;
            f16_to_f64(f64_to_f16(a))
        })
        .collect::<Vec<_>>();
    cpu_projection(&fx.shared_host[2], &act)
}

fn cpu_moe_row(fx: &SynthLayer, xrow: &[u16], pick: &[i32], wts: &[f32], shared: bool) -> Vec<f32> {
    let d = fx.dims;
    assert_eq!(xrow.len(), d.hidden);
    assert_eq!((pick.len(), wts.len()), (d.topk, d.topk));
    let x = xrow.iter().map(|&v| bff(v) as f64).collect::<Vec<_>>();
    let mut out = vec![0.0f64; d.hidden];
    for slot in 0..d.topk {
        let e = pick[slot];
        if e < 0 || e as usize >= d.experts {
            continue;
        }
        let y = cpu_expert(fx, &x, e as usize);
        let w = wts[slot] as f64;
        for j in 0..d.hidden {
            out[j] += w * y[j];
        }
    }
    if shared {
        let sh = cpu_shared(fx, &x);
        for j in 0..d.hidden {
            out[j] += sh[j];
        }
    }
    out.iter().map(|v| *v as f32).collect()
}

fn decode_dev(fx: &SynthLayer, st: &Stream, x: &[u16], pick: &[i32], wts: &[f32], rows: usize, with_shared: bool) -> Vec<f32> {
    let d = fx.dims;
    assert_eq!((x.len(), pick.len(), wts.len()), (rows * d.hidden, rows * d.topk, rows * d.topk));
    let xd = up(x);
    let pd = up(pick);
    let wd = up(wts);
    let mut out = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    let mut s = m5::DecodeScratch::new(&d, m5::MAX_DECODE_ROWS, &fx.shared, m5::KC).unwrap();
    m5::decode(&fx.layer, with_shared.then_some(&fx.shared), &xd, rows, &pd, &wd, &mut out, m5::OutDtype::F32, &mut s, st)
        .unwrap();
    dl(&out, st)
}

fn routing(rng: &mut Rng, rows: usize, dims: gb_cuda::moe::MoeDims, hot: bool) -> (Vec<i32>, Vec<f32>) {
    let mut pick = Vec::with_capacity(rows * dims.topk);
    let mut wts = Vec::with_capacity(rows * dims.topk);
    let hot_ids: Vec<i32> = (0..dims.topk as i32).collect();
    for _row in 0..rows {
        let mut ids = if hot {
            hot_ids.clone()
        } else {
            let mut all: Vec<i32> = (0..dims.experts as i32).collect();
            for i in (1..all.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                all.swap(i, j);
            }
            all[..dims.topk].to_vec()
        };
        // Keep the order deterministic but nontrivial: rotate by a row-independent random amount.
        if !hot {
            let rot = (rng.next_u64() % dims.topk as u64) as usize;
            ids.rotate_left(rot);
        }
        let mut ws: Vec<f32> = (0..dims.topk).map(|_| 0.05 + rng.uniform(0.0, 1.0)).collect();
        let sum: f32 = ws.iter().sum();
        for w in &mut ws {
            *w = (*w / sum) * dims.scale;
        }
        pick.extend(ids);
        wts.extend(ws);
    }
    (pick, wts)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn smoke_full_shape_decode_matches_dense_dequantized_reference() {
    gpu!();
    let st = Stream::new().unwrap();
    let fx = full_layer();
    let d = fx.dims;
    let mut rng = Rng(0xdec0de);
    let x: Vec<u16> = (0..d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
    let (pick, wts) = routing(&mut rng, 1, d, false);
    let got = decode_dev(fx, &st, &x, &pick, &wts, 1, true);
    let want = cpu_moe_row(fx, &x, &pick, &wts, true);
    let err = max_abs(&got, &want);
    eprintln!("dense dequantized reference: max abs err {err:.6e}");
    assert!(err < 1e-3, "decode vs dense dequantized reference: max abs err {err}");
}

fn decode_dev_dtype(
    fx: &SynthLayer,
    st: &Stream,
    x: &[u16],
    pick: &[i32],
    wts: &[f32],
    rows: usize,
    with_shared: bool,
    out_dtype: m5::OutDtype,
) -> (Vec<f32>, Vec<u16>) {
    let d = fx.dims;
    let xd = up(x);
    let pd = up(pick);
    let wd = up(wts);
    let mut out = DevBuf::zeroed(rows * d.hidden * out_dtype.size()).unwrap();
    let mut s = m5::DecodeScratch::new(&d, m5::MAX_DECODE_ROWS, &fx.shared, m5::KC).unwrap();
    m5::decode(&fx.layer, with_shared.then_some(&fx.shared), &xd, rows, &pd, &wd, &mut out, out_dtype, &mut s, st).unwrap();
    st.sync().unwrap();
    match out_dtype {
        m5::OutDtype::F32 => (out.to_vec().unwrap(), Vec::new()),
        m5::OutDtype::BF16 => (Vec::new(), out.to_vec().unwrap()),
    }
}

#[test]
fn decode_rows_1_2_7_16_64_are_bit_invariant_at_any_position() {
    gpu!();
    let st = Stream::new().unwrap();
    let fx = full_layer();
    let d = fx.dims;
    let mut rng = Rng(0x1090_0160);
    let target_x: Vec<u16> = (0..d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
    let (target_pick, target_wts) = routing(&mut rng, 1, d, false);
    let base = decode_dev(fx, &st, &target_x, &target_pick, &target_wts, 1, true);
    let base_bits = bits32(&base);

    for rows in [2usize, 7, 16, 64] {
        let pos = (rows * 5 + 3) % rows;
        // rows 2 and 7 repeat the target's experts in every row, so experts have multiple rows and split into GT=8
        // chunks; rows 16 and 64 use all-distinct picks within every row. Both grouping stressors must leave the target row alone.
        let hot = rows <= 7;
        let mut x: Vec<u16> = (0..rows * d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
        x[pos * d.hidden..(pos + 1) * d.hidden].copy_from_slice(&target_x);
        let (mut pick, mut wts) = routing(&mut rng, rows, d, hot);
        pick[pos * d.topk..(pos + 1) * d.topk].copy_from_slice(&target_pick);
        wts[pos * d.topk..(pos + 1) * d.topk].copy_from_slice(&target_wts);
        let got = decode_dev(fx, &st, &x, &pick, &wts, rows, true);
        let row = bits32(&got[pos * d.hidden..(pos + 1) * d.hidden]);
        assert_eq!(row, base_bits, "rows {rows}: target row at position {pos} moved");
        eprintln!("decode row invariance: rows {rows}, position {pos}, 0 differing bits");
    }
}

#[test]
fn additive_shared_and_zero_boundaries_are_bit_exact_and_bf16_rounds_once() {
    gpu!();
    let st = Stream::new().unwrap();
    let fx = full_layer();
    let d = fx.dims;
    let rows = 4;
    let mut rng = Rng(0xadd1);
    let x: Vec<u16> = (0..rows * d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
    let (pick, mut wts) = routing(&mut rng, rows, d, false);

    // Zero routed weights: the combine copies the shared row. Compare against a standalone SharedExpert launch bit-for-bit.
    let zero_wts = vec![0.0f32; rows * d.topk];
    let got_zero = decode_dev(fx, &st, &x, &pick, &zero_wts, rows, true);
    let xd = up(&x);
    let mut shared_only = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    let mut shs = SharedScratch::new(&fx.shared, rows).unwrap();
    fx.shared.forward(&xd, Dtype::BF16, rows, &mut shared_only, &mut shs, &st).unwrap();
    let shared_vec: Vec<f32> = dl(&shared_only, &st);
    assert_eq!(bits32(&got_zero), bits32(&shared_vec), "zero routed weights must yield the shared output bit-for-bit");

    // An explicit zero shared buffer must not change the routed output. This is the additive zero boundary in the opposite direction.
    let pd = up(&pick);
    let wd = up(&wts);
    let zsh = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    let mut with_zero = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    let mut without = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    let mut s = m5::DecodeScratch::new(&d, m5::MAX_DECODE_ROWS, &fx.shared, m5::KC).unwrap();
    m5::decode_routed(&fx.layer, &xd, rows, &pd, &wd, Some(&zsh), &mut with_zero, m5::OutDtype::F32, &mut s, &st).unwrap();
    m5::decode_routed(&fx.layer, &xd, rows, &pd, &wd, None, &mut without, m5::OutDtype::F32, &mut s, &st).unwrap();
    let a: Vec<f32> = dl(&with_zero, &st);
    let b: Vec<f32> = dl(&without, &st);
    assert_eq!(bits32(&a), bits32(&b), "zero shared expert must yield the routed output bit-for-bit");

    // bf16 output is exactly one round-to-nearest-even of the fp32 combine, not a second arithmetic path.
    let (f32out, _) = decode_dev_dtype(fx, &st, &x, &pick, &mut wts, rows, true, m5::OutDtype::F32);
    let (_, bf16out) = decode_dev_dtype(fx, &st, &x, &pick, &wts, rows, true, m5::OutDtype::BF16);
    let want: Vec<u16> = f32out.iter().map(|&v| bf(v)).collect();
    assert_eq!(bf16out, want, "bf16 output differs from one rounding of the fp32 output");
}

#[test]
fn mixed_whole_bit_widths_match_dense_reference_and_prefill_is_close() {
    gpu!();
    let st = Stream::new().unwrap();
    let fx = mixed_layer();
    let d = fx.dims;
    assert!(fx.layer.uniform_bits().is_none(), "the mixed fixture must really mix widths");
    let mut rng = Rng(0x5150aa3d);
    let x: Vec<u16> = (0..d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
    let (pick, wts) = routing(&mut rng, 1, d, false);
    let got = decode_dev(fx, &st, &x, &pick, &wts, 1, true);
    let want = cpu_moe_row(fx, &x, &pick, &wts, true);
    let err = max_abs(&got, &want);
    eprintln!("mixed-width decode dense reference: max abs err {err:.6e}");
    assert!(err < 1e-3, "mixed-width decode vs dense reference: {err}");

    // The prefill bank is built over the same per-expert device buffers and its mixed-width bands. Compare the first
    // decode-sized window of an 80-row prefill with decode; the implementations are different but must agree numerically.
    let rows = 80usize;
    let xr: Vec<u16> = (0..rows * d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
    let (pr, wr) = routing(&mut rng, rows, d, false);
    let xd = up(&xr);
    let pd = up(&pr);
    let wd = up(&wr);
    let mut pout = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    let mut ps = m5::MoePrefillScratch::new(&d, rows, &fx.shared).unwrap();
    m5::prefill(&fx.layer, Some(&fx.shared), &xd, Dtype::BF16, rows, &pd, &wd, &mut pout, &mut ps, &st).unwrap();
    let pv: Vec<f32> = dl(&pout, &st);
    let dn = 8usize;
    let dv = decode_dev(fx, &st, &xr[..dn * d.hidden], &pr[..dn * d.topk], &wr[..dn * d.topk], dn, true);
    let err = max_abs(&dv, &pv[..dn * d.hidden]);
    eprintln!("mixed-width decode-vs-prefill: max abs err {err:.6e}");
    assert!(err < 2e-3, "mixed-width decode-vs-prefill err {err}");
}

fn prefill_chunks(
    fx: &SynthLayer,
    st: &Stream,
    x: &[u16],
    pick: &[i32],
    wts: &[f32],
    rows: usize,
    chunks: &[usize],
    scratch: &mut m5::MoePrefillScratch,
) -> Vec<f32> {
    let d = fx.dims;
    assert_eq!(chunks.iter().sum::<usize>(), rows);
    let mut out = Vec::with_capacity(rows * d.hidden);
    let mut at = 0usize;
    for &n in chunks {
        let xd = up(&x[at * d.hidden..(at + n) * d.hidden]);
        let pd = up(&pick[at * d.topk..(at + n) * d.topk]);
        let wd = up(&wts[at * d.topk..(at + n) * d.topk]);
        let mut od = DevBuf::zeroed(n * d.hidden * 4).unwrap();
        m5::prefill(&fx.layer, Some(&fx.shared), &xd, Dtype::BF16, n, &pd, &wd, &mut od, scratch, st).unwrap();
        out.extend(dl::<f32>(&od, st));
        at += n;
    }
    out
}

#[test]
fn prefill_512_chunkings_are_bit_invariant_and_close_to_decode() {
    gpu!();
    let st = Stream::new().unwrap();
    let fx = full_layer();
    let d = fx.dims;
    let rows = 512usize;
    let mut rng = Rng(0x512c4444);
    let x: Vec<u16> = (0..rows * d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
    let (pick, wts) = routing(&mut rng, rows, d, false);
    let mut scratch = m5::MoePrefillScratch::new(&d, rows, &fx.shared).unwrap();
    let base = prefill_chunks(fx, &st, &x, &pick, &wts, rows, &[512], &mut scratch);
    for chunks in [&[256usize, 256][..], &[129, 383][..]] {
        let got = prefill_chunks(fx, &st, &x, &pick, &wts, rows, chunks, &mut scratch);
        assert_eq!(bits32(&got), bits32(&base), "prefill chunking {chunks:?} changed output bits");
        eprintln!("prefill chunking {chunks:?}: 0 differing bits vs [512]");
    }

    // Decode and prefill use different matrix engines. They are both tied to the same dense reference; this is the plan's
    // cross-path agreement bound, not a bit-exactness claim.
    let dn = 16usize;
    let dec = decode_dev(fx, &st, &x[..dn * d.hidden], &pick[..dn * d.topk], &wts[..dn * d.topk], dn, true);
    let err = max_abs(&dec, &base[..dn * d.hidden]);
    eprintln!("decode rows 1..16 vs [512]-row prefill: max abs err {err:.6e}");
    assert!(err < 2e-3, "decode-vs-prefill max abs err {err}");
}

fn linear_decode_bf16(w: &Exl3Weights, st: &Stream, x: &[u16], rows: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * w.k);
    let xd = up(x);
    let mut y = DevBuf::zeroed(rows * w.n * 4).unwrap();
    let mut ws = DevBuf::zeroed(w.workspace_bytes(rows).max(16)).unwrap();
    w.forward(&xd, &mut y, rows, Dtype::BF16, Dtype::F32, &mut ws, st).unwrap();
    dl(&y, st)
}

fn linear_prefill_bf16(w: &Exl3Weights, st: &Stream, x: &[u16], rows: usize, scratch: &mut DevBuf) -> Vec<u16> {
    assert_eq!(x.len(), rows * w.k);
    let xd = up(x);
    let mut y = DevBuf::zeroed(rows * w.n * 2).unwrap();
    w.forward_prefill_pinned(&xd, &mut y, rows, Dtype::BF16, scratch, st).unwrap();
    dl(&y, st)
}

#[test]
fn exl3_shape_plans_and_decode_prefill_row_invariance_pins_cover_all_minicpm5_shapes() {
    gpu!();
    let st = Stream::new().unwrap();
    let shapes = [(2048usize, 8192usize), (2048, 256), (4096, 2048), (8192, 2048), (2048, 512), (512, 2048), (2048, 130560)];
    for (si, (k, n)) in shapes.iter().copied().enumerate() {
        let (sk, wk) = gb_cuda::exl3_linear::decode_plan(k, n).unwrap();
        let pin = gb_cuda::exl3_linear::prefill_pin_for(k, n).unwrap();
        gb_cuda::exl3_linear::prefill_pin_check(17, k, n).unwrap();
        assert!(sk >= 1 && wk >= 1, "{k}x{n}: invalid decode plan");
        eprintln!("shape {k}x{n}: decode plan (splits {sk}, warps {wk}), prefill pin {pin:?}");

        let host = synth_group(k, n, 4, Codebook::Mul1, 0x5a9e0 + si as u64);
        let w = Exl3Weights::from_loaded(&host).unwrap();
        let mut rng = Rng(0x5a9e00 + si as u64);
        let target: Vec<u16> = (0..k).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
        let base_d = linear_decode_bf16(&w, &st, &target, 1);
        let base_db = bits32(&base_d);
        for rows in [7usize, 16, 64] {
            let pos = (rows * 5 + 3) % rows;
            let mut x: Vec<u16> = (0..rows * k).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
            x[pos * k..(pos + 1) * k].copy_from_slice(&target);
            let got = linear_decode_bf16(&w, &st, &x, rows);
            assert_eq!(bits32(&got[pos * n..(pos + 1) * n]), base_db, "{k}x{n}: decode rows {rows} moved row {pos}");
        }

        let mut pws = DevBuf::zeroed(w.prefill_scratch_bytes(17).max(16)).unwrap();
        let base_p = linear_prefill_bf16(&w, &st, &target, 1, &mut pws);
        for rows in [7usize, 17] {
            let pos = (rows * 5 + 3) % rows;
            let mut x: Vec<u16> = (0..rows * k).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
            x[pos * k..(pos + 1) * k].copy_from_slice(&target);
            let got = linear_prefill_bf16(&w, &st, &x, rows, &mut pws);
            assert_eq!(got[pos * n..(pos + 1) * n], base_p[..], "{k}x{n}: pinned prefill rows {rows} moved row {pos}");
        }
        eprintln!("shape {k}x{n}: decode rows 1/7/16/64 and pinned prefill rows 1/7/17 bit-invariant");
    }
}

fn oracle_dir() -> Option<PathBuf> {
    let d = std::env::var_os("REXL3_MINICPM5_ORACLE_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".hermes/cache/scratch/minicpm5/golden/tier_a")))?;
    d.join("manifest.json").exists().then_some(d)
}

fn read_tensor_bytes(path: &Path, name: &str, dtype: &str, elem: usize) -> (Vec<usize>, Vec<u8>) {
    let (header_len, _data_len, header) = gb_exl3::checkpoint::read_header_checked(path).unwrap();
    let t = header.get(name).unwrap_or_else(|| panic!("{}: no tensor {name}", path.display()));
    assert_eq!(t["dtype"].as_str().unwrap(), dtype, "{name}: dtype");
    let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let off = t["data_offsets"].as_array().unwrap();
    let (lo, hi) = (off[0].as_u64().unwrap(), off[1].as_u64().unwrap());
    let elems: usize = shape.iter().product();
    assert_eq!(hi - lo, elems as u64 * elem as u64, "{name}: byte length");
    let mut f = std::fs::File::open(path).unwrap();
    f.seek(SeekFrom::Start(8 + header_len + lo)).unwrap();
    let mut bytes = vec![0u8; elems * elem];
    f.read_exact(&mut bytes).unwrap();
    (shape, bytes)
}

fn tensor_bf16(path: &Path, name: &str) -> (Vec<usize>, Vec<u16>) {
    let (shape, bytes) = read_tensor_bytes(path, name, "BF16", 2);
    (shape, bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}
fn tensor_i32(path: &Path, name: &str) -> (Vec<usize>, Vec<i32>) {
    let (shape, bytes) = read_tensor_bytes(path, name, "I32", 4);
    (shape, bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}
fn tensor_f32(path: &Path, name: &str) -> (Vec<usize>, Vec<f32>) {
    let (shape, bytes) = read_tensor_bytes(path, name, "F32", 4);
    (shape, bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

#[test]
fn tier_a_oracle_routing_vectors_drive_the_160_expert_layer() {
    gpu!();
    let Some(dir) = oracle_dir() else {
        eprintln!("MiniCPM5 Tier A oracle absent: skipping");
        return;
    };
    let path = dir.join("mlp.safetensors");
    let (xs, x) = tensor_bf16(&path, "x");
    let (ps, pick) = tensor_i32(&path, "moe_pick");
    let (ws, wts) = tensor_f32(&path, "moe_weights");
    assert_eq!(xs, vec![17, m5::HIDDEN]);
    assert_eq!(ps, vec![17, m5::TOP_K]);
    assert_eq!(ws, ps);
    for row in 0..17 {
        let ids = &pick[row * m5::TOP_K..(row + 1) * m5::TOP_K];
        assert!(ids.iter().all(|&e| (0..m5::EXPERTS as i32).contains(&e)), "oracle pick outside the 160 experts");
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        assert!(sorted.windows(2).all(|w| w[0] != w[1]), "oracle pick repeats an expert within a row");
        let wr = &wts[row * m5::TOP_K..(row + 1) * m5::TOP_K];
        assert!(wr.iter().all(|v| v.is_finite() && *v > 0.0), "oracle weights must be positive fp32");
        let sum: f32 = wr.iter().sum();
        assert!((sum - m5::ROUTE_SCALE).abs() < 2e-5, "oracle route sum {sum}");
    }

    // The oracle file intentionally does not store its randomly initialized expert weight tensors, so its moe_out cannot be
    // compared against an EXL3 quantization. What it does pin exactly is the production input distribution and pre-routed
    // contract (x, pick_i32, fp32 slot weights). Feed row 0 through the synthetic 160-expert layer and require the same dense
    // dequantized-reference agreement as the random contract cases.
    let st = Stream::new().unwrap();
    let fx = full_layer();
    let row = 0usize;
    let xrow = &x[row * m5::HIDDEN..(row + 1) * m5::HIDDEN];
    let prow = &pick[row * m5::TOP_K..(row + 1) * m5::TOP_K];
    let wrow = &wts[row * m5::TOP_K..(row + 1) * m5::TOP_K];
    let got = decode_dev(fx, &st, xrow, prow, wrow, 1, true);
    let want = cpu_moe_row(fx, xrow, prow, wrow, true);
    let err = max_abs(&got, &want);
    eprintln!("Tier A oracle x/pick/wts row 0 through synthetic EXL3 experts: max abs err {err:.6e}");
    assert!(err < 1e-3, "oracle-shaped routing vector dense-reference err {err}");
}

fn fnv1a_bytes(parts: &[&[u8]]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for part in parts {
        for &b in *part {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}
fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

// Printed on sm_121 with REXL3_GOLDEN_WRITE=1, then pinned here. It pins the fused grouped decode, fp32 slot-order
// combine, and shared-expert addition together: any arithmetic-order change moves this hash even when error tolerances pass.
const GOLDEN: &[(&str, u64)] = &[("sm_121", 0x712d_c2b0_cab3_e18b)];

#[test]
fn moe_decode_golden_hash_is_pinned() {
    gpu!();
    let st = Stream::new().unwrap();
    let fx = full_layer();
    let d = fx.dims;
    let rows = 5usize;
    let mut rng = Rng(0x605e_ed01);
    let x: Vec<u16> = (0..rows * d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
    let (pick, wts) = routing(&mut rng, rows, d, false);
    let got = decode_dev(fx, &st, &x, &pick, &wts, rows, true);
    let bytes = bytes_f32(&got);
    let h = fnv1a_bytes(&[&bytes]);
    common::golden::check_pin(GOLDEN, "the MiniCPM5 MoE decode output hash", h);
}

#[test]
fn decode_workspace_and_shape_contracts_are_enforced() {
    gpu!();
    let fx = full_layer();
    let d = fx.dims;
    for rows in [1usize, 2, 7, 16, 64] {
        let got = m5::workspace_bytes(rows, d.topk, d.hidden, d.inter, m5::KC);
        assert_eq!(
            got,
            m5::decode_workspace_bytes_for(rows, d.topk, d.hidden, d.inter, m5::KC),
            "rows {rows}: CUDA/workspace host mirror mismatch"
        );
        assert!(got > 0);
    }
    assert_eq!(m5::workspace_bytes(64, d.topk, d.hidden, d.inter, 3), 0, "KC=3 does not divide H/128=16");
    assert!(m5::DecodeScratch::new(&d, 65, &fx.shared, m5::KC).is_err(), "65 rows must be rejected");
    assert!(m5::DecodeScratch::new(&d, m5::MAX_DECODE_ROWS, &fx.shared, 3).is_err(), "invalid KC must fail before allocation");
}

#[test]
fn uniform_six_bit_full_shape_decode_matches_dense_reference() {
    gpu!();
    let st = Stream::new().unwrap();
    // Local rather than the shared fixture: this is the plan's second uniform-width case (6 bpw) at the real 160-expert shape.
    let fx = synth_expert_layer(m5::DIMS, |_, _| 6, 0x5eed_0006);
    let d = fx.dims;
    let mut rng = Rng(0x6b17);
    let x: Vec<u16> = (0..d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
    let (pick, wts) = routing(&mut rng, 1, d, false);
    let got = decode_dev(&fx, &st, &x, &pick, &wts, 1, true);
    let want = cpu_moe_row(&fx, &x, &pick, &wts, true);
    let err = max_abs(&got, &want);
    eprintln!("uniform 6-bit dense reference: max abs err {err:.6e}");
    assert!(err < 1e-3, "uniform 6-bit decode vs dense reference: {err}");
}

#[test]
fn hot_rows_64_fill_every_1024_entry_and_split_groups_without_moving_the_target_row() {
    gpu!();
    let st = Stream::new().unwrap();
    let fx = full_layer();
    let d = fx.dims;
    let rows = 64usize;
    let pos = 37usize;
    let mut rng = Rng(0x644007);
    let target_x: Vec<u16> = (0..d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
    let target_pick: Vec<i32> = (0..d.topk as i32).collect();
    let mut target_wts: Vec<f32> = (0..d.topk).map(|_| 0.05 + rng.uniform(0.0, 1.0)).collect();
    let sum: f32 = target_wts.iter().sum();
    for w in &mut target_wts {
        *w = (*w / sum) * d.scale;
    }
    let base = decode_dev(fx, &st, &target_x, &target_pick, &target_wts, 1, true);

    let mut x: Vec<u16> = (0..rows * d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
    x[pos * d.hidden..(pos + 1) * d.hidden].copy_from_slice(&target_x);
    let (mut pick, mut wts) = routing(&mut rng, rows, d, true);
    pick[pos * d.topk..(pos + 1) * d.topk].copy_from_slice(&target_pick);
    wts[pos * d.topk..(pos + 1) * d.topk].copy_from_slice(&target_wts);
    // Every one of the 1,024 entries is valid and each hot expert receives 64 tokens (eight GT=8 group tiles).
    assert_eq!(pick.len(), rows * d.topk);
    let got = decode_dev(fx, &st, &x, &pick, &wts, rows, true);
    assert_eq!(
        bits32(&got[pos * d.hidden..(pos + 1) * d.hidden]),
        bits32(&base),
        "hot rows=64 split-group case moved the target row"
    );
    eprintln!("hot rows 64, all 1,024 entries valid, 64 tokens per hot expert: 0 differing bits");
}

#[test]
#[ignore = "speed diagnostic; run explicitly with --ignored"]
fn bench_decode_rows_1_16_64() {
    gpu!();
    let st = Stream::new().unwrap();
    let fx = full_layer();
    let d = fx.dims;
    let mut rng = Rng(0xbe11c0);
    for rows in [1usize, 16, 64] {
        let x: Vec<u16> = (0..rows * d.hidden).map(|_| bf(normalish(&mut rng) * 0.2)).collect();
        let (pick, wts) = routing(&mut rng, rows, d, false);
        let xd = up(&x);
        let pd = up(&pick);
        let wd = up(&wts);
        let mut out = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
        let mut s = m5::DecodeScratch::new(&d, m5::MAX_DECODE_ROWS, &fx.shared, m5::KC).unwrap();
        for _ in 0..5 {
            m5::decode(&fx.layer, Some(&fx.shared), &xd, rows, &pd, &wd, &mut out, m5::OutDtype::F32, &mut s, &st).unwrap();
        }
        st.sync().unwrap();
        let iters = 100usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            m5::decode(&fx.layer, Some(&fx.shared), &xd, rows, &pd, &wd, &mut out, m5::OutDtype::F32, &mut s, &st).unwrap();
        }
        st.sync().unwrap();
        let sec = t0.elapsed().as_secs_f64() / iters as f64;
        // 4-bit trellis bytes are exact for the fixture; scales are small but included through Exl3Weights::weight_bytes.
        let mut active = std::collections::BTreeSet::new();
        for &e in &pick {
            active.insert(e);
        }
        let routed: usize = active
            .iter()
            .map(|&e| {
                fx.layer.experts[e as usize].gate.weight_bytes()
                    + fx.layer.experts[e as usize].up.weight_bytes()
                    + fx.layer.experts[e as usize].down.weight_bytes()
            })
            .sum();
        let shared = fx.shared.weight_bytes();
        let gib = (routed + shared) as f64 / (1 << 30) as f64;
        eprintln!(
            "rows {rows}: {sec:.6} s/layer ({:.3} us), {:.1} MiB read, {:.1} GiB/s effective",
            sec * 1e6,
            gib * 1024.0,
            gib / sec
        );
    }
}
