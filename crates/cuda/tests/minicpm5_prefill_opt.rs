//! SWE-2.1 prefill optimization pins: MiniCPM5's 6-bit ring-fed MoE prefill, the tiled/shared-memory router, and the
//! upgraded attention-prefill workspace contract. GPU tests skip when there is no device.
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments)]
mod common;

use common::exl3_synth::synth_group;
use common::Rng;
use core::ffi::c_void;
use gb_cuda::attention::{BlockTable, RowIndex};
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::minicpm5_attn as m5a;
use gb_cuda::minicpm5_attn_prefill as m5pf;
use gb_cuda::minicpm5_moe as m5;
use gb_cuda::minicpm5_router as m5r;
use gb_cuda::moe::{EventTimer, SharedExpert};
use gb_cuda::num::f32_to_bf16;
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::Codebook;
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
fn cp(b: &DevBuf) -> *const c_void {
    b.ptr() as *const c_void
}
fn bits32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
fn normalish(r: &mut Rng) -> f32 {
    (0..4).map(|_| r.uniform(-1.0, 1.0)).sum::<f32>() * 0.5
}

struct Fixture {
    layer: m5::ExpertLayer,
    shared: SharedExpert,
}

// The fixture is immutable after construction: device weight buffers are only read by kernels, and every test allocates
// its own stream, scratch and outputs. This is the same soundness argument as the existing MiniCPM5 MoE tests.
struct SharedFixture(Fixture);
unsafe impl Send for SharedFixture {}
unsafe impl Sync for SharedFixture {}

fn synth_6bit_layer() -> Fixture {
    let d = m5::DIMS;
    let make = |proj: usize, k: usize, n: usize| {
        (0..d.experts)
            .map(|e| synth_group(k, n, 6, Codebook::Mul1, 0x515e_ed00 + (proj * 1_000_000 + e) as u64))
            .collect::<Vec<_>>()
    };
    let gate = make(0, d.hidden, d.inter);
    let up = make(1, d.hidden, d.inter);
    let down = make(2, d.inter, d.hidden);
    let experts = (0..d.experts)
        .map(|e| m5::RoutedExpert {
            gate: Exl3Weights::from_loaded(&gate[e]).unwrap(),
            up: Exl3Weights::from_loaded(&up[e]).unwrap(),
            down: Exl3Weights::from_loaded(&down[e]).unwrap(),
        })
        .collect::<Vec<_>>();
    let layer = m5::ExpertLayer::new(experts, d).unwrap();
    let sh: [_; 3] = std::array::from_fn(|p| {
        synth_group(
            if p == 2 { d.inter } else { d.hidden },
            if p == 2 { d.hidden } else { d.inter },
            6,
            Codebook::Mul1,
            0x515e_5a00 + p as u64,
        )
    });
    let shared = SharedExpert::new(
        Exl3Weights::from_loaded(&sh[0]).unwrap(),
        Exl3Weights::from_loaded(&sh[1]).unwrap(),
        Exl3Weights::from_loaded(&sh[2]).unwrap(),
        0.0,
    )
    .unwrap();
    Fixture { layer, shared }
}

fn fixture() -> &'static Fixture {
    static L: OnceLock<SharedFixture> = OnceLock::new();
    &L.get_or_init(|| SharedFixture(synth_6bit_layer())).0
}

fn routing(rng: &mut Rng, rows: usize, hot: bool, holes: bool) -> (Vec<i32>, Vec<f32>) {
    let d = m5::DIMS;
    let mut pick = Vec::with_capacity(rows * d.topk);
    let mut wts = Vec::with_capacity(rows * d.topk);
    for _row in 0..rows {
        let mut ids = if hot {
            (0..d.topk as i32).collect::<Vec<_>>()
        } else {
            let mut all: Vec<i32> = (0..d.experts as i32).collect();
            for i in (1..all.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                all.swap(i, j);
            }
            all[..d.topk].to_vec()
        };
        let rot = (rng.next_u64() % d.topk as u64) as usize;
        ids.rotate_left(rot);
        if holes {
            for (i, id) in ids.iter_mut().enumerate() {
                if (i + rot) % 5 == 0 {
                    *id = if (i + rot) % 10 == 0 { -1 } else { d.experts as i32 };
                }
            }
        }
        let mut ws: Vec<f32> = (0..d.topk).map(|_| 0.05 + rng.uniform(0.0, 1.0)).collect();
        let sum: f32 = ws.iter().sum();
        for w in &mut ws {
            *w = (*w / sum) * d.scale;
        }
        pick.extend(ids);
        wts.extend(ws);
    }
    (pick, wts)
}

fn input_case(rng: &mut Rng, rows: usize, hot: bool, holes: bool) -> (Vec<u16>, Vec<f32>, Vec<i32>, Vec<f32>) {
    let d = m5::DIMS;
    let x = (0..rows * d.hidden).map(|_| f32_to_bf16(normalish(rng) * 0.2)).collect::<Vec<_>>();
    let shared = (0..rows * d.hidden).map(|_| normalish(rng) * 0.1).collect::<Vec<_>>();
    let (pick, wts) = routing(rng, rows, hot, holes);
    (x, shared, pick, wts)
}

fn run_bank(
    fx: &Fixture,
    st: &Stream,
    scratch: &mut m5::MoePrefillScratch,
    x: &[u16],
    shared: &[f32],
    pick: &[i32],
    wts: &[f32],
    rows: usize,
    ring: bool,
    with_shared: bool,
) -> (Vec<f32>, Vec<f32>) {
    let d = m5::DIMS;
    let xd = up(x);
    let shd = up(shared);
    // The pre-change production path used the serial planner; the ring path requires the bit-identical parallel one.
    scratch.experts.use_parallel_plan(ring);
    scratch.experts.poison(if ring { 0xa5 } else { 0x5a }, st).unwrap();
    scratch.experts.set_picks_f32(pick, wts).unwrap();
    let mut out = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    let sh = with_shared.then_some(&shd);
    if ring {
        fx.layer.prefill.run_prefill_ring_f32_wts(&xd, Dtype::BF16, rows, sh, &mut out, &mut scratch.experts, st).unwrap();
    } else {
        fx.layer.prefill.run_prefill_f32_wts(&xd, Dtype::BF16, rows, sh, &mut out, &mut scratch.experts, st).unwrap();
    }
    st.sync().unwrap();
    let y: Vec<f32> = scratch.experts.y_pairs.to_vec().unwrap();
    (out.to_vec().unwrap(), y[..rows * d.topk * d.hidden].to_vec())
}

fn assert_same_moe(what: &str, got: &(Vec<f32>, Vec<f32>), want: &(Vec<f32>, Vec<f32>), pick: &[i32]) {
    let d = m5::DIMS;
    assert_eq!(bits32(&got.0), bits32(&want.0), "{what}: routed prefill output bits differ");
    for (p, &e) in pick.iter().enumerate() {
        if e < 0 || e as usize >= d.experts {
            continue;
        }
        let r = p * d.hidden..(p + 1) * d.hidden;
        assert_eq!(bits32(&got.1[r.clone()]), bits32(&want.1[r.clone()]), "{what}: pair {p} expert {e} y bits differ");
    }
}

#[test]
fn ring_prefill_is_selected_and_matches_the_generic_path_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    let fx = fixture();
    let d = m5::DIMS;
    let mut scratch = m5::MoePrefillScratch::new(&d, m5::MAX_PREFILL_ROWS, &fx.shared).unwrap();
    let scratch_bytes = scratch.bytes();
    assert_eq!(
        scratch_bytes,
        m5::MoePrefillScratch::bytes_for(&d, m5::MAX_PREFILL_ROWS).unwrap(),
        "prefill scratch plan/alloc mismatch"
    );
    println!("M5OPT-MOE-SCRATCH max_rows {} bytes {scratch_bytes}", m5::MAX_PREFILL_ROWS);
    assert!(fx.layer.prefill.ring_prefill(&scratch.experts), "6-bit MiniCPM5 prefill did not qualify for the ring path");

    let mut rng = Rng(0x6b17_e160);
    for (rows, hot, holes) in [(1usize, false, false), (17, true, false), (129, false, true)] {
        let (x, shared, pick, wts) = input_case(&mut rng, rows, hot, holes);
        let want = run_bank(fx, &st, &mut scratch, &x, &shared, &pick, &wts, rows, false, true);
        let got = run_bank(fx, &st, &mut scratch, &x, &shared, &pick, &wts, rows, true, true);
        assert_same_moe(&format!("rows {rows} hot {hot} holes {holes}"), &got, &want, &pick);
    }
    println!("M5OPT-MOE-BITS 6-bit MiniCPM5 shape: ring and generic outputs/y compared bit-for-bit at rows 1, 17, 129");

    // The production wrapper reads the same picks/weights and must take the same ring result (here without a shared input).
    let rows = 129usize;
    let (x, shared, pick, wts) = input_case(&mut rng, rows, false, false);
    let (direct, _) = run_bank(fx, &st, &mut scratch, &x, &shared, &pick, &wts, rows, true, false);
    let xd = up(&x);
    let pd = up(&pick);
    let wd = up(&wts);
    let mut wrapped = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    m5::prefill_routed(&fx.layer, &xd, Dtype::BF16, rows, &pd, &wd, None, &mut wrapped, &mut scratch, &st).unwrap();
    st.sync().unwrap();
    assert_eq!(
        bits32(&wrapped.to_vec().unwrap()),
        bits32(&direct),
        "production prefill dispatch differs from the direct ring path"
    );
}

fn bench_bank(
    fx: &Fixture,
    st: &Stream,
    scratch: &mut m5::MoePrefillScratch,
    x: &DevBuf,
    shared: &DevBuf,
    rows: usize,
    ring: bool,
) -> (f64, Vec<f32>) {
    let d = m5::DIMS;
    let mut out = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    let t = EventTimer::new(2).unwrap();
    let mut call = |out: &mut DevBuf| {
        if ring {
            fx.layer.prefill.run_prefill_ring_f32_wts(x, Dtype::BF16, rows, Some(shared), out, &mut scratch.experts, st).unwrap();
        } else {
            fx.layer.prefill.run_prefill_f32_wts(x, Dtype::BF16, rows, Some(shared), out, &mut scratch.experts, st).unwrap();
        }
    };
    call(&mut out);
    st.sync().unwrap();
    let mut times = Vec::new();
    for _ in 0..3 {
        t.record(0, st).unwrap();
        call(&mut out);
        t.record(1, st).unwrap();
        times.push(t.ms(0, 1).unwrap() as f64);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    st.sync().unwrap();
    (times[times.len() / 2], out.to_vec().unwrap())
}

#[test]
fn ring_prefill_speed_at_1024_and_4096_rows() {
    gpu!();
    let st = Stream::new().unwrap();
    let fx = fixture();
    let d = m5::DIMS;
    let mut scratch = m5::MoePrefillScratch::new(&d, m5::MAX_PREFILL_ROWS, &fx.shared).unwrap();
    assert!(fx.layer.prefill.ring_prefill(&scratch.experts));
    let mut rng = Rng(0x6b17_b399);
    println!("| rows | generic ms | ring ms | speedup | generic TFLOP/s | ring TFLOP/s |");
    println!("|---:|---:|---:|---:|---:|---:|");
    for rows in [1024usize, 4096] {
        let (xhv, shv, pick, wts) = input_case(&mut rng, rows, false, false);
        let x = up(&xhv);
        let shared = up(&shv);
        scratch.experts.use_parallel_plan(false);
        scratch.experts.set_picks_f32(&pick, &wts).unwrap();
        let (generic, generic_out) = bench_bank(fx, &st, &mut scratch, &x, &shared, rows, false);
        scratch.experts.use_parallel_plan(true);
        scratch.experts.set_picks_f32(&pick, &wts).unwrap();
        let (ring, ring_out) = bench_bank(fx, &st, &mut scratch, &x, &shared, rows, true);
        assert_eq!(bits32(&ring_out), bits32(&generic_out), "rows {rows}: benchmark outputs differ bitwise");
        let flops = rows as f64 * d.topk as f64 * 6.0 * d.hidden as f64 * d.inter as f64;
        println!(
            "| {rows} | {generic:.3} | {ring:.3} | {:.2}x | {:.2} | {:.2} |",
            generic / ring,
            flops / (generic / 1000.0) / 1e12,
            flops / (ring / 1000.0) / 1e12
        );
    }
}

fn run_route(st: &Stream, x: &[u16], gate: &[f32], bias: &[f32], rows: usize) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    let xd = up(x);
    let gd = up(gate);
    let bd = up(bias);
    let logits = DevBuf::zeroed(rows * m5r::EXPERTS * 4).unwrap();
    let pick = DevBuf::zeroed(rows * m5r::TOP_K * 4).unwrap();
    let wts = DevBuf::zeroed(rows * m5r::TOP_K * 4).unwrap();
    unsafe {
        m5r::route(cp(&xd), cp(&gd), cp(&bd), rows, m5r::ROUTE_SCALE, logits.ptr(), pick.ptr(), wts.ptr(), st).unwrap();
    }
    st.sync().unwrap();
    (logits.to_vec().unwrap(), pick.to_vec().unwrap(), wts.to_vec().unwrap())
}

fn route_host_chunks(x: &[u16], gate: &[f32], bias: &[f32], rows: usize) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    if rows <= 129 {
        return m5r::route_host(x, gate, bias, rows, m5r::HIDDEN, m5r::EXPERTS, m5r::TOP_K, m5r::ROUTE_SCALE);
    }
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8).min(rows);
    let chunk_rows = rows.div_ceil(threads);
    let parts = std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for start in (0..rows).step_by(chunk_rows) {
            let n = chunk_rows.min(rows - start);
            let xr = &x[start * m5r::HIDDEN..(start + n) * m5r::HIDDEN];
            jobs.push(scope.spawn(move || {
                (start, n, m5r::route_host(xr, gate, bias, n, m5r::HIDDEN, m5r::EXPERTS, m5r::TOP_K, m5r::ROUTE_SCALE))
            }));
        }
        jobs.into_iter().map(|j| j.join().unwrap()).collect::<Vec<_>>()
    });
    let mut logits = vec![0.0; rows * m5r::EXPERTS];
    let mut pick = vec![0; rows * m5r::TOP_K];
    let mut wts = vec![0.0; rows * m5r::TOP_K];
    for (start, n, part) in parts {
        logits[start * m5r::EXPERTS..(start + n) * m5r::EXPERTS].copy_from_slice(&part.0);
        pick[start * m5r::TOP_K..(start + n) * m5r::TOP_K].copy_from_slice(&part.1);
        wts[start * m5r::TOP_K..(start + n) * m5r::TOP_K].copy_from_slice(&part.2);
    }
    (logits, pick, wts)
}

fn router_case(rng: &mut Rng, rows: usize) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
    let x = (0..rows * m5r::HIDDEN)
        .map(|i| {
            let heavy = if i % 997 == 0 { 20.0 } else { 1.0 };
            f32_to_bf16(rng.uniform(-0.7, 0.7) * heavy)
        })
        .collect();
    let gate = (0..m5r::EXPERTS * m5r::HIDDEN).map(|_| rng.uniform(-0.025, 0.025)).collect();
    let bias = (0..m5r::EXPERTS).map(|_| rng.uniform(-0.15, 0.15)).collect();
    (x, gate, bias)
}

#[test]
fn tiled_and_wide_router_rows_match_the_host_mirror_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4096_5eed);
    for rows in [1usize, 7, 8, 17, 129, 4096] {
        let (x, gate, bias) = router_case(&mut rng, rows);
        let got = run_route(&st, &x, &gate, &bias, rows);
        let want = route_host_chunks(&x, &gate, &bias, rows);
        assert_eq!(bits32(&got.0), bits32(&want.0), "rows {rows}: router logits bits differ");
        assert_eq!(got.1, want.1, "rows {rows}: router picks differ");
        assert_eq!(bits32(&got.2), bits32(&want.2), "rows {rows}: router weight bits differ");
        println!("M5OPT-ROUTER-BITS rows {rows}: logits/picks/weights bit-identical");
    }
}

#[test]
fn router_nan_keys_keep_the_legacy_scan_semantics() {
    gpu!();
    let st = Stream::new().unwrap();
    let rows = 3usize;
    let mut logits = vec![0.0f32; rows * m5r::EXPERTS];
    // A NaN at the first unchosen index blocks later finite keys in the legacy scan; a later NaN does not.
    logits[0] = f32::NAN;
    logits[1] = 80.0;
    logits[m5r::EXPERTS] = 80.0;
    logits[m5r::EXPERTS + 7] = f32::NAN;
    logits[2 * m5r::EXPERTS + 5] = f32::NAN;
    logits[2 * m5r::EXPERTS + 6] = f32::NAN;
    let mut bias = vec![0.0f32; m5r::EXPERTS];
    bias[11] = 0.25;
    let ld = up(&logits);
    let bd = up(&bias);
    let pick = DevBuf::zeroed(rows * m5r::TOP_K * 4).unwrap();
    let wts = DevBuf::zeroed(rows * m5r::TOP_K * 4).unwrap();
    unsafe {
        m5r::select(cp(&ld), cp(&bd), rows, m5r::EXPERTS, m5r::TOP_K, m5r::ROUTE_SCALE, pick.ptr(), wts.ptr(), &st).unwrap();
    }
    st.sync().unwrap();
    let gotp: Vec<i32> = pick.to_vec().unwrap();
    let gotw: Vec<f32> = wts.to_vec().unwrap();
    let mut wantp = vec![0; rows * m5r::TOP_K];
    let mut wantw = vec![0.0; rows * m5r::TOP_K];
    for r in 0..rows {
        m5r::select_mirror(
            &logits[r * m5r::EXPERTS..(r + 1) * m5r::EXPERTS],
            &bias,
            m5r::TOP_K,
            m5r::ROUTE_SCALE,
            &mut wantp[r * m5r::TOP_K..(r + 1) * m5r::TOP_K],
            &mut wantw[r * m5r::TOP_K..(r + 1) * m5r::TOP_K],
        );
    }
    assert_eq!(gotp, wantp, "NaN-key picks differ");
    // NaN payloads/signs are platform-propagation details of the final fp32 arithmetic, not selection order. Every
    // non-NaN weight is still compared bitwise; NaN positions must agree exactly.
    for (i, (&g, &w)) in gotw.iter().zip(&wantw).enumerate() {
        if g.is_nan() || w.is_nan() {
            assert!(g.is_nan() && w.is_nan(), "weight {i}: NaN position differs: {g} vs {w}");
        } else {
            assert_eq!(g.to_bits(), w.to_bits(), "weight {i}: finite bits differ");
        }
    }
    assert!(gotw.iter().any(|v| v.is_nan()), "test input did not exercise NaN weights");
}

fn median_ms(st: &Stream, mut launch: impl FnMut()) -> f64 {
    let t = EventTimer::new(2).unwrap();
    launch();
    st.sync().unwrap();
    let mut v = Vec::new();
    for _ in 0..5 {
        t.record(0, st).unwrap();
        launch();
        t.record(1, st).unwrap();
        v.push(t.ms(0, 1).unwrap() as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn router_speed_at_1024_and_4096_rows() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4096_b311);
    println!("| rows | optimized router ms |");
    println!("|---:|---:|");
    for rows in [1024usize, 4096] {
        let (x, gate, bias) = router_case(&mut rng, rows);
        let xd = up(&x);
        let gd = up(&gate);
        let bd = up(&bias);
        let logits = DevBuf::zeroed(rows * m5r::EXPERTS * 4).unwrap();
        let pick = DevBuf::zeroed(rows * m5r::TOP_K * 4).unwrap();
        let wts = DevBuf::zeroed(rows * m5r::TOP_K * 4).unwrap();
        let ms = median_ms(&st, || unsafe {
            m5r::route(cp(&xd), cp(&gd), cp(&bd), rows, m5r::ROUTE_SCALE, logits.ptr(), pick.ptr(), wts.ptr(), &st).unwrap();
        });
        println!("| {rows} | {ms:.3} |");
    }
}

fn rnd_attn_bf16(rng: &mut Rng, n: usize) -> Vec<u16> {
    (0..n).map(|_| m5a::f32_to_bf16(rng.uniform(-0.7, 0.7))).collect()
}

fn prefill_rows_with_context(
    st: &Stream,
    q: &[u16],
    pool: &m5a::KvPool,
    table: &BlockTable,
    positions: &[i32],
    slots: &[i32],
    workspace_context: usize,
    launch_context: usize,
    piece: usize,
) -> Vec<u16> {
    let rows = positions.len();
    let qd = up(q);
    let out = DevBuf::zeroed_view(rows * m5a::Q_ROW_ELEMS * 2).unwrap();
    let cap = piece.max(1).min(rows.max(1));
    let mut ws = m5a::AttnWorkspace::new_with_prefill_rows(1, cap, workspace_context).unwrap();
    for first in (0..rows).step_by(cap) {
        let n = cap.min(rows - first);
        let idx = RowIndex::from_host(&slots[first..first + n], &positions[first..first + n]).unwrap();
        let qb = qd.subview(first * m5a::Q_ROW_ELEMS * 2, n * m5a::Q_ROW_ELEMS * 2);
        let mut ob = out.subview(first * m5a::Q_ROW_ELEMS * 2, n * m5a::Q_ROW_ELEMS * 2);
        unsafe { m5a::prefill_with_context(&qb, pool, table, &idx, &mut ob, &mut ws, launch_context, st).unwrap() };
    }
    st.sync().unwrap();
    out.to_vec().unwrap()
}

#[test]
fn attention_chunking_and_empty_splits_are_bit_exact_across_the_32k_boundary() {
    gpu!();
    let st = Stream::new().unwrap();
    let cache_tokens = 32_769usize;
    let rows = 128usize;
    let first_pos = cache_tokens - rows;
    let pages = cache_tokens.div_ceil(m5a::BLOCK_TOKENS);
    let table_host = vec![(0..pages as u32).collect::<Vec<_>>()];
    let table = BlockTable::from_host(&table_host, pages).unwrap();
    let pool = m5a::KvPool::new(pages).unwrap();
    let mut rng = Rng(0x3276_8001);

    // Fill the causal cache once. Future keys cannot affect a row through the causal mask, so this is equivalent to
    // incremental cache writes while letting one cache serve every chunking below.
    let positions: Vec<i32> = (0..cache_tokens as i32).collect();
    let slots = vec![0i32; cache_tokens];
    for first in (0..cache_tokens).step_by(4096) {
        let n = 4096usize.min(cache_tokens - first);
        let k = rnd_attn_bf16(&mut rng, n * m5a::KV_ROW_ELEMS);
        let v = rnd_attn_bf16(&mut rng, n * m5a::KV_ROW_ELEMS);
        let kd = up(&k);
        let vd = up(&v);
        let idx = RowIndex::from_host(&slots[first..first + n], &positions[first..first + n]).unwrap();
        unsafe { m5a::kv_write(&kd, &vd, &pool, &table, &idx, &st).unwrap() };
    }
    st.sync().unwrap();

    let q = rnd_attn_bf16(&mut rng, rows * m5a::Q_ROW_ELEMS);
    let qpos: Vec<i32> = (first_pos as i32..cache_tokens as i32).collect();
    let qslots = vec![0i32; rows];
    let one = prefill_rows_with_context(&st, &q, &pool, &table, &qpos, &qslots, cache_tokens, cache_tokens, rows);
    for piece in [1usize, 17, 37, 64] {
        let got = prefill_rows_with_context(&st, &q, &pool, &table, &qpos, &qslots, cache_tokens, cache_tokens, piece);
        assert_eq!(got, one, "piece {piece}: chunking across the 32,768-key split changed output bits");
    }

    // A 98,304-position workspace has an entirely empty third split for this launch. Its extra CTAs must not move a bit.
    let wide = prefill_rows_with_context(&st, &q, &pool, &table, &qpos, &qslots, 98_304, cache_tokens, 37);
    assert_eq!(wide, one, "empty split CTAs changed output bits");
    println!(
        "M5OPT-ATTN-BOUNDARY rows {rows} positions {first_pos}..{}: chunking and empty split CTAs bit-exact",
        cache_tokens - 1
    );
}

#[test]
fn attention_split_and_workspace_layouts_are_in_lockstep() {
    gpu!();
    assert_eq!(m5pf::FLASH_SPLIT_KEYS, 32_768);
    assert_eq!(m5pf::FLASH_ROWS_PER_CTA, 8, "the host row-block bound stays the conservative eight-row bound");
    for rows in [1usize, 3, 1024] {
        for ctx in [8_192usize, 32_768, 65_536, 262_144] {
            assert_eq!(
                m5pf::ffi_flash_workspace_bytes(rows, ctx),
                m5pf::flash_workspace_bytes(rows, ctx),
                "rows {rows} context {ctx}: host/CUDA flash workspace mismatch"
            );
        }
    }
    println!("M5OPT-ATTN split keys {}, host conservative row bound {}", m5pf::FLASH_SPLIT_KEYS, m5pf::FLASH_ROWS_PER_CTA);
}
