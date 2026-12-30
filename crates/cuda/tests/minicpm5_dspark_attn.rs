//! MiniCPM5 DSpark draft attention: the composition the draft runs — non-causal block attention at the target's exact
//! attention geometry (32 query over 2 KV heads of 128, bf16 pages of 256 tokens) built from `minicpm5_attn`'s
//! split-K decode kernel and the generic `glue::attn_prep` norm+RoPE step. No new kernel exists (see
//! `gb_cuda::minicpm5_dspark`); these tests pin what the composition must guarantee:
//!
//! * `attn_prep` at the draft's head counts matches the host reference (the 34-head warp-loop path no other shape
//!   exercises), at positions up to the 524,288-token context;
//! * the position-bound trick is exactly the DSpark non-causal block attention: bitwise against the kernel's bit
//!   mirror at committed lengths across the 512-key chunk boundaries (1, 511, 512, 513, 4096, 65536), and within
//!   bf16 tolerance of an independent plain-fp32 reference of the semantics;
//! * visibility is exactly the committed context plus the whole block: keys past the block end never participate, and
//!   keys after a row's true position do (non-causal);
//! * rows are batch-invariant, and a hole page reads as zeros exactly like the mirror documents.
#![cfg(not(gb_no_cuda))]
#![allow(clippy::needless_range_loop)]
mod common;

use common::Rng;
use gb_cuda::attention::{BlockTable, RowIndex};
use gb_cuda::glue::{self, AttnPrepCfg};
use gb_cuda::minicpm5_attn as m5a;
use gb_cuda::minicpm5_dspark as dsp;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};
use std::ffi::c_void;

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
fn zeros(bytes: usize) -> DevBuf {
    DevBuf::zeroed(bytes).unwrap()
}
fn cp(b: &DevBuf) -> *const c_void {
    b.ptr() as *const c_void
}
fn mp(b: &DevBuf) -> *mut c_void {
    b.ptr()
}
fn dl<T: Copy + Default>(b: &DevBuf) -> Vec<T> {
    b.to_vec().unwrap()
}

/// The draft's exact prep shape: 32 query heads over 2 KV heads of 128, no gate, the full head width rotary at the
/// draft config's theta.
const PREP: AttnPrepCfg =
    AttnPrepCfg { heads: 32, kv_heads: 2, head_dim: 128, rotary_dim: 128, has_gate: false, eps: 1e-6, theta: 5e6 };

fn rnd_bf16(rng: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<u16> {
    (0..n).map(|_| f32_to_bf16(rng.uniform(lo, hi))).collect()
}

// ----------------------------------------------------------------------------------------------------- prep reference

fn butterfly32(mut a: [f32; 32]) -> f32 {
    // the kernel's xor-butterfly order: lane l folds l^16, l^8, ... — for a sum this is the fixed tree below
    for off in [16usize, 8, 4, 2, 1] {
        for l in 0..32 {
            if l & off == 0 {
                a[l] = a[l] + a[l + off];
            }
        }
    }
    a[0]
}

fn prep_head_ref(x: &[u16], w: &[f32], eps: f32, pos: i32, rotary: usize, theta: f32) -> (Vec<f64>, Vec<f64>) {
    let hd = x.len();
    let f: Vec<f32> = x.iter().map(|&v| bf16_to_f32(v)).collect();
    let mut lanes = [0f32; 32];
    for (l, la) in lanes.iter_mut().enumerate() {
        let mut s = 0f32;
        for j in 0..hd / 32 {
            let v = f[l + 32 * j];
            s += v * v;
        }
        *la = s;
    }
    let ss = butterfly32(lanes);
    let inv = 1.0f32 / (ss / hd as f32 + eps).sqrt();
    let n: Vec<f32> = (0..hd).map(|d| ((f[d] * inv) * w[d]) as f32).collect();
    // the kernel rounds the normed value to bf16 before the rotation (`rbf` in attn_prep_k)
    let nb: Vec<f32> = n.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
    let mut out: Vec<f64> = nb.iter().map(|&v| v as f64).collect();
    let mut scale: Vec<f64> = nb.iter().map(|&v| (v as f64).abs()).collect();
    let half = rotary / 2;
    for i in 0..half {
        let invf = (theta as f64).powf(-((2 * i) as f64) / rotary as f64) as f32;
        let ang = (pos as f32 * invf) as f64;
        let (c, s) = (ang.cos(), ang.sin());
        let (a, b) = (nb[i] as f64, nb[i + half] as f64);
        out[i] = a * c - b * s;
        out[i + half] = b * c + a * s;
        scale[i] = a.abs().max(b.abs());
        scale[i + half] = scale[i];
    }
    (out, scale)
}

fn weights(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.uniform(0.5, 1.5)).collect()
}

#[test]
fn prep_matches_host_reference_at_the_draft_geometry() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0xD5AA);
    let (h, kv, hd) = (PREP.heads, PREP.kv_heads, PREP.head_dim);
    // positions across the whole native context, including past 2^18 where fp32 angle arithmetic coarsens
    let pos: Vec<i32> = vec![0, 1, 2, 63, 1000, 40_000, 131_071, 262_144, 300_001, 524_280];
    let rows = pos.len();
    let q_in = rnd_bf16(&mut rng, rows * h * hd, -1.0, 1.0);
    let k_in = rnd_bf16(&mut rng, rows * kv * hd, -1.0, 1.0);
    let qw = weights(&mut rng, hd);
    let kw = weights(&mut rng, hd);
    let (dq, dk, dp, dqw, dkw) = (up(&q_in), up(&k_in), up(&pos), up(&qw), up(&kw));
    let dqo = zeros(rows * h * hd * 2);
    let dko = zeros(rows * kv * hd * 2);
    unsafe {
        glue::attn_prep(
            &PREP,
            cp(&dq),
            cp(&dk),
            cp(&dp),
            cp(&dqw),
            cp(&dkw),
            mp(&dqo),
            core::ptr::null_mut(),
            mp(&dko),
            rows,
            &st,
        )
        .unwrap()
    };
    st.sync().unwrap();
    let (gotq, gotk) = (dl::<u16>(&dqo), dl::<u16>(&dko));
    let (mut bad, mut total) = (0usize, 0usize);
    for r in 0..rows {
        for hh in 0..h {
            let src = &q_in[(r * h + hh) * hd..(r * h + hh + 1) * hd];
            let want = prep_head_ref(src, &qw, PREP.eps, pos[r], PREP.rotary_dim, PREP.theta);
            let base = (r * h + hh) * hd;
            for d in 0..hd {
                let g = bf16_to_f32(gotq[base + d]) as f64;
                let tol = want.0[d].abs() / 256.0 + 1e-5 * want.1[d] + 1e-30;
                total += 1;
                assert!((g - want.0[d]).abs() <= tol, "q r{r} h{hh} d{d}: got {g} want {} tol {tol}", want.0[d]);
                bad += (f32_to_bf16(want.0[d] as f32) != gotq[base + d]) as usize;
            }
        }
        for hh in 0..kv {
            let src = &k_in[(r * kv + hh) * hd..(r * kv + hh + 1) * hd];
            let want = prep_head_ref(src, &kw, PREP.eps, pos[r], PREP.rotary_dim, PREP.theta);
            let base = (r * kv + hh) * hd;
            for d in 0..hd {
                let g = bf16_to_f32(gotk[base + d]) as f64;
                let tol = want.0[d].abs() / 256.0 + 1e-5 * want.1[d] + 1e-30;
                total += 1;
                assert!((g - want.0[d]).abs() <= tol, "k r{r} h{hh} d{d}: got {g} want {} tol {tol}", want.0[d]);
                bad += (f32_to_bf16(want.0[d] as f32) != gotk[base + d]) as usize;
            }
        }
    }
    assert!(bad * 50 <= total, "{bad} of {total} elements are not the nearest bf16 of the reference");
}

// -------------------------------------------------------------------------------------------------- block attention

/// One stream's draft scenario: `committed` context rows plus one 7-row block, all written at their true positions;
/// the block's queries run at the visibility bound `committed + 6`.
struct Scenario {
    q: Vec<u16>,
    tables: Vec<Vec<u32>>,
    pool_blocks: usize,
    committed: usize,
    pool: m5a::KvPool,
    table: BlockTable,
}

fn build_scenario(st: &Stream, committed: usize, seed: u64) -> Scenario {
    let mut rng = Rng(seed);
    let block = dsp::BLOCK_ROWS;
    let len = committed + block;
    let k = rnd_bf16(&mut rng, len * m5a::KV_ROW_ELEMS, -0.75, 0.75);
    let v = rnd_bf16(&mut rng, len * m5a::KV_ROW_ELEMS, -0.75, 0.75);
    let q = rnd_bf16(&mut rng, block * m5a::Q_ROW_ELEMS, -0.75, 0.75);
    let positions: Vec<i32> = (0..len as i32).collect();
    let slots = vec![0i32; len];
    let pages = len.div_ceil(m5a::BLOCK_TOKENS).max(1);
    // reverse the physical pages so the table is not the identity
    let table: Vec<u32> = (0..pages as u32).rev().collect();
    let max_blocks = table.len();
    let bt = BlockTable::from_host(&[table.clone()], max_blocks).unwrap();
    let pool = m5a::KvPool::new(pages).unwrap();
    let kd = up(&k);
    let vd = up(&v);
    let idx = RowIndex::from_host(&slots, &positions).unwrap();
    unsafe { m5a::kv_write(&kd, &vd, &pool, &bt, &idx, st).unwrap() };
    st.sync().unwrap();
    Scenario { q, tables: vec![table], pool_blocks: pages, committed, pool, table: bt }
}

/// Device attention of the scenario's block rows at the non-causal visibility bound.
fn device_block_attn(sc: &Scenario, st: &Stream) -> Vec<u16> {
    let block = dsp::BLOCK_ROWS;
    let bound = dsp::block_visibility(sc.committed, block) as i32;
    let slots = vec![0i32; block];
    let vis = vec![bound; block];
    let qd = up(&sc.q);
    let idx = RowIndex::from_host(&slots, &vis).unwrap();
    let mut out = zeros(block * m5a::Q_ROW_ELEMS * 2);
    let ctx = bound as usize + 1;
    let mut ws = m5a::AttnWorkspace::new(block, ctx).unwrap();
    unsafe { m5a::decode(&qd, &sc.pool, &sc.table, &idx, &mut out, &mut ws, ctx, st).unwrap() };
    st.sync().unwrap();
    dl(&out)
}

/// The kernel's bit mirror of the same launch: the cache rebuilt on the host, the rows at the same inflated positions.
fn mirror_block_attn(sc: &Scenario) -> Vec<u16> {
    let block = dsp::BLOCK_ROWS;
    let bound = dsp::block_visibility(sc.committed, block) as i32;
    let max_blocks = sc.tables[0].len();
    let mut flat = vec![-1i32; max_blocks];
    for (i, &b) in sc.tables[0].iter().enumerate() {
        flat[i] = b as i32;
    }
    // rebuild the cache contents exactly: the mirror's kv_write_host transcribes the same writes, so re-run the writes
    // the scenario issued (positions 0..committed+block of slot 0) from the pool itself is not possible on the host —
    // the scenario's writes are deterministic, so download the pool planes instead
    let elems = sc.pool_blocks * m5a::BLOCK_TOKENS * m5a::KV_ROW_ELEMS;
    let mut kc = vec![0u16; elems];
    let mut vc = vec![0u16; elems];
    sc.pool.k.download_range(0, &mut kc).unwrap();
    sc.pool.v.download_range(0, &mut vc).unwrap();
    let slots = vec![0i32; block];
    let vis = vec![bound; block];
    m5a::cpu::causal_gqa_ref(&sc.q, &kc, &vc, &flat, max_blocks, &slots, &vis)
}

#[test]
fn block_attention_is_bit_exact_against_the_mirror_across_chunk_boundaries() {
    gpu!();
    let st = Stream::new().unwrap();
    // committed lengths at and around the 512-key split chunks and the 256-token pages, plus a 65536-token context
    for committed in [0usize, 1, 255, 256, 505, 511, 512, 513, 4096, 65536] {
        let sc = build_scenario(&st, committed, 0xB10C_0000 + committed as u64);
        let got = device_block_attn(&sc, &st);
        let want = mirror_block_attn(&sc);
        assert_eq!(got, want, "committed {committed}: the block attention differs from the bit transcription");
    }
}

#[test]
fn block_attention_matches_the_independent_semantics_reference() {
    gpu!();
    let st = Stream::new().unwrap();
    for committed in [0usize, 1, 300, 1024, 4096] {
        let sc = build_scenario(&st, committed, 0xB10C_1000 + committed as u64);
        let got = device_block_attn(&sc, &st);
        let block = dsp::BLOCK_ROWS;
        let bound = dsp::block_visibility(sc.committed, block) as i32;
        let max_blocks = sc.tables[0].len();
        let mut flat = vec![-1i32; max_blocks];
        for (i, &b) in sc.tables[0].iter().enumerate() {
            flat[i] = b as i32;
        }
        let elems = sc.pool_blocks * m5a::BLOCK_TOKENS * m5a::KV_ROW_ELEMS;
        let mut kc = vec![0u16; elems];
        let mut vc = vec![0u16; elems];
        sc.pool.k.download_range(0, &mut kc).unwrap();
        sc.pool.v.download_range(0, &mut vc).unwrap();
        let slots = vec![0i32; block];
        let vis = vec![bound; block];
        let want = dsp::host::block_attention_ref(&sc.q, &kc, &vc, &flat, max_blocks, &slots, &vis);
        // fp32 reference vs fixed-order bf16 kernel: close, not bitwise; the scale of a softmax output is the inputs'
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let (gf, wf) = (bf16_to_f32(g) as f64, bf16_to_f32(w) as f64);
            assert!((gf - wf).abs() <= 0.02 * wf.abs() + 0.002, "committed {committed} element {i}: device {gf} reference {wf}");
        }
    }
}

#[test]
fn visibility_is_the_whole_block_and_nothing_past_it() {
    gpu!();
    let st = Stream::new().unwrap();
    let committed = 700usize;
    let sc = build_scenario(&st, committed, 0xB10C_2000);
    let got = device_block_attn(&sc, &st);
    let block = dsp::BLOCK_ROWS;
    // 1. non-causal: row 0's output differs from what causal-at-its-true-position attention would give — the rows
    //    after it in the block participate. Causal row 0 sees positions 0..=committed (itself only of the block).
    let causal_vis: Vec<i32> = (0..block).map(|j| (committed + j) as i32).collect();
    {
        let qd = up(&sc.q);
        let slots = vec![0i32; block];
        let idx = RowIndex::from_host(&slots, &causal_vis).unwrap();
        let mut out = zeros(block * m5a::Q_ROW_ELEMS * 2);
        let ctx = *causal_vis.last().unwrap() as usize + 1;
        let mut ws = m5a::AttnWorkspace::new(block, ctx).unwrap();
        unsafe { m5a::decode(&qd, &sc.pool, &sc.table, &idx, &mut out, &mut ws, ctx, &st).unwrap() };
        st.sync().unwrap();
        let causal = dl::<u16>(&out);
        assert_ne!(
            &causal[..m5a::Q_ROW_ELEMS],
            &got[..m5a::Q_ROW_ELEMS],
            "row 0 must see the rows after it in the block (non-causal)"
        );
    }
    // 2. nothing past the block end participates: rewrite the scenario into a wider pool whose pages continue past
    //    the block end, write large garbage K/V at positions bound+1.., and the output must not move one bit.
    {
        let mut rng = Rng(0xB10C_2100);
        let extra = 40usize;
        let first = committed + block;
        let len = first + extra;
        let pages = len.div_ceil(m5a::BLOCK_TOKENS).max(1);
        let table: Vec<u32> = (0..pages as u32).rev().collect();
        let bt = BlockTable::from_host(&[table.clone()], pages).unwrap();
        let pool = m5a::KvPool::new(pages).unwrap();
        // the original rows at their true positions (rebuilt from the same seed sequence)
        let mut rng2 = Rng(0xB10C_2000);
        let len0 = committed + block;
        let k0 = rnd_bf16(&mut rng2, len0 * m5a::KV_ROW_ELEMS, -0.75, 0.75);
        let v0 = rnd_bf16(&mut rng2, len0 * m5a::KV_ROW_ELEMS, -0.75, 0.75);
        let positions0: Vec<i32> = (0..len0 as i32).collect();
        let slots0 = vec![0i32; len0];
        let kd = up(&k0);
        let vd = up(&v0);
        let idx0 = RowIndex::from_host(&slots0, &positions0).unwrap();
        unsafe { m5a::kv_write(&kd, &vd, &pool, &bt, &idx0, &st).unwrap() };
        // the garbage rows past the block end
        let kx = rnd_bf16(&mut rng, extra * m5a::KV_ROW_ELEMS, -4.0, 4.0);
        let vx = rnd_bf16(&mut rng, extra * m5a::KV_ROW_ELEMS, -4.0, 4.0);
        let positionsx: Vec<i32> = (first..first + extra).map(|p| p as i32).collect();
        let slotsx = vec![0i32; extra];
        let kd = up(&kx);
        let vd = up(&vx);
        let idxx = RowIndex::from_host(&slotsx, &positionsx).unwrap();
        unsafe { m5a::kv_write(&kd, &vd, &pool, &bt, &idxx, &st).unwrap() };
        st.sync().unwrap();
        let sc2 = Scenario { q: sc.q.clone(), tables: vec![table], pool_blocks: pages, committed, pool, table: bt };
        let got2 = device_block_attn(&sc2, &st);
        assert_eq!(got, got2, "keys past the block end must not participate, bit for bit");
    }
}

#[test]
fn rows_are_batch_invariant() {
    gpu!();
    let st = Stream::new().unwrap();
    let committed = 300usize;
    let sc = build_scenario(&st, committed, 0xB10C_3000);
    let block = dsp::BLOCK_ROWS;
    let bound = dsp::block_visibility(committed, block) as i32;
    let whole = device_block_attn(&sc, &st);
    // one row a launch: the bits do not move
    for r in 0..block {
        let qrow = &sc.q[r * m5a::Q_ROW_ELEMS..(r + 1) * m5a::Q_ROW_ELEMS];
        let qd = up(qrow);
        let idx = RowIndex::from_host(&[0i32], &[bound]).unwrap();
        let mut out = zeros(m5a::Q_ROW_ELEMS * 2);
        let ctx = bound as usize + 1;
        let mut ws = m5a::AttnWorkspace::new(1, ctx).unwrap();
        unsafe { m5a::decode(&qd, &sc.pool, &sc.table, &idx, &mut out, &mut ws, ctx, &st).unwrap() };
        st.sync().unwrap();
        let one = dl::<u16>(&out);
        assert_eq!(
            &whole[r * m5a::Q_ROW_ELEMS..(r + 1) * m5a::Q_ROW_ELEMS],
            &one[..],
            "row {r} alone differs from the 7-row batch"
        );
    }
    // reversed order in one batch
    let rev: Vec<usize> = (0..block).rev().collect();
    let mut qrev = vec![0u16; block * m5a::Q_ROW_ELEMS];
    for (i, &r) in rev.iter().enumerate() {
        qrev[i * m5a::Q_ROW_ELEMS..(i + 1) * m5a::Q_ROW_ELEMS]
            .copy_from_slice(&sc.q[r * m5a::Q_ROW_ELEMS..(r + 1) * m5a::Q_ROW_ELEMS]);
    }
    let qd = up(&qrev);
    let slots = vec![0i32; block];
    let vis = vec![bound; block];
    let idx = RowIndex::from_host(&slots, &vis).unwrap();
    let mut out = zeros(block * m5a::Q_ROW_ELEMS * 2);
    let ctx = bound as usize + 1;
    let mut ws = m5a::AttnWorkspace::new(block, ctx).unwrap();
    unsafe { m5a::decode(&qd, &sc.pool, &sc.table, &idx, &mut out, &mut ws, ctx, &st).unwrap() };
    st.sync().unwrap();
    let got = dl::<u16>(&out);
    for (i, &r) in rev.iter().enumerate() {
        assert_eq!(
            &got[i * m5a::Q_ROW_ELEMS..(i + 1) * m5a::Q_ROW_ELEMS],
            &whole[r * m5a::Q_ROW_ELEMS..(r + 1) * m5a::Q_ROW_ELEMS],
            "row {r} reversed differs"
        );
    }
}

#[test]
fn a_hole_page_reads_as_zeros_exactly_like_the_mirror() {
    gpu!();
    let st = Stream::new().unwrap();
    // the draft never has holes in its visible range (its tables cover the committed context densely), but the page
    // walk's rule for one is pinned: keys on a negative page read as zeros, device and mirror alike
    let committed = 300usize;
    let sc = build_scenario(&st, committed, 0xB10C_4000);
    let block = dsp::BLOCK_ROWS;
    let bound = dsp::block_visibility(committed, block) as i32;
    let max_blocks = sc.tables[0].len();
    // page index 1 (positions 256..511, inside the visible range) becomes a hole
    let mut flat = vec![-1i32; max_blocks];
    for (i, &b) in sc.tables[0].iter().enumerate() {
        flat[i] = if i == 1 { -1 } else { b as i32 };
    }
    let mut bt = BlockTable::from_host(&sc.tables, max_blocks).unwrap();
    bt.buf.upload(&flat).unwrap();
    let slots = vec![0i32; block];
    let vis = vec![bound; block];
    let qd = up(&sc.q);
    let idx = RowIndex::from_host(&slots, &vis).unwrap();
    let mut out = zeros(block * m5a::Q_ROW_ELEMS * 2);
    let ctx = bound as usize + 1;
    let mut ws = m5a::AttnWorkspace::new(block, ctx).unwrap();
    unsafe { m5a::decode(&qd, &sc.pool, &bt, &idx, &mut out, &mut ws, ctx, &st).unwrap() };
    st.sync().unwrap();
    let got = dl::<u16>(&out);
    let elems = sc.pool_blocks * m5a::BLOCK_TOKENS * m5a::KV_ROW_ELEMS;
    let mut kc = vec![0u16; elems];
    let mut vc = vec![0u16; elems];
    sc.pool.k.download_range(0, &mut kc).unwrap();
    sc.pool.v.download_range(0, &mut vc).unwrap();
    let want = m5a::cpu::causal_gqa_ref(&sc.q, &kc, &vc, &flat, max_blocks, &slots, &vis);
    assert_eq!(got, want, "a hole page must read as zeros, bit for bit with the mirror");
    // and it must differ from the hole-less run: the hole is really in the visible range
    let whole = device_block_attn(&sc, &st);
    assert_ne!(got, whole, "the hole has to change the output or the test proves nothing");
}

#[test]
fn two_streams_in_one_launch_do_not_interfere() {
    gpu!();
    let st = Stream::new().unwrap();
    // one pool, two slots with disjoint page spans and different committed lengths
    let block = dsp::BLOCK_ROWS;
    let mut rng = Rng(0xB10C_5000);
    let lens = [520usize, 40usize];
    let pages0 = (lens[0] + block).div_ceil(m5a::BLOCK_TOKENS);
    let pages1 = (lens[1] + block).div_ceil(m5a::BLOCK_TOKENS);
    let pool_blocks = pages0 + pages1;
    let max_blocks = pages0.max(pages1) + 1;
    let t0: Vec<u32> = (0..pages0 as u32).collect();
    let t1: Vec<u32> = (0..pages1 as u32).map(|p| p + pages0 as u32).collect();
    let tables = vec![t0.clone(), t1.clone()];
    let bt = BlockTable::from_host(&tables, max_blocks).unwrap();
    let pool = m5a::KvPool::new(pool_blocks).unwrap();
    for (slot, &len) in lens.iter().enumerate() {
        let total = len + block;
        let k = rnd_bf16(&mut rng, total * m5a::KV_ROW_ELEMS, -0.75, 0.75);
        let v = rnd_bf16(&mut rng, total * m5a::KV_ROW_ELEMS, -0.75, 0.75);
        let positions: Vec<i32> = (0..total as i32).collect();
        let slots = vec![slot as i32; total];
        let kd = up(&k);
        let vd = up(&v);
        let idx = RowIndex::from_host(&slots, &positions).unwrap();
        unsafe { m5a::kv_write(&kd, &vd, &pool, &bt, &idx, &st).unwrap() };
    }
    st.sync().unwrap();
    let q = rnd_bf16(&mut rng, 2 * block * m5a::Q_ROW_ELEMS, -0.75, 0.75);
    // one launch: rows 0..6 slot 0, rows 7..13 slot 1
    let mut slots = Vec::new();
    let mut vis = Vec::new();
    for (slot, &len) in lens.iter().enumerate() {
        for _ in 0..block {
            slots.push(slot as i32);
            vis.push((len + block - 1) as i32);
        }
    }
    let qd = up(&q);
    let idx = RowIndex::from_host(&slots, &vis).unwrap();
    let mut out = zeros(2 * block * m5a::Q_ROW_ELEMS * 2);
    let ctx = *vis.iter().max().unwrap() as usize + 1;
    let mut ws = m5a::AttnWorkspace::new(2 * block, ctx).unwrap();
    unsafe { m5a::decode(&qd, &pool, &bt, &idx, &mut out, &mut ws, ctx, &st).unwrap() };
    st.sync().unwrap();
    let both = dl::<u16>(&out);
    // the mirror computes the same rows independently
    let mut flat = vec![-1i32; 2 * max_blocks];
    for (slot, t) in tables.iter().enumerate() {
        for (i, &b) in t.iter().enumerate() {
            flat[slot * max_blocks + i] = b as i32;
        }
    }
    let elems = pool_blocks * m5a::BLOCK_TOKENS * m5a::KV_ROW_ELEMS;
    let mut kc = vec![0u16; elems];
    let mut vc = vec![0u16; elems];
    pool.k.download_range(0, &mut kc).unwrap();
    pool.v.download_range(0, &mut vc).unwrap();
    let want = m5a::cpu::causal_gqa_ref(&q, &kc, &vc, &flat, max_blocks, &slots, &vis);
    assert_eq!(both, want, "two streams in one launch differ from the independent rows");
}
