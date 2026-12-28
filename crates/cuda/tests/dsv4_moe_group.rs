//! DeepSeek-V4.1's routed-expert block on the device (`src/dsv4_moe.rs`'s `MoeScratch` / `moe_experts`,
//! `csrc/dsv4_moe_group.cu`): grouping, gather, per-expert segments at each expert's own bit width, and the weighted
//! scatter-add.
//!
//! # What is compared, and against what
//!
//! The reference is the *same arithmetic done per token*: for every `(row, k)` slot, run its expert's `w1` and `w3` on
//! one row, apply the clamps and the silu on the host in fp32 (rounding once to fp16, exactly as the kernel does), run
//! `w2` on that one row, and accumulate `w * y` into the row in fp32 in ascending `k`. That is the old host-driven loop,
//! which is the thing this replaces — so the test pins the grouping, the permutation, the packing, the segment views, the
//! dtypes and the scatter against it. The GEMM itself is not re-derived here: it is the same `Exl3Weights::forward` on
//! both sides, and `exl3_big.rs` / the EXL3 suite pin it against the decode path and the pack.
//!
//! The experts are **mixed-K**: each of the four experts has its own `(w1, w2, w3)` bit widths (1..6, and `w1 != w3`),
//! its own codebook, and its own random trellis, so a block that assumed one width for the layer decodes garbage.
//!
//! GPU tests self-skip with "not run: no device" when there is no device.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod common;

use common::Rng;
use gb_cuda::dsv4_moe::{moe_experts, swiglu_scalar, MoeGroups, MoeScratch};
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::rt::Block;
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::checkpoint::{Group, LoadedGroup};
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_exl3::Bits;
use gb_exl3::Codebook;
use std::sync::Arc;

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("not run: no device");
            return;
        }
    };
}

const H: usize = 256; // model width
const I: usize = 128; // expert width
const E: usize = 4; // experts
const TOPK: usize = 3;
const LIMIT: f32 = 10.0;

fn normal(r: &mut Rng) -> f64 {
    let (a, b) = ((r.next_u64() >> 11) as f64 / (1u64 << 53) as f64, (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64);
    (-2.0 * a.max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

fn scale_vec(r: &mut Rng, n: usize, mag: f64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            f16_to_f64(f64_to_f16(
                (if r.next_u64() & 1 == 1 { -1.0 } else { 1.0 }) * mag * (0.5 + (r.next_u64() >> 40) as f64 / 16777216.0),
            ))
        })
        .collect()
}

/// One projection's raw parts, as the pack states them: random trellis words, fp16 scales.
struct Parts {
    k: usize,
    n: usize,
    /// Twice the bits per weight — the width the trellis stores and the grouped kernels dispatch on. Odd for the
    /// half-integer widths 1.5/2.5/3.5 bpw.
    k2: usize,
    cb: Codebook,
    trellis: Vec<i16>,
    suh: Vec<f64>,
    svh: Vec<f64>,
}

fn parts(r: &mut Rng, k: usize, n: usize, k2: usize, cb: Codebook) -> Parts {
    // a 16 x 16 tile is 8 * k2 int16 words (`gbx::tile_words<K2>() * 2`)
    let words = (k / 16) * (n / 16) * 8 * k2;
    Parts {
        k,
        n,
        k2,
        cb,
        trellis: (0..words).map(|_| r.next_u64() as i16).collect(),
        suh: scale_vec(r, k, 1.0),
        svh: scale_vec(r, n, 1.0 / (k as f64).sqrt()),
    }
}

fn group_of(p: &Parts) -> Group {
    Group {
        prefix: "synthetic".into(),
        bits: Bits::from_twice(p.k2 as u8).expect("k2 is a width the pack writes, twice the bits"),
        codebook: p.cb,
        k: p.k,
        n: p.n,
        in_scales: "suh",
        out_scales: "svh",
        bias: false,
        files: vec![],
        bytes: 0,
    }
}

fn triples() -> Vec<[(usize, Codebook); 3]> {
    // (w1, w2, w3) a expert, as (K2, codebook); w1 != w3 on every expert, and both ends of the pack's 1..=6 bits range
    vec![
        [(2, Codebook::Mul1), (12, Codebook::Mcg), (6, Codebook::Inst3)],
        [(12, Codebook::Inst3), (2, Codebook::Mul1), (12, Codebook::Mcg)],
        [(6, Codebook::Mcg), (6, Codebook::Inst3), (2, Codebook::Mul1)],
        [(4, Codebook::Mul1), (8, Codebook::Mcg), (10, Codebook::Inst3)],
    ]
}

/// A bank the grouped kernels can run: every projection `Codebook::Mul1` (the pack's experts are mul1) and a `K2` in
/// `2..=8`, the half-integer widths included. `(w1, w3)` differ from `w2` on both experts, and one expert is a mixed
/// even/odd triple so an odd width has to work next to an even one.
fn half_k2_triples() -> Vec<[(usize, Codebook); 3]> {
    vec![
        [(2, Codebook::Mul1), (3, Codebook::Mul1), (2, Codebook::Mul1)],
        [(3, Codebook::Mul1), (5, Codebook::Mul1), (3, Codebook::Mul1)],
        [(5, Codebook::Mul1), (7, Codebook::Mul1), (5, Codebook::Mul1)],
        [(7, Codebook::Mul1), (8, Codebook::Mul1), (6, Codebook::Mul1)],
    ]
}

/// One bank of experts with the given `(K2, codebook)` triples: `[expert][w1, w2, w3]`, each projection its own width.
fn bank_parts_of(triples: &[[(usize, Codebook); 3]]) -> Vec<[Parts; 3]> {
    let mut r = Rng(0x4453_5634_3121);
    triples
        .iter()
        .map(|t| [parts(&mut r, H, I, t[0].0, t[0].1), parts(&mut r, I, H, t[1].0, t[1].1), parts(&mut r, H, I, t[2].0, t[2].1)])
        .collect()
}

/// The four experts of the test bank: `[expert][w1, w2, w3]`, each projection its own width.
fn bank_parts() -> Vec<[Parts; 3]> {
    bank_parts_of(&triples())
}

fn loaded(p: &Parts) -> LoadedGroup {
    LoadedGroup {
        group: group_of(p),
        trellis: p.trellis.clone(),
        kt: p.k / 16,
        nt: p.n / 16,
        suh: p.suh.clone(),
        svh: p.svh.clone(),
        bias: None,
    }
}

fn owned_bank(parts: &[[Parts; 3]]) -> Vec<[Exl3Weights; 3]> {
    parts
        .iter()
        .map(|t| {
            [
                Exl3Weights::from_loaded(&loaded(&t[0])).unwrap(),
                Exl3Weights::from_loaded(&loaded(&t[1])).unwrap(),
                Exl3Weights::from_loaded(&loaded(&t[2])).unwrap(),
            ]
        })
        .collect()
}

/// Three projections of one expert over **pageable host** views (no upload, no device): `from_parts` only checks the
/// lengths, so this is the bank a refusal arm can inspect in a stub build.
fn host_bank(k: usize, n: usize, k2: usize, cb: Codebook) -> [Exl3Weights; 3] {
    let mk = |k: usize, n: usize| {
        let g = Group {
            prefix: "synthetic".into(),
            bits: Bits::from_twice(k2 as u8).unwrap(),
            codebook: cb,
            k,
            n,
            in_scales: "suh",
            out_scales: "svh",
            bias: false,
            files: vec![],
            bytes: 0,
        };
        let trellis = DevBuf::zeroed_pageable_view((k / 16) * (n / 16) * 8 * k2 * 2).unwrap();
        let suh = DevBuf::zeroed_pageable_view(k * 2).unwrap();
        let svh = DevBuf::zeroed_pageable_view(n * 2).unwrap();
        Exl3Weights::from_parts(&g, trellis, suh, svh, None).unwrap()
    };
    [mk(k, n), mk(n, k), mk(k, n)]
}

fn align512(n: usize) -> usize {
    n.div_ceil(512) * 512
}

/// The same bank, laid out as a streamed expert would be: one slab, every projection at its own offset inside it, and
/// every `Exl3Weights` a view filled from the pack's own bytes — what the ExpertCache's `slot_view` hands the model.
fn slab_bank(parts: &[[Parts; 3]]) -> (Arc<Block>, Vec<[Exl3Weights; 3]>) {
    let mut offsets = Vec::new();
    let mut total = 0usize;
    for t in parts {
        let mut row = [(0usize, 0usize, 0usize); 3];
        for (i, p) in t.iter().enumerate() {
            let trellis = (p.k / 16) * (p.n / 16) * 16 * p.k2;
            row[i] = (total, trellis, p.k * 2);
            total += align512(trellis + p.k * 2 + p.n * 2);
        }
        offsets.push(row);
    }
    let block = Arc::new(Block::alloc(total).unwrap());
    let bank = parts
        .iter()
        .zip(&offsets)
        .map(|(t, o)| {
            let mut three = Vec::with_capacity(3);
            for (i, p) in t.iter().enumerate() {
                let (off, trellis_bytes, suh_bytes) = o[i];
                let mut trellis = DevBuf::view(&block, off, trellis_bytes);
                let mut suh = DevBuf::view(&block, off + trellis_bytes, suh_bytes);
                let mut svh = DevBuf::view(&block, off + trellis_bytes + suh_bytes, p.n * 2);
                trellis.upload(&p.trellis).unwrap();
                suh.upload(&p.suh.iter().map(|&v| f64_to_f16(v)).collect::<Vec<u16>>()).unwrap();
                svh.upload(&p.svh.iter().map(|&v| f64_to_f16(v)).collect::<Vec<u16>>()).unwrap();
                three.push(Exl3Weights::from_dims_k2(p.k, p.n, p.k2, p.cb, trellis, suh, svh, None).unwrap());
            }
            [three.remove(0), three.remove(0), three.remove(0)]
        })
        .collect();
    (block, bank)
}

fn f16_bytes(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f64_to_f16(x as f64)).collect()
}

fn unf16(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&x| f16_to_f64(x) as f32).collect()
}

fn dl16(b: &DevBuf, st: &Stream) -> Vec<f32> {
    st.sync().unwrap();
    unf16(&b.to_vec::<u16>().unwrap())
}

/// The old per-token loop: one row an expert, host swiglu, host accumulation, in ascending `k`.
fn host_reference(
    bank: &[[Exl3Weights; 3]],
    x: &[f32],
    picks: &[i32],
    wts: &[f32],
    rows: usize,
    shared: &[f32],
    st: &Stream,
) -> Vec<f32> {
    let mut out = shared.to_vec();
    let mut ws = DevBuf::zeroed(bank[0][0].workspace_bytes(1).max(1024)).unwrap();
    for r in 0..rows {
        for k in 0..TOPK {
            let e = picks[r * TOPK + k] as usize;
            let xr = DevBuf::from_slice(&f16_bytes(&x[r * H..(r + 1) * H])).unwrap();
            let mut g = DevBuf::zeroed(I * 2).unwrap();
            let mut u = DevBuf::zeroed(I * 2).unwrap();
            let mut y = DevBuf::zeroed(H * 2).unwrap();
            bank[e][0].forward_any(&xr, &mut g, 1, Dtype::F16, Dtype::F16, &mut ws, st).unwrap();
            bank[e][2].forward_any(&xr, &mut u, 1, Dtype::F16, Dtype::F16, &mut ws, st).unwrap();
            let (gv, uv) = (dl16(&g, st), dl16(&u, st));
            let act: Vec<f32> = (0..I).map(|i| swiglu_scalar(gv[i], uv[i], 1.0, LIMIT)).collect();
            let ab = DevBuf::from_slice(&f16_bytes(&act)).unwrap();
            bank[e][1].forward_any(&ab, &mut y, 1, Dtype::F16, Dtype::F16, &mut ws, st).unwrap();
            let yv = dl16(&y, st);
            let w = wts[r * TOPK + k];
            for d in 0..H {
                out[r * H + d] += w * yv[d];
            }
        }
    }
    out
}

/// A deterministic selection: `rows * topk` distinct-per-row expert ids and fp16 weights in `[-1, 1]`.
fn selection(rows: usize, seed: u64) -> (Vec<i32>, Vec<f32>) {
    let mut r = Rng(seed);
    let mut picks = vec![0i32; rows * TOPK];
    let mut wts = vec![0f32; rows * TOPK];
    for row in 0..rows {
        let mut pool: Vec<i32> = (0..E as i32).collect();
        for k in 0..TOPK {
            let j = (r.next_u64() % pool.len() as u64) as usize;
            picks[row * TOPK + k] = pool.remove(j);
            wts[row * TOPK + k] = f16_to_f64(f64_to_f16(normal(&mut r) * 0.3)) as f32;
        }
    }
    (picks, wts)
}

fn run(
    bank: &[[Exl3Weights; 3]],
    rows: usize,
    seed: u64,
    st: &Stream,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, gb_cuda::dsv4_moe::MoeStats) {
    let (picks, wts) = selection(rows, seed);
    let mut r = Rng(seed ^ 0x9e37);
    let x: Vec<f32> = (0..rows * H).map(|_| normal(&mut r) as f32).collect();
    let shared: Vec<f32> = (0..rows * H).map(|_| normal(&mut r) as f32).collect();

    let xb = DevBuf::from_slice(&f16_bytes(&x)).unwrap();
    let mut sharedb = DevBuf::from_slice(&f16_bytes(&shared)).unwrap();
    let mut outb = DevBuf::zeroed(rows * H * 4).unwrap();
    let picksb = DevBuf::from_slice(&picks).unwrap();
    let wtsb = DevBuf::from_slice(&f16_bytes(&wts)).unwrap();
    let mut moe = MoeScratch::new(rows, TOPK, H, I, E).unwrap();

    let stats = moe_experts(
        &mut moe,
        |e| Ok(MoeGroups::Resident(&bank[e])),
        rows,
        &xb,
        &mut sharedb,
        &picksb,
        &wtsb,
        &mut outb,
        LIMIT,
        st,
    )
    .unwrap();

    let want = host_reference(bank, &x, &picks, &wts, rows, &unf16(&f16_bytes(&shared)), st);
    (dl32(&outb, st), dl16(&sharedb, st), want, stats)
}

/// The same block through the **grouped fast kernels** — `build_expert_descs` + `moe_experts_resident`, which is the
/// path a served layer takes. `moe_experts` (above) runs the per-expert `forward_any` loop and would pass even if every
/// `gemv_packed_cta` / `mma_packed_cta` template were wrong, so a half-integer-width claim has to be made here: rows
/// `<= 16` dispatch `gemv_packed_cta<K2>` (decode) and `> 16` dispatch `mma_packed_cta<K2>` (prefill).
fn run_fast(
    bank: &[[Exl3Weights; 3]],
    rows: usize,
    seed: u64,
    st: &Stream,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, gb_cuda::dsv4_moe::MoeStats) {
    let (picks, wts) = selection(rows, seed);
    let mut r = Rng(seed ^ 0x9e37);
    let x: Vec<f32> = (0..rows * H).map(|_| normal(&mut r) as f32).collect();
    let shared: Vec<f32> = (0..rows * H).map(|_| normal(&mut r) as f32).collect();

    let xb = DevBuf::from_slice(&f16_bytes(&x)).unwrap();
    let mut sharedb = DevBuf::from_slice(&f16_bytes(&shared)).unwrap();
    let mut outb = DevBuf::zeroed(rows * H * 4).unwrap();
    let picksb = DevBuf::from_slice(&picks).unwrap();
    let wtsb = DevBuf::from_slice(&f16_bytes(&wts)).unwrap();
    let refs: Vec<&[Exl3Weights]> = bank.iter().map(|g| &g[..]).collect();
    let descs =
        gb_cuda::dsv4_moe::build_expert_descs(&refs, H, I).unwrap().expect("K2 2..=8 with mul1 codebooks has a descriptor table");
    let mut moe = MoeScratch::new(rows, TOPK, H, I, E).unwrap();

    let stats =
        gb_cuda::dsv4_moe::moe_experts_resident(&mut moe, &descs, rows, &xb, &mut sharedb, &picksb, &wtsb, &mut outb, LIMIT, st)
            .unwrap();

    let want = host_reference(bank, &x, &picks, &wts, rows, &unf16(&f16_bytes(&shared)), st);
    (dl32(&outb, st), dl16(&sharedb, st), want, stats)
}

fn dl32(b: &DevBuf, st: &Stream) -> Vec<f32> {
    st.sync().unwrap();
    b.to_vec::<f32>().unwrap()
}

/// Both of the block's outputs against the per-token loop.
///
/// The tolerance is fp16 noise, not slack: the reference runs each expert on **one** row and the block runs it on its
/// whole segment, and the EXL3 decode path's reduction order depends on `m` (`rotate_in` vs `rotate_in_frag`, and the
/// tile grouping), so two evaluations of the same arithmetic differ in the last fp16 bit of `y` — 2^-11 relative, which
/// is what 2e-3 covers. A wrong expert, a wrong permutation or a wrong weight is O(1) relative and cannot hide here.
/// The fp16 copy of the same sum is checked at the same relative tolerance (an ulp count is the wrong measure near
/// zero, where fp16's resolution is 6e-8).
fn both(what: &str, got32: &[f32], got16: &[f32], want: &[f32]) {
    close(&format!("{what} (fp32)"), got32, want, 2e-3);
    close(&format!("{what} (fp16)"), got16, want, 2e-3);
}

fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    let mut worst = (0f32, 0usize);
    for i in 0..got.len() {
        let d = (got[i] - want[i]).abs() / want[i].abs().max(1.0);
        if d > worst.0 {
            worst = (d, i);
        }
    }
    assert!(
        worst.0 <= tol,
        "{what}: element {} is {} vs {}, relative {:.3e} > {tol:.1e}",
        worst.1,
        got[worst.1],
        want[worst.1],
        worst.0
    );
}

// ================================================================================================================================

/// **What a width is, in the width the kernels take.** `Exl3Weights::k2` is the pack's own `trellis.shape[2] / 8` and
/// reaches a slot unhalved, so an odd width (1.5/2.5/3.5 bpw) slices and reconstructs exactly `8 * k2` int16 words a tile
/// and not the 8 of `bits = k2 / 2`. The refuse arm is the fail-closed half: a trellis one word a tile short is an error
/// at every width, never a buffer that decodes its neighbour's bits.
///
/// Stub-safe: `zeroed_pageable_view` is host memory, so nothing here needs a device.
#[test]
fn a_slot_states_its_width_exactly_at_every_k2_the_pack_writes() {
    let st = Stream::new().ok();
    for k2 in 2..=8usize {
        let (k, n) = (256usize, 128usize);
        let tiles = (k / 16) * (n / 16);
        let trellis = DevBuf::zeroed_pageable_view(tiles * 16 * k2).unwrap();
        let suh = DevBuf::zeroed_pageable_view(k * 2).unwrap();
        let svh = DevBuf::zeroed_pageable_view(n * 2).unwrap();
        let w = Exl3Weights::from_dims_k2(k, n, k2, Codebook::Mul1, trellis, suh, svh, None)
            .unwrap_or_else(|e| panic!("k2 {k2}: {e:?}"));
        assert_eq!(w.k2, k2, "the stored width is exact");
        assert_eq!(w.bits, k2 / 2, "bits is the whole part, which is why k2 travels separately");
        assert!(
            w.buffers().iter().any(|(n, b)| *n == "trellis" && b.bytes() == tiles * 16 * k2),
            "k2 {k2}: a tile is 8 * k2 int16 words"
        );
        // and a trellis that is not that wide is refused rather than decoded at a stride it does not have
        let short = DevBuf::zeroed_pageable_view(tiles * 16 * k2 - 2).unwrap();
        let suh = DevBuf::zeroed_pageable_view(k * 2).unwrap();
        let svh = DevBuf::zeroed_pageable_view(n * 2).unwrap();
        assert!(
            Exl3Weights::from_dims_k2(k, n, k2, Codebook::Mul1, short, suh, svh, None).is_err(),
            "k2 {k2}: a trellis one word short must not build"
        );
    }
    let _ = st;
}

/// **Which widths have a grouped fast path.** `K2` 2..=8 is the set the `dsv4_moe_group.cu` switches enumerate (the
/// half-integer 3/5/7 among them); everything else — 1, 9, 4.5 bits' 9, the wider widths `exl3_linear` still runs —
/// takes the per-expert loop, which is the only correct answer for a width no template exists for.
#[test]
fn only_the_widths_with_a_kernel_template_claim_a_fast_path() {
    for k2 in 2..=8usize {
        assert!(gb_cuda::dsv4_moe::K2::supported(k2), "k2 {k2} has a template");
    }
    for k2 in [0usize, 1, 9, 10, 11, 12, 16, 17, 18] {
        assert!(!gb_cuda::dsv4_moe::K2::supported(k2), "k2 {k2} has no template");
    }
    // 4.5 bits is 9 and not a width `gb_exl3::Bits` names, so it is refused by both halves of the test
    assert!(Bits::from_twice(9).is_none());
    assert_eq!(Bits::ALL_TWICE, [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]);
}

// ================================================================================================================================
// The tile decoder, mirrored on the host: `csrc/exl3_linear_decode.cuh` in Rust, bit for bit.
//
// A lane of a warp holds values `8 * lane .. 8 * lane + 7` of a 16x16 tile. `lane_start` says which of the tile's
// `4 * K2` 32-bit words it starts at and at which bit, and the lane reads `lane_words(K2)` of them at `(word + q) % TW`
// — **modularly**, which is what makes the odd widths work: a lane's first window starts 16 bits before its own first
// value (`E(8 * lane) - 16`), i.e. inside the *previous* tile's bits, so at K2 = 3 lane 1 that index is -3 and the read
// wraps from the tile's last word to word 0. K2 = 7 is the one width whose 25-bit value span (`E(7) - E(0)`) needs a
// **third** word, so `lane_states_at` reads `w[2]` (and a 7-bit step holds `8 * 28 / 32 = 7` words a lane, not the 24 of
// the per-tile path).
//
// This module is a deliberate translation of the device code, not a tidier equivalent: it is the proof that the tile
// addressing is the one `gb_exl3` decodes with, before any of it runs on a GPU.
mod lane {
    /// 32-bit words of a 16x16 tile: 256 values of `k2` / 2 bits (`4 * K2`, or `gbx::tile_words<K2>()`).
    pub fn tile_words(k2: usize) -> usize {
        4 * k2
    }

    /// `E(p)`: one past the last stream bit of value `p`'s 16-bit window (`stream_end`'s `(p + 1) * k2 - ((p + 1) & 1)`
    /// halving).
    pub fn stream_end(k2: usize, p: usize) -> u32 {
        let p1 = p as u32 + 1;
        if k2 & 1 == 1 {
            (p1 * k2 as u32 - (p1 & 1)) / 2
        } else {
            p1 * (k2 as u32 / 2)
        }
    }

    /// Words a lane reads: the most any lane's eight windows span (2, or 3 at 3.5 bpw).
    pub fn lane_words(k2: usize) -> usize {
        let mut most = 0u32;
        for l in 0..32usize {
            let first = ((stream_end(k2, 8 * l) as i64 - 16 + 128 * k2 as i64) % 32) as u32;
            let need = first + stream_end(k2, 8 * l + 7) - stream_end(k2, 8 * l) + 16;
            most = most.max(need);
        }
        (most as usize).div_ceil(32)
    }

    /// `E(8 * lane) - 16` before the tile wrap: negative from lane 0 at every width (the window of a lane's first value
    /// starts in the previous tile), and the reason `lane_start` adds `128 * K2` before the modulo.
    pub fn first_bit(k2: usize, lane: usize) -> i64 {
        4 * lane as i64 * k2 as i64 + k2 as i64 / 2 - 16
    }

    /// The index of the first word this lane reads, and the bit offset of its first window in that word.
    pub fn lane_start(k2: usize, lane: usize) -> (usize, u32) {
        let first = first_bit(k2, lane) + 128 * k2 as i64;
        assert!(first >= 0, "k2 {k2} lane {lane}: the pre-wrap index must be lifted above zero");
        (((first >> 5) as usize) % tile_words(k2), (first & 31) as u32)
    }

    /// The word indices this lane reads, in order — `(word + q) % TW`, so a lane can wrap to word 0.
    pub fn lane_words_read(k2: usize, lane: usize) -> Vec<usize> {
        let (word, _) = lane_start(k2, lane);
        (0..lane_words(k2)).map(|q| (word + q) % tile_words(k2)).collect()
    }

    /// `__funnelshift_l(lo, hi, s)`: the high 32 bits of `hi:lo` shifted left by `s` (a shift of 0 returns `hi`).
    fn funnel_l(lo: u32, hi: u32, s: u32) -> u32 {
        let s = s & 31;
        if s == 0 {
            hi
        } else {
            (hi << s) | (lo >> (32 - s))
        }
    }

    /// Bits `[d, d + 16)` of the 96-bit big-endian stream `hi:mid:lo` (`window16`).
    fn window16(hi: u32, mid: u32, lo: u32, d: u32) -> u32 {
        if d <= 16 {
            (hi >> (16 - d)) & 0xffff
        } else if d < 32 {
            funnel_l(mid, hi, d) >> 16
        } else if d <= 48 {
            (mid >> (48 - d)) & 0xffff
        } else {
            funnel_l(lo, mid, d - 32) >> 16
        }
    }

    /// This lane's eight 16-bit states (`lane_states_at`): `hi`/`mid`/`lo` are the 96-bit big-endian stream starting at
    /// the lane's first window, and value `j` is the window `E(j) - E(0)` bits into it.
    pub fn states(words: &[u32], k2: usize, lane: usize) -> [u16; 8] {
        let tw = tile_words(k2);
        assert_eq!(words.len(), tw, "a tile is {tw} words at k2 {k2}");
        let (word, offset) = lane_start(k2, lane);
        let lw = lane_words(k2);
        let mut w = [0u32; 3];
        for (q, slot) in w.iter_mut().take(lw).enumerate() {
            *slot = words[(word + q) % tw];
        }
        // 3.5 bpw is the one width whose span reaches a third word; every other width's `w[2]` is not read
        let c = if lw > 2 { w[2] } else { 0 };
        let hi = funnel_l(w[1], w[0], offset);
        let mid = funnel_l(c, w[1], offset);
        let lo = c << offset;
        let mut s = [0u16; 8];
        for (j, slot) in s.iter_mut().enumerate() {
            let d = stream_end(k2, j) - stream_end(k2, 0);
            *slot = window16(hi, mid, lo, d) as u16;
        }
        s
    }

    /// A whole tile's 256 16-bit **states** in stream order (`p = 8 * lane + j`); the codebook maps each to its fp16
    /// value, exactly as `decode2<Mul1>` does on the device and `gb_exl3::unpack` does on the host.
    pub fn tile_states(words: &[u32], k2: usize) -> [u16; 256] {
        let mut out = [0u16; 256];
        for lane in 0..32usize {
            out[lane * 8..lane * 8 + 8].copy_from_slice(&states(words, k2, lane));
        }
        out
    }
}

/// A tile's `8 * K2` int16 words from its `4 * K2` 32-bit words (the trellis layout `unpack` reads).
fn tile_i16(words: &[u32]) -> Vec<i16> {
    words.iter().flat_map(|&w| [(w as u16) as i16, (w >> 16) as u16 as i16]).collect()
}

/// `gb_exl3`'s private `fwht_128`, verbatim: `H x / sqrt(128)` by the fast Walsh-Hadamard butterflies. `decode_weight`
/// is a float64 reference whose summation order *is* part of its answer, so the mirror below has to sum in the same
/// order to compare bit for bit.
fn fwht_128(x: &mut [f64]) {
    let mut h = 1;
    while h < 128 {
        for i in (0..128).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let scale = 1.0 / (128f64).sqrt();
    x.iter_mut().for_each(|v| *v *= scale);
}

/// [`gb_exl3::decode_weight`] applied to a matrix of fp16 bits the *lane mirror* produced: `H_K W_q H_N` with the row
/// and column scales, in the same order and the same float64 arithmetic the crate's own decoder uses.
fn decode_weight_from_bits(w: &[u16], k: usize, n: usize, suh: &[f64], svh: &[f64]) -> Vec<f64> {
    let mut w: Vec<f64> = w.iter().map(|&b| f16_to_f64(b)).collect();
    // H_K: each column's block of 128 rows
    let mut col = [0.0f64; 128];
    for kb in (0..k).step_by(128) {
        for j in 0..n {
            for (i, c) in col.iter_mut().enumerate() {
                *c = w[(kb + i) * n + j];
            }
            fwht_128(&mut col);
            for (i, c) in col.iter().enumerate() {
                w[(kb + i) * n + j] = *c;
            }
        }
    }
    // the row scales, then (.) H_N on each row's blocks of 128 columns, then the column scales
    for (i, row) in w.chunks_exact_mut(n).enumerate() {
        row.iter_mut().for_each(|v| *v *= suh[i]);
        for block in row.chunks_exact_mut(128) {
            fwht_128(block);
        }
        for (v, s) in row.iter_mut().zip(svh) {
            *v *= s;
        }
    }
    w
}

/// **The odd-K2 tile decoder, proved on the CPU before it runs on a GPU.** `lane_start` + `(word + q) % TW` +
/// `window16` + `lane_states_at` — the code path `gemv_packed_cta` and `mma_packed_cta` take for 1.5/2.5/3.5 bpw —
/// reproduced in host Rust and compared against `gb_exl3`'s own decoder for **every** `K2` the grouped kernels have a
/// template for (2..=8), **all 32 lanes**, all 8 values a lane: 256 values a tile, bit for bit.
///
/// Then the same at the shape `decode_weight` takes (`K = N = 128`, `kt = nt = 8`), so the last tile of a real
/// allocation is decoded too: a lane's modular read must not walk off the end of the trellis into the next tile, and
/// the layer the mirror reconstructs must be the one `gb_exl3::decode_weight` decodes — 16,384 values, four of the
/// crate's float64 bits each. Pure host test: no device needed, it is the proof that has to hold before one does.
#[test]
fn the_lane_decoder_is_bit_exact_to_decode_weight_at_every_k2() {
    let table = gb_exl3::codebook(Codebook::Mul1);
    let (rows, cols) = gb_exl3::tile_positions();
    let mut r = Rng(0x4b32_7469_6c65_2101);

    // (1) one tile, one K2 at a time: all 256 states against `gb_exl3::states`, then the codebook on top of them, exactly
    //     as `decode2<Mul1>` does on the device and `unpack` does on the host
    for k2 in 2..=8usize {
        let bits = Bits::from_twice(k2 as u8).unwrap();
        assert_eq!(lane::tile_words(k2), bits.tile_words() / 2, "k2 {k2}: 4 * K2 u32 words is 8 * K2 int16");
        let words: Vec<u32> = (0..lane::tile_words(k2)).map(|_| r.next_u64() as u32).collect();
        let trellis = tile_i16(&words);
        let mine = lane::tile_states(&words, k2);
        let want_states = gb_exl3::states(&trellis, bits, &bits.stream_ends());
        for p in 0..256usize {
            assert_eq!(
                mine[p],
                want_states[p],
                "k2 {k2}: state {p} (lane {}, j {}) is {:04x}, gb_exl3 says {:04x}",
                p / 8,
                p % 8,
                mine[p],
                want_states[p]
            );
        }
        let golden = gb_exl3::unpack(&trellis, 1, 1, bits, &table);
        for p in 0..256usize {
            let (row, col) = (rows[p] as usize, cols[p] as usize);
            assert_eq!(
                table[mine[p] as usize],
                golden[row * 16 + col],
                "k2 {k2}: value {p} (lane {}, j {}) decodes as {:04x}, gb_exl3 says {:04x}",
                p / 8,
                p % 8,
                table[mine[p] as usize],
                golden[row * 16 + col]
            );
        }
    }

    // (2) the two odd shapes the kernel has to get right, as literals
    assert_eq!((2..=8).map(lane::lane_words).collect::<Vec<_>>(), vec![2, 2, 2, 2, 2, 3, 2], "only 3.5 bpw reads 3");
    assert_eq!(8 * lane::lane_words(7), 24, "K2 = 7: the generic step load keeps 24 u32 a thread");
    // 1.5 bpw, lane 1: the window starts 3 bits BEFORE the tile's word 0 (`E(8) - 16`), so the two words wrap
    assert_eq!(lane::first_bit(3, 1), -3, "the negative-bit case");
    assert_eq!(lane::lane_start(3, 1), (11, 29));
    assert_eq!(lane::lane_words_read(3, 1), vec![11, 0], "wraps from the tile's last word to word 0");
    // 3.5 bpw: a three-word window, wrapping for lanes whose start is near the end of the tile
    assert_eq!(lane::lane_words_read(7, 0), vec![27, 0, 1]);
    assert_eq!(lane::lane_words_read(7, 31), vec![26, 27, 0]);
    // every lane at every width reads only indices a tile has (no read past the allocation), and the pre-wrap index
    // never needs more than the `128 * K2` lift `lane_start` applies: it always lands in `[-16, 32 * TW)`
    for k2 in 2..=8usize {
        assert!(lane::first_bit(k2, 0) < 0, "k2 {k2}: lane 0's window starts in the previous tile");
        for l in 0..32usize {
            assert!((-16..32 * lane::tile_words(k2) as i64).contains(&lane::first_bit(k2, l)), "k2 {k2} lane {l}");
            assert!(lane::lane_words_read(k2, l).iter().all(|&i| i < lane::tile_words(k2)));
        }
    }

    // (3) K = N = 128 (kt = nt = 8, 64 tiles): the whole layer the mirror reconstructs, against `decode_weight`,
    //     including the LAST tile of the allocation
    for k2 in 2..=8usize {
        let bits = Bits::from_twice(k2 as u8).unwrap();
        let (kt, nt) = (8usize, 8usize);
        let (k, n) = (kt * 16, nt * 16);
        let tiles: Vec<Vec<u32>> =
            (0..kt * nt).map(|_| (0..lane::tile_words(k2)).map(|_| r.next_u64() as u32).collect()).collect();
        let mut trellis = Vec::with_capacity(kt * nt * 8 * k2);
        let mut mine = vec![0u16; k * n];
        for (t, words) in tiles.iter().enumerate() {
            trellis.extend_from_slice(&tile_i16(words));
            let (kk, nn) = (t / nt, t % nt);
            let states = lane::tile_states(words, k2);
            for p in 0..256usize {
                mine[(kk * 16 + rows[p] as usize) * n + nn * 16 + cols[p] as usize] = table[states[p] as usize];
            }
        }
        let unpacked = gb_exl3::unpack(&trellis, kt, nt, bits, &table);
        assert_eq!(mine, unpacked, "k2 {k2}: the mirror's 128 x 128 matrix is the crate's unpacked one");

        // unit scales keep the comparison about the *decode*: `decode_weight`'s rotations are then the only arithmetic
        let (suh, svh) = (vec![1.0f64; k], vec![1.0f64; n]);
        let want = gb_exl3::decode_weight(&trellis, kt, nt, bits, &table, &suh, &svh);
        let got = decode_weight_from_bits(&mine, k, n, &suh, &svh);
        let bad = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(bad, 0, "k2 {k2}: {bad} of {} float64 values differ from decode_weight", want.len());
    }
}

/// **A bank with a width no kernel runs has no descriptor table, and a bank of widths 2..=8 has one whose fields are the
/// exact `k2`.** `build_expert_descs_sparse` is what the fast path is gated on: `None` here means the per-expert loop
/// runs (non-Mul1, unsupported width), and the table it does build states `w1_k2/w3_k2/w2_k2` — so a half-integer expert
/// reaches `gemv_packed_cta<K2>` with 3, 5 or 7 and not with 1, 2 or 3 halved.
#[test]
fn a_descriptor_table_states_the_exact_k2_or_does_not_exist() {
    // The refusal arms need no device: `build_expert_descs_sparse` answers `None` before it uploads anything. A bank at
    // a width the kernels have no template for, and a bank whose codebook is not the pack's mul1, are both "no fast
    // path" — the per-expert loop then runs `forward_any`, which is exact at any `K2`.
    let off_template = host_bank(H, I, 10, Codebook::Mul1); // 5.0 bits: a width the format writes, no kernel template
    let one: Vec<Option<&[Exl3Weights]>> = vec![Some(&off_template[..])];
    assert!(gb_cuda::dsv4_moe::build_expert_descs_sparse(&one, H, I).unwrap().is_none(), "k2 10 has no template");
    let mut mcg = host_bank(H, I, 5, Codebook::Mul1);
    let g = |k: usize, n: usize| Group {
        prefix: "synthetic".into(),
        bits: Bits::from_twice(5).unwrap(),
        codebook: Codebook::Mcg,
        k,
        n,
        in_scales: "suh",
        out_scales: "svh",
        bias: false,
        files: vec![],
        bytes: 0,
    };
    mcg[0] = Exl3Weights::from_parts(
        &g(H, I),
        DevBuf::zeroed_pageable_view((H / 16) * (I / 16) * 8 * 5 * 2).unwrap(),
        DevBuf::zeroed_pageable_view(H * 2).unwrap(),
        DevBuf::zeroed_pageable_view(I * 2).unwrap(),
        None,
    )
    .unwrap();
    assert_eq!(mcg[0].codebook, Codebook::Mcg);
    let one: Vec<Option<&[Exl3Weights]>> = vec![Some(&mcg[..])];
    assert!(gb_cuda::dsv4_moe::build_expert_descs_sparse(&one, H, I).unwrap().is_none(), "not mul1");

    // The table it does build states the exact `k2` (the device half of the check).
    if !device_available() {
        eprintln!("not run: no device");
        return;
    }
    let bank = owned_bank(&bank_parts_of(&half_k2_triples()));
    let owned: Vec<Option<&[Exl3Weights]>> = bank.iter().map(|g| Some(&g[..])).collect();
    let table = gb_cuda::dsv4_moe::build_expert_descs_sparse(&owned, H, I).unwrap().expect("K2 2..=8 all have templates");
    let descs: Vec<gb_cuda::dsv4_moe::Dsv4ExpertDesc> = table.to_vec().unwrap();
    assert_eq!(descs.len(), bank.len());
    for (e, d) in descs.iter().enumerate() {
        let want = half_k2_triples()[e];
        assert_eq!(
            (d.w1_k2, d.w2_k2, d.w3_k2),
            (want[0].0 as i32, want[1].0 as i32, want[2].0 as i32),
            "expert {e}: the descriptor is the width the trellis is"
        );
        assert_eq!(d.pad, 0);
    }
}

/// The whole routed block at decode depth on four **half-integer-width** experts — `(w1, w3, w2)` of `(2, 2, 3)`,
/// `(3, 3, 5)`, `(5, 5, 7)` and `(7, 7, 8)` — against the per-token loop: the odd-`K2` tile stepping (`stream_end`'s
/// `(p + 1) * k2 - ((p + 1) & 1)` halves) and the tile stride are the ones `decode_weight` uses, so the outputs agree to
/// the same fp16 noise as the even widths.
///
/// **Through the grouped fast kernels** (`run_fast` -> `moe_experts_resident`), not the per-expert fallback: at 1 and 8
/// rows that is `gemv_packed_cta<3/5/7>`, so this is the test that says the half-integer *decode* template exists and
/// decodes the pack's own bytes. 8 rows pins the multi-pass arm too (`slots = 24` over four experts exceeds `MAX_R = 8`).
#[test]
fn gpu_moe_decode_matches_the_per_token_loop_on_half_k2_experts() {
    gpu!();
    let st = Stream::new().unwrap();
    let bank = owned_bank(&bank_parts_of(&half_k2_triples()));
    for rows in [1usize, 8] {
        let (got32, got16, want, stats) = run_fast(&bank, rows, 0x5157 + rows as u64, &st);
        both(&format!("half-k2 decode {rows} rows"), &got32, &got16, &want);
        let want_active = if rows == 1 { TOPK } else { E };
        assert_eq!(stats.active, want_active, "rows {rows}: {stats:?}");
    }
}

/// The same bank at prefill depth, 17 and 128 rows: 17 is the first count that leaves the gemv's 16-row cap (so it must
/// be `mma_packed_cta`), and 128 is a full chunk — an odd `K2` therefore proves the prefill tile read and not only the
/// gemv one.
#[test]
fn gpu_moe_prefill_matches_the_per_token_loop_on_half_k2_experts() {
    gpu!();
    let st = Stream::new().unwrap();
    let bank = owned_bank(&bank_parts_of(&half_k2_triples()));
    for rows in [17usize, 128] {
        let (got32, got16, want, stats) = run_fast(&bank, rows, 0x5157_feed + rows as u64, &st);
        both(&format!("half-k2 prefill {rows} rows"), &got32, &got16, &want);
        assert_eq!(stats.active, E);
    }
}

/// The same weights as views into one slab: a streamed expert's `k2`-sized slices (`(k/16) * (n/16) * 16 * k2` bytes)
/// decode identically to the resident bank, at an odd width as much as an even one — through the fast kernels, at both
/// an odd exposure's row count (1, 8) and a prefill chunk (128).
#[test]
fn gpu_moe_streamed_slab_views_match_the_bank_at_half_k2() {
    gpu!();
    let st = Stream::new().unwrap();
    let parts = bank_parts_of(&half_k2_triples());
    let owned = owned_bank(&parts);
    let (_block, slabbed) = slab_bank(&parts);
    for rows in [1usize, 8, 128] {
        let (a, _, _, _) = run_fast(&owned, rows, 0x77 + rows as u64, &st);
        let (b, b16, _, _) = run_fast(&slabbed, rows, 0x77 + rows as u64, &st);
        close(&format!("half-k2 slab vs owned, {rows} rows"), &b, &a, 0.0);
        both(&format!("half-k2 slab vs owned, {rows} rows"), &b, &b16, &a);
    }
}

// ================================================================================================================================

/// The whole routed block at decode depth, on four experts of four different `(w1, w2, w3)` widths: the f16 output and
/// the fp32 output both equal the per-token loop's.
#[test]
fn gpu_moe_decode_matches_the_per_token_loop_on_mixed_k_experts() {
    gpu!();
    let st = Stream::new().unwrap();
    let bank = owned_bank(&bank_parts());
    for rows in [1usize, 8] {
        let (got32, got16, want, stats) = run(&bank, rows, 0x1234 + rows as u64, &st);
        both(&format!("decode {rows} rows"), &got32, &got16, &want);
        // one row names exactly top-k experts; eight name all four
        let want_active = if rows == 1 { TOPK } else { E };
        assert_eq!(stats.active, want_active, "rows {rows}: {stats:?}");
        assert_eq!(stats.launches, 4 * stats.active + 3);
        assert_eq!(stats.slots, rows * TOPK);
    }
}

/// The same at a full prefill chunk (128 rows): the segment views, the permutation and the scatter all still hold, and
/// an expert's segment is its own rows only.
#[test]
fn gpu_moe_prefill_128_rows_matches_the_per_token_loop() {
    gpu!();
    let st = Stream::new().unwrap();
    let bank = owned_bank(&bank_parts());
    let (got32, got16, want, stats) = run(&bank, 128, 0xfeed, &st);
    both("prefill 128 rows", &got32, &got16, &want);
    assert_eq!(stats.active, E);
    assert_eq!(stats.launches, 4 * E + 3);
}

/// The same weights as views into one slab (what a streamed expert is) give the same bits as the resident bank: the
/// segment addressing is a pointer offset, not an allocation, and a lease-free view decodes identically.
#[test]
fn gpu_moe_streamed_slab_views_match_the_resident_bank() {
    gpu!();
    let st = Stream::new().unwrap();
    let parts = bank_parts();
    let owned = owned_bank(&parts);
    let (_block, slabbed) = slab_bank(&parts);
    for rows in [1usize, 128] {
        let (a, a16, _, _) = run(&owned, rows, 0xabc + rows as u64, &st);
        let (b, b16, _, _) = run(&slabbed, rows, 0xabc + rows as u64, &st);
        close(&format!("slab vs owned, {rows} rows"), &b, &a, 0.0);
        both(&format!("slab vs owned, {rows} rows"), &b, &b16, &a);
        let _ = a16;
    }
}

/// A selection that names one expert from every slot and one that names a single expert: the degenerate groupings the
/// histogram and the segment loop have to survive.
#[test]
fn gpu_moe_degenerate_selections() {
    gpu!();
    let st = Stream::new().unwrap();
    let bank = owned_bank(&bank_parts());
    let rows = 5usize;
    let mut r = Rng(7);
    let x: Vec<f32> = (0..rows * H).map(|_| normal(&mut r) as f32).collect();
    let shared: Vec<f32> = (0..rows * H).map(|_| normal(&mut r) as f32).collect();

    for (tag, picks) in [
        ("all one expert", vec![2i32; rows * TOPK]),
        ("each slot the next expert", (0..rows * TOPK).map(|i| (i % E) as i32).collect::<Vec<_>>()),
    ] {
        let wts: Vec<f32> = (0..rows * TOPK).map(|i| (0.1 + 0.01 * i as f32)).collect();
        let xb = DevBuf::from_slice(&f16_bytes(&x)).unwrap();
        let mut sharedb = DevBuf::from_slice(&f16_bytes(&shared)).unwrap();
        let mut outb = DevBuf::zeroed(rows * H * 4).unwrap();
        let picksb = DevBuf::from_slice(&picks).unwrap();
        let wtsb = DevBuf::from_slice(&f16_bytes(&wts)).unwrap();
        let mut moe = MoeScratch::new(rows, TOPK, H, I, E).unwrap();
        let stats = moe_experts(
            &mut moe,
            |e| Ok(MoeGroups::Resident(&bank[e])),
            rows,
            &xb,
            &mut sharedb,
            &picksb,
            &wtsb,
            &mut outb,
            LIMIT,
            &st,
        )
        .unwrap();
        let want = host_reference(&bank, &x, &picks, &wts, rows, &unf16(&f16_bytes(&shared)), &st);
        both(tag, &dl32(&outb, &st), &dl16(&sharedb, &st), &want);
        if tag == "all one expert" {
            assert_eq!((stats.active, stats.launches), (1, 7), "{stats:?}");
        }
    }
}
/// An arena sized for a full chunk, driven by a one-row call: the grouping must cover `rows * topk` slots and no more.
/// (A block that grouped the arena's depth would fold 127 rows of stale picks into expert 0 — which is what this pins.)
#[test]
fn gpu_moe_a_short_call_groups_only_its_own_rows() {
    gpu!();
    let st = Stream::new().unwrap();
    let bank = owned_bank(&bank_parts());
    let (cap, rows) = (128usize, 1usize);
    let (picks, wts) = selection(cap, 0x5151);
    let mut r = Rng(0x2222);
    let x: Vec<f32> = (0..cap * H).map(|_| normal(&mut r) as f32).collect();
    let shared: Vec<f32> = (0..cap * H).map(|_| normal(&mut r) as f32).collect();

    let xb = DevBuf::from_slice(&f16_bytes(&x)).unwrap();
    let mut sharedb = DevBuf::from_slice(&f16_bytes(&shared)).unwrap();
    let mut outb = DevBuf::zeroed(cap * H * 4).unwrap();
    let picksb = DevBuf::from_slice(&picks).unwrap();
    let wtsb = DevBuf::from_slice(&f16_bytes(&wts)).unwrap();
    let mut moe = MoeScratch::new(cap, TOPK, H, I, E).unwrap();

    let stats = moe_experts(
        &mut moe,
        |e| Ok(MoeGroups::Resident(&bank[e])),
        rows,
        &xb,
        &mut sharedb,
        &picksb,
        &wtsb,
        &mut outb,
        LIMIT,
        &st,
    )
    .unwrap();
    assert_eq!(stats.slots, rows * TOPK);
    assert_eq!(stats.active, TOPK);
    assert_eq!(stats.launches, 4 * TOPK + 3);
    let want = host_reference(&bank, &x, &picks, &wts, rows, &unf16(&f16_bytes(&shared)), &st);
    let n = rows * H;
    both("short call", &dl32(&outb, &st)[..n], &dl16(&sharedb, &st)[..n], &want[..n]);
}

// ------------------------------------------------------------------ the stable packing (the tensor-parallel y-exchange's contract)

/// The grouped block's packed order must be ASCENDING SLOT within every expert's segment — `group_k`'s documented
/// contract, which its `atomicAdd` placement cannot guarantee (arrival order). The single-rank result is
/// packing-invariant (the scatter sums in `k` order), but the TP y-exchange swaps `y` BY PACKED POSITION: two
/// ranks holding different permutations of the same routing exchange bytes the receiver scatters as the wrong
/// slots — the first live two-rank gate's layer-3 three-way divergence and, one divergence later, a collective
/// hang. Pure host test: no device needed.
#[test]
fn the_stable_pack_is_ascending_slot_within_each_expert() {
    use gb_cuda::dsv4_moe::pack_stable_host;
    // 8 slots over 4 experts, collision-heavy: expert 2 owns slots 1, 4, 6 (descending interleaved), expert 0 owns 0, 5
    let picks: Vec<i32> = vec![0, 2, -1, 3, 2, 0, 2, 3];
    let wts: Vec<u16> = (0..8).map(|i| 0x3000 + i as u16).collect();
    let counts = [2usize, 0, 3, 2]; // expert 1 unrouted, one pruned slot (-1) not counted, 7 placed of 8
    let mut offsets = vec![0i32];
    for (e, &c) in counts.iter().enumerate() {
        offsets.push(offsets[e] + c as i32);
    }
    let (perm, pinv, wpack) = pack_stable_host(&offsets, &picks, &wts);
    // the segments, in expert order, are exactly the expert's slots ascending
    let seg = |e: usize| (offsets[e] as usize..offsets[e + 1] as usize).map(|p| perm[p]).collect::<Vec<i32>>();
    assert_eq!(seg(0), vec![0i32, 5], "expert 0's segment is its slots ascending");
    assert_eq!(seg(1), Vec::<i32>::new(), "an unrouted expert has an empty segment");
    assert_eq!(seg(2), vec![1i32, 4, 6], "expert 2's segment is its slots ascending — the race cannot say this");
    assert_eq!(seg(3), vec![3i32, 7]);
    // unplaced tail beyond the packed total stays the kernel's padding
    assert_eq!(perm[7], -1);
    // pinv is perm's inverse, pruned slots unplaced
    for (i, &e) in picks.iter().enumerate() {
        match e {
            -1 => assert_eq!(pinv[i], -1, "a pruned slot is unplaced"),
            _ => assert_eq!(perm[pinv[i] as usize], i as i32, "pinv inverts perm at slot {i}"),
        }
    }
    // the packed weight rides its slot: wpack[p] == wts[perm[p]]
    for p in 0..8 {
        if perm[p] >= 0 {
            assert_eq!(wpack[p], wts[perm[p] as usize]);
        }
    }
    // a pure function of the picks: same inputs, same bytes (the two ranks' contract)
    assert_eq!(pack_stable_host(&offsets, &picks, &wts), (perm.clone(), pinv.clone(), wpack.clone()));
}

/// `MoeScratch::pack_stable` lands the host's stable permutation in the scratch the kernels read: after it, the
/// device's `perm`/`pinv`/`wpack` are exactly `pack_stable_host`'s, whatever the racy grouping produced first.
/// Device-gated, like the rest of this file.
#[test]
fn pack_stable_lands_the_stable_permutation_in_the_scratch() {
    gpu!();
    use gb_cuda::dsv4_moe::pack_stable_host;
    let (rows, topk) = (8usize, TOPK);
    let slots = rows * topk;
    // collision-heavy: every row picks the same two experts, so segments are long and arrival order is free to differ
    let picks: Vec<i32> = (0..slots).map(|i| if i % 2 == 0 { 1 } else { 2 }).collect();
    let wts: Vec<u16> = (0..slots).map(|i| 0x3000 + (i % 8) as u16).collect();
    let counts = [0usize, slots / 2, slots / 2, 0];
    let mut offsets = vec![0i32];
    for (e, &c) in counts.iter().enumerate() {
        offsets.push(offsets[e] + c as i32);
    }
    let mut moe = MoeScratch::new(rows, topk, H, I, E).unwrap();
    let picksb = DevBuf::from_slice(&picks).unwrap();
    let wtsb = DevBuf::from_slice(&wts).unwrap();
    let st = Stream::new().unwrap();
    moe.group_on(&picksb, &wtsb, rows, &st).unwrap();
    moe.pack_stable(&picksb, &wtsb, &offsets, rows, &st).unwrap();
    st.sync().unwrap();
    let (perm, pinv, wpack) = pack_stable_host(&offsets, &picks, &wts);
    assert_eq!(moe.perm_host().unwrap(), perm, "the scratch's perm is the stable one");
    assert_eq!(moe.pinv_host().unwrap(), pinv);
    assert_eq!(moe.wpack_host().unwrap(), wpack);
}

/// The same contract at the LIVE shape the TP y-exchange first failed on (arena 2048 rows deep, a 17-row call, topk 6
/// over 384 experts, every row pinning the same six experts on one rank's half): the race has the widest room here, so a
/// regrouping that regresses to arrival order is caught by the one test the group's bytes depend on.
#[test]
fn pack_stable_holds_at_the_tp_live_shape() {
    gpu!();
    use gb_cuda::dsv4_moe::pack_stable_host;
    let (arena_rows, rows, topk, h, inter, experts) = (2048usize, 17usize, 6usize, 128usize, 64usize, 384usize);
    let arena_slots = arena_rows * topk;
    let slots = rows * topk;
    // In Dsv41Model, `s.picks` and `s.wts` are preallocated at `MAX_ROWS * topk` with zeroed tail (`0` = expert 0):
    // `pack_stable` must slice to the call's `slots`, never walk the arena's trailing zeros as expert-0 picks.
    let mut picks: Vec<i32> = vec![0; arena_slots];
    let mut wts: Vec<u16> = vec![0; arena_slots];
    for i in 0..slots {
        picks[i] = ((i % 6) + 1) as i32;
        wts[i] = 0x3800 + (i % 4) as u16;
    }
    let picksb = DevBuf::from_slice(&picks).unwrap();
    let wtsb = DevBuf::from_slice(&wts).unwrap();
    let mut moe = MoeScratch::new(arena_rows, topk, h, inter, experts).unwrap();
    let st = Stream::new().unwrap();
    moe.group_on(&picksb, &wtsb, rows, &st).unwrap();
    st.sync().unwrap();
    let offsets = moe.offsets_host().unwrap();
    moe.pack_stable(&picksb, &wtsb, &offsets, rows, &st).unwrap();
    st.sync().unwrap();
    let (perm, pinv, wpack) = pack_stable_host(&offsets[..=experts], &picks[..slots], &wts[..slots]);
    assert_eq!(&moe.perm_host().unwrap()[..slots], &perm[..slots], "the live positions are the stable pack's");
    assert_eq!(&moe.pinv_host().unwrap()[..slots], &pinv[..slots], "the live pinv is the stable pack's");
    assert_eq!(&moe.wpack_host().unwrap()[..slots], &wpack[..slots], "the live weights are the stable pack's");
}

#[test]
fn moe_experts_resident_tp_and_interleave_o_halves_are_bit_identical_to_single_rank() {
    gpu!();
    use gb_cuda::dsv4_moe::{
        build_expert_descs, build_expert_descs_sparse, interleave_o_halves, moe_experts_resident, moe_experts_resident_tp,
    };
    let st = Stream::new().unwrap();
    let (h, inter, experts, topk) = (256usize, 128usize, 4usize, 6usize);
    let mut r = Rng(0x9988_7766);
    // The stored widths — twice the bits — the four experts are built at, rotated per expert so every one is a
    // different `(w1, w2, w3)` triple. Mixed even/odd (1.0, 1.5, 2.5 and 4.0 bpw) so the ranks' halves run the
    // half-integer templates on both sides of the split, not only the integer ones.
    const W: [usize; 4] = [2, 3, 5, 8];
    let raw: Vec<[Parts; 3]> = (0..experts)
        .map(|e| {
            let b1 = W[e % 4];
            let b2 = W[(e + 1) % 4];
            let b3 = W[(e + 2) % 4];
            [
                parts(&mut r, h, inter, b1, Codebook::Mul1),
                parts(&mut r, inter, h, b2, Codebook::Mul1),
                parts(&mut r, h, inter, b3, Codebook::Mul1),
            ]
        })
        .collect();
    let bank = owned_bank(&raw);
    let refs_all: Vec<&[Exl3Weights]> = bank.iter().map(|g| &g[..]).collect();
    let desc_all = build_expert_descs(&refs_all, h, inter).unwrap().unwrap();
    let opts_r0: Vec<Option<&[Exl3Weights]>> = (0..experts).map(|e| if e < 2 { Some(&bank[e][..]) } else { None }).collect();
    let opts_r1: Vec<Option<&[Exl3Weights]>> = (0..experts).map(|e| if e >= 2 { Some(&bank[e][..]) } else { None }).collect();
    let desc_r0 = build_expert_descs_sparse(&opts_r0, h, inter).unwrap().unwrap();
    let desc_r1 = build_expert_descs_sparse(&opts_r1, h, inter).unwrap().unwrap();

    for rows in [1usize, 4, 8, 17] {
        let slots = rows * topk;
        let x: Vec<f32> = (0..rows * h).map(|_| normal(&mut r) as f32).collect();
        let shared: Vec<f32> = (0..rows * h).map(|_| normal(&mut r) as f32).collect();
        let picks: Vec<i32> = (0..slots).map(|i| if i % 11 == 10 { -1 } else { ((i * 3 + 1) % experts) as i32 }).collect();
        let wts: Vec<f32> = (0..slots).map(|i| 0.1 + 0.02 * (i % 7) as f32).collect();

        let xb = DevBuf::from_slice(&f16_bytes(&x)).unwrap();
        let picksb = DevBuf::from_slice(&picks).unwrap();
        let wtsb = DevBuf::from_slice(&f16_bytes(&wts)).unwrap();

        let mut sh_single = DevBuf::from_slice(&f16_bytes(&shared)).unwrap();
        let mut out_single = DevBuf::zeroed(rows * h * 4).unwrap();
        let mut moe_s = MoeScratch::new(32, topk, h, inter, experts).unwrap();
        moe_experts_resident(&mut moe_s, &desc_all, rows, &xb, &mut sh_single, &picksb, &wtsb, &mut out_single, LIMIT, &st)
            .unwrap();

        let mut sh_r0 = DevBuf::from_slice(&f16_bytes(&shared)).unwrap();
        let mut sh_r1 = DevBuf::from_slice(&f16_bytes(&shared)).unwrap();
        let mut out_r0 = DevBuf::zeroed(rows * h * 4).unwrap();
        let mut out_r1 = DevBuf::zeroed(rows * h * 4).unwrap();
        let mut moe_0 = MoeScratch::new(32, topk, h, inter, experts).unwrap();
        let mut moe_1 = MoeScratch::new(32, topk, h, inter, experts).unwrap();
        let mut y_peer_0 = DevBuf::zeroed(32 * topk * h * 2).unwrap();
        let mut y_peer_1 = DevBuf::zeroed(32 * topk * h * 2).unwrap();

        // Simulate rank 1's pre-pass first so we have rank 1's `y` ready for rank 0's swap, and vice versa.
        let mut r1_y_bytes = vec![0u8; slots * h * 2];
        let mut r0_y_bytes = vec![0u8; slots * h * 2];
        moe_experts_resident_tp(
            &mut moe_1,
            &desc_r1,
            2..4,
            |y1, _yp1, _off, bytes, s| {
                s.sync()?;
                y1.download_range(0, &mut r1_y_bytes[..bytes])
            },
            &mut y_peer_1,
            rows,
            false,
            &xb,
            &mut sh_r1,
            &picksb,
            &wtsb,
            &mut out_r1,
            LIMIT,
            &st,
        )
        .unwrap();
        moe_experts_resident_tp(
            &mut moe_0,
            &desc_r0,
            0..2,
            |y0, yp0, _off, bytes, s| {
                s.sync()?;
                y0.download_range(0, &mut r0_y_bytes[..bytes])?;
                unsafe { s.memcpy_h2d_async(yp0.ptr(), r1_y_bytes.as_ptr(), bytes) }
            },
            &mut y_peer_0,
            rows,
            false,
            &xb,
            &mut sh_r0,
            &picksb,
            &wtsb,
            &mut out_r0,
            LIMIT,
            &st,
        )
        .unwrap();
        // Re-run rank 1 with rank 0's `y` bytes so both ranks are verified.
        let mut sh_r1 = DevBuf::from_slice(&f16_bytes(&shared)).unwrap();
        moe_experts_resident_tp(
            &mut moe_1,
            &desc_r1,
            2..4,
            |_y1, yp1, _off, bytes, s| unsafe { s.memcpy_h2d_async(yp1.ptr(), r0_y_bytes.as_ptr(), bytes) },
            &mut y_peer_1,
            rows,
            false,
            &xb,
            &mut sh_r1,
            &picksb,
            &wtsb,
            &mut out_r1,
            LIMIT,
            &st,
        )
        .unwrap();
        st.sync().unwrap();

        let single_f32: Vec<u32> = out_single.to_vec().unwrap();
        let r0_f32: Vec<u32> = out_r0.to_vec().unwrap();
        let r1_f32: Vec<u32> = out_r1.to_vec().unwrap();
        let single_f16: Vec<u16> = sh_single.to_vec().unwrap();
        let r0_f16: Vec<u16> = sh_r0.to_vec().unwrap();
        let r1_f16: Vec<u16> = sh_r1.to_vec().unwrap();
        assert_eq!(r0_f32, single_f32, "rows={rows}: rank 0 f32 output must match single-rank bit for bit");
        assert_eq!(r1_f32, single_f32, "rows={rows}: rank 1 f32 output must match single-rank bit for bit");
        assert_eq!(r0_f16, single_f16, "rows={rows}: rank 0 f16 output must match single-rank bit for bit");
        assert_eq!(r1_f16, single_f16, "rows={rows}: rank 1 f16 output must match single-rank bit for bit");

        // Also verify `interleave_o_halves` at this row count.
        let half = 128usize;
        let left_h: Vec<u16> = (0..rows * half).map(|i| (i as u16).wrapping_mul(3)).collect();
        let right_h: Vec<u16> = (0..rows * half).map(|i| (i as u16).wrapping_mul(7).wrapping_add(1)).collect();
        let left_b = DevBuf::from_slice(&left_h).unwrap();
        let right_b = DevBuf::from_slice(&right_h).unwrap();
        let mut dst_b = DevBuf::zeroed(rows * 2 * half * 2).unwrap();
        interleave_o_halves(&left_b, &right_b, &mut dst_b, rows, half, &st).unwrap();
        st.sync().unwrap();
        let got: Vec<u16> = dst_b.to_vec().unwrap();
        for rr in 0..rows {
            assert_eq!(&got[rr * 2 * half..rr * 2 * half + half], &left_h[rr * half..(rr + 1) * half]);
            assert_eq!(&got[rr * 2 * half + half..(rr + 1) * 2 * half], &right_h[rr * half..(rr + 1) * half]);
        }
    }
}

/// **The prefill shapes that leave one CTA's grouping behind.** A prefill step is `rows * topk` slots, so an expert's
/// segment grows past a single block's comfortable width: `group_fast_launch` keeps the one-block counting sort for a
/// decode step, and above `GROUP_MIN_SLOTS` (1,024 slots) splits the same stable sort into per-chunk histograms, one
/// prefix block and a parallel scatter. The GEMM side moves at the same time: a prefill step is tiled into 128-row
/// blocks (`MT = 8`, `grouped_gemm_w13_kd`/`grouped_gemm_w2_kd` with 48 KiB of dynamic shared memory) instead of the
/// 64-row `grouped_gemm_*_k<4>` block.
///
/// The row counts are chosen to land on both paths: 128 rows is 768 slots, under the split threshold, so it pins the
/// step-128 GEMM against the per-token loop with the single-block grouping; 256 rows is 1,536 slots (6 chunks) and 512
/// is 3,072 (12 chunks), which run the multi-CTA histogram/prefix/place and 2/4 128-row GEMM steps. Every shape is
/// compared to the same per-token reference the rest of this file uses, so a grouping that reordered one expert's
/// slots (or dropped a tail block, or ran the 64-row tile width while `step_r` claimed 128) is O(1) wrong here.
#[test]
fn gpu_moe_prefill_multi_cta_grouping_matches_the_per_token_loop() {
    gpu!();
    let st = Stream::new().unwrap();
    let bank = owned_bank(&bank_parts_of(&half_k2_triples()));
    for rows in [128usize, 256, 512] {
        let (got32, got16, want, stats) = run_fast(&bank, rows, 0x9a11_c7a0 + rows as u64, &st);
        both(&format!("multi-CTA prefill {rows} rows"), &got32, &got16, &want);
        assert_eq!(stats.active, E, "rows {rows}: {stats:?}");
        assert_eq!(stats.slots, rows * TOPK, "rows {rows}: {stats:?}");
    }
}
