//! Inkling-2 attention on the GPU against its contracts. Two arithmetics, dispatched by call kind (`gb-model`
//! `families::inkling2_loop::model::PassKind`):
//!
//! * prompt rows: [`k::attn_prompt`] (the tensor-core flash kernel `attn_flash_k` for a bf16 cache; the scan for q4);
//! * decode steps and verify windows: [`k::attn_decode`] (bf16: the shared-KV pair `attn_ds_k` / `attn_ds_reduce_k`, fixed absolute
//!   splits of [`k::DS_SPLIT_FULL`] / [`k::DS_SPLIT_SWA`] keys; q4: the key-parallel scan `attn_k` / `attn_split_k` / `attn_split_reduce_k`).
//!
//! The contracts checked here, per case:
//!
//! * prompt rows are invariant to the cut: every row of one call over all the rows equals, bit for bit, the same row inside differently
//!   cut calls (1-row and 2-row tails, many small pieces, pieces ending at the 1,024 window, the 1,536-row ring and 8,192 when the case
//!   crosses them). This is what makes chunked == whole and cached == cold (the tail after a partial hit is just another cut) hold;
//! * a prompt row reads only its own keys: rewriting the cache with finite garbage at every position above the last row and below the
//!   first row's window changes no bit;
//! * decode rows are invariant to the window: a row alone equals the same row inside a 2..8-row window (drafted == serial), also for
//!   windows straddling every split boundary the rows cross (positions k S - 1, k S, k S + 1), and for calls whose rows read
//!   different slots;
//! * both arithmetics are within a bf16-level tolerance of the two-pass formula ([`attn_row_naive_host`]), full and sliding, at contexts up
//!   to 16,500.
//!
//! The decode == prompt-row identity is NOT a contract any more (it was dropped for prefill throughput); the test prints how far the two
//! arithmetics are apart. Cases cross the window edges: the 1,024 sliding window and rel extent, the 1,536-row ring (a sliding case also
//! runs on a ring block table: 6 pages addressed as `pos / 256 % 6`), 8,192 and 16K; full and sliding; bf16 and q4 KV.
//!
//!     cargo test -p gb-cuda --release --test inkling2_attn_exact -- --nocapture
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use gb_cuda::inkling2_loop::{self as k, attn_row_naive_host, bf16_to_f32, AttnIo, AttnRowHost, AttnShape, KvFmt};
use gb_cuda::{device_available, DevBuf, Stream};

const HEADS: usize = 24;
const KV_HEADS: usize = 8;
const HD: usize = 128;
const EXTENT: usize = 1024;
const RING_PAGES: usize = 6;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| (((self.next() * scale).to_bits()) >> 16) as u16).collect()
    }
}

/// q4 records from bf16 values, the kernel's format (`store_rec4`): per 32 dims an E8M0 scale 2^e, e the smallest with 2^e >= max(amax,
/// 1e-4) / 6, nibbles = sign | nearest E2M1 magnitude (ties to the lower code). Returns (bytes, the dequantised f32 values).
fn q4_records(vals: &[u16]) -> (Vec<u8>, Vec<f32>) {
    let recs = vals.len() / HD;
    let mut bytes = vec![0u8; recs * 68];
    let mut deq = vec![0f32; vals.len()];
    let mags = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for r in 0..recs {
        for g in 0..4 {
            let xs: Vec<f32> = (0..32).map(|i| bf16_to_f32(vals[r * HD + 32 * g + i])).collect();
            let am = xs.iter().fold(0f32, |a, x| a.max(x.abs())).max(1e-4) / 6.0;
            let bits = am.to_bits();
            let mut e = ((bits >> 23) & 0xff) as i32 - 127 + i32::from(bits & 0x7fffff != 0);
            e = e.clamp(-126, 127);
            bytes[r * 68 + 64 + g] = (e + 127) as u8;
            let sc = (2f32).powi(e);
            for i in 0..32 {
                let q = xs[i] / sc;
                let a = q.abs();
                let code = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0].iter().filter(|&&b| a > b).count();
                let nib = code as u8 | if q < 0.0 { 8 } else { 0 };
                let d = 32 * g + i;
                bytes[r * 68 + d / 2] |= if d % 2 == 0 { nib } else { nib << 4 };
                deq[r * HD + d] = if q < 0.0 { -mags[code] * sc } else { mags[code] * sc };
            }
        }
    }
    (bytes, deq)
}

struct Case {
    /// The position after the last row.
    ctx: usize,
    window: usize,
    fmt: KvFmt,
    /// Prompt rows: the last `rows` positions before `ctx`.
    rows: usize,
    /// A ring block table (sliding only): `RING_PAGES` pages, position `j` in page `j / 256 % RING_PAGES`.
    ring: bool,
}

fn lo_of(p: usize, window: usize) -> usize {
    if window > 0 {
        (p + 1).saturating_sub(window)
    } else {
        0
    }
}

/// The cut patterns of `rows` rows starting at position `p0`, as piece lengths: 1-row and 2-row tails, small pieces, pieces of 64 and
/// 127, and pieces that end at the window, ring and 8,192 boundaries the rows cross.
fn cut_patterns(p0: usize, rows: usize) -> Vec<Vec<usize>> {
    let mut pats: Vec<Vec<usize>> = Vec::new();
    let fill = |first: &[usize], each: usize| -> Vec<usize> {
        let mut v: Vec<usize> = first.iter().copied().filter(|&x| x > 0).collect();
        let mut left = rows - v.iter().sum::<usize>();
        while left > 0 {
            let n = each.min(left);
            v.push(n);
            left -= n;
        }
        v
    };
    if rows >= 3 {
        pats.push(vec![rows - 1, 1]);
        pats.push(vec![rows - 2, 2]);
        pats.push(vec![1, 2, rows - 3]);
    }
    if rows > 22 {
        pats.push(fill(&[5, 17], rows));
    }
    pats.push(fill(&[], 64));
    pats.push(fill(&[], 127));
    // pieces ending exactly at the boundaries the rows cross
    let mut cuts: Vec<usize> =
        [1024usize, 1536, 8192, 16384].iter().copied().filter(|&b| b > p0 && b < p0 + rows).map(|b| b - p0).collect();
    if !cuts.is_empty() {
        cuts.push(rows);
        let mut v = Vec::new();
        let mut prev = 0;
        for c in cuts {
            v.push(c - prev);
            prev = c;
        }
        pats.push(v);
    }
    pats
}

fn run_case(st: &Stream, c: &Case) {
    let mut rng = Lcg(0xa77e
        ^ (c.ctx as u64)
        ^ ((c.window as u64) << 24)
        ^ (matches!(c.fmt, KvFmt::Q4) as u64) << 40
        ^ (c.ring as u64) << 41);
    let max_pages = c.ctx.div_ceil(256);
    // the block table: a ring for the sliding ring case, else every page in a scrambled order
    let (table, pool_pages): (Vec<i32>, usize) = if c.ring {
        ((0..max_pages).map(|p| ((p % RING_PAGES) * 5 % RING_PAGES) as i32).collect(), RING_PAGES)
    } else {
        // a permutation: the even pages in order, then the odd ones backwards
        ((0..max_pages).map(|p| if p % 2 == 0 { p / 2 } else { max_pages - 1 - p / 2 } as i32).collect(), max_pages)
    };
    let n = pool_pages * 256 * KV_HEADS * HD;
    let mut kb = rng.bf16s(n, 1.0);
    let mut vb = rng.bf16s(n, 1.0);
    let upload = |kb: &[u16], vb: &[u16]| -> (DevBuf, DevBuf, Vec<f32>, Vec<f32>) {
        match c.fmt {
            KvFmt::Bf16 => (
                DevBuf::from_slice(kb).unwrap(),
                DevBuf::from_slice(vb).unwrap(),
                kb.iter().map(|&b| bf16_to_f32(b)).collect(),
                vb.iter().map(|&b| bf16_to_f32(b)).collect(),
            ),
            _ => {
                let (kq, kd) = q4_records(kb);
                let (vq, vd) = q4_records(vb);
                (DevBuf::from_slice(&kq).unwrap(), DevBuf::from_slice(&vq).unwrap(), kd, vd)
            }
        }
    };
    let (k_dev, v_dev, kf, vf) = upload(&kb, &vb);
    let block_table = DevBuf::from_slice(&table).unwrap();
    let rows = c.rows.min(c.ctx);
    let p0 = c.ctx - rows;
    let pos: Vec<i32> = (0..rows).map(|r| (p0 + r) as i32).collect();
    let q = rng.bf16s(rows * HEADS * HD, 0.5);
    let rel = rng.bf16s(rows * HEADS * 16, 0.5);
    let sink = rng.bf16s(rows * HEADS, 0.5);
    let gate = rng.bf16s(rows * HEADS * HD, 1.0);
    let rel_proj = rng.bf16s(16 * EXTENT, 0.1);
    let shape = |r: usize| AttnShape {
        rows: r,
        heads: HEADS,
        kv_heads: KV_HEADS,
        window: c.window,
        kv_fmt: c.fmt,
        max_pages,
        extent: EXTENT,
        scale: (HD as f32).powf(-0.5),
    };
    let rel_proj_d = DevBuf::from_slice(&rel_proj).unwrap();
    // run rows [r0, r1) in one call: prompt rows (`attn_prompt`) when `prompt`, else the decode entry
    let call = |kd: &DevBuf, vd: &DevBuf, r0: usize, r1: usize, prompt: bool| -> Vec<u16> {
        let m = r1 - r0;
        let qd = DevBuf::from_slice(&q[r0 * HEADS * HD..r1 * HEADS * HD]).unwrap();
        let rd = DevBuf::from_slice(&rel[r0 * HEADS * 16..r1 * HEADS * 16]).unwrap();
        let sd = DevBuf::from_slice(&sink[r0 * HEADS..r1 * HEADS]).unwrap();
        let gd = DevBuf::from_slice(&gate[r0 * HEADS * HD..r1 * HEADS * HD]).unwrap();
        let pd = DevBuf::from_slice(&pos[r0..r1]).unwrap();
        let io = AttnIo {
            q: &qd,
            rel: &rd,
            sink: &sd,
            gate: &gd,
            pos: &pd,
            block_table: &block_table,
            k_cache: kd,
            v_cache: vd,
            rel_proj: &rel_proj_d,
        };
        let mut part =
            DevBuf::alloc(k::attn_prompt_scratch_bytes(m, HEADS, EXTENT).max(k::attn_decode_scratch_bytes(m, HEADS, max_pages)))
                .unwrap();
        let mut out = DevBuf::alloc(m * HEADS * HD * 2).unwrap();
        // poison the output, so a row no path writes cannot pass as zeros
        out.upload(&vec![0x7fc0u16; m * HEADS * HD]).unwrap();
        if prompt {
            k::attn_prompt(&io, 0, &shape(m), &mut part, &mut out, st).unwrap();
        } else {
            let slots = DevBuf::from_slice(&vec![0i32; m]).unwrap();
            k::attn_decode(&io, &slots, &shape(m), &mut part, &mut out, st).unwrap();
        }
        st.sync().unwrap();
        let mut o = vec![0u16; m * HEADS * HD];
        out.download(&mut o).unwrap();
        o
    };
    let tag = format!("ctx {} window {} {:?} rows {rows}{}", c.ctx, c.window, c.fmt, if c.ring { " ring" } else { "" });
    let stride = HEADS * HD;

    // 1. prompt rows: invariant to the cut
    let whole = call(&k_dev, &v_dev, 0, rows, true);
    assert!(whole.iter().all(|&b| bf16_to_f32(b).is_finite()), "{tag}: a prompt row was not written (or is not finite)");
    let pats = cut_patterns(p0, rows);
    for pat in &pats {
        let mut cut = Vec::with_capacity(whole.len());
        let mut r = 0;
        for &len in pat {
            cut.extend(call(&k_dev, &v_dev, r, r + len, true));
            r += len;
        }
        assert_eq!(r, rows);
        for row in 0..rows {
            assert_eq!(
                &whole[row * stride..(row + 1) * stride],
                &cut[row * stride..(row + 1) * stride],
                "{tag}: prompt row {row} (position {}) depends on the cut {pat:?}",
                p0 + row
            );
        }
    }

    // 2. prompt rows read only their own keys: finite garbage at every position above the last row and below the first row's window
    //    (a linear table only: on the ring those slots hold other positions' live keys)
    let mut garbage_checked = false;
    if !c.ring {
        let lo_first = lo_of(p0, c.window);
        let mut touched = 0usize;
        for pi in 0..max_pages {
            for t in 0..256 {
                let j = pi * 256 + t;
                if j < lo_first || j >= c.ctx {
                    let base = ((table[pi] as usize) * 256 + t) * KV_HEADS * HD;
                    for x in 0..KV_HEADS * HD {
                        kb[base + x] = (((rng.next() * 3.0e4).to_bits()) >> 16) as u16;
                        vb[base + x] = (((rng.next() * 3.0e4).to_bits()) >> 16) as u16;
                    }
                    touched += 1;
                }
            }
        }
        if touched > 0 {
            let (kg, vg, _, _) = upload(&kb, &vb);
            let g = call(&kg, &vg, 0, rows, true);
            assert_eq!(whole, g, "{tag}: a prompt row read a key outside its window ({touched} positions rewritten)");
            garbage_checked = true;
        }
    }

    // 3. decode rows: a row alone == the same row in windows of 2..8 rows
    let sample: Vec<usize> = {
        let mut v = vec![0usize, rows / 2, rows - 1];
        v.dedup();
        v
    };
    let mut dec_rows: Vec<(usize, Vec<u16>)> = Vec::new();
    for &r in &sample {
        dec_rows.push((r, call(&k_dev, &v_dev, r, r + 1, false)));
    }
    for w in 2..=8usize {
        if w > rows {
            break;
        }
        // a window ending at the last row, and one starting at the first row
        for r0 in [rows - w, 0] {
            let win = call(&k_dev, &v_dev, r0, r0 + w, false);
            for (r, one) in &dec_rows {
                if *r >= r0 && *r < r0 + w {
                    assert_eq!(
                        &win[(r - r0) * stride..(r - r0 + 1) * stride],
                        &one[..],
                        "{tag}: decode row {r} differs in a {w}-row window"
                    );
                }
            }
            // and every row of the window against its own single-row call
            for r in r0..r0 + w {
                let one = call(&k_dev, &v_dev, r, r + 1, false);
                assert_eq!(
                    &win[(r - r0) * stride..(r - r0 + 1) * stride],
                    &one[..],
                    "{tag}: decode row {r} differs in a {w}-row window at {r0}"
                );
            }
        }
    }

    // 3b. decode windows straddling the split boundaries: 8 rows around every multiple of the split size inside the rows
    if c.rows >= 8 {
        let sk = k::ds_split_keys(c.window);
        let mut b = (p0 + 4).div_ceil(sk) * sk;
        while b + 4 <= p0 + rows {
            let r0 = b - 4 - p0;
            let win = call(&k_dev, &v_dev, r0, r0 + 8, false);
            for r in r0..r0 + 8 {
                let one = call(&k_dev, &v_dev, r, r + 1, false);
                assert_eq!(
                    &win[(r - r0) * stride..(r - r0 + 1) * stride],
                    &one[..],
                    "{tag}: decode row {r} (position {}) differs in the 8-row window around split boundary {b}",
                    p0 + r
                );
            }
            b += sk;
        }
    }

    // 4. both arithmetics against the formula, every head, on the sampled rows; and how far apart they are
    let pos_of = |j: usize| -> usize { (table[j / 256] as usize) * 256 + j % 256 };
    let rp: Vec<f32> = rel_proj.iter().map(|&b| bf16_to_f32(b)).collect();
    let (mut worst_p, mut worst_d, mut apart, mut ulps) = (0f32, 0f32, 0f32, 0usize);
    let mut n_el = 0usize;
    for (r, dec) in &dec_rows {
        let r = *r;
        for h in 0..HEADS {
            let g = h / (HEADS / KV_HEADS);
            let f = |src: &Vec<f32>, j: usize| -> Vec<f32> {
                let t = pos_of(j) * KV_HEADS + g;
                src[t * HD..(t + 1) * HD].to_vec()
            };
            let keys = |j: usize| f(&kf, j);
            let vals = |j: usize| f(&vf, j);
            let qv: Vec<f32> = q[(r * HEADS + h) * HD..(r * HEADS + h + 1) * HD].iter().map(|&b| bf16_to_f32(b)).collect();
            let rv: Vec<f32> = rel[(r * HEADS + h) * 16..(r * HEADS + h + 1) * 16].iter().map(|&b| bf16_to_f32(b)).collect();
            let gv: Vec<f32> = gate[(r * HEADS + h) * HD..(r * HEADS + h + 1) * HD].iter().map(|&b| bf16_to_f32(b)).collect();
            let row = AttnRowHost {
                q: &qv,
                rel: &rv,
                sink: bf16_to_f32(sink[r * HEADS + h]),
                gate: &gv,
                p: pos[r] as usize,
                window: c.window,
                extent: EXTENT,
                scale: (HD as f32).powf(-0.5),
                rel_proj: &rp,
                keys: &keys,
                vals: &vals,
            };
            let want = attn_row_naive_host(&row);
            for d in 0..HD {
                let gp = bf16_to_f32(whole[r * stride + h * HD + d]);
                let gd = bf16_to_f32(dec[h * HD + d]);
                let den = want[d].abs().max(1e-2);
                let (ep, ed) = ((gp - want[d]).abs() / den, (gd - want[d]).abs() / den);
                worst_p = worst_p.max(ep);
                worst_d = worst_d.max(ed);
                apart = apart.max((gp - gd).abs() / den);
                ulps += usize::from(whole[r * stride + h * HD + d] != dec[h * HD + d]);
                n_el += 1;
                assert!(ep <= 0.02, "{tag} prompt row {r} head {h} dim {d}: {gp} vs the formula {}", want[d]);
                assert!(ed <= 0.02, "{tag} decode row {r} head {h} dim {d}: {gd} vs the formula {}", want[d]);
            }
        }
    }
    println!(
        "EXACT {tag}: prompt rows cut-invariant over {} patterns{}, decode rows window-invariant (2..8); worst rel err vs formula: prompt \
         {worst_p:.2e}, decode {worst_d:.2e}; prompt vs decode: {ulps}/{n_el} elements differ, worst {apart:.2e}",
        pats.len(),
        if garbage_checked { ", own keys only" } else { "" }
    );
}

#[test]
fn attention_contracts_hold_for_prompt_and_decode_rows_across_the_window_edges() {
    if !device_available() {
        panic!("no CUDA device: this test needs one (skips are not passes)");
    }
    let st = Stream::new().unwrap();
    let cases = [
        // (ctx, window, fmt, rows, ring)
        (40usize, 0usize, KvFmt::Bf16, 300usize, false),
        (300, 0, KvFmt::Bf16, 300, false),
        (1100, 1024, KvFmt::Bf16, 300, false),
        (1100, 0, KvFmt::Bf16, 300, false),
        (1700, 1024, KvFmt::Bf16, 300, false),
        (1700, 1024, KvFmt::Bf16, 300, true),
        (2100, 1024, KvFmt::Bf16, 512, true),
        (1700, 0, KvFmt::Bf16, 300, false),
        (8400, 0, KvFmt::Bf16, 300, false),
        (8400, 1024, KvFmt::Bf16, 300, false),
        (16500, 0, KvFmt::Bf16, 200, false),
        (16500, 1024, KvFmt::Bf16, 200, false),
        (300, 0, KvFmt::Q4, 300, false),
        (1700, 1024, KvFmt::Q4, 300, false),
        (8400, 0, KvFmt::Q4, 300, false),
    ];
    for &(ctx, window, fmt, rows, ring) in &cases {
        run_case(&st, &Case { ctx, window, fmt, rows, ring });
    }
}

/// `bf16_linear`: a row's bits are the same through the decode-sized matvec (rows <= 8) and the 64 x 64 tile kernel (more rows),
/// and within a bf16 ulp-level tolerance of an f64 dot product. Shapes: the sink projection (2304 -> 24), a dynamic short-conv
/// projection (2304 -> 4096), a k that is not a multiple of 32.
#[test]
fn bf16_linear_rows_match_between_the_matvec_and_the_tile_kernel() {
    if !device_available() {
        panic!("no CUDA device: this test needs one (skips are not passes)");
    }
    let st = Stream::new().unwrap();
    for &(k, n, bias) in &[(2304usize, 24usize, false), (2304, 4096, true), (100, 70, true)] {
        let mut rng = Lcg(0xb16 ^ (k as u64) ^ ((n as u64) << 20));
        let rows = 40usize;
        let x = rng.bf16s(rows * k, 1.0);
        let w = rng.bf16s(n * k, 0.05);
        let b = rng.bf16s(n, 0.5);
        let wd = DevBuf::from_slice(&w).unwrap();
        let bd = DevBuf::from_slice(&b).unwrap();
        let run = |r0: usize, r1: usize| -> Vec<u16> {
            let m = r1 - r0;
            let xd = DevBuf::from_slice(&x[r0 * k..r1 * k]).unwrap();
            let mut yd = DevBuf::alloc(m * n * 2).unwrap();
            k::bf16_linear(&xd, &wd, if bias { Some(&bd) } else { None }, &mut yd, m, k, n, &st).unwrap();
            st.sync().unwrap();
            let mut y = vec![0u16; m * n];
            yd.download(&mut y).unwrap();
            y
        };
        let tile = run(0, rows);
        for r0 in [0usize, 3, 37] {
            let r1 = (r0 + if r0 == 3 { 8 } else { 1 }).min(rows);
            let mv = run(r0, r1);
            assert_eq!(&tile[r0 * n..r1 * n], &mv[..], "k {k} n {n}: matvec rows {r0}..{r1} != the tile kernel's rows");
        }
        for r in [0usize, rows - 1] {
            for j in 0..n {
                let mut want = 0f64;
                for kk in 0..k {
                    want += bf16_to_f32(x[r * k + kk]) as f64 * bf16_to_f32(w[j * k + kk]) as f64;
                }
                if bias {
                    want += bf16_to_f32(b[j]) as f64;
                }
                let got = bf16_to_f32(tile[r * n + j]) as f64;
                assert!((got - want).abs() <= 1e-2 * want.abs().max(0.05), "k {k} n {n} row {r} col {j}: {got} vs {want}");
            }
        }
        println!("EXACT bf16_linear k={k} n={n}: matvec rows == tile rows, within tolerance of f64");
    }
}

/// A decode call whose rows read different slots (own block tables, own keys): every row equals its one-row call bit for bit, so
/// a CTA never shares a K/V tile across slots. bf16 cache (the shared-KV pair), full and sliding.
#[test]
fn decode_rows_of_different_slots_match_their_one_row_calls() {
    if !device_available() {
        panic!("no CUDA device: this test needs one (skips are not passes)");
    }
    let st = Stream::new().unwrap();
    let mut rng = Lcg(0x5107_5107);
    let max_pages = 12usize; // 3,072 positions a slot
    let n_slots = 3usize;
    let table: Vec<i32> = (0..n_slots * max_pages).map(|i| ((i * 7) % (n_slots * max_pages)) as i32).collect();
    let pool = n_slots * max_pages * 256 * KV_HEADS * HD;
    let kc = DevBuf::from_slice(&rng.bf16s(pool, 1.0)).unwrap();
    let vc = DevBuf::from_slice(&rng.bf16s(pool, 1.0)).unwrap();
    let bt = DevBuf::from_slice(&table).unwrap();
    let rel_proj = DevBuf::from_slice(&rng.bf16s(16 * EXTENT, 0.1)).unwrap();
    // rows: slot 2 at 3000, slot 0 at 511 / 512 / 513 (a full-attention split boundary), slot 1 at 1100, slot 0 at 2047, slot 2 at 127
    let rows_spec: [(i32, i32); 7] = [(2, 3000), (0, 511), (0, 512), (0, 513), (1, 1100), (0, 2047), (2, 127)];
    let m = rows_spec.len();
    let q = rng.bf16s(m * HEADS * HD, 0.5);
    let rel = rng.bf16s(m * HEADS * 16, 0.5);
    let sink = rng.bf16s(m * HEADS, 0.5);
    let gate = rng.bf16s(m * HEADS * HD, 1.0);
    for &window in &[0usize, 1024] {
        let run = |idx: &[usize]| -> Vec<u16> {
            let n = idx.len();
            let pick = |v: &[u16], w: usize| -> Vec<u16> { idx.iter().flat_map(|&i| v[i * w..(i + 1) * w].to_vec()).collect() };
            let qd = DevBuf::from_slice(&pick(&q, HEADS * HD)).unwrap();
            let rd = DevBuf::from_slice(&pick(&rel, HEADS * 16)).unwrap();
            let sd = DevBuf::from_slice(&pick(&sink, HEADS)).unwrap();
            let gd = DevBuf::from_slice(&pick(&gate, HEADS * HD)).unwrap();
            let pd = DevBuf::from_slice(&idx.iter().map(|&i| rows_spec[i].1).collect::<Vec<i32>>()).unwrap();
            let sl = DevBuf::from_slice(&idx.iter().map(|&i| rows_spec[i].0).collect::<Vec<i32>>()).unwrap();
            let io = AttnIo {
                q: &qd,
                rel: &rd,
                sink: &sd,
                gate: &gd,
                pos: &pd,
                block_table: &bt,
                k_cache: &kc,
                v_cache: &vc,
                rel_proj: &rel_proj,
            };
            let shape = AttnShape {
                rows: n,
                heads: HEADS,
                kv_heads: KV_HEADS,
                window,
                kv_fmt: KvFmt::Bf16,
                max_pages,
                extent: EXTENT,
                scale: (HD as f32).powf(-0.5),
            };
            let mut part = DevBuf::alloc(k::attn_decode_scratch_bytes(n, HEADS, max_pages)).unwrap();
            let mut out = DevBuf::alloc(n * HEADS * HD * 2).unwrap();
            out.upload(&vec![0x7fc0u16; n * HEADS * HD]).unwrap();
            k::attn_decode(&io, &sl, &shape, &mut part, &mut out, &st).unwrap();
            st.sync().unwrap();
            let mut o = vec![0u16; n * HEADS * HD];
            out.download(&mut o).unwrap();
            o
        };
        let all: Vec<usize> = (0..m).collect();
        let whole = run(&all);
        assert!(whole.iter().all(|&b| bf16_to_f32(b).is_finite()), "window {window}: a row was not written");
        for i in 0..m {
            let one = run(&[i]);
            assert_eq!(
                &whole[i * HEADS * HD..(i + 1) * HEADS * HD],
                &one[..],
                "window {window}: row {i} {:?} differs in the mixed-slot call",
                rows_spec[i]
            );
        }
    }
}
