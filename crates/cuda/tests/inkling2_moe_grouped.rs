//! GPU bit-identity tests for `gb_cuda::inkling2_moe::prefill` (the grouped prefill MoE of Inkling-2-Mini): every row's output must
//! equal `inkling2_moe::decode` of that row alone, and of the row inside windows of 8, bit for bit.
//!
//! Real shapes (hidden 2304, expert width 1152, top 8), synthetic EXL3 experts (random trellis words, mul1 codebook, random sign
//! vectors per expert), at several width mixes: the comparison pack's (4, 4) and (5, 5) bits, a mix of every width the quant lane
//! ships ({2, 2.5, 3, 3.5, 4, 5, 6, 8} bits, gate and up tied, down free), half widths only, the 8-bit (8, 8) case and the low
//! widths. Routing forces expert pair counts of 1, 16, 17, 64 and 65 and one expert on every row (both item classes, the 4-tile split
//! and the tile padding), includes the sentinel pick (index = experts, no expert) and an all-zero input row.
//!
//! A CUDA device is REQUIRED: without one the tests panic (no skip counts as a pass).

use gb_cuda::inkling2_moe::{self, Tables, HIDDEN, INTER, TOPK};
use gb_cuda::rt::{DevBuf, Stream};

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

fn rand_bf16(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            let u = ((next_u64(&mut s) >> 40) as f32) * (1.0 / (1u32 << 24) as f32) * 2.0 - 1.0;
            f32_to_bf16(u * scale)
        })
        .collect()
}

fn rand_signs(len: usize, seed: u64) -> Vec<u16> {
    // fp16 +-1.0 and +-0.5
    const VALS: [u16; 4] = [0x3c00, 0xbc00, 0x3800, 0xb800];
    let mut s = seed;
    (0..len).map(|_| VALS[(next_u64(&mut s) >> 62) as usize]).collect()
}

fn trellis(k: usize, n: usize, k2: usize, seed: u64) -> DevBuf {
    let n_u16 = (k / 16) * (n / 16) * 16 * k2 / 2;
    let mut s = seed;
    let v: Vec<u16> = (0..n_u16).map(|_| (next_u64(&mut s) >> 48) as u16).collect();
    DevBuf::from_slice(&v).expect("upload trellis")
}

/// One layer of synthetic experts: trellis buffers come from a small pool per (shape, width) (three distinct matrices each), so a
/// 128-expert layer stays cheap; every expert has its own sign vectors, so no two experts compute the same function.
struct Layer {
    _bufs: Vec<DevBuf>,
    tables: Tables,
    experts: usize,
}

fn layer(name: &str, experts: usize, k2_gu: impl Fn(usize) -> usize, k2_d: impl Fn(usize) -> usize) -> Layer {
    use std::collections::BTreeMap;
    let mut pool: BTreeMap<(bool, usize), Vec<DevBuf>> = BTreeMap::new();
    let mut seed = 0x5eed_0000u64 ^ (name.len() as u64 * 7919);
    for e in 0..experts {
        for (down, k2) in [(false, k2_gu(e)), (true, k2_d(e))] {
            pool.entry((down, k2)).or_insert_with(|| {
                (0..3)
                    .map(|i| {
                        seed = seed.wrapping_add(101 + i);
                        if down {
                            trellis(INTER, HIDDEN, k2, seed)
                        } else {
                            trellis(HIDDEN, INTER, k2, seed)
                        }
                    })
                    .collect()
            });
        }
    }
    let mut bufs = Vec::new();
    let mut ptrs = vec![0u64; 9 * experts];
    let mut ktab = vec![0i32; 3 * experts];
    for e in 0..experts {
        let (kg, kd) = (k2_gu(e), k2_d(e));
        let tg = pool[&(false, kg)][e % 3].ptr() as u64;
        let tu = pool[&(false, kg)][(e + 1) % 3].ptr() as u64;
        let td = pool[&(true, kd)][(e + 2) % 3].ptr() as u64;
        let mut sign = |len: usize, salt: u64| {
            let b = DevBuf::from_slice(&rand_signs(len, (e as u64) << 8 ^ salt ^ seed)).expect("upload signs");
            let p = b.ptr() as u64;
            bufs.push(b);
            p
        };
        let (gsu, gsv, usu, usv, dsu, dsv) =
            (sign(HIDDEN, 1), sign(INTER, 2), sign(HIDDEN, 3), sign(INTER, 4), sign(INTER, 5), sign(HIDDEN, 6));
        for (k, p) in [tg, gsu, gsv, tu, usu, usv, td, dsu, dsv].into_iter().enumerate() {
            ptrs[k * experts + e] = p;
        }
        ktab[3 * e] = kg as i32;
        ktab[3 * e + 1] = kg as i32;
        ktab[3 * e + 2] = kd as i32;
    }
    for (_, v) in pool {
        bufs.extend(v);
    }
    let tables = Tables::from_host(&ptrs, &ktab, experts).expect("Tables::from_host");
    assert!(tables.grouped(), "{name}: tables must take the grouped path");
    Layer { _bufs: bufs, tables, experts }
}

/// Router picks for `rows` rows: 8 distinct experts a row; expert 0 on every row, expert 1 on row 0 only, 2 on rows < 16, 3 on rows
/// < 17, 4 on rows < 64, 5 on rows < 65 (pair counts 1, 16, 17, 64, 65 and `rows`), the rest uniform over 6..E; every 7th row has the
/// sentinel (index E) in its last slot. Weights f32 in (0.02, 0.3).
fn picks(rows: usize, experts: usize, seed: u64) -> (Vec<i32>, Vec<f32>) {
    let mut s = seed;
    let mut sel = Vec::with_capacity(rows * TOPK);
    let mut rw = Vec::with_capacity(rows * TOPK);
    for r in 0..rows {
        let mut row: Vec<i32> = vec![0];
        for (e, lim) in [(1, 1), (2, 16), (3, 17), (4, 64), (5, 65)] {
            if r < lim {
                row.push(e);
            }
        }
        while row.len() < TOPK {
            let e = 6 + (next_u64(&mut s) >> 33) as usize % (experts - 6);
            if !row.contains(&(e as i32)) {
                row.push(e as i32);
            }
        }
        // shuffle the slot order (the combine adds in slot order, so slot positions matter)
        for i in (1..TOPK).rev() {
            let j = (next_u64(&mut s) >> 33) as usize % (i + 1);
            row.swap(i, j);
        }
        if r % 7 == 3 {
            // the sentinel takes the last slot that holds an unforced expert, so the forced counts stay exact
            let j = (0..TOPK).rev().find(|&j| row[j] >= 6).expect("a row has at least two unforced experts");
            row[j] = experts as i32;
        }
        sel.extend_from_slice(&row);
        for _ in 0..TOPK {
            rw.push(0.02 + 0.28 * ((next_u64(&mut s) >> 40) as f32) / (1u32 << 24) as f32);
        }
    }
    // the forced pair counts hold exactly
    let count = |e: i32| sel.iter().filter(|&&v| v == e).count();
    for (e, want) in [(0, rows), (1, 1), (2, rows.min(16)), (3, rows.min(17)), (4, rows.min(64)), (5, rows.min(65))] {
        assert_eq!(count(e), want, "rows={rows}: expert {e} pair count");
    }
    assert!(count(experts as i32) > 0, "rows={rows}: no sentinel pick");
    (sel, rw)
}

fn download_u16(b: &DevBuf, n: usize) -> Vec<u16> {
    let mut v = vec![0u16; n];
    b.download(&mut v).expect("download");
    v
}

/// Grouped output, decode of each row alone, decode in windows of 8: all three bit-equal on every row.
fn check(l: &Layer, name: &str, rows: usize, st: &Stream) {
    let mut x = rand_bf16(rows * HIDDEN, 0xa11ce ^ rows as u64 ^ (l.experts as u64) << 20, 0.05);
    if rows > 4 {
        x[4 * HIDDEN..5 * HIDDEN].fill(0); // an all-zero input row
    }
    let (sel, rw) = picks(rows, l.experts, 0xb0b ^ rows as u64);
    let d_x = DevBuf::from_slice(&x).unwrap();
    let d_sel = DevBuf::from_slice(&sel).unwrap();
    let d_rw = DevBuf::from_slice(&rw).unwrap();

    // grouped, on a workspace full of 0xff bytes (padding rows and stale slots must not matter), run twice
    let wsb = inkling2_moe::prefill_ws_bytes(rows, l.experts);
    let mut ws = DevBuf::zeroed_view(wsb).unwrap();
    ws.memset_range_async(0, wsb, 0xff, st).unwrap();
    let mut d_out = DevBuf::zeroed_view(rows * HIDDEN * 2).unwrap();
    inkling2_moe::prefill(&d_x, &d_sel, &d_rw, &l.tables, &mut ws, &mut d_out, rows, st).expect("inkling2_moe::prefill");
    st.sync().unwrap();
    let got = download_u16(&d_out, rows * HIDDEN);
    inkling2_moe::prefill(&d_x, &d_sel, &d_rw, &l.tables, &mut ws, &mut d_out, rows, st).expect("inkling2_moe::prefill (again)");
    st.sync().unwrap();
    assert_eq!(got, download_u16(&d_out, rows * HIDDEN), "{name} rows={rows}: grouped path not deterministic");

    // the oracle: decode on each row alone, and in windows of 8
    let (ab, db) = inkling2_moe::scratch_bytes(8);
    let mut act = DevBuf::zeroed(ab).unwrap();
    let mut down = DevBuf::zeroed(db).unwrap();
    let d_alone = DevBuf::zeroed_view(rows * HIDDEN * 2).unwrap();
    let d_win = DevBuf::zeroed_view(rows * HIDDEN * 2).unwrap();
    for (w, dst) in [(1usize, &d_alone), (8usize, &d_win)] {
        let mut r0 = 0;
        while r0 < rows {
            let n = w.min(rows - r0);
            let xv = d_x.subview(r0 * HIDDEN * 2, n * HIDDEN * 2);
            let sv = d_sel.subview(r0 * TOPK * 4, n * TOPK * 4);
            let rv = d_rw.subview(r0 * TOPK * 4, n * TOPK * 4);
            let mut ov = dst.subview(r0 * HIDDEN * 2, n * HIDDEN * 2);
            inkling2_moe::decode(&xv, &sv, &rv, &l.tables, &mut act, &mut down, &mut ov, n, st).expect("inkling2_moe::decode");
            r0 += n;
        }
    }
    st.sync().unwrap();
    let alone = download_u16(&d_alone, rows * HIDDEN);
    let win = download_u16(&d_win, rows * HIDDEN);
    assert_eq!(alone, win, "{name} rows={rows}: decode alone != decode in windows of 8 (oracle broken)");
    let nz = alone.iter().filter(|&&v| v & 0x7fff != 0).count();
    assert!(nz > rows * HIDDEN / 2, "{name} rows={rows}: the oracle output is mostly zero ({nz} nonzero)");
    let bad: Vec<(usize, usize, u16, u16)> = got
        .iter()
        .zip(alone.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, (&a, &b))| (i / HIDDEN, i % HIDDEN, a, b))
        .take(8)
        .collect();
    let nbad = got.iter().zip(alone.iter()).filter(|(a, b)| a != b).count();
    assert!(bad.is_empty(), "{name} rows={rows}: grouped != decode alone on {nbad} values; first (row, col, got, want): {bad:?}");
    eprintln!("{name} rows={rows}: {} values bit-equal (grouped = decode alone = decode windows of 8)", rows * HIDDEN);
}

const ROWS: [usize; 6] = [9, 16, 37, 128, 512, 2048];
const MIX_K2: [usize; 8] = [4, 5, 6, 7, 8, 10, 12, 16]; // 2, 2.5, 3, 3.5, 4, 5, 6, 8 bits

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn device() -> Stream {
    Stream::new().expect("these tests need a CUDA device; none is available (a skip is not a pass)")
}

fn run_mix(name: &str, experts: usize, gu: impl Fn(usize) -> usize, d: impl Fn(usize) -> usize) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let st = device();
    let l = layer(name, experts, gu, d);
    for rows in ROWS {
        check(&l, name, rows, &st);
    }
}

#[test]
#[ignore]
fn grouped_equals_decode_pack_4bit() {
    run_mix("pack4 (4,4) E128", 128, |_| 8, |_| 8);
}

#[test]
#[ignore]
fn grouped_equals_decode_pack_5bit() {
    run_mix("pack5 (5,5) E128", 128, |_| 10, |_| 10);
}

#[test]
#[ignore]
fn grouped_equals_decode_every_shipped_width_mixed() {
    run_mix("mixed {2..8} E128", 128, |e| MIX_K2[e % 8], |e| MIX_K2[(3 * e + 1) % 8]);
}

#[test]
#[ignore]
fn grouped_equals_decode_half_widths() {
    run_mix("half {1.5,2.5,3.5} E32", 32, |e| [5, 7, 3][e % 3], |e| [3, 5, 7][(e + 1) % 3]);
}

#[test]
#[ignore]
fn grouped_equals_decode_8bit_super_writer() {
    run_mix("w8 (8,8) E16", 16, |_| 16, |_| 16);
}

#[test]
#[ignore]
fn grouped_equals_decode_low_and_7bit() {
    run_mix("low {1,2 | 1,3,7} E16", 16, |e| [2, 4][e % 2], |e| [2, 6, 14][e % 3]);
}

/// Tables with gate != up on an expert are refused by the grouped path (the model falls back to the per-expert path).
#[test]
#[ignore]
fn untied_gate_up_is_refused() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let st = device();
    let ptrs = vec![0u64; 9 * 2];
    let t = Tables::from_host(&ptrs, &[8, 8, 8, 8, 10, 8], 2).unwrap();
    assert!(!t.grouped());
    let x = DevBuf::zeroed(16 * HIDDEN * 2).unwrap();
    let sel = DevBuf::zeroed(16 * TOPK * 4).unwrap();
    let rw = DevBuf::zeroed(16 * TOPK * 4).unwrap();
    let mut ws = DevBuf::zeroed(inkling2_moe::prefill_ws_bytes(16, 2)).unwrap();
    let mut out = DevBuf::zeroed(16 * HIDDEN * 2).unwrap();
    assert!(inkling2_moe::prefill(&x, &sel, &rw, &t, &mut ws, &mut out, 16, &st).is_err());
}

fn time_ms(st: &Stream, reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    st.sync().unwrap();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t0 = std::time::Instant::now();
        f();
        st.sync().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    best
}

/// Speed: grouped vs the decode kernels (in windows of 8, as a > 8-row decode call would be) at the comparison pack's widths, and
/// the grouped path at the other whole and half widths at 16, 512 and 2,048 rows. Uniform picks over 128 experts. `--ignored`.
#[test]
#[ignore]
fn bench_grouped_vs_decode() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let st = device();
    let uniform = |rows: usize, e: usize| {
        let mut s = 0x77u64 ^ rows as u64;
        let mut sel = Vec::new();
        for _ in 0..rows {
            let mut row: Vec<i32> = Vec::new();
            while row.len() < TOPK {
                let v = ((next_u64(&mut s) >> 33) as usize % e) as i32;
                if !row.contains(&v) {
                    row.push(v);
                }
            }
            sel.extend(row);
        }
        (sel, vec![0.125f32; rows * TOPK])
    };
    let mut widths: Vec<(usize, usize)> = vec![(8, 8), (10, 10)];
    for k in [4, 5, 6, 7, 12, 16] {
        widths.push((k, k));
    }
    for (kg, kd) in widths {
        let l = layer("bench", 128, |_| kg, |_| kd);
        let rows_list: &[usize] = if kg == 8 || kg == 10 { &[9, 16, 32, 64, 128, 512, 2048] } else { &[16, 512, 2048] };
        for &rows in rows_list {
            let x = rand_bf16(rows * HIDDEN, 3, 0.05);
            let (sel, rw) = uniform(rows, 128);
            let d_x = DevBuf::from_slice(&x).unwrap();
            let d_sel = DevBuf::from_slice(&sel).unwrap();
            let d_rw = DevBuf::from_slice(&rw).unwrap();
            let mut ws = DevBuf::zeroed_view(inkling2_moe::prefill_ws_bytes(rows, 128)).unwrap();
            let mut out = DevBuf::zeroed_view(rows * HIDDEN * 2).unwrap();
            let g =
                time_ms(&st, 10, || inkling2_moe::prefill(&d_x, &d_sel, &d_rw, &l.tables, &mut ws, &mut out, rows, &st).unwrap());
            let (ab, db) = inkling2_moe::scratch_bytes(8);
            let mut act = DevBuf::zeroed(ab).unwrap();
            let mut down = DevBuf::zeroed(db).unwrap();
            let dec = time_ms(&st, 5, || {
                let mut r0 = 0;
                while r0 < rows {
                    let n = 8.min(rows - r0);
                    let mut ov = out.subview(r0 * HIDDEN * 2, n * HIDDEN * 2);
                    inkling2_moe::decode(
                        &d_x.subview(r0 * HIDDEN * 2, n * HIDDEN * 2),
                        &d_sel.subview(r0 * TOPK * 4, n * TOPK * 4),
                        &d_rw.subview(r0 * TOPK * 4, n * TOPK * 4),
                        &l.tables,
                        &mut act,
                        &mut down,
                        &mut ov,
                        n,
                        &st,
                    )
                    .unwrap();
                    r0 += n;
                }
            });
            println!(
                "bench k2=({kg},{kd}) bits=({},{}) rows={rows}: grouped {g:.3} ms ({:.1} us/row), decode-8 windows {dec:.3} ms",
                kg as f64 / 2.0,
                kd as f64 / 2.0,
                g * 1e3 / rows as f64
            );
        }
    }
}

/// Speed of what a decode round runs: one MoE layer at 1, 2, 4 and 8 rows on the decode path (`inkling2_moe::decode`: a serial step,
/// then a verify window) and, from 2 rows, on the grouped path, beside the expert trellis bytes the call reads and the rate that
/// implies. Uniform picks over 128 experts at the 4- and 5-bit widths; both paths get the same picks. The rate is arithmetic over
/// the trellis bytes (the signs, the activations and the outputs are not counted). With `REXL3_MOE_BENCH_READ_GBS` set to a card's
/// measured read bandwidth, each line also says what share of it the call reads at. Host-timed with a sync, so a call's launch
/// overhead is in its time. `--ignored`.
#[test]
#[ignore]
fn bench_decode_and_grouped_round_windows() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let st = device();
    let read_gbs: f64 = std::env::var("REXL3_MOE_BENCH_READ_GBS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.0);
    for k2 in [8usize, 10] {
        let l = layer("round", 128, |_| k2, |_| k2);
        for rows in [1usize, 2, 4, 8] {
            let mut s = 0x51u64 ^ (rows as u64 * 131 + k2 as u64);
            let mut sel: Vec<i32> = Vec::new();
            for _ in 0..rows {
                let mut row: Vec<i32> = Vec::new();
                while row.len() < TOPK {
                    let v = ((next_u64(&mut s) >> 33) as usize % 128) as i32;
                    if !row.contains(&v) {
                        row.push(v);
                    }
                }
                sel.extend(row);
            }
            let mut distinct_ids = sel.clone();
            distinct_ids.sort_unstable();
            distinct_ids.dedup();
            let distinct = distinct_ids.len();
            let bytes = distinct as f64 * (HIDDEN * INTER) as f64 * (3 * k2) as f64 / 16.0; // gate, up and down trellises: k x n x k2 / 16 bytes a matrix (k2 = 2 x bits), as the fixture sizes them and the pack stores them
            let d_x = DevBuf::from_slice(&rand_bf16(rows * HIDDEN, 7 + rows as u64, 0.05)).unwrap();
            let d_sel = DevBuf::from_slice(&sel).unwrap();
            let d_rw = DevBuf::from_slice(&vec![0.125f32; rows * TOPK]).unwrap();
            let mut out = DevBuf::zeroed(rows * HIDDEN * 2).unwrap();
            let (act_bytes, down_bytes) = inkling2_moe::scratch_bytes(8);
            let mut act = DevBuf::zeroed(act_bytes).unwrap();
            let mut down = DevBuf::zeroed(down_bytes).unwrap();
            let dec = time_ms(&st, 20, || {
                inkling2_moe::decode(&d_x, &d_sel, &d_rw, &l.tables, &mut act, &mut down, &mut out, rows, &st).unwrap()
            });
            let rate = |ms: f64| bytes / 1e9 / (ms / 1e3);
            let mut line = format!(
                "round k2={k2} bits={} rows={rows} distinct_experts={distinct} expert_bytes={:.1} MB: decode {dec:.3} ms ({:.0} GB/s)",
                k2 / 2,
                bytes / 1e6,
                rate(dec)
            );
            if rows > 1 && l.tables.grouped() {
                let mut ws = DevBuf::zeroed(inkling2_moe::prefill_ws_bytes(rows, 128)).unwrap();
                let g = time_ms(&st, 20, || {
                    inkling2_moe::prefill(&d_x, &d_sel, &d_rw, &l.tables, &mut ws, &mut out, rows, &st).unwrap()
                });
                line.push_str(&format!("; grouped {g:.3} ms ({:.0} GB/s)", rate(g)));
            }
            if read_gbs > 0.0 {
                line.push_str(&format!(
                    "; the decode call reads at {:.0} % of a {read_gbs} GB/s read",
                    100.0 * rate(dec) / read_gbs
                ));
            }
            println!("{line}");
        }
    }
}
