//! NemoChonk DSA sparse attention (crates/cuda/csrc/nck_attn.cu): the FP8 KV row write and the 16/1/256 attention against the host
//! reference bit for bit, an f64 softmax numerically, row invariance, a verify window against serial decode, chunked against whole
//! prefill, and a golden. Index lists are synthetic (dense 0..pos, or ascending subsets), so these tests do not need the indexer.
#![cfg(not(gb_no_cuda))]

mod common;

use common::Rng;
use gb_cuda::nck_dsa::reference as host;
use gb_cuda::nck_dsa::*;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};
use std::time::Instant;

const QKV: usize = NQ * HD + 2 * HD; // the fused [q 4096 | k 256 | v 256] projection row

macro_rules! need_gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
    };
}

fn dev<T: Copy>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}
fn bf(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}
fn f(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| bf16_to_f32(b)).collect()
}

/// A slot's paged KV cache (scrambled physical pages).
struct Kv {
    pages: DevBuf,
    table: BlockTable,
    table_host: Vec<i32>,
    max_blocks: usize,
}

impl Kv {
    fn new(rng: &mut Rng, slots: usize, max_context: usize) -> Self {
        let max_blocks = max_context.div_ceil(PAGE);
        let n = slots * max_blocks;
        let mut ids: Vec<i32> = (0..n as i32).collect();
        for i in (1..n).rev() {
            ids.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        Self {
            pages: DevBuf::zeroed(n * KV_PAGE_BYTES).unwrap(),
            table: BlockTable::from_host(&ids, max_blocks).unwrap(),
            table_host: ids,
            max_blocks,
        }
    }
    fn row<'a>(&self, host: &'a [u8], slot: usize, pos: usize) -> &'a [u8] {
        let blk = self.table_host[slot * self.max_blocks + pos / PAGE] as usize;
        let o = blk * KV_PAGE_BYTES + (pos % PAGE) * KV_ROW;
        &host[o..o + KV_ROW]
    }
}

/// Fused projection rows `[rows][QKV]`, magnitudes varied by row.
fn random_qkv(rng: &mut Rng, rows: usize) -> Vec<u16> {
    let mut v = Vec::with_capacity(rows * QKV);
    for r in 0..rows {
        let amp = [0.3f32, 2.0, 9.0, 0.02][r % 4];
        v.extend(bf(&rng.vec(QKV, -amp, amp)));
    }
    v
}

fn write_kv(st: &Stream, kv: &mut Kv, qkv: &[u16], slot: i32, pos0: usize) {
    let rows = qkv.len() / QKV;
    for s in (0..rows).step_by(MAX_ROWS) {
        let n = (rows - s).min(MAX_ROWS);
        let r = Rows::from_host(&vec![slot; n], &(0..n).map(|i| (pos0 + s + i) as i32).collect::<Vec<_>>()).unwrap();
        // k at value 4096 of each row, v at 4352 (copied out: the launcher takes a base pointer and a stride)
        let k: Vec<u16> = (0..n).flat_map(|i| qkv[(s + i) * QKV + NQ * HD..(s + i) * QKV + NQ * HD + HD].to_vec()).collect();
        let v: Vec<u16> = (0..n).flat_map(|i| qkv[(s + i) * QKV + NQ * HD + HD..(s + i + 1) * QKV].to_vec()).collect();
        kv_write(st, &dev(&k), HD, &dev(&v), HD, &mut kv.pages, &kv.table, &r).unwrap();
    }
    st.sync().unwrap();
}

/// A row's list: dense 0..=pos when pos + 1 <= 2048, else 2048 ascending positions of 0..=pos chosen by `seed`.
fn list_for(pos: usize, seed: u64) -> Vec<i32> {
    if !row_sparse(pos) {
        return (0..=pos as i32).collect();
    }
    let mut rng = Rng(seed ^ (pos as u64).wrapping_mul(0x9E37));
    let mut chosen = vec![false; pos + 1];
    let mut n = 0;
    chosen[pos] = true; // often selected in practice; not required
    n += 1;
    while n < TOPK {
        let j = (rng.next_u64() % (pos as u64 + 1)) as usize;
        if !chosen[j] {
            chosen[j] = true;
            n += 1;
        }
    }
    (0..=pos as i32).filter(|&j| chosen[j as usize]).collect()
}

/// Runs the attention for rows (`q` bf16 `[rows][QKV]`, q first) with explicit lists; returns bf16 outputs `[rows][4096]`.
fn run_attn(st: &Stream, kv: &Kv, qkv: &[u16], slots: &[i32], pos: &[i32], lists: &[Vec<i32>]) -> Vec<u16> {
    run_attn_parts(st, kv, qkv, slots, pos, lists).0
}

/// A row's chunk partials as the partial kernel wrote them: (acc `[chunk][head][256]`, m `[chunk][head]`, l `[chunk][head]`), only
/// the chunks the row's count reaches (the rest of the workspace is never written).
type Parts = (Vec<f32>, Vec<f32>, Vec<f32>);

fn run_attn_parts(st: &Stream, kv: &Kv, qkv: &[u16], slots: &[i32], pos: &[i32], lists: &[Vec<i32>]) -> (Vec<u16>, Vec<Parts>) {
    let rows = slots.len();
    let r = Rows::from_host(slots, pos).unwrap();
    let mut idx = vec![-1i32; rows * TOPK];
    let mut cnt = vec![0i32; rows];
    for (i, l) in lists.iter().enumerate() {
        idx[i * TOPK..i * TOPK + l.len()].copy_from_slice(l);
        cnt[i] = l.len() as i32;
    }
    let mut ws = AttnWorkspace::new(rows).unwrap();
    let mut out = DevBuf::zeroed(rows * NQ * HD * 2).unwrap();
    attn(st, &dev(qkv), QKV, &kv.pages, &kv.table, &r, &dev(&idx), &dev(&cnt), &mut ws, &mut out, NQ * HD).unwrap();
    st.sync().unwrap();
    const NCH: usize = TOPK / ATTN_CHUNK;
    let row_floats = NCH * NQ * (HD + 2);
    let parts = cnt
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let used = (c as usize).div_ceil(ATTN_CHUNK);
            let base = i * row_floats * 4;
            let acc = ws.buf.slice(base, used * NQ * HD * 4).to_vec::<f32>().unwrap();
            let m = ws.buf.slice(base + NCH * NQ * HD * 4, used * NQ * 4).to_vec::<f32>().unwrap();
            let l = ws.buf.slice(base + (NCH * NQ * HD + NCH * NQ) * 4, used * NQ * 4).to_vec::<f32>().unwrap();
            (acc, m, l)
        })
        .collect();
    (out.to_vec().unwrap(), parts)
}

#[test]
fn kv_write_matches_host_bit_for_bit() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(31);
    let mut kv = Kv::new(&mut rng, 2, 1024);
    let mut qkv = random_qkv(&mut rng, 200);
    for v in qkv[7 * QKV + NQ * HD..7 * QKV + NQ * HD + 128].iter_mut() {
        *v = 0; // a zero group: scale 0, codes 0
    }
    write_kv(&st, &mut kv, &qkv, 1, 300);
    let hp = kv.pages.to_vec::<u8>().unwrap();
    for r in 0..200 {
        let row = &qkv[r * QKV..(r + 1) * QKV];
        let want = host::kv_row(&f(&row[NQ * HD..NQ * HD + HD]), &f(&row[NQ * HD + HD..]));
        assert_eq!(kv.row(&hp, 1, 300 + r), &want[..], "row {r}");
    }
}

#[test]
fn attention_matches_host_bit_for_bit() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(32);
    let n = 6000;
    let mut kv = Kv::new(&mut rng, 1, n);
    let qkv = random_qkv(&mut rng, n);
    write_kv(&st, &mut kv, &qkv, 0, 0);
    // counts 1, 77, 128, 129, 2047, 2048 (dense) and sparse rows
    let pos = [0usize, 76, 127, 128, 2046, 2047, 2048, 4000, 5999];
    let qs: Vec<u16> = pos.iter().flat_map(|&p| qkv[p * QKV..(p + 1) * QKV].to_vec()).collect();
    let lists: Vec<Vec<i32>> = pos.iter().map(|&p| list_for(p, 7)).collect();
    let (got, parts) = run_attn_parts(&st, &kv, &qs, &vec![0; pos.len()], &pos.map(|p| p as i32), &lists);
    let hp = kv.pages.to_vec::<u8>().unwrap();
    for (r, &p) in pos.iter().enumerate() {
        let rows: Vec<&[u8]> = lists[r].iter().map(|&j| kv.row(&hp, 0, j as usize)).collect();
        // the fp32 partials first: a one-ulp change in a logit or a chunk sum shows here even where the bf16 output hides it
        let (acc, m, l) = &parts[r];
        for (h, hp_parts) in host::attention_parts(&f(&qs[r * QKV..r * QKV + NQ * HD]), &rows).iter().enumerate() {
            for (c, (hm, hl, hacc)) in hp_parts.iter().enumerate() {
                assert_eq!(m[c * NQ + h].to_bits(), hm.to_bits(), "row {r} head {h} chunk {c}: max");
                assert_eq!(l[c * NQ + h].to_bits(), hl.to_bits(), "row {r} head {h} chunk {c}: sum");
                let a = &acc[(c * NQ + h) * HD..(c * NQ + h + 1) * HD];
                if let Some(i) = (0..HD).find(|&i| a[i].to_bits() != hacc[i].to_bits()) {
                    panic!("row {r} head {h} chunk {c} acc {i}: device {} host {}", a[i], hacc[i]);
                }
            }
        }
        let want = host::attention(&f(&qs[r * QKV..r * QKV + NQ * HD]), &rows);
        let g = f(&got[r * NQ * HD..(r + 1) * NQ * HD]);
        if let Some(i) = (0..NQ * HD).find(|&i| g[i].to_bits() != want[i].to_bits()) {
            panic!("row {r} (pos {p}) value {i}: device {} host {}", g[i], want[i]);
        }
    }
}

/// The shipping window: rows at and past 262,144 attend over FP8 rows spread across the whole slot, against the host bit for bit.
/// Only the listed rows are written (a full slot of projections would be 2.4 GB on the host).
#[test]
fn attention_matches_host_at_the_shipping_window() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(36);
    let max_ctx = 262_144 + 512;
    let mut kv = Kv::new(&mut rng, 2, max_ctx);
    let pos = [262_143usize, 262_400, 200_000];
    let slots = [1i32, 1, 0];
    let lists: Vec<Vec<i32>> = pos.iter().map(|&p| list_for(p, 9)).collect();
    let mut qs = Vec::new();
    for (r, &p) in pos.iter().enumerate() {
        let mut need: Vec<usize> = lists[r].iter().map(|&j| j as usize).collect();
        need.push(p);
        need.sort_unstable();
        need.dedup();
        let rows = random_qkv(&mut rng, need.len());
        for (s, chunk) in need.chunks(MAX_ROWS).enumerate() {
            let rr = Rows::from_host(&vec![slots[r]; chunk.len()], &chunk.iter().map(|&j| j as i32).collect::<Vec<_>>()).unwrap();
            let k: Vec<u16> = (0..chunk.len()).flat_map(|i| rows[(s * MAX_ROWS + i) * QKV + NQ * HD..][..HD].to_vec()).collect();
            let v: Vec<u16> =
                (0..chunk.len()).flat_map(|i| rows[(s * MAX_ROWS + i) * QKV + NQ * HD + HD..][..HD].to_vec()).collect();
            kv_write(&st, &dev(&k), HD, &dev(&v), HD, &mut kv.pages, &kv.table, &rr).unwrap();
        }
        let me = need.binary_search(&p).unwrap();
        qs.extend_from_slice(&rows[me * QKV..(me + 1) * QKV]);
    }
    st.sync().unwrap();
    let pi: Vec<i32> = pos.iter().map(|&p| p as i32).collect();
    let got = run_attn(&st, &kv, &qs, &slots, &pi, &lists);
    let hp = kv.pages.to_vec::<u8>().unwrap();
    for (r, &p) in pos.iter().enumerate() {
        let rows: Vec<&[u8]> = lists[r].iter().map(|&j| kv.row(&hp, slots[r] as usize, j as usize)).collect();
        let want = host::attention(&f(&qs[r * QKV..r * QKV + NQ * HD]), &rows);
        let g = f(&got[r * NQ * HD..(r + 1) * NQ * HD]);
        if let Some(i) = (0..NQ * HD).find(|&i| g[i].to_bits() != want[i].to_bits()) {
            panic!("row {r} (pos {p}) value {i}: device {} host {}", g[i], want[i]);
        }
    }
}

mod raw {
    use core::ffi::c_void;
    extern "C" {
        pub fn gb_nck_kv_write(
            k: *const c_void,
            k_stride: i32,
            v: *const c_void,
            v_stride: i32,
            pages: *mut c_void,
            block_table: *const i32,
            max_blocks: i32,
            row_slot: *const i32,
            row_pos: *const i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// The K/V write and the attention refuse a slot outside the table, a position past its blocks, a page buffer smaller than its
/// pages and K/V strides under 256 values; the launcher refuses the short strides itself (no Rust check in front of it).
#[test]
fn kv_write_and_attn_refuse_out_of_range() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(37);
    let kv = Kv::new(&mut rng, 2, 1024); // 2 slots x 4 blocks
    let mut pages = DevBuf::zeroed(kv.pages.bytes()).unwrap();
    let mut small = DevBuf::zeroed(kv.pages.bytes() - KV_PAGE_BYTES).unwrap();
    let qkv = random_qkv(&mut rng, 1);
    let (k, v) = (dev(&qkv[NQ * HD..NQ * HD + HD]), dev(&qkv[NQ * HD + HD..]));
    let ok = Rows::from_host(&[1], &[1023]).unwrap();
    let slot_out = Rows::from_host(&[2], &[0]).unwrap();
    let pos_out = Rows::from_host(&[0], &[1024]).unwrap();
    assert!(kv_write(&st, &k, HD, &v, HD, &mut pages, &kv.table, &ok).is_ok());
    assert!(kv_write(&st, &k, HD, &v, HD, &mut pages, &kv.table, &slot_out).is_err(), "slot outside the table");
    assert!(kv_write(&st, &k, HD, &v, HD, &mut pages, &kv.table, &pos_out).is_err(), "position past the blocks");
    assert!(kv_write(&st, &k, HD, &v, HD, &mut small, &kv.table, &ok).is_err(), "page buffer too small");
    let k2 = dev(&vec![0u16; 2 * HD]);
    let two = Rows::from_host(&[0, 0], &[0, 1]).unwrap();
    assert!(kv_write(&st, &k2, HD - 8, &k2, HD, &mut pages, &kv.table, &two).is_err(), "k stride");
    assert!(kv_write(&st, &k2, HD, &k2, HD - 8, &mut pages, &kv.table, &two).is_err(), "v stride");
    let rc = |ks: i32, vs: i32| unsafe {
        raw::gb_nck_kv_write(
            k2.ptr(),
            ks,
            k2.ptr(),
            vs,
            pages.ptr(),
            kv.table.ids.ptr() as *const i32,
            kv.table.max_blocks as i32,
            two.slot.ptr() as *const i32,
            two.pos.ptr() as *const i32,
            2,
            st.raw(),
        )
    };
    assert_ne!(rc(HD as i32 - 8, HD as i32), 0, "launcher: k stride");
    assert_ne!(rc(HD as i32, HD as i32 - 8), 0, "launcher: v stride");
    assert_eq!(rc(HD as i32, HD as i32), 0, "launcher: full strides");
    let mut ws = AttnWorkspace::new(1).unwrap();
    let mut out = DevBuf::zeroed(NQ * HD * 2).unwrap();
    let (idx, cnt) = (dev(&vec![0i32; TOPK]), dev(&[1i32]));
    let q = dev(&qkv[..NQ * HD]);
    assert!(attn(&st, &q, NQ * HD, &pages, &kv.table, &ok, &idx, &cnt, &mut ws, &mut out, NQ * HD).is_ok());
    assert!(attn(&st, &q, NQ * HD, &pages, &kv.table, &slot_out, &idx, &cnt, &mut ws, &mut out, NQ * HD).is_err(), "attn slot");
    assert!(
        attn(&st, &q, NQ * HD, &pages, &kv.table, &pos_out, &idx, &cnt, &mut ws, &mut out, NQ * HD).is_err(),
        "attn position"
    );
    assert!(attn(&st, &q, NQ * HD, &small, &kv.table, &ok, &idx, &cnt, &mut ws, &mut out, NQ * HD).is_err(), "attn pages");
    st.sync().unwrap();
}

/// The attention of the FP8 rows in f64 (exp, one softmax over the whole list): the device is within bf16 rounding of it.
#[test]
fn attention_matches_f64_softmax() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(33);
    let n = 3000;
    let mut kv = Kv::new(&mut rng, 1, n);
    let qkv = random_qkv(&mut rng, n);
    write_kv(&st, &mut kv, &qkv, 0, 0);
    let pos = [500usize, 2999];
    let qs: Vec<u16> = pos.iter().flat_map(|&p| qkv[p * QKV..(p + 1) * QKV].to_vec()).collect();
    let lists: Vec<Vec<i32>> = pos.iter().map(|&p| list_for(p, 3)).collect();
    let got = run_attn(&st, &kv, &qs, &[0, 0], &pos.map(|p| p as i32), &lists);
    let hp = kv.pages.to_vec::<u8>().unwrap();
    let sc = |row: &[u8], k: usize| f32::from_le_bytes(row[512 + 4 * k..516 + 4 * k].try_into().unwrap()) as f64;
    let mut worst = 0f64;
    for r in 0..2 {
        let q = f(&qs[r * QKV..r * QKV + NQ * HD]);
        for h in 0..NQ {
            let rows: Vec<&[u8]> = lists[r].iter().map(|&j| kv.row(&hp, 0, j as usize)).collect();
            let s: Vec<f64> = rows
                .iter()
                .map(|row| {
                    (0..HD).map(|i| q[h * HD + i] as f64 * host::e4m3_decode(row[i]) as f64 * sc(row, i / 128)).sum::<f64>()
                        / 16.0
                })
                .collect();
            let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let l: f64 = p.iter().sum();
            let mut num = 0f64;
            let mut den = 0f64;
            for i in 0..HD {
                let want: f64 = rows
                    .iter()
                    .zip(&p)
                    .map(|(row, pj)| pj * host::e4m3_decode(row[256 + i]) as f64 * sc(row, 2 + i / 128))
                    .sum::<f64>()
                    / l;
                let g = bf16_to_f32(got[r * NQ * HD + h * HD + i]) as f64;
                num += (g - want) * (g - want);
                den += want * want;
            }
            worst = worst.max((num / den).sqrt());
        }
    }
    assert!(worst < 4e-3, "relative RMS against f64 {worst}");
    eprintln!("relative RMS against the f64 softmax: {worst:.2e}");
}

#[test]
fn rows_do_not_change_bits() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(34);
    let n = 5000;
    let mut kv = Kv::new(&mut rng, 2, n);
    let qkv = random_qkv(&mut rng, n);
    write_kv(&st, &mut kv, &qkv, 0, 0);
    write_kv(&st, &mut kv, &qkv[..3000 * QKV], 1, 0);
    let pos = [10usize, 4999, 2999, 2047, 300, 4100, 2500];
    let slots = [0i32, 0, 1, 1, 0, 0, 1];
    let qs: Vec<u16> = pos.iter().flat_map(|&p| qkv[p * QKV..(p + 1) * QKV].to_vec()).collect();
    let lists: Vec<Vec<i32>> = pos.iter().map(|&p| list_for(p, 9)).collect();
    let pi = pos.map(|p| p as i32);
    let all = run_attn(&st, &kv, &qs, &slots, &pi, &lists);
    for r in 0..pos.len() {
        let one = run_attn(&st, &kv, &qs[r * QKV..(r + 1) * QKV], &slots[r..=r], &pi[r..=r], &lists[r..=r]);
        assert_eq!(&one[..], &all[r * NQ * HD..(r + 1) * NQ * HD], "row {r} alone");
    }
    let rev: Vec<usize> = (0..pos.len()).rev().collect();
    let rq: Vec<u16> = rev.iter().flat_map(|&r| qs[r * QKV..(r + 1) * QKV].to_vec()).collect();
    let back = run_attn(
        &st,
        &kv,
        &rq,
        &rev.iter().map(|&r| slots[r]).collect::<Vec<_>>(),
        &rev.iter().map(|&r| pi[r]).collect::<Vec<_>>(),
        &rev.iter().map(|&r| lists[r].clone()).collect::<Vec<_>>(),
    );
    for (k, &r) in rev.iter().enumerate() {
        assert_eq!(&back[k * NQ * HD..(k + 1) * NQ * HD], &all[r * NQ * HD..(r + 1) * NQ * HD], "row {r} reversed");
    }
}

/// A verify window of 4 rows (KV written for all 4, then one attention call) against serial decode.
#[test]
fn window_equals_serial_decode() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(35);
    for base in [2044usize, 3000] {
        let qkv = random_qkv(&mut rng, base + 4);
        let mut a = Kv::new(&mut Rng(1), 1, 4096);
        let mut b = Kv::new(&mut Rng(1), 1, 4096);
        write_kv(&st, &mut a, &qkv[..base * QKV], 0, 0);
        write_kv(&st, &mut b, &qkv[..base * QKV], 0, 0);
        let pos: Vec<i32> = (0..4).map(|i| (base + i) as i32).collect();
        let lists: Vec<Vec<i32>> = pos.iter().map(|&p| list_for(p as usize, 11)).collect();
        let qs = &qkv[base * QKV..(base + 4) * QKV];
        write_kv(&st, &mut a, qs, 0, base);
        let win = run_attn(&st, &a, qs, &[0; 4], &pos, &lists);
        for i in 0..4 {
            write_kv(&st, &mut b, &qs[i * QKV..(i + 1) * QKV], 0, base + i);
            let one = run_attn(&st, &b, &qs[i * QKV..(i + 1) * QKV], &[0], &pos[i..=i], &lists[i..=i]);
            assert_eq!(&one[..], &win[i * NQ * HD..(i + 1) * NQ * HD], "base {base} window row {i} vs serial");
        }
        assert_eq!(a.pages.to_vec::<u8>().unwrap(), b.pages.to_vec::<u8>().unwrap(), "cache bytes");
    }
}

#[test]
fn chunked_prefill_equals_whole() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(36);
    let n = 2600;
    let qkv = random_qkv(&mut rng, n);
    let mut a = Kv::new(&mut Rng(2), 1, 4096);
    let mut b = Kv::new(&mut Rng(2), 1, 4096);
    write_kv(&st, &mut a, &qkv, 0, 0);
    let (mut whole, mut chunked) = (Vec::new(), Vec::new());
    for s in (0..n).step_by(MAX_ROWS) {
        let m = (n - s).min(MAX_ROWS);
        let pos: Vec<i32> = (s..s + m).map(|p| p as i32).collect();
        let lists: Vec<Vec<i32>> = pos.iter().map(|&p| list_for(p as usize, 13)).collect();
        whole.extend(run_attn(&st, &a, &qkv[s * QKV..(s + m) * QKV], &vec![0; m], &pos, &lists));
        write_kv(&st, &mut b, &qkv[s * QKV..(s + m) * QKV], 0, s);
        for c0 in (0..m).step_by(45) {
            let k = (m - c0).min(45);
            chunked.extend(run_attn(
                &st,
                &b,
                &qkv[(s + c0) * QKV..(s + c0 + k) * QKV],
                &vec![0; k],
                &pos[c0..c0 + k],
                &lists[c0..c0 + k],
            ));
        }
    }
    assert_eq!(a.pages.to_vec::<u8>().unwrap(), b.pages.to_vec::<u8>().unwrap(), "cache bytes");
    assert!(whole == chunked, "outputs differ");
}

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}
fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Regenerate: REXL3_GOLDEN_WRITE=1 cargo test --release -p gb-cuda --test nck_attn golden_nck_attn_hashes -- --ignored
/// The gate: REXL3_GOLDEN_OUT=<file> with the same command writes the hashes to <file> instead of comparing them.
#[test]
#[ignore]
fn golden_nck_attn_hashes() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut text = String::new();
    for (case, (n, rows)) in [(200usize, 1usize), (2100, 4), (9000, 3)].into_iter().enumerate() {
        let mut rng = Rng(2000 + case as u64);
        let mut kv = Kv::new(&mut rng, 1, n);
        let qkv = random_qkv(&mut rng, n);
        write_kv(&st, &mut kv, &qkv, 0, 0);
        let pos: Vec<i32> = (0..rows).map(|i| (n - 1 - 5 * i) as i32).collect();
        let lists: Vec<Vec<i32>> = pos.iter().map(|&p| list_for(p as usize, 17)).collect();
        let qs: Vec<u16> = pos.iter().flat_map(|&p| qkv[p as usize * QKV..(p as usize + 1) * QKV].to_vec()).collect();
        let out = run_attn(&st, &kv, &qs, &vec![0; rows], &pos, &lists);
        text += &format!(
            "case {case} n {n} rows {rows} cache {:016x} out {:016x}\n",
            fnv64(&kv.pages.to_vec::<u8>().unwrap()),
            fnv64(bytes_of(&out))
        );
    }
    // the GPU gate (`scripts/gpu_gate.sh`) runs this with REXL3_GOLDEN_OUT and diffs the file it names against the committed one;
    // run by hand, the test compares itself
    if let Ok(out) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&out, &text).unwrap_or_else(|e| panic!("{out}: {e}"));
        return;
    }
    let (path, want) = common::golden::check_file("golden_nck_attn.txt", &text);
    assert_eq!(text, want, "golden {}", path.display());
}

/// Decode-shaped timing (2,048 selected rows a query) for 1, 4 and 16 rows against the byte roof (528 bytes a selected row, the
/// rows of a window counted once when they overlap). Each step runs 8 layers back to back over 8 separate caches, so the rows
/// are not served from L2 between layers; the figure is a layer's share. Run with --ignored --nocapture.
#[test]
#[ignore]
fn bench_attn() {
    need_gpu!();
    const LAYERS: usize = 8;
    let st = Stream::new().unwrap();
    let mut rng = Rng(37);
    let n = 131_072;
    let kv = Kv::new(&mut rng, 1, n);
    // cache bytes filled directly: random codes (no NaN) with unit-ish scales
    let mut hp = vec![0u8; kv.pages.bytes()];
    for (i, b) in hp.iter_mut().enumerate() {
        *b = if i % KV_ROW >= 512 { 0 } else { (rng.next_u64() & 0x77) as u8 };
    }
    for row in hp.chunks_mut(KV_ROW) {
        for k in 0..4 {
            row[512 + 4 * k..516 + 4 * k].copy_from_slice(&0.0625f32.to_le_bytes());
        }
    }
    let layers: Vec<DevBuf> = (0..LAYERS).map(|_| dev(&hp)).collect();
    let bw = std::env::var("NCK_BW_GBS").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(235.0);
    println!("rows  us_a_layer  us_a_row  roof_us  frac   (8 layers a step, median of 17 steps; roof: unique selected rows x 528 B at {bw} GB/s)");
    for rows in [1usize, 4, 16, 128] {
        let pos: Vec<i32> = (0..rows).map(|i| (n - rows + i) as i32).collect();
        let lists: Vec<Vec<i32>> = pos.iter().map(|&p| list_for(p as usize, 19)).collect();
        let mut uniq: Vec<i32> = lists.concat();
        uniq.sort_unstable();
        uniq.dedup();
        let qkv = random_qkv(&mut rng, rows);
        let r = Rows::from_host(&vec![0; rows], &pos).unwrap();
        let mut idx = vec![-1i32; rows * TOPK];
        for (i, l) in lists.iter().enumerate() {
            idx[i * TOPK..(i + 1) * TOPK].copy_from_slice(l);
        }
        let (idx_d, cnt_d, q_d) = (dev(&idx), dev(&vec![TOPK as i32; rows]), dev(&qkv));
        let mut ws = AttnWorkspace::new(rows).unwrap();
        let mut out = DevBuf::zeroed(rows * NQ * HD * 2).unwrap();
        let mut ts = Vec::new();
        for it in 0..20 {
            st.sync().unwrap();
            let t0 = Instant::now();
            for pages in &layers {
                attn(&st, &q_d, QKV, pages, &kv.table, &r, &idx_d, &cnt_d, &mut ws, &mut out, NQ * HD).unwrap();
            }
            st.sync().unwrap();
            if it >= 3 {
                ts.push(t0.elapsed().as_secs_f64() * 1e6 / LAYERS as f64);
            }
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = ts[ts.len() / 2];
        let roof = uniq.len() as f64 * KV_ROW as f64 / (bw * 1e3);
        println!("{rows:>4} {med:>11.1} {:>9.1} {roof:>8.1} {:>5.2}", med / rows as f64, roof / med);
    }
}
