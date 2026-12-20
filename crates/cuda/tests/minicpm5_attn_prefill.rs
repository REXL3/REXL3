//! MiniCPM5 fast prefill attention: oracle parity, positional hybrid determinism, holes, long context, bit pins and speed.
//!
//! The deep rows (absolute position >= 1,024) use `csrc/minicpm5_attn_prefill.cu`'s bf16 tensor-core flash kernel.  The shallow rows
//! deliberately remain the scalar arithmetic pinned by `minicpm5_attn.rs`; these tests pin the boundary and the deep kernel itself.
#![allow(clippy::too_many_arguments)]

mod common;

use common::Rng;
use gb_cuda::attention::{BlockTable, RowIndex};
use gb_cuda::minicpm5_attn as m5a;
use gb_cuda::minicpm5_attn_prefill as m5pf;
use gb_cuda::{device_available, DevBuf, Stream};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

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

fn rnd_bf16(rng: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<u16> {
    (0..n).map(|_| m5a::f32_to_bf16(rng.uniform(lo, hi))).collect()
}

fn flat_tables(tables: &[Vec<u32>], max_blocks: usize) -> Vec<i32> {
    let mut flat = vec![0i32; tables.len() * max_blocks];
    for (slot, blocks) in tables.iter().enumerate() {
        assert!(blocks.len() <= max_blocks);
        for (i, &b) in blocks.iter().enumerate() {
            flat[slot * max_blocks + i] = b as i32;
        }
    }
    flat
}

fn reversed_table(len: usize) -> Vec<u32> {
    let pages = len.div_ceil(m5a::BLOCK_TOKENS).max(1);
    (0..pages as u32).rev().collect()
}

fn write_kv(st: &Stream, pool: &m5a::KvPool, table: &BlockTable, k: &[u16], v: &[u16], positions: &[i32], slots: &[i32]) {
    assert_eq!(positions.len(), slots.len());
    let rows = positions.len();
    assert_eq!(k.len(), rows * m5a::KV_ROW_ELEMS);
    assert_eq!(v.len(), rows * m5a::KV_ROW_ELEMS);
    let kd = up(k);
    let vd = up(v);
    let idx = RowIndex::from_host(slots, positions).unwrap();
    unsafe { m5a::kv_write(&kd, &vd, pool, table, &idx, st).unwrap() };
    st.sync().unwrap();
}

fn prepare_case(
    st: &Stream,
    tables: &[Vec<u32>],
    pool_blocks: usize,
    k: &[u16],
    v: &[u16],
    positions: &[i32],
    slots: &[i32],
) -> (m5a::KvPool, BlockTable) {
    let max_blocks = tables.iter().map(|t| t.len()).max().unwrap_or(1);
    let table = BlockTable::from_host(tables, max_blocks).unwrap();
    let pool = m5a::KvPool::new(pool_blocks).unwrap();
    write_kv(st, &pool, &table, k, v, positions, slots);
    (pool, table)
}

/// The public prefill entry, row-sliced to at most `piece` rows a call.  The output buffer is one allocation and every
/// piece writes its own rows; row invariance is part of what the tests assert, not an assumption they get for free.
fn public_prefill_rows(
    st: &Stream,
    q: &[u16],
    pool: &m5a::KvPool,
    table: &BlockTable,
    positions: &[i32],
    slots: &[i32],
    max_context: usize,
    piece: usize,
) -> Vec<u16> {
    assert_eq!(positions.len(), slots.len());
    let rows = positions.len();
    assert_eq!(q.len(), rows * m5a::Q_ROW_ELEMS);
    let qd = up(q);
    let out = DevBuf::zeroed_view(rows * m5a::Q_ROW_ELEMS * 2).unwrap();
    let cap = piece.max(1).min(rows.max(1));
    let mut ws = m5a::AttnWorkspace::new_with_prefill_rows(1, cap, max_context).unwrap();
    for first in (0..rows).step_by(cap) {
        let n = cap.min(rows - first);
        let idx = RowIndex::from_host(&slots[first..first + n], &positions[first..first + n]).unwrap();
        let qb = qd.subview(first * m5a::Q_ROW_ELEMS * 2, n * m5a::Q_ROW_ELEMS * 2);
        let mut ob = out.subview(first * m5a::Q_ROW_ELEMS * 2, n * m5a::Q_ROW_ELEMS * 2);
        unsafe { m5a::prefill(&qb, pool, table, &idx, &mut ob, &mut ws, st).unwrap() };
    }
    st.sync().unwrap();
    out.to_vec().unwrap()
}

/// Row-sliced prefill through `prefill_with_context`: the workspace may be shaped for a longer context than the
/// launch.  This is the production launch form; the test below pins its bitwise equality with a full-capacity launch.
fn shaped_prefill_rows(
    st: &Stream,
    q: &[u16],
    pool: &m5a::KvPool,
    table: &BlockTable,
    positions: &[i32],
    slots: &[i32],
    workspace_context: usize,
    launch_context: usize,
    piece: usize,
    selective: bool,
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
        let all_deep = selective && positions[first] as usize >= m5pf::FAST_FROM_POS;
        unsafe {
            if all_deep {
                let row_blocks = m5pf::deep_row_blocks(&slots[first..first + n]);
                m5a::prefill_deep_with_context_and_row_blocks(
                    &qb,
                    pool,
                    table,
                    &idx,
                    &mut ob,
                    &mut ws,
                    launch_context,
                    row_blocks,
                    st,
                )
                .unwrap();
            } else {
                m5a::prefill_with_context(&qb, pool, table, &idx, &mut ob, &mut ws, launch_context, st).unwrap();
            }
        }
    }
    st.sync().unwrap();
    out.to_vec().unwrap()
}

type CaseData = (Vec<u16>, Vec<u16>, Vec<u16>, Vec<i32>, Vec<i32>, Vec<Vec<u32>>, usize);

fn case_len(len: usize, seed: u64) -> CaseData {
    let mut rng = Rng(seed);
    let rows = len;
    let q = rnd_bf16(&mut rng, rows * m5a::Q_ROW_ELEMS, -0.75, 0.75);
    let k = rnd_bf16(&mut rng, rows * m5a::KV_ROW_ELEMS, -0.75, 0.75);
    let v = rnd_bf16(&mut rng, rows * m5a::KV_ROW_ELEMS, -0.75, 0.75);
    let positions: Vec<i32> = (0..len as i32).collect();
    let slots = vec![0i32; rows];
    let table = reversed_table(len);
    let pool_blocks = table.len();
    (q, k, v, positions, slots, vec![table], pool_blocks)
}

fn host_cache(
    k: &[u16],
    v: &[u16],
    positions: &[i32],
    slots: &[i32],
    flat: &[i32],
    max_blocks: usize,
    pool_blocks: usize,
) -> (Vec<u16>, Vec<u16>) {
    let elems = pool_blocks * m5a::BLOCK_TOKENS * m5a::KV_ROW_ELEMS;
    let mut kc = vec![0u16; elems];
    let mut vc = vec![0u16; elems];
    m5a::cpu::kv_write_host(k, v, &mut kc, &mut vc, flat, max_blocks, slots, positions);
    (kc, vc)
}

fn host_row_head(
    q_row: &[u16],
    kc: &[u16],
    vc: &[u16],
    flat: &[i32],
    max_blocks: usize,
    slot: i32,
    pos: i32,
    head: usize,
) -> [u16; m5a::HEAD_DIM] {
    let chunks = (pos as usize + 1).div_ceil(m5a::CHUNK_KEYS).max(1);
    let parts: Vec<_> =
        (0..chunks).map(|c| m5a::cpu::partial_chunk(q_row, kc, vc, flat, max_blocks, slot, pos, head, c)).collect();
    let mut out = [0u16; m5a::HEAD_DIM];
    m5a::cpu::merge_partials(&parts, &mut out);
    out
}

fn max_bf16_abs_diff(a: &[u16], b: &[u16]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| (m5a::bf16_to_f32(x) - m5a::bf16_to_f32(y)).abs()).fold(0.0, f32::max)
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

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn no_cuda_stub_build_reports_no_device_and_zero_ffi_sizes() {
    if gb_cuda::rt::kernels_built() {
        eprintln!("CUDA build: stub assertion not applicable");
        return;
    }
    assert!(!device_available());
    assert_eq!(m5pf::ffi_flash_workspace_bytes(3, 8192), 0);
    assert!(m5pf::flash_workspace_bytes(3, 8192) > 0);
    assert!(m5pf::hybrid_workspace_bytes(3, 8192) >= m5pf::flash_workspace_bytes(3, 8192));
}

#[test]
fn chunked_prefill_bits_are_invariant_across_threshold_and_split_boundaries() {
    gpu!();
    let st = Stream::new().unwrap();
    let len = 8321usize; // crosses position 1024 and the first 8192-key split boundary
    let (q, k, v, positions, slots, tables, pool_blocks) = case_len(len, 0xF17E_8321);
    let (pool0, table0) = prepare_case(&st, &tables, pool_blocks, &k, &v, &positions, &slots);
    let one = public_prefill_rows(&st, &q, &pool0, &table0, &positions, &slots, len, 512);

    // Incremental prefill: write and attend irregular prompt pieces.  The pieces cross both the scalar/flash threshold
    // (position 1024 inside the second piece) and the split boundary (position 8192 inside the last piece).  Piece widths
    // are intentionally not multiples of the kernel's eight-row CTA, so its row-block grouping changes too.
    let cuts = [1000usize, 25, 3000, 4096, 200];
    assert_eq!(cuts.iter().sum::<usize>(), len);
    let table = BlockTable::from_host(&tables, tables[0].len()).unwrap();
    let pool = m5a::KvPool::new(pool_blocks).unwrap();
    let mut merged = Vec::new();
    let mut start = 0usize;
    for take in cuts {
        let end = start + take;
        let ks = &k[start * m5a::KV_ROW_ELEMS..end * m5a::KV_ROW_ELEMS];
        let vs = &v[start * m5a::KV_ROW_ELEMS..end * m5a::KV_ROW_ELEMS];
        let qs = &q[start * m5a::Q_ROW_ELEMS..end * m5a::Q_ROW_ELEMS];
        let ps = &positions[start..end];
        let ss = &slots[start..end];
        write_kv(&st, &pool, &table, ks, vs, ps, ss);
        let part = public_prefill_rows(&st, qs, &pool, &table, ps, ss, len, 37);
        merged.extend_from_slice(&part);
        start = end;
    }
    assert_eq!(merged.len(), one.len());
    assert_eq!(merged, one, "irregular incremental prefill chunks changed the output bits");
}

fn populate_all_slots(st: &Stream, tables: &[Vec<u32>], pool_blocks: usize, len: usize, seed: u64) -> (m5a::KvPool, BlockTable) {
    let mut rng = Rng(seed);
    let slots_n = tables.len();
    let max_blocks = tables.iter().map(|t| t.len()).max().unwrap_or(1);
    let table = BlockTable::from_host(tables, max_blocks).unwrap();
    let pool = m5a::KvPool::new(pool_blocks).unwrap();
    let positions: Vec<i32> = (0..len as i32).collect();
    for slot in 0..slots_n {
        let k = rnd_bf16(&mut rng, len * m5a::KV_ROW_ELEMS, -0.75, 0.75);
        let v = rnd_bf16(&mut rng, len * m5a::KV_ROW_ELEMS, -0.75, 0.75);
        let slots = vec![slot as i32; len];
        write_kv(st, &pool, &table, &k, &v, &positions, &slots);
    }
    (pool, table)
}

#[test]
fn deep_row_output_is_invariant_to_batch_width_order_and_mixed_positions() {
    gpu!();
    let st = Stream::new().unwrap();
    let cache_len = 4200usize;
    // Sixteen filler slots are enough to vary the row-block plan; rows may share a slot here because this test only
    // reads a cache it has already populated.  Keeping the slot count fixed lets the widest batch stay small.
    let slot_count = 17usize;
    let pages = cache_len.div_ceil(m5a::BLOCK_TOKENS);
    let tables: Vec<Vec<u32>> =
        (0..slot_count).map(|slot| (0..pages as u32).rev().map(|p| slot as u32 * pages as u32 + p).collect()).collect();
    let pool_blocks = slot_count * pages;
    let (pool, table) = populate_all_slots(&st, &tables, pool_blocks, cache_len, 0xDEE9_0000);
    let mut rng = Rng(0x5157_FA57);
    let target_q = rnd_bf16(&mut rng, m5a::Q_ROW_ELEMS, -0.75, 0.75);
    let target_pos = 3_757i32;
    let mut pinned: Option<Vec<u16>> = None;
    for rows in [1usize, 2, 7, 16, 64, 128, 512, 1024] {
        let at = rows / 2;
        let mut q = rnd_bf16(&mut rng, rows * m5a::Q_ROW_ELEMS, -0.75, 0.75);
        q[at * m5a::Q_ROW_ELEMS..(at + 1) * m5a::Q_ROW_ELEMS].copy_from_slice(&target_q);
        let mixed = [11usize, 1023, 1024, 2048, 4099];
        let mut positions: Vec<i32> = (0..rows).map(|r| mixed[(r * 3 + rows) % mixed.len()] as i32).collect();
        positions[at] = target_pos;
        let mut slots: Vec<i32> = (0..rows).map(|r| 1 + (r % (slot_count - 1)) as i32).collect();
        slots[at] = 0;
        let got = public_prefill_rows(&st, &q, &pool, &table, &positions, &slots, cache_len, rows);
        let row = got[at * m5a::Q_ROW_ELEMS..(at + 1) * m5a::Q_ROW_ELEMS].to_vec();
        if let Some(want) = &pinned {
            assert_eq!(&row, want, "target row moved in a {rows}-row mixed batch");
        } else {
            pinned = Some(row);
        }
    }
}

#[test]
fn exact_row_block_launch_matches_conservative_launch_for_fragmented_deep_rows() {
    gpu!();
    let st = Stream::new().unwrap();
    let cache_len = 4200usize;
    let pages = cache_len.div_ceil(m5a::BLOCK_TOKENS);
    let tables: Vec<Vec<u32>> =
        (0..2).map(|slot| (0..pages as u32).rev().map(|p| slot as u32 * pages as u32 + p).collect()).collect();
    let (pool, table) = populate_all_slots(&st, &tables, 2 * pages, cache_len, 0x0B10_CA11);
    let rows = 64usize;
    let mut rng = Rng(0xB10C_5EED);
    let q = rnd_bf16(&mut rng, rows * m5a::Q_ROW_ELEMS, -0.75, 0.75);
    // Three-row runs alternate slots, so the exact plan uses 22 row blocks while the conservative launch grid uses 64.
    // Positions are deliberately non-monotone: the host bound is exact because every row is deep, not because rows are sorted.
    let positions: Vec<i32> = (0..rows).map(|r| 1024 + ((r * 197 + 11) % 3000) as i32).collect();
    let slots: Vec<i32> = (0..rows).map(|r| ((r / 3) & 1) as i32).collect();
    let row_blocks = m5pf::deep_row_blocks(&slots);
    assert_eq!(row_blocks, 22);
    let idx = RowIndex::from_host(&slots, &positions).unwrap();
    let qd = up(&q);
    let mut wide = DevBuf::zeroed(rows * m5a::Q_ROW_ELEMS * 2).unwrap();
    let mut exact = DevBuf::zeroed(rows * m5a::Q_ROW_ELEMS * 2).unwrap();
    let mut ws = DevBuf::alloc(m5pf::flash_workspace_bytes(rows, cache_len)).unwrap();
    unsafe {
        m5pf::flash_deep(&qd, &pool, &table, &idx, &mut wide, &mut ws, cache_len, m5pf::FAST_FROM_POS, &st).unwrap();
        m5pf::flash_deep_with_row_blocks(
            &qd,
            &pool,
            &table,
            &idx,
            &mut exact,
            &mut ws,
            cache_len,
            m5pf::FAST_FROM_POS,
            row_blocks,
            &st,
        )
        .unwrap();
    }
    st.sync().unwrap();
    let exact_bits = exact.to_vec::<u16>().unwrap();
    let wide_bits = wide.to_vec::<u16>().unwrap();
    assert_eq!(exact_bits, wide_bits, "exact row-block launch changed fragmented-row bits");
}

#[test]
fn exact_context_launches_are_bit_identical_and_repeatable() {
    gpu!();
    let st = Stream::new().unwrap();
    assert_eq!(m5pf::ffi_flash_workspace_bytes(3, 8192), m5pf::flash_workspace_bytes(3, 8192));
    assert_eq!(m5pf::ffi_flash_workspace_bytes(1024, 65_536), m5pf::flash_workspace_bytes(1024, 65_536));
    let len = 8321usize;
    let (q, k, v, positions, slots, tables, pool_blocks) = case_len(len, 0xE7AC_8321);
    let (pool, table) = prepare_case(&st, &tables, pool_blocks, &k, &v, &positions, &slots);
    // A 32,768-position workspace launched for its whole capacity has extra empty split CTAs.  The exact 8,321-position
    // production launch must produce the same bits, and repeating it must reproduce them exactly.
    let full = shaped_prefill_rows(&st, &q, &pool, &table, &positions, &slots, 32_768, 32_768, 1024, true);
    let exact = shaped_prefill_rows(&st, &q, &pool, &table, &positions, &slots, 32_768, len, 1024, true);
    let again = shaped_prefill_rows(&st, &q, &pool, &table, &positions, &slots, 32_768, len, 1024, true);
    let hybrid = shaped_prefill_rows(&st, &q, &pool, &table, &positions, &slots, 32_768, len, 1024, false);
    assert_eq!(exact, full, "context-shaped launch bits depend on empty split CTAs");
    assert_eq!(again, exact, "repeating the same fast prefill launch changed its bits");
    assert_eq!(hybrid, exact, "skipping the empty shallow-row launches changed deep bits");
}

#[test]
fn paged_hole_zeros_match_the_host_mirror_semantics() {
    gpu!();
    let st = Stream::new().unwrap();
    let len = 5000usize;
    let pages = len.div_ceil(m5a::BLOCK_TOKENS);
    let mut logical = reversed_table(len);
    // Holes at logical pages touching shallow, threshold-crossing, mid and deep tiles.  Negative entries are the paged-KV
    // hole representation; both kernels zero-fill the tile but still count the zero key in the softmax denominator.
    for page in [1usize, 4, 9, 17] {
        if page < logical.len() {
            logical[page] = u32::MAX;
        }
    }
    let mut rng = Rng(0x401E_5000);
    let q = rnd_bf16(&mut rng, len * m5a::Q_ROW_ELEMS, -0.65, 0.65);
    let k = rnd_bf16(&mut rng, len * m5a::KV_ROW_ELEMS, -0.65, 0.65);
    let v = rnd_bf16(&mut rng, len * m5a::KV_ROW_ELEMS, -0.65, 0.65);
    let positions: Vec<i32> = (0..len as i32).collect();
    let slots = vec![0i32; len];
    let max_blocks = pages;
    let pool = m5a::KvPool::zeroed(pages).unwrap();
    let mut table = BlockTable::from_host(&[vec![0u32; pages]], max_blocks).unwrap();
    let flat_signed: Vec<i32> = logical.iter().map(|&x| x as i32).collect();
    table.buf.upload(&flat_signed).unwrap();
    write_kv(&st, &pool, &table, &k, &v, &positions, &slots);

    // Rows below and above the positional split, all deep enough to read at least one hole.
    let sample_rows = [1023usize, 1024, 2049, 4999];
    let sample_positions: Vec<i32> = sample_rows.iter().map(|&x| x as i32).collect();
    let sample_slots = vec![0i32; sample_rows.len()];
    let mut qs = Vec::new();
    for &r in &sample_rows {
        qs.extend_from_slice(&q[r * m5a::Q_ROW_ELEMS..(r + 1) * m5a::Q_ROW_ELEMS]);
    }
    let got = public_prefill_rows(&st, &qs, &pool, &table, &sample_positions, &sample_slots, len, 4);
    let (kc, vc) = host_cache(&k, &v, &positions, &slots, &flat_signed, max_blocks, pages);
    let mut worst = 0.0f32;
    for (ri, &r) in sample_rows.iter().enumerate() {
        for head in [0usize, 5, 31] {
            let qrow = &q[r * m5a::Q_ROW_ELEMS..(r + 1) * m5a::Q_ROW_ELEMS];
            let want = host_row_head(qrow, &kc, &vc, &flat_signed, max_blocks, 0, r as i32, head);
            let base = (ri * m5a::HEADS + head) * m5a::HEAD_DIM;
            let diff = max_bf16_abs_diff(&got[base..base + m5a::HEAD_DIM], &want);
            worst = worst.max(diff);
            if r == 1023 {
                assert_eq!(&got[base..base + m5a::HEAD_DIM], &want, "shallow row {r} head {head} lost scalar bits");
            } else {
                assert!(diff <= 2e-3, "deep row {r} head {head}: hole diff {diff}");
            }
        }
    }
    eprintln!("paged-hole deep rows: worst sampled abs diff {worst:.6}");
}

#[test]
fn long_context_524288_dense_pages_matches_host_mirror_on_sampled_heads() {
    gpu!();
    let st = Stream::new().unwrap();
    let tokens = m5a::MAX_POSITIONS;
    let nblocks = tokens / m5a::BLOCK_TOKENS;
    let table_vec: Vec<u32> = (0..nblocks as u32).collect();
    let tables = vec![table_vec];
    let flat = flat_tables(&tables, nblocks);
    let table = BlockTable::from_host(&tables, nblocks).unwrap();
    let pool = m5a::KvPool::new(nblocks).unwrap();
    let elems = nblocks * m5a::BLOCK_TOKENS * m5a::KV_ROW_ELEMS;
    let mut kc = vec![0u16; elems];
    let mut vc = vec![0u16; elems];

    // Fill every page with deterministic dense data in 8,192-row batches.  This keeps the test sensitive to long-range
    // attention instead of making nearly every key a zero vector, while bounding host allocations to the two cache mirrors.
    let mut rng = Rng(0x0052_4288_DE15);
    let batch = 8192usize;
    for start in (0..tokens).step_by(batch) {
        let rows = batch.min(tokens - start);
        let k = rnd_bf16(&mut rng, rows * m5a::KV_ROW_ELEMS, -0.55, 0.55);
        let v = rnd_bf16(&mut rng, rows * m5a::KV_ROW_ELEMS, -0.55, 0.55);
        let ps: Vec<i32> = (start as i32..(start + rows) as i32).collect();
        let ss = vec![0i32; rows];
        write_kv(&st, &pool, &table, &k, &v, &ps, &ss);
        m5a::cpu::kv_write_host(&k, &v, &mut kc, &mut vc, &flat, nblocks, &ss, &ps);
    }

    let q = rnd_bf16(&mut rng, m5a::Q_ROW_ELEMS, -0.55, 0.55);
    let pos = [tokens as i32 - 1];
    let got = public_prefill_rows(&st, &q, &pool, &table, &pos, &[0], tokens, 1);
    assert!(got.iter().all(|&x| m5a::bf16_to_f32(x).is_finite()), "long-context fast prefill is not finite");
    let mut worst = 0.0f32;
    for head in [3usize, 29] {
        let want = host_row_head(&q, &kc, &vc, &flat, nblocks, 0, pos[0], head);
        let base = head * m5a::HEAD_DIM;
        let diff = max_bf16_abs_diff(&got[base..base + m5a::HEAD_DIM], &want);
        worst = worst.max(diff);
        assert!(diff <= 2e-3, "524,288-context head {head}: diff {diff} exceeds 2e-3");
    }
    eprintln!("524,288-context fast prefill: worst sampled abs diff {worst:.6}");
}

// Printed on sm_121 with REXL3_GOLDEN_WRITE=1, then pinned here.  The hashed rows all sit at positions >= 1024, so this
// is a pin of the tensor-core kernel, not of the scalar compatibility path.
const PREFILL_GOLDEN: &[(&str, u64)] = &[("sm_121", 0x6d9a_440d_bd6b_6916)];

#[test]
fn fast_prefill_golden_hash_is_pinned() {
    gpu!();
    let st = Stream::new().unwrap();
    let len = 2112usize;
    let (q, k, v, positions, slots, tables, pool_blocks) = case_len(len, 0xFA57_601D);
    let (pool, table) = prepare_case(&st, &tables, pool_blocks, &k, &v, &positions, &slots);
    let got64 = public_prefill_rows(&st, &q, &pool, &table, &positions, &slots, len, 64);
    let got = public_prefill_rows(&st, &q, &pool, &table, &positions, &slots, len, 1024);
    assert_eq!(got, got64, "64-row and 1,024-row prefill launches differ");
    let deep = &got[m5pf::FAST_FROM_POS * m5a::Q_ROW_ELEMS..];
    let bytes = u16_bytes(deep);
    let h = fnv1a_bytes(&[&bytes]);
    common::golden::check_pin(PREFILL_GOLDEN, "the MiniCPM5 fast prefill attention output hash", h);
}

fn oracle_dir() -> Option<PathBuf> {
    let d = std::env::var_os("REXL3_MINICPM5_ORACLE_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".hermes/cache/scratch/minicpm5/golden/tier_a")))?;
    d.join("manifest.json").exists().then_some(d)
}

fn read_bf16_tensor(path: &Path, name: &str) -> (Vec<usize>, Vec<u16>) {
    let (header_len, _data_len, header) = gb_exl3::checkpoint::read_header_checked(path).unwrap();
    let t = header.get(name).unwrap_or_else(|| panic!("{}: no tensor {name}", path.display()));
    assert_eq!(t["dtype"].as_str().unwrap(), "BF16", "{name}: dtype");
    let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let off = t["data_offsets"].as_array().unwrap();
    let (lo, hi) = (off[0].as_u64().unwrap(), off[1].as_u64().unwrap());
    let elems: usize = shape.iter().product();
    assert_eq!(hi - lo, elems as u64 * 2, "{name}: byte length");
    let mut f = std::fs::File::open(path).unwrap();
    f.seek(SeekFrom::Start(8 + header_len + lo)).unwrap();
    let mut bytes = vec![0u8; elems * 2];
    f.read_exact(&mut bytes).unwrap();
    let bits = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    (shape, bits)
}

#[test]
fn tier_a_oracle_fast_prefill_matches_within_2e_minus_3() {
    gpu!();
    let Some(dir) = oracle_dir() else {
        eprintln!("MiniCPM5 Tier A oracle absent: skipping");
        return;
    };
    let st = Stream::new().unwrap();
    // Lengths above the positional threshold exercise the tensor-core kernel; length 1024 remains entirely on the scalar
    // bits and is the boundary control.  Rows are evaluated in the model's 1,024-row public prefill pieces.
    for len in [1usize, 17, 255, 256, 257, 1024, 4097] {
        let path = dir.join(format!("attention_len_{len}.safetensors"));
        let (qs, q) = read_bf16_tensor(&path, "q");
        let (ks, k) = read_bf16_tensor(&path, "k");
        let (vs, v) = read_bf16_tensor(&path, "v");
        let (ws, want) = read_bf16_tensor(&path, "attn_out");
        assert_eq!(qs, vec![len, m5a::HEADS, m5a::HEAD_DIM]);
        assert_eq!(ks, vec![len, m5a::KV_HEADS, m5a::HEAD_DIM]);
        assert_eq!(vs, ks);
        assert_eq!(ws, qs);
        let positions: Vec<i32> = (0..len as i32).collect();
        let slots = vec![0i32; len];
        let table = reversed_table(len);
        let tables = vec![table];
        let (pool, table) = prepare_case(&st, &tables, len.div_ceil(m5a::BLOCK_TOKENS).max(1), &k, &v, &positions, &slots);
        let got = public_prefill_rows(&st, &q, &pool, &table, &positions, &slots, len, 512);
        let diff = max_bf16_abs_diff(&got, &want);
        let mean = got.iter().zip(&want).map(|(&x, &y)| (m5a::bf16_to_f32(x) - m5a::bf16_to_f32(y)).abs() as f64).sum::<f64>()
            / got.len() as f64;
        assert!(diff <= 2e-3, "Tier A oracle length {len}: max abs diff {diff} exceeds 2e-3");
        eprintln!("Tier A oracle fast prefill length {len}: max abs diff {diff:.6}, mean {mean:.6e}");
    }
}

/// Median over `reps` of the stream time of `launch` (event to event), after one warm-up call.
fn median_ms(st: &Stream, reps: usize, mut launch: impl FnMut()) -> f64 {
    let t = gb_cuda::moe::EventTimer::new(2).unwrap();
    launch();
    st.sync().unwrap();
    let mut v = Vec::new();
    for _ in 0..reps {
        t.record(0, st).unwrap();
        launch();
        t.record(1, st).unwrap();
        v.push(t.ms(0, 1).unwrap() as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// A dense deterministic cache of `tokens` positions on the identity table.  Non-zero contents keep the online
/// softmax's rescaling behaviour representative; setup and cache writes are outside the measured region.
fn speed_cache(st: &Stream, tokens: usize, seed: u64) -> (m5a::KvPool, BlockTable) {
    let pages = tokens.div_ceil(m5a::BLOCK_TOKENS).max(1);
    let table = BlockTable::from_host(&[(0..pages as u32).collect()], pages).unwrap();
    let pool = m5a::KvPool::new(pages).unwrap();
    let mut rng = Rng(seed);
    let batch = 8192usize;
    for first in (0..tokens).step_by(batch) {
        let rows = batch.min(tokens - first);
        let k = rnd_bf16(&mut rng, rows * m5a::KV_ROW_ELEMS, -0.55, 0.55);
        let v = rnd_bf16(&mut rng, rows * m5a::KV_ROW_ELEMS, -0.55, 0.55);
        let positions: Vec<i32> = (first as i32..(first + rows) as i32).collect();
        let slots = vec![0i32; rows];
        write_kv(st, &pool, &table, &k, &v, &positions, &slots);
    }
    (pool, table)
}

#[test]
fn fast_prefill_attention_speed_is_well_above_the_scalar_kernel() {
    gpu!();
    let st = Stream::new().unwrap();
    let rows = 1024usize;
    let mut rng = Rng(0xBE4C_05ED);
    let q = rnd_bf16(&mut rng, rows * m5a::Q_ROW_ELEMS, -0.7, 0.7);
    let qd = up(&q);
    println!("| prefill tokens | attention ms | attention tok/s | effective TFLOP/s |");
    println!("|---:|---:|---:|---:|");
    let mut slow = Vec::new();
    for tokens in [8192usize, 32_768, 65_536] {
        let (pool, table) = speed_cache(&st, tokens, 0xCA46_0000 + tokens as u64);
        let all_positions: Vec<i32> = (0..tokens as i32).collect();
        let all_slots = vec![0i32; tokens];
        let pos_all = up(&all_positions);
        let slot_all = up(&all_slots);
        let slices: Vec<RowIndex> = (0..tokens)
            .step_by(rows)
            .map(|first| RowIndex {
                slot: slot_all.subview(first * 4, rows * 4),
                pos: pos_all.subview(first * 4, rows * 4),
                rows,
            })
            .collect();
        let row_blocks: Vec<usize> =
            (0..tokens).step_by(rows).map(|first| m5pf::deep_row_blocks(&all_slots[first..first + rows])).collect();
        let mut out = DevBuf::zeroed(rows * m5a::Q_ROW_ELEMS * 2).unwrap();
        let mut ws = DevBuf::alloc(m5pf::hybrid_workspace_bytes(rows, tokens)).unwrap();
        let ms = median_ms(&st, 3, || {
            for (si, idx) in slices.iter().enumerate() {
                let first = si * rows;
                unsafe {
                    if first + rows <= m5pf::FAST_FROM_POS {
                        m5pf::low_exact(&qd, &pool, &table, idx, &mut out, &mut ws, &st).unwrap();
                    } else if first >= m5pf::FAST_FROM_POS {
                        let row_blocks = row_blocks[si];
                        m5pf::flash_deep_with_row_blocks(
                            &qd,
                            &pool,
                            &table,
                            idx,
                            &mut out,
                            &mut ws,
                            first + rows,
                            m5pf::FAST_FROM_POS,
                            row_blocks,
                            &st,
                        )
                        .unwrap();
                    } else {
                        m5pf::prefill_hybrid(&qd, &pool, &table, idx, &mut out, &mut ws, first + rows, &st).unwrap();
                    }
                }
            }
        });
        // 128 score MACs and 128 weighted-value MACs per query head and key: 512 FLOPs x 32 heads.
        let flops = (tokens as f64) * ((tokens + 1) as f64) * 0.5 * 32.0 * 512.0;
        let tok_s = tokens as f64 / (ms / 1000.0);
        let tflops = flops / (ms / 1000.0) / 1e12;
        println!("| {tokens} | {ms:.3} | {tok_s:.0} | {tflops:.1} |");
        // Floor 20 TFLOP/s (~4x the scalar kernel's 4.9 TFLOP/s effective attention term). Measured on the
        // development GB10 while a co-resident 131k-bench serve held the GPU at ~96% utilisation: 23.6, 32.3
        // and 33.9 TFLOP/s at 8192, 32768 and 65536 tokens (7x at the deep lengths); an idle box should do
        // better. The floor is set below the shared-GPU measurement so it holds there and still fails if the
        // path falls back to the scalar kernel.
        if tflops < 20.0 {
            slow.push((tokens, tflops));
        }
    }
    assert!(slow.is_empty(), "fast prefill attention below the 20 TFLOP/s floor: {slow:?}");
}
