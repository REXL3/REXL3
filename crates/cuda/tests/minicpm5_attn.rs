//! MiniCPM5 dense causal GQA attention: bit-exact host mirror, decode/prefill identity, row invariance,
//! chunked-prefill invariance, a 524,288-token paged-context stress, pinned output bits, and the M3 Tier A oracle.
#![cfg(not(gb_no_cuda))]
mod common;

use common::Rng;
use gb_cuda::attention::{BlockTable, RowIndex};
use gb_cuda::minicpm5_attn as m5a;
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

fn attention_only(
    st: &Stream,
    q: &[u16],
    pool: &m5a::KvPool,
    table: &BlockTable,
    positions: &[i32],
    slots: &[i32],
    prefill: bool,
) -> Vec<u16> {
    assert_eq!(positions.len(), slots.len());
    let rows = positions.len();
    assert_eq!(q.len(), rows * m5a::Q_ROW_ELEMS);
    let qd = up(q);
    let idx = RowIndex::from_host(slots, positions).unwrap();
    let mut out = DevBuf::zeroed(rows * m5a::Q_ROW_ELEMS * 2).unwrap();
    let ctx = positions.iter().max().copied().unwrap_or(0) as usize + 1;
    let mut ws = m5a::AttnWorkspace::new(rows, ctx).unwrap();
    unsafe {
        if prefill {
            m5a::prefill(&qd, pool, table, &idx, &mut out, &mut ws, st).unwrap();
        } else {
            m5a::decode(&qd, pool, table, &idx, &mut out, &mut ws, ctx, st).unwrap();
        }
    }
    st.sync().unwrap();
    out.to_vec().unwrap()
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

fn run_attention(
    st: &Stream,
    q: &[u16],
    k: &[u16],
    v: &[u16],
    positions: &[i32],
    slots: &[i32],
    tables: &[Vec<u32>],
    pool_blocks: usize,
    prefill: bool,
) -> Vec<u16> {
    let (pool, table) = prepare_case(st, tables, pool_blocks, k, v, positions, slots);
    attention_only(st, q, &pool, &table, positions, slots, prefill)
}

fn host_mirror(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    positions: &[i32],
    slots: &[i32],
    tables: &[Vec<u32>],
    pool_blocks: usize,
) -> Vec<u16> {
    let max_blocks = tables.iter().map(|t| t.len()).max().unwrap_or(1);
    let flat = flat_tables(tables, max_blocks);
    let elems = pool_blocks * m5a::BLOCK_TOKENS * m5a::KV_ROW_ELEMS;
    let mut kc = vec![0u16; elems];
    let mut vc = vec![0u16; elems];
    m5a::cpu::kv_write_host(k, v, &mut kc, &mut vc, &flat, max_blocks, slots, positions);
    m5a::cpu::causal_gqa_ref(q, &kc, &vc, &flat, max_blocks, slots, positions)
}

fn case_len(len: usize, seed: u64) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<i32>, Vec<i32>, Vec<Vec<u32>>, usize) {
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

#[test]
fn decode_matches_the_host_mirror_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    assert_eq!(m5a::AttnWorkspace::ffi_decode_bytes(3, 1025), m5a::decode_workspace_bytes(3, 1025));
    for len in [1usize, 17, 255, 256, 257, 1024] {
        let (q, k, v, positions, slots, tables, pool_blocks) = case_len(len, 0xA77E_0000 + len as u64);
        let got = run_attention(&st, &q, &k, &v, &positions, &slots, &tables, pool_blocks, false);
        let want = host_mirror(&q, &k, &v, &positions, &slots, &tables, pool_blocks);
        assert_eq!(got, want, "decode length {len}: device differs from the bit transcription");
    }
}

#[test]
fn prefill_and_decode_are_bit_identical() {
    gpu!();
    let st = Stream::new().unwrap();
    for len in [1usize, 17, 255, 256, 257, 513, 1024] {
        let (q, k, v, positions, slots, tables, pool_blocks) = case_len(len, 0xA77E_1000 + len as u64);
        let (pool, table) = prepare_case(&st, &tables, pool_blocks, &k, &v, &positions, &slots);
        let d = attention_only(&st, &q, &pool, &table, &positions, &slots, false);
        let p = attention_only(&st, &q, &pool, &table, &positions, &slots, true);
        assert_eq!(d, p, "length {len}: prefill differs from decode");
    }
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
fn row_output_is_invariant_to_batch_size() {
    gpu!();
    let st = Stream::new().unwrap();
    let len = 257usize;
    let cache_len = 600usize;
    let max_rows = 64usize;
    let pages = cache_len.div_ceil(m5a::BLOCK_TOKENS);
    // Every slot owns a disjoint reversed span of physical pages; reusing one physical page across slots would make
    // the filler writes overwrite the target sequence and would not represent a real paged KV pool.
    let tables: Vec<Vec<u32>> =
        (0..max_rows + 1).map(|slot| (0..pages as u32).rev().map(|p| slot as u32 * pages as u32 + p).collect()).collect();
    let pool_blocks = (max_rows + 1) * pages;
    let (pool, table) = populate_all_slots(&st, &tables, pool_blocks, cache_len, 0xBAA7_C0DE);
    let mut rng = Rng(0x5157_0001);
    let target_q = rnd_bf16(&mut rng, m5a::Q_ROW_ELEMS, -0.75, 0.75);
    let target_pos = len as i32 - 1;
    let mut pinned: Option<Vec<u16>> = None;
    for rows in [1usize, 2, 7, 16, 64] {
        let at = rows / 2;
        let mut q = rnd_bf16(&mut rng, rows * m5a::Q_ROW_ELEMS, -0.75, 0.75);
        q[at * m5a::Q_ROW_ELEMS..(at + 1) * m5a::Q_ROW_ELEMS].copy_from_slice(&target_q);
        let mixed = [11usize, 184, 512, 590];
        let mut positions: Vec<i32> = (0..rows).map(|r| mixed[r % mixed.len()] as i32).collect();
        positions[at] = target_pos;
        // The target uses slot zero. Fillers use slots one upward, so their cache writes cannot perturb it.
        let mut slots: Vec<i32> = (0..rows).map(|r| 1 + (rows - 1 - r) as i32).collect();
        slots[at] = 0;
        let got = attention_only(&st, &q, &pool, &table, &positions, &slots, false);
        let row = got[at * m5a::Q_ROW_ELEMS..(at + 1) * m5a::Q_ROW_ELEMS].to_vec();
        if let Some(want) = &pinned {
            assert_eq!(&row, want, "target row moved when batch rows became {rows}");
        } else {
            pinned = Some(row);
        }
    }
}

#[test]
fn chunked_prefill_is_bit_identical_to_one_shot_prefill() {
    gpu!();
    let st = Stream::new().unwrap();
    let len = 1024usize;
    let (q, k, v, positions, slots, tables, pool_blocks) = case_len(len, 0xC0CC_1024);
    let table = BlockTable::from_host(&tables, tables[0].len()).unwrap();

    let (pool1, table1) = prepare_case(&st, &tables, pool_blocks, &k, &v, &positions, &slots);
    let one = attention_only(&st, &q, &pool1, &table1, &positions, &slots, true);

    let run_chunks = |cuts: &[usize]| {
        assert_eq!(cuts.iter().sum::<usize>(), len);
        let pool = m5a::KvPool::new(pool_blocks).unwrap();
        let mut merged = Vec::new();
        let mut start = 0usize;
        for &take in cuts {
            let end = start + take;
            let rows = end - start;
            let ks = &k[start * m5a::KV_ROW_ELEMS..end * m5a::KV_ROW_ELEMS];
            let vs = &v[start * m5a::KV_ROW_ELEMS..end * m5a::KV_ROW_ELEMS];
            let qs = &q[start * m5a::Q_ROW_ELEMS..end * m5a::Q_ROW_ELEMS];
            let ps: Vec<i32> = (start as i32..end as i32).collect();
            let ss = vec![0i32; rows];
            write_kv(&st, &pool, &table, ks, vs, &ps, &ss);
            let part = attention_only(&st, qs, &pool, &table, &ps, &ss, true);
            merged.extend_from_slice(&part);
            start = end;
        }
        merged
    };
    let merged = run_chunks(&[256, 256, 256, 256]);
    assert_eq!(merged.len(), one.len());
    assert_eq!(merged, one, "four 256-row prefill chunks differ from one 1024-row prefill");
    let uneven = run_chunks(&[129, 383, 512]);
    assert_eq!(uneven, one, "uneven [129, 383, 512] prefill chunks differ from one 1024-row prefill");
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

// Printed on sm_121 with REXL3_GOLDEN_WRITE=1, then pinned here.
const GOLDEN: &[(&str, u64)] = &[("sm_121", 0xc8e3_beca_8780_58c3)];

#[test]
fn attention_golden_hash_is_pinned() {
    gpu!();
    let st = Stream::new().unwrap();
    let len = 257usize;
    let (q, k, v, positions, slots, tables, pool_blocks) = case_len(len, 0x601D_A77E);
    let got = run_attention(&st, &q, &k, &v, &positions, &slots, &tables, pool_blocks, false);
    let bytes = u16_bytes(&got);
    let h = fnv1a_bytes(&[&bytes]);
    common::golden::check_pin(GOLDEN, "the MiniCPM5 attention output hash", h);
}

#[test]
fn context_524288_reversed_pages_is_finite_and_matches_sparse_mirror_head() {
    gpu!();
    let st = Stream::new().unwrap();
    let nblocks = m5a::MAX_POSITIONS / m5a::BLOCK_TOKENS;
    // Every logical page points at the physical page in reverse order; most pages intentionally remain zero.
    let table_vec: Vec<u32> = (0..nblocks as u32).rev().collect();
    let tables = vec![table_vec];
    let max_blocks = nblocks;
    let table = BlockTable::from_host(&tables, max_blocks).unwrap();
    let pool = m5a::KvPool::zeroed(nblocks).unwrap();
    let write_pos = [0i32, 1, 255, 256, 257, 4095, 131071, 262143, 524286, 524287];
    let rows = write_pos.len();
    let mut rng = Rng(0x524288);
    let k = rnd_bf16(&mut rng, rows * m5a::KV_ROW_ELEMS, -0.65, 0.65);
    let v = rnd_bf16(&mut rng, rows * m5a::KV_ROW_ELEMS, -0.65, 0.65);
    let slots = vec![0i32; rows];
    write_kv(&st, &pool, &table, &k, &v, &write_pos, &slots);

    let q = rnd_bf16(&mut rng, m5a::Q_ROW_ELEMS, -0.65, 0.65);
    let qd = up(&q);
    let pos = [m5a::MAX_POSITIONS as i32 - 1];
    let idx = RowIndex::from_host(&[0], &pos).unwrap();
    let mut out = DevBuf::zeroed(m5a::Q_ROW_ELEMS * 2).unwrap();
    let mut ws = m5a::AttnWorkspace::new(1, m5a::MAX_POSITIONS).unwrap();
    let timer = gb_cuda::moe::EventTimer::new(2).unwrap();
    timer.record(0, &st).unwrap();
    unsafe { m5a::decode(&qd, &pool, &table, &idx, &mut out, &mut ws, m5a::MAX_POSITIONS, &st).unwrap() };
    timer.record(1, &st).unwrap();
    let ms = timer.ms(0, 1).unwrap();
    let got = out.to_vec().unwrap();
    assert!(got.iter().all(|&x| m5a::bf16_to_f32(x).is_finite()), "long-context output is not finite");
    eprintln!("minicpm5 attention pos=524287 decode: {ms:.3} ms");

    // One exact host-mirrored head is enough to prove the reversed sparse paging path without materializing the whole
    // output reference; the full bit mirror is covered densely at shorter lengths above.
    let flat = flat_tables(&tables, max_blocks);
    let elems = nblocks * m5a::BLOCK_TOKENS * m5a::KV_ROW_ELEMS;
    let mut kc = vec![0u16; elems];
    let mut vc = vec![0u16; elems];
    m5a::cpu::kv_write_host(&k, &v, &mut kc, &mut vc, &flat, max_blocks, &slots, &write_pos);
    let head = 5usize;
    let chunks = m5a::MAX_POSITIONS.div_ceil(m5a::CHUNK_KEYS);
    let parts: Vec<_> =
        (0..chunks).map(|c| m5a::cpu::partial_chunk(&q, &kc, &vc, &flat, max_blocks, 0, pos[0], head, c)).collect();
    let mut want_head = [0u16; m5a::HEAD_DIM];
    m5a::cpu::merge_partials(&parts, &mut want_head);
    let got_head = &got[head * m5a::HEAD_DIM..(head + 1) * m5a::HEAD_DIM];
    assert_eq!(got_head, &want_head, "head {head} differs at absolute position 524287");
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

fn max_bf16_abs_diff(a: &[u16], b: &[u16]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| (m5a::bf16_to_f32(x) - m5a::bf16_to_f32(y)).abs()).fold(0.0, f32::max)
}

#[test]
fn tier_a_oracle_attention_matches_within_2e_minus_3() {
    gpu!();
    let Some(dir) = oracle_dir() else {
        eprintln!("MiniCPM5 Tier A oracle absent: skipping");
        return;
    };
    let st = Stream::new().unwrap();
    // Every row t has absolute position t and all K/V rows are already paged, so this is exactly the oracle's causal
    // triangle. The oracle files store q/out as [L][32][128] and k/v as [L][2][128], the kernels' row-major layouts.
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
        let got = run_attention(&st, &q, &k, &v, &positions, &slots, &tables, len.div_ceil(m5a::BLOCK_TOKENS).max(1), true);
        let diff = max_bf16_abs_diff(&got, &want);
        assert!(diff <= 2e-3, "Tier A oracle length {len}: max abs diff {diff} exceeds 2e-3");
        eprintln!("Tier A oracle length {len}: max abs diff {diff:.6}");
    }
}
