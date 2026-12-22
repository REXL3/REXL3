//! Draft-tree attention exactness on the GPU (`crates/cuda/src/muse_glimmer.rs` tree kernels).
//!
//! For a 32Q/2KV Muse-Glimmer shape, a tree window's rows each must produce bit-for-bit the attention output of the
//! plain chain decode of their own root path over a mirror cache that holds the same committed prefix: siblings that
//! share a logical position never see each other's keys (zero cross-branch leakage), and the accepted path committed
//! with `kv_write_rows` must leave cache bytes equal to writing that path serially. Checked for both cache formats
//! (bf16 sliding ring and q4 global pages) and for a two-slot window mixing two trees.

use gb_cuda::muse_glimmer::{self as mg, bf16_to_f32, f32_to_bf16, KvFmt, HEAD_DIM as HD};
use gb_cuda::rt::{DevBuf, Stream};

const HEADS: usize = 32;
const KVH: usize = 2;
const PAGE: usize = 256;

fn gpu_stream() -> Option<Stream> {
    if !gb_cuda::device_available() {
        return None;
    }
    Stream::new().ok()
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16(self.next() * scale)).collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn tree_kv(
    st: &Stream,
    q: &[u16],
    gate: &[u16],
    tokens_k: &[u16],
    tokens_v: &[u16],
    slots: &[i32],
    pos: &[i32],
    base: &[i32],
    paths: &[Vec<i32>],
    path_stride: usize,
    node_k: &[u16],
    node_v: &[u16],
    table: &[i32],
    kc: &[u8],
    vc: &[u8],
    window: usize,
    ring_pages: usize,
    fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    max_pos_hint: i32,
) -> Vec<u16> {
    let rows = pos.len();
    let _ = (tokens_k, tokens_v);
    let qd = DevBuf::from_slice(q).unwrap();
    let gd = DevBuf::from_slice(gate).unwrap();
    let sd = DevBuf::from_slice(slots).unwrap();
    let pd = DevBuf::from_slice(pos).unwrap();
    let bd = DevBuf::from_slice(base).unwrap();
    let mut pt = vec![-1i32; rows * path_stride];
    for (r, p) in paths.iter().enumerate() {
        for (l, &v) in p.iter().enumerate() {
            pt[r * path_stride + l] = v;
        }
    }
    let ptd = DevBuf::from_slice(&pt).unwrap();
    let td = DevBuf::from_slice(table).unwrap();
    let kd = DevBuf::from_slice(kc).unwrap();
    let vd = DevBuf::from_slice(vc).unwrap();
    let recs = rows * KVH * fmt.record_bytes();
    let mut nk = DevBuf::zeroed(recs).unwrap();
    let mut nv = DevBuf::zeroed(recs).unwrap();
    let knd = DevBuf::from_slice(node_k).unwrap();
    let vnd = DevBuf::from_slice(node_v).unwrap();
    mg::node_write(&knd, &vnd, &mut nk, &mut nv, rows, KVH, fmt, st).unwrap();
    let mut part = DevBuf::zeroed(mg::attn_split_scratch_bytes(rows, HEADS)).unwrap();
    let mut out = DevBuf::zeroed(rows * HEADS * HD * 2).unwrap();
    let max_pos = if max_pos_hint > 0 { max_pos_hint as usize } else { pos.iter().copied().max().unwrap_or(0) as usize };
    mg::attn_decode_tree(
        &qd,
        Some(&gd),
        &sd,
        &pd,
        &bd,
        &ptd,
        path_stride,
        &nk,
        &nv,
        &td,
        &kd,
        &vd,
        &mut part,
        &mut out,
        rows,
        HEADS,
        KVH,
        window,
        ring_pages,
        fmt,
        max_pages,
        scale,
        max_pos,
        st,
    )
    .unwrap();
    st.sync().unwrap();
    let mut got = vec![0u16; rows * HEADS * HD];
    out.download(&mut got).unwrap();
    let _ = (tokens_k, tokens_v);
    got
}

/// One row's chain decode over a mirror of `prefix_cache` with the row's root-path K/V written at `base..=row_pos`.
#[allow(clippy::too_many_arguments)]
fn chain_row(
    st: &Stream,
    q_row: &[u16],
    gate_row: &[u16],
    path_k: &[u16],
    path_v: &[u16],
    slot: i32,
    base: i32,
    row_pos: i32,
    table: &[i32],
    prefix_k: &[u8],
    prefix_v: &[u8],
    window: usize,
    ring_pages: usize,
    fmt: KvFmt,
    max_pages: usize,
    scale: f32,
) -> (Vec<u16>, Vec<u8>, Vec<u8>) {
    let n = (row_pos - base + 1) as usize;
    let mut kc = prefix_k.to_vec();
    let mut vc = prefix_v.to_vec();
    // write the chain rows into the mirror cache (positions base..=row_pos)
    {
        let kd = DevBuf::from_slice(path_k).unwrap();
        let vd = DevBuf::from_slice(path_v).unwrap();
        let sd = DevBuf::from_slice(&vec![slot; n]).unwrap();
        let pd: Vec<i32> = (base..=row_pos).collect();
        let pdd = DevBuf::from_slice(&pd).unwrap();
        let td = DevBuf::from_slice(table).unwrap();
        let mut kcd = DevBuf::from_slice(prefix_k).unwrap();
        let mut vcd = DevBuf::from_slice(prefix_v).unwrap();
        mg::kv_write(&kd, &vd, &sd, &pdd, &td, &mut kcd, &mut vcd, n, KVH, max_pages, fmt, ring_pages, &st).unwrap();
        st.sync().unwrap();
        kcd.download(&mut kc).unwrap();
        vcd.download(&mut vc).unwrap();
    }
    let qd = DevBuf::from_slice(q_row).unwrap();
    let gd = DevBuf::from_slice(gate_row).unwrap();
    let sd = DevBuf::from_slice(&[slot]).unwrap();
    let pd = DevBuf::from_slice(&[row_pos]).unwrap();
    let td = DevBuf::from_slice(table).unwrap();
    let kd = DevBuf::from_slice(&kc).unwrap();
    let vd = DevBuf::from_slice(&vc).unwrap();
    let mut part = DevBuf::zeroed(mg::attn_split_scratch_bytes(1, HEADS)).unwrap();
    let mut out = DevBuf::zeroed(HEADS * HD * 2).unwrap();
    mg::attn_decode(
        &qd,
        Some(&gd),
        &sd,
        &pd,
        &td,
        &kd,
        &vd,
        &mut part,
        &mut out,
        1,
        HEADS,
        KVH,
        window,
        ring_pages,
        fmt,
        max_pages,
        scale,
        st,
    )
    .unwrap();
    st.sync().unwrap();
    let mut got = vec![0u16; HEADS * HD];
    out.download(&mut got).unwrap();
    (got, kc, vc)
}

/// `gb_exl3_rotate_in` on a bf16 input (`x_dtype = 1`), the unfused reference for [`mg::attn_decode_tree_rot_in`].
#[cfg(not(gb_no_cuda))]
unsafe fn rotate_in_bf16(
    x: *const core::ffi::c_void,
    suh: *const core::ffi::c_void,
    xh: *mut core::ffi::c_void,
    rows: usize,
    k: usize,
    st: &Stream,
) {
    extern "C" {
        fn gb_exl3_rotate_in(
            x: *const core::ffi::c_void,
            x_dtype: i32,
            suh: *const core::ffi::c_void,
            xh: *mut core::ffi::c_void,
            m: i32,
            k: i32,
            stream: *mut core::ffi::c_void,
        ) -> i32;
    }
    let rc = gb_exl3_rotate_in(x, 1, suh, xh, rows as i32, k as i32, st.raw());
    assert_eq!(rc, 0, "gb_exl3_rotate_in failed with {rc}");
}

#[cfg(gb_no_cuda)]
unsafe fn rotate_in_bf16(
    _x: *const core::ffi::c_void,
    _suh: *const core::ffi::c_void,
    _xh: *mut core::ffi::c_void,
    _rows: usize,
    _k: usize,
    _st: &Stream,
) {
    unreachable!("no CUDA device in the stub build")
}

/// `mg::attn_decode_tree_rot_in` is bit-identical to `mg::attn_decode_tree` followed by `gb_exl3_rotate_in` on the bf16
/// attention output (the tree split pass + the fused reduce/rotate-in kernel), across single-slice and multi-slice grids
/// and the bf16/q4 records.
#[test]
fn gpu_tree_rot_in_is_bit_identical_to_unfused_reduce_and_rotate_in() {
    let Some(st) = gpu_stream() else { return };
    let scale = 3.87f32 / 128f32.sqrt();
    const SV: [u16; 16] = [
        0x3C00, 0xBC00, 0x3800, 0xB800, 0x3400, 0x3E00, 0x4200, 0x4000, 0xC200, 0x2000, 0x2C00, 0x3000, 0x3600, 0x3A00, 0x3C80,
        0xBC80,
    ];
    for (label, fmt, window, ring_pages, max_pages, base, max_pos_hint, seed) in [
        ("global-bf16-single", KvFmt::Bf16, 0usize, 0usize, 2usize, 40i32, 255usize, 0x1101u64),
        ("global-bf16-exact", KvFmt::Bf16, 0, 0, 2, 40, 47, 0x1102),
        ("global-q4-multi", KvFmt::Q4, 0, 0, 8, 1200, 1200, 0x1103),
        ("swa-bf16-multi", KvFmt::Bf16, 2048, 5, 5, 300, 320, 0x1104),
        ("swa-bf16-single-row", KvFmt::Bf16, 2048, 5, 5, 20, 255, 0x1105),
    ] {
        let mut rng = Lcg(seed);
        let table: Vec<i32> = (0..max_pages as i32).collect();
        let cache_bytes = max_pages * PAGE * KVH * fmt.record_bytes();
        let mut kc = vec![0u8; cache_bytes];
        let mut vc = vec![0u8; cache_bytes];
        {
            let td = DevBuf::from_slice(&table).unwrap();
            let n = base as usize;
            let k = rng.bf16s(n * KVH * HD, 1.0);
            let v = rng.bf16s(n * KVH * HD, 1.0);
            let kd = DevBuf::from_slice(&k).unwrap();
            let vd = DevBuf::from_slice(&v).unwrap();
            let sd = DevBuf::from_slice(&vec![0i32; n]).unwrap();
            let pd: Vec<i32> = (0..base).collect();
            let pdd = DevBuf::from_slice(&pd).unwrap();
            let mut kcd = DevBuf::zeroed(cache_bytes).unwrap();
            let mut vcd = DevBuf::zeroed(cache_bytes).unwrap();
            mg::kv_write(&kd, &vd, &sd, &pdd, &td, &mut kcd, &mut vcd, n, KVH, max_pages, fmt, ring_pages, &st).unwrap();
            st.sync().unwrap();
            kcd.download(&mut kc).unwrap();
            vcd.download(&mut vc).unwrap();
        }
        let par: Vec<i32> = vec![-1, 0, 0, 1, 1, 3, 2, 5];
        let rows = par.len();
        let mut depth = vec![0i32; rows];
        for i in 1..rows {
            depth[i] = depth[par[i] as usize] + 1;
        }
        let pos: Vec<i32> = depth.iter().map(|&d| base + d).collect();
        let slots = vec![0i32; rows];
        let row_base = vec![base; rows];
        let mut paths: Vec<Vec<i32>> = Vec::new();
        for i in 0..rows {
            let mut p = Vec::new();
            let mut cur = i as i32;
            while cur >= 0 {
                p.push(cur);
                cur = par[cur as usize];
            }
            p.reverse();
            paths.push(p);
        }
        let stride = 8usize;
        let mut pt = vec![-1i32; rows * stride];
        for (r, p) in paths.iter().enumerate() {
            for (l, &v) in p.iter().enumerate() {
                pt[r * stride + l] = v;
            }
        }
        let q = rng.bf16s(rows * HEADS * HD, 1.0);
        let gate = rng.bf16s(rows * HEADS * HD, 4.0);
        let node_k = rng.bf16s(rows * KVH * HD, 1.0);
        let node_v = rng.bf16s(rows * KVH * HD, 1.0);
        let suh: Vec<u16> = (0..HEADS * HD).map(|i| SV[((i * 7) ^ (i >> 3)) % SV.len()]).collect();
        let qd = DevBuf::from_slice(&q).unwrap();
        let gd = DevBuf::from_slice(&gate).unwrap();
        let sd = DevBuf::from_slice(&slots).unwrap();
        let pd = DevBuf::from_slice(&pos).unwrap();
        let bd = DevBuf::from_slice(&row_base).unwrap();
        let ptd = DevBuf::from_slice(&pt).unwrap();
        let td = DevBuf::from_slice(&table).unwrap();
        let kd = DevBuf::from_slice(&kc).unwrap();
        let vd = DevBuf::from_slice(&vc).unwrap();
        let suhd = DevBuf::from_slice(&suh).unwrap();
        let knd = DevBuf::from_slice(&node_k).unwrap();
        let vnd = DevBuf::from_slice(&node_v).unwrap();
        let mut nk = DevBuf::zeroed(rows * KVH * fmt.record_bytes()).unwrap();
        let mut nv = DevBuf::zeroed(rows * KVH * fmt.record_bytes()).unwrap();
        mg::node_write(&knd, &vnd, &mut nk, &mut nv, rows, KVH, fmt, &st).unwrap();
        // Unfused reference: tree attention to bf16, then EXL3 rotate-in.
        let mut part = DevBuf::zeroed(mg::attn_split_scratch_bytes(rows, HEADS)).unwrap();
        let mut out = DevBuf::zeroed(rows * HEADS * HD * 2).unwrap();
        mg::attn_decode_tree(
            &qd,
            Some(&gd),
            &sd,
            &pd,
            &bd,
            &ptd,
            stride,
            &nk,
            &nv,
            &td,
            &kd,
            &vd,
            &mut part,
            &mut out,
            rows,
            HEADS,
            KVH,
            window,
            ring_pages,
            fmt,
            max_pages,
            scale,
            max_pos_hint,
            &st,
        )
        .unwrap();
        let xh_ref = DevBuf::zeroed(rows * HEADS * HD * 2).unwrap();
        unsafe { rotate_in_bf16(out.ptr(), suhd.ptr(), xh_ref.ptr(), rows, HEADS * HD, &st) };
        // Fused wrapper.
        let mut part2 = DevBuf::zeroed(mg::attn_split_scratch_bytes(rows, HEADS)).unwrap();
        let mut xh = DevBuf::zeroed(rows * HEADS * HD * 2).unwrap();
        mg::attn_decode_tree_rot_in(
            &qd,
            Some(&gd),
            &suhd,
            &sd,
            &pd,
            &bd,
            &ptd,
            stride,
            &nk,
            &nv,
            &td,
            &kd,
            &vd,
            &mut part2,
            &mut xh,
            rows,
            HEADS,
            KVH,
            window,
            ring_pages,
            fmt,
            max_pages,
            scale,
            max_pos_hint,
            &st,
        )
        .unwrap();
        st.sync().unwrap();
        let (mut a, mut b) = (vec![0u16; rows * HEADS * HD], vec![0u16; rows * HEADS * HD]);
        xh.download(&mut a).unwrap();
        xh_ref.download(&mut b).unwrap();
        let bad = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
        assert_eq!(bad, 0, "{label}: attn_decode_tree_rot_in differs from tree attention + rotate_in on {bad} of {}", a.len());
    }
}

#[test]
fn gpu_tree_rows_equal_their_root_path_chains_and_commit_matches() {
    let Some(st) = gpu_stream() else { return };
    let scale = 3.87f32 / 128f32.sqrt();
    let mut rng = Lcg(0x7ee5_1234);

    for (label, fmt, window, ring_pages, max_pages, base0, base1) in [
        ("global-q4", KvFmt::Q4, 0usize, 0usize, 8usize, 1100i32, 300i32),
        ("swa-bf16", KvFmt::Bf16, 1024usize, 5usize, 5usize, 1400i32, 200i32),
    ] {
        let n_slots = 2usize;
        // Block tables: slot s maps its page indices to distinct physical pages.
        let mut table = vec![0i32; n_slots * max_pages];
        for s in 0..n_slots {
            for p in 0..max_pages {
                table[s * max_pages + p] = (s * max_pages + p) as i32;
            }
        }
        let cache_bytes = n_slots * max_pages * PAGE * KVH * fmt.record_bytes();
        // Prefix caches: each slot's committed tokens 0..base-1 written through the same kv_write the model uses.
        let mut prefix_k0 = vec![0u8; cache_bytes];
        let mut prefix_v0 = vec![0u8; cache_bytes];
        let mut prefix_k1 = vec![0u8; cache_bytes];
        let mut prefix_v1 = vec![0u8; cache_bytes];
        {
            let td = DevBuf::from_slice(&table).unwrap();
            for (slot, base) in [(0usize, base0), (1usize, base1)] {
                let n = base as usize;
                let k = rng.bf16s(n * KVH * HD, 1.0);
                let v = rng.bf16s(n * KVH * HD, 1.0);
                let kd = DevBuf::from_slice(&k).unwrap();
                let vd = DevBuf::from_slice(&v).unwrap();
                let sd = DevBuf::from_slice(&vec![slot as i32; n]).unwrap();
                let pd: Vec<i32> = (0..base).collect();
                let pdd = DevBuf::from_slice(&pd).unwrap();
                let mut kcd = DevBuf::zeroed(cache_bytes).unwrap();
                let mut vcd = DevBuf::zeroed(cache_bytes).unwrap();
                mg::kv_write(&kd, &vd, &sd, &pdd, &td, &mut kcd, &mut vcd, n, KVH, max_pages, fmt, ring_pages, &st).unwrap();
                st.sync().unwrap();
                if slot == 0 {
                    kcd.download(&mut prefix_k0).unwrap();
                    vcd.download(&mut prefix_v0).unwrap();
                } else {
                    kcd.download(&mut prefix_k1).unwrap();
                    vcd.download(&mut prefix_v1).unwrap();
                }
            }
        }
        // Two trees in one window: slot 0 has 8 rows (root + 7 nodes, depth up to 3), slot 1 has 4 rows (depth 2).
        let parents: Vec<Vec<i32>> = vec![vec![-1, 0, 0, 1, 1, 3, 2, 5], vec![-1, 0, 0, 1]];
        let bases = [base0, base1];
        let slots_of = [0usize, 1usize];
        let mut pos: Vec<i32> = Vec::new();
        let mut depth: Vec<i32> = Vec::new();
        let mut slots: Vec<i32> = Vec::new();
        let mut base: Vec<i32> = Vec::new();
        let mut paths: Vec<Vec<i32>> = Vec::new();
        let mut offs = Vec::new();
        for (t, par) in parents.iter().enumerate() {
            let row0 = pos.len() as i32;
            offs.push(row0);
            let mut d = vec![0i32; par.len()];
            for i in 1..par.len() {
                d[i] = d[par[i] as usize] + 1;
            }
            for i in 0..par.len() {
                depth.push(d[i]);
                pos.push(bases[t] + d[i]);
                slots.push(slots_of[t] as i32);
                base.push(bases[t]);
                let mut pth = Vec::new();
                let mut cur = i as i32;
                while cur >= 0 {
                    pth.push(row0 + cur);
                    cur = par[cur as usize];
                }
                pth.reverse();
                paths.push(pth);
            }
        }
        let rows = pos.len();
        let stride = 8usize;
        let q = rng.bf16s(rows * HEADS * HD, 1.0);
        let gate = rng.bf16s(rows * HEADS * HD, 4.0);
        let node_k = rng.bf16s(rows * KVH * HD, 1.0);
        let node_v = rng.bf16s(rows * KVH * HD, 1.0);
        // Combine the two slots' prefix caches into one cache image.
        let mut kc = vec![0u8; cache_bytes];
        let mut vc = vec![0u8; cache_bytes];
        kc[..prefix_k0.len().min(cache_bytes)].copy_from_slice(&prefix_k0[..prefix_k0.len().min(cache_bytes)]);
        vc[..prefix_v0.len().min(cache_bytes)].copy_from_slice(&prefix_v0[..prefix_v0.len().min(cache_bytes)]);
        let _ = (&prefix_k1, &prefix_v1, &kc, &vc);
        // Build the combined cache from both prefix images: slot 0's pages first, then slot 1's.
        let page_bytes = fmt.page_bytes(KVH);
        for p in 0..max_pages {
            kc[(0 * max_pages + p) * page_bytes..(0 * max_pages + p + 1) * page_bytes]
                .copy_from_slice(&prefix_k0[(0 * max_pages + p) * page_bytes..(0 * max_pages + p + 1) * page_bytes]);
            vc[(0 * max_pages + p) * page_bytes..(0 * max_pages + p + 1) * page_bytes]
                .copy_from_slice(&prefix_v0[(0 * max_pages + p) * page_bytes..(0 * max_pages + p + 1) * page_bytes]);
            kc[(1 * max_pages + p) * page_bytes..(1 * max_pages + p + 1) * page_bytes]
                .copy_from_slice(&prefix_k1[(1 * max_pages + p) * page_bytes..(1 * max_pages + p + 1) * page_bytes]);
            vc[(1 * max_pages + p) * page_bytes..(1 * max_pages + p + 1) * page_bytes]
                .copy_from_slice(&prefix_v1[(1 * max_pages + p) * page_bytes..(1 * max_pages + p + 1) * page_bytes]);
        }
        let got = tree_kv(
            &st,
            &q,
            &gate,
            &[],
            &[],
            &slots,
            &pos,
            &base,
            &paths,
            stride,
            &node_k,
            &node_v,
            &table,
            &kc,
            &vc,
            window,
            ring_pages,
            fmt,
            max_pages,
            scale,
            0,
        );
        // Every row must equal the chain decode of its own root path over a mirror cache with that path written.
        for r in 0..rows {
            let slot = slots[r] as usize;
            let (pk, pv) = if slot == 0 { (&prefix_k0, &prefix_v0) } else { (&prefix_k1, &prefix_v1) };
            // path_k/path_v: the root-path rows' node K/V, oldest (root) first
            let mut path_k: Vec<u16> = Vec::new();
            let mut path_v: Vec<u16> = Vec::new();
            for &g in &paths[r] {
                let g = g as usize;
                path_k.extend_from_slice(&node_k[g * KVH * HD..(g + 1) * KVH * HD]);
                path_v.extend_from_slice(&node_v[g * KVH * HD..(g + 1) * KVH * HD]);
            }
            let (want, _, _) = chain_row(
                &st,
                &q[r * HEADS * HD..(r + 1) * HEADS * HD],
                &gate[r * HEADS * HD..(r + 1) * HEADS * HD],
                &path_k,
                &path_v,
                slot as i32,
                base[r],
                pos[r],
                &table,
                pk,
                pv,
                window,
                ring_pages,
                fmt,
                max_pages,
                scale,
            );
            let got_row = &got[r * HEADS * HD..(r + 1) * HEADS * HD];
            let mut bad = 0usize;
            let mut maxdiff = 0.0f32;
            for (i, (&a, &b)) in got_row.iter().zip(want.iter()).enumerate() {
                if a != b {
                    bad += 1;
                    let d = (bf16_to_f32(a) - bf16_to_f32(b)).abs();
                    if d > maxdiff {
                        maxdiff = d;
                    }
                    let _ = i;
                }
            }
            assert_eq!(
                bad, 0,
                "{label}: tree row {r} (slot {slot}, pos {}, depth {}, path {:?}) differs from its root-path chain decode: {bad} of {} bits, max diff {maxdiff}",
                pos[r], depth[r], paths[r], HEADS * HD
            );
        }
        // Commit of an accepted root path (slot 0: [0, 1, 3, 5]; slot 1: [8, 9, 10]) leaves cache bytes identical to
        // writing that path serially.
        for (slot, par, row0, acc) in
            [(0usize, &parents[0], offs[0], vec![0usize, 1, 3, 5]), (1usize, &parents[1], offs[1], vec![0usize, 1, 2])]
        {
            let _ = par;
            let global: Vec<usize> = acc.iter().map(|&r| (row0 as usize) + r).collect();
            let n = global.len();
            let src: Vec<i32> = global.iter().map(|&g| g as i32).collect();
            let svec = vec![slot as i32; n];
            let pvec: Vec<i32> = (0..n).map(|i| bases[slot] + i as i32).collect();
            let node_rec = rows * KVH * fmt.record_bytes();
            let mut nk = DevBuf::zeroed(node_rec).unwrap();
            let mut nv = DevBuf::zeroed(node_rec).unwrap();
            let knd = DevBuf::from_slice(&node_k).unwrap();
            let vnd = DevBuf::from_slice(&node_v).unwrap();
            mg::node_write(&knd, &vnd, &mut nk, &mut nv, rows, KVH, fmt, &st).unwrap();
            let srd = DevBuf::from_slice(&src).unwrap();
            let sd = DevBuf::from_slice(&svec).unwrap();
            let pd = DevBuf::from_slice(&pvec).unwrap();
            let td = DevBuf::from_slice(&table).unwrap();
            let mut kcom = DevBuf::from_slice(&kc).unwrap();
            let mut vcom = DevBuf::from_slice(&vc).unwrap();
            mg::kv_write_rows(&nk, &nv, &srd, &sd, &pd, &td, &mut kcom, &mut vcom, n, KVH, max_pages, fmt, ring_pages, &st)
                .unwrap();
            st.sync().unwrap();
            let mut k_out = vec![0u8; cache_bytes];
            let mut v_out = vec![0u8; cache_bytes];
            kcom.download(&mut k_out).unwrap();
            vcom.download(&mut v_out).unwrap();
            // Serial reference: mirror of the combined cache with the accepted path written by kv_write.
            let mut k_ref = kc.clone();
            let mut v_ref = vc.clone();
            {
                let mut pk: Vec<u16> = Vec::new();
                let mut pv: Vec<u16> = Vec::new();
                for &g in &global {
                    pk.extend_from_slice(&node_k[g * KVH * HD..(g + 1) * KVH * HD]);
                    pv.extend_from_slice(&node_v[g * KVH * HD..(g + 1) * KVH * HD]);
                }
                let kd = DevBuf::from_slice(&pk).unwrap();
                let vd = DevBuf::from_slice(&pv).unwrap();
                let sd = DevBuf::from_slice(&svec).unwrap();
                let pd = DevBuf::from_slice(&pvec).unwrap();
                let td = DevBuf::from_slice(&table).unwrap();
                let mut kcd = DevBuf::from_slice(&k_ref).unwrap();
                let mut vcd = DevBuf::from_slice(&v_ref).unwrap();
                mg::kv_write(&kd, &vd, &sd, &pd, &td, &mut kcd, &mut vcd, n, KVH, max_pages, fmt, ring_pages, &st).unwrap();
                st.sync().unwrap();
                kcd.download(&mut k_ref).unwrap();
                vcd.download(&mut v_ref).unwrap();
            }
            assert_eq!(k_out, k_ref, "{label}: slot {slot} committed node K bytes differ from serial kv_write");
            assert_eq!(v_out, v_ref, "{label}: slot {slot} committed node V bytes differ from serial kv_write");
        }
    }
}

/// A wide tree (24 rows: the anchor plus 23 nodes, depth up to 5, so the tree attention takes its `B = 16` block shape)
/// must be bit-identical to each row's root-path chain decode for both the exact round `max_pos` and the constant
/// capture-safe bound (`max_ctx - 1`) the graphed tree window passes. The graphed trunk bounds the tree split grid by a
/// constant so one captured graph serves every round's advancing positions; the extra grid slices must be bit-neutral.
#[test]
fn gpu_wide_tree_rows_and_constant_max_pos_bound_are_bit_exact() {
    let Some(st) = gpu_stream() else { return };
    let scale = 3.87f32 / 128f32.sqrt();
    let mut rng = Lcg(0x0bad_c0de_2468);
    for (label, fmt, window, ring_pages, max_pages, base) in
        [("global-q4", KvFmt::Q4, 0usize, 0usize, 8usize, 1500i32), ("swa-bf16", KvFmt::Bf16, 1024usize, 5usize, 5usize, 1400i32)]
    {
        let table: Vec<i32> = (0..max_pages as i32).collect();
        let cache_bytes = max_pages * PAGE * KVH * fmt.record_bytes();
        // prefix cache for the single slot
        let n = base as usize;
        let pk_vals = rng.bf16s(n * KVH * HD, 1.0);
        let pv_vals = rng.bf16s(n * KVH * HD, 1.0);
        let mut prefix_k = vec![0u8; cache_bytes];
        let mut prefix_v = vec![0u8; cache_bytes];
        {
            let kd = DevBuf::from_slice(&pk_vals).unwrap();
            let vd = DevBuf::from_slice(&pv_vals).unwrap();
            let sd = DevBuf::from_slice(&vec![0i32; n]).unwrap();
            let pd: Vec<i32> = (0..base).collect();
            let pdd = DevBuf::from_slice(&pd).unwrap();
            let td = DevBuf::from_slice(&table).unwrap();
            let mut kcd = DevBuf::zeroed(cache_bytes).unwrap();
            let mut vcd = DevBuf::zeroed(cache_bytes).unwrap();
            mg::kv_write(&kd, &vd, &sd, &pdd, &td, &mut kcd, &mut vcd, n, KVH, max_pages, fmt, ring_pages, &st).unwrap();
            st.sync().unwrap();
            kcd.download(&mut prefix_k).unwrap();
            vcd.download(&mut prefix_v).unwrap();
        }
        // 24-row tree: root 0, node i's parent is (i - 1) / 2, so depth <= 5 and siblings share logical positions.
        let rows = 24usize;
        let parents: Vec<i32> = (0..rows as i32).map(|i| if i == 0 { -1 } else { (i - 1) / 2 }).collect();
        let mut depth = vec![0i32; rows];
        for i in 1..rows {
            depth[i] = depth[parents[i] as usize] + 1;
        }
        let pos: Vec<i32> = depth.iter().map(|&d| base + d).collect();
        let slots = vec![0i32; rows];
        let basev = vec![base; rows];
        let paths: Vec<Vec<i32>> = (0..rows)
            .map(|i| {
                let mut pth = Vec::new();
                let mut cur = i as i32;
                while cur >= 0 {
                    pth.push(cur);
                    cur = parents[cur as usize];
                }
                pth.reverse();
                pth
            })
            .collect();
        let q = rng.bf16s(rows * HEADS * HD, 1.0);
        let gate = rng.bf16s(rows * HEADS * HD, 4.0);
        let node_k = rng.bf16s(rows * KVH * HD, 1.0);
        let node_v = rng.bf16s(rows * KVH * HD, 1.0);
        for hint in [0i32, 262_143] {
            let got = tree_kv(
                &st,
                &q,
                &gate,
                &[],
                &[],
                &slots,
                &pos,
                &basev,
                &paths,
                8,
                &node_k,
                &node_v,
                &table,
                &prefix_k,
                &prefix_v,
                window,
                ring_pages,
                fmt,
                max_pages,
                scale,
                hint,
            );
            for r in 0..rows {
                let mut path_k: Vec<u16> = Vec::new();
                let mut path_v: Vec<u16> = Vec::new();
                for &g in &paths[r] {
                    let g = g as usize;
                    path_k.extend_from_slice(&node_k[g * KVH * HD..(g + 1) * KVH * HD]);
                    path_v.extend_from_slice(&node_v[g * KVH * HD..(g + 1) * KVH * HD]);
                }
                let (want, _, _) = chain_row(
                    &st,
                    &q[r * HEADS * HD..(r + 1) * HEADS * HD],
                    &gate[r * HEADS * HD..(r + 1) * HEADS * HD],
                    &path_k,
                    &path_v,
                    0,
                    basev[r],
                    pos[r],
                    &table,
                    &prefix_k,
                    &prefix_v,
                    window,
                    ring_pages,
                    fmt,
                    max_pages,
                    scale,
                );
                let got_row = &got[r * HEADS * HD..(r + 1) * HEADS * HD];
                let bad = got_row.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
                assert_eq!(
                bad, 0,
                "{label}: wide tree row {r} (pos {}, depth {}, hint {hint}, len {}) differs from its chain decode: {bad} bits",
                pos[r], depth[r], paths[r].len()
            );
            }
        }
    }
}
