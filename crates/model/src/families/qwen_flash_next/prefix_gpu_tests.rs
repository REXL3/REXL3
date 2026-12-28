//! Real-pack proof that a snapshot captured INSIDE a chunk (`chunk_plan`, `CutSink`) holds the bytes of the snapshot a slice
//! ending at the cut captures (`slice_end`, `capture`), and that the chunk's own result is unchanged. Run only on an idle GPU
//! box: `REXL3_FLASH_NEXT_DIR` (the target pack) and, for the DFlash2 arm, `REXL3_FN_DRAFT_DIR`; `--ignored --test-threads=1`.
//!
//! What is compared, per cut, between the two ways of taking it:
//! * the arena slot's trunk region, every byte: 36 x (GDN `S`, conv history), the PLE ring, every QSA raw-key ring;
//! * the snapshot's bookkeeping (`Meta`: length, MTP progress, the draft window's start);
//! * the trunk's stack row before the cut, from which the resumed slot's MTP head writes its row at the cut;
//! * the draft window's rows `lo..len` of every draft layer, K and V;
//! * the K and V rows and the complete pooled-key groups before the cut of every page the handle holds, every layer.
//!
//! Regions a snapshot never wrote (the arena is not zeroed) are not compared: a draft window's rows past `len - lo`. Besides the
//! snapshots: the prompt's last-row candidates and the slot's final state (the MTP head's rows and pooled keys included) are compared
//! between the two runs, and a restore from every in-chunk snapshot followed by the rest of the prompt gives the cold candidates and state.
use super::*;
use crate::families::qwen_flash_next::model::ModelOptions;
use gb_cuda::dflash2::DraftCtxLayout;
use std::path::PathBuf;

fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h = (*h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
}

fn bytes_of(buf: &DevBuf, off: usize, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    buf.download_range(off, &mut v).unwrap();
    v
}

/// Everything a snapshot holds, read back from the device.
#[derive(PartialEq, Eq, Debug)]
struct Dump {
    len: usize,
    meta: Meta,
    trunk: Vec<u8>,
    mtp_stack: Vec<u8>,
    draft: Vec<u8>,
    /// FNV-1a of the handle's pages: K and V rows and the complete pooled groups before the cut, every layer.
    pages: u64,
}

fn dump(m: &mut FlashNextModel, a: &SnapshotArena, c: &Captured) -> Dump {
    m.flush().unwrap();
    m.stream.sync().unwrap();
    let lay = a.layout;
    let meta = a.slots.meta[c.handle.snap as usize].expect("a captured snapshot has its bookkeeping");
    let base = c.handle.snap as usize * lay.bytes();
    let trunk = bytes_of(&a.data, base, lay.mtp_at());
    let mtp_stack = match meta.mtp_done {
        true => bytes_of(&a.data, base + lay.mtp_at(), lay.mtp_stack),
        false => Vec::new(),
    };
    let mut draft = Vec::new();
    if let Some(lo) = meta.draft_lo {
        let row = m.cfg.member.draft_geom().ring_row_bytes();
        let at = c.handle.snap as usize * DraftCtxLayout::WINDOW * row;
        for (k, v) in a.draft_k.iter().zip(&a.draft_v) {
            draft.extend(bytes_of(k, at, (c.len - lo) * row));
            draft.extend(bytes_of(v, at, (c.len - lo) * row));
        }
    }
    let mut pages = 0xcbf2_9ce4_8422_2325u64;
    let n_trunk = m.kv.len();
    for (i, kv) in m.kv.iter().chain(m.mtp_kv.iter()).enumerate() {
        let row = kv.block_bytes() / BLOCK_TOKENS;
        // the MTP layer is one position ahead: its row at an unaligned cut is in the handle's last page too
        let rows = c.len + usize::from(i == n_trunk && meta.mtp_done && c.len % BLOCK_TOKENS != 0);
        for (p, &page) in c.handle.pages.iter().enumerate() {
            let n = rows.saturating_sub(p * BLOCK_TOKENS).min(BLOCK_TOKENS);
            fnv(&mut pages, &bytes_of(&kv.k, page as usize * kv.block_bytes(), n * row));
            fnv(&mut pages, &bytes_of(&kv.v, page as usize * kv.block_bytes(), n * row));
        }
    }
    let group = qsa::DK * 2;
    for (i, pool) in m.qsa_pool.iter().enumerate() {
        // the MTP layer's group `j` is complete once its position `4 j + 3` is written, one row later than the trunk's
        let rows = c.len + usize::from(i == n_trunk && meta.mtp_done);
        let groups = rows / qsa::CR;
        for (p, &page) in c.handle.pages.iter().enumerate() {
            let n = groups.saturating_sub(p * qsa::PAGE_BLOCKS).min(qsa::PAGE_BLOCKS);
            fnv(&mut pages, &bytes_of(pool, page as usize * qsa::PAGE_BLOCKS * group, n * group));
        }
    }
    Dump { len: c.len, meta, trunk, mtp_stack, draft, pages }
}

/// FNV-1a of `slot`'s recurrent state and rings as they are now, and of the MTP head's K and V rows and complete pooled keys of its
/// `total` positions.
fn state_hash(m: &mut FlashNextModel, a: &SnapshotArena, slot: usize, total: usize) -> u64 {
    m.flush().unwrap();
    m.stream.sync().unwrap();
    let lay = a.layout;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..lay.gdn_layers {
        fnv(&mut h, &bytes_of(&m.pools.s[i], slot * lay.s, lay.s));
        fnv(&mut h, &bytes_of(&m.pools.conv[i], slot * lay.conv, lay.conv));
    }
    fnv(&mut h, &bytes_of(&m.ple_ring, slot * lay.ple, lay.ple));
    for ring in &m.qsa_ring {
        fnv(&mut h, &bytes_of(ring, slot * lay.qsa_ring, lay.qsa_ring));
    }
    if let Some(kv) = &m.mtp_kv {
        assert_eq!(m.mtp_done.get(&slot), Some(&(total - 1)), "the head's progress at the prompt's end");
        let (row, group, pool) = (kv.block_bytes() / BLOCK_TOKENS, qsa::DK * 2, m.qsa_pool.last());
        for (p, &page) in m.kv_tab.blocks_of(slot).iter().enumerate() {
            let rows = total.saturating_sub(p * BLOCK_TOKENS).min(BLOCK_TOKENS);
            fnv(&mut h, &bytes_of(&kv.k, page as usize * kv.block_bytes(), rows * row));
            fnv(&mut h, &bytes_of(&kv.v, page as usize * kv.block_bytes(), rows * row));
            if let Some(pool) = pool {
                fnv(&mut h, &bytes_of(pool, page as usize * qsa::PAGE_BLOCKS * group, rows / qsa::CR * group));
            }
        }
    }
    h
}

struct Run {
    ends: Vec<usize>,
    captured: Vec<Captured>,
    row: (Vec<i32>, Vec<u32>),
    state: u64,
}

/// Prefill `prompt` from `done` in slot 0, slices on the grid of `chunk`, snapshots at `cuts`.
fn prefill(
    m: &mut FlashNextModel,
    a: &mut SnapshotArena,
    prompt: &[u32],
    mut done: usize,
    chunk: usize,
    cuts: &[usize],
    in_chunk: bool,
) -> Run {
    let (mut ends, mut captured, mut row) = (Vec::new(), Vec::new(), None);
    while done < prompt.len() {
        let req = SliceRequest { slot: 0, prompt, done, candidates: 8, cuts, chunk };
        let r = slice_with_cuts_as(m, a, req, in_chunk).unwrap();
        done = r.end;
        ends.push(r.end);
        captured.extend(r.captured);
        row = r.row;
    }
    let row = row.expect("the last slice gives the candidates");
    let state = state_hash(m, a, 0, prompt.len());
    Run { ends, captured, row: (row.ids, row.vals.iter().map(|v| v.to_bits()).collect()), state }
}

/// One prompt and its cuts, taken both ways and compared.
fn case(m: &mut FlashNextModel, a: &mut SnapshotArena, total: usize, chunk: usize, cuts: &[usize]) {
    let vocab = m.vocab_size() as u64;
    let prompt: Vec<u32> = (0..total).map(|i| ((i as u64 * 2_654_435_761 + total as u64) % (vocab - 16) + 8) as u32).collect();
    let grid = chunk.min(m.opts.prefill_rows);
    let free = a.free_count();

    // the reference: every cut ends a slice and is captured after it
    let two = prefill(m, a, &prompt, 0, chunk, cuts, false);
    assert!(cuts.iter().all(|c| two.ends.contains(c)), "{total}/{chunk}: the reference did not end a slice at every cut");
    let want: Vec<Dump> = two.captured.iter().map(|c| dump(m, a, c)).collect();
    assert_eq!(want.iter().map(|d| d.len).collect::<Vec<_>>(), cuts, "{total}/{chunk}: reference snapshots");
    for c in two.captured {
        release(m, a, c.handle).unwrap();
    }
    m.end_slot(0);

    // in the chunk: the slices are the grid's, whatever the cuts
    let one = prefill(m, a, &prompt, 0, chunk, cuts, true);
    let mut planned = Vec::new();
    while planned.last() != Some(&total) {
        planned.push(chunk_plan(planned.last().copied().unwrap_or(0), total, grid, cuts).0);
    }
    assert_eq!(one.ends, planned, "{total}/{chunk}: the slices are not the chunk plan's");
    assert!(one.ends.len() < two.ends.len(), "{total}/{chunk}: no cut was inside a chunk, the comparison would be vacuous");
    let got: Vec<Dump> = one.captured.iter().map(|c| dump(m, a, c)).collect();
    assert_eq!(got.len(), want.len(), "{total}/{chunk}: snapshots taken");
    for (g, w) in got.iter().zip(&want) {
        let tag = format!("prompt {total}, chunk {chunk}, cut {}", w.len);
        assert_eq!(g.meta, w.meta, "{tag}: bookkeeping");
        if let Some(at) = g.trunk.iter().zip(&w.trunk).position(|(x, y)| x != y) {
            panic!("{tag}: the trunk region differs first at byte {at} of {}", w.trunk.len());
        }
        assert!(g.mtp_stack == w.mtp_stack, "{tag}: the stack row before the cut differs");
        assert!(g.draft == w.draft, "{tag}: the draft window differs");
        assert_eq!(g.pages, w.pages, "{tag}: the pages' rows before the cut differ");
        assert_eq!(w.mtp_stack.is_empty(), m.mtp_kv.is_none(), "{tag}: the stack row is kept for a model with an MTP head");
        eprintln!(
            "identical: {tag} ({} trunk bytes, {} stack bytes, {} draft bytes, draft_lo {:?})",
            w.trunk.len(),
            w.mtp_stack.len(),
            w.draft.len(),
            w.meta.draft_lo
        );
    }
    assert_eq!(one.row, two.row, "{total}/{chunk}: the prompt's candidates changed");
    assert_eq!(one.state, two.state, "{total}/{chunk}: the slot's final state changed");

    // a hit on every in-chunk snapshot: restore, the rest of the prompt, the cold candidates and final state
    for c in &one.captured {
        restore(m, a, 0, &c.handle, c.len).unwrap();
        let hit = prefill(m, a, &prompt, c.len, chunk, &[], true);
        assert_eq!(hit.row, two.row, "prompt {total}, chunk {chunk}: a hit at {} differs from cold", c.len);
        assert_eq!(hit.state, two.state, "prompt {total}, chunk {chunk}: the state after a hit at {} differs from cold", c.len);
        m.end_slot(0);
    }
    for c in one.captured {
        release(m, a, c.handle).unwrap();
    }
    m.end_slot(0);
    assert_eq!(a.free_count(), free, "{total}/{chunk}: a snapshot slot leaked");
}

/// (prompt tokens, chunk grid, cuts). Page-aligned and not, 64-aligned and not, just above `min_cut`, one and two rows into a
/// chunk (shorter than the conv history), every residue of the pooling group, several in one chunk, on a chunk boundary, past
/// the dense attention range (2,048) and deep in a long prompt, more cuts in a chunk than it takes inside itself.
const CASES: &[(usize, usize, &[usize])] = &[
    (193, 4096, &[129]),
    (320, 4096, &[256]),
    (448, 4096, &[384]),
    (577, 4096, &[513]),
    (900, 4096, &[512, 836]),
    (1582, 1024, &[1024, 1518]),
    (1500, 1024, &[1025, 1026, 1027, 1436]),
    (3675, 1024, &[2048, 2304, 3611]),
    (3675, 4096, &[130, 255, 2047, 2049, 3611]),
    (6000, 4096, &[4873, 5936]),
    (6000, 512, &[4873, 5936]),
    (17000, 4096, &[8192, 12288, 16936]),
];

fn pack() -> Option<PathBuf> {
    let Some(dir) = std::env::var_os("REXL3_FLASH_NEXT_DIR") else {
        eprintln!("not run: REXL3_FLASH_NEXT_DIR needs an idle GPU box");
        return None;
    };
    assert!(gb_cuda::device_available(), "the snapshot comparison needs a CUDA device");
    Some(PathBuf::from(dir))
}

fn options() -> ModelOptions {
    ModelOptions { slots: 1, kv_pages: 160, max_context: 32_768, prefill_rows: 4096, warm: false, kv_fmt: QfnKvFmt::Bf16 }
}

fn arena(m: &mut FlashNextModel) -> SnapshotArena {
    let mtp = m.mtp_kv.is_some();
    let budget = CacheBudget {
        snapshot_slots: 6,
        page_blocks: 80,
        snapshot_bytes: snapshot_bytes_with(&m.cfg, mtp, m.has_dflash()),
        page_bytes: page_bytes(&m.cfg, mtp),
    };
    SnapshotArena::new(m, budget).unwrap()
}

#[test]
#[ignore]
fn real_pack_in_chunk_snapshot_bytes_equal_two_slice_with_the_mtp_head() {
    let Some(dir) = pack() else { return };
    let mut m = FlashNextModel::load_with(&dir, options(), true, None).unwrap();
    assert!(m.has_mtp() && m.captures_in_chunk(), "the pack needs its MTP head");
    let mut a = arena(&mut m);
    for &(total, chunk, cuts) in CASES {
        case(&mut m, &mut a, total, chunk, cuts);
    }
}

#[test]
#[ignore]
fn real_pack_in_chunk_snapshot_bytes_equal_two_slice_with_the_dflash2_draft() {
    let Some(dir) = pack() else { return };
    let Some(draft_dir) = std::env::var_os("REXL3_FN_DRAFT_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_FN_DRAFT_DIR is unset");
        return;
    };
    let opts = options();
    let mut m = FlashNextModel::load_with(&dir, opts, false, None).unwrap();
    let weights = crate::families::qwen_flash_next::weights::WeightMap::from_dir(&dir, &m.cfg).unwrap();
    let d = crate::families::qwen_flash_next::engine::load_draft(&draft_dir, &m.cfg, &weights, opts.slots, opts.prefill_rows, 0)
        .unwrap();
    m.enable_dflash(d.draft, d.weight_bytes, d.sub_head_bytes).unwrap();
    assert!(m.has_dflash() && m.captures_in_chunk());
    let mut a = arena(&mut m);
    for &(total, chunk, cuts) in CASES {
        case(&mut m, &mut a, total, chunk, cuts);
    }
}
