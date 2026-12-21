//! NemoChonk DSA sublayer entry point (`nck_dsa::sublayer`): the K/V and indexer-key writes, the selection and the attention of
//! one KV class in one call. Rejected drafts leave no trace, a mixed call (prefill chunk, decode row, draft rows of different
//! slots) equals the same rows one at a time, a `shared` sublayer equals a direct attention on the `full` sublayer's selection, and
//! two classes on one block table never touch each other's pages. The kernels themselves are tested in `nck_index` / `nck_attn`.
#![cfg(not(gb_no_cuda))]

mod common;

use common::Rng;
use gb_cuda::nck_dsa::*;
use gb_cuda::num::f32_to_bf16;
use gb_cuda::{device_available, DevBuf, Stream};

macro_rules! need_gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
    };
}

const MAX_CONTEXT: usize = 4096;
const SLOTS: usize = 3;
const EPS: f32 = 1e-6;
const OUT: usize = NQ * HD;

fn dev<T: Copy>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}
fn bf(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}

/// One row's projections, a function of (slot, position, salt) only, so a row has the same inputs in any grouping of calls.
struct RowIn {
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
    ik: Vec<u16>,
    iw: Vec<u16>,
    iq: Vec<u16>,
}

fn row_in(slot: usize, pos: usize, salt: u64) -> RowIn {
    let mut rng = Rng(0x5eed ^ (slot as u64) << 40 ^ (pos as u64) << 8 ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let amp = [0.3f32, 2.0, 9.0][pos % 3];
    RowIn {
        q: bf(&rng.vec(NQ * HD, -amp, amp)),
        k: bf(&rng.vec(HD, -amp, amp)),
        v: bf(&rng.vec(HD, -amp, amp)),
        ik: bf(&rng.vec(ID, -4.0, 4.0)),
        iw: bf(&rng.vec(IH, -2.0, 2.0)),
        iq: bf(&rng.vec(IH * ID, -3.0, 3.0)),
    }
}

/// A KV class's page memory (zeroed), as many pages as the shared table addresses.
struct Class {
    kv: DevBuf,
    ik: Option<DevBuf>,
}

impl Class {
    fn new(n_pages: usize, own_indexer: bool) -> Self {
        Self {
            kv: DevBuf::zeroed(n_pages * KV_PAGE_BYTES).unwrap(),
            ik: own_indexer.then(|| DevBuf::zeroed(n_pages * IK_PAGE_BYTES).unwrap()),
        }
    }
}

/// The scrambled block table every class shares, and its page count.
fn table(rng: &mut Rng) -> (BlockTable, usize) {
    let max_blocks = MAX_CONTEXT.div_ceil(PAGE);
    let n = SLOTS * max_blocks;
    let mut ids: Vec<i32> = (0..n as i32).collect();
    for i in (1..n).rev() {
        ids.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
    (BlockTable::from_host(&ids, max_blocks).unwrap(), n)
}

struct Norm {
    w: DevBuf,
    b: DevBuf,
}

fn norm(rng: &mut Rng) -> Norm {
    Norm { w: dev(&rng.vec(ID, 0.5, 1.5)), b: dev(&rng.vec(ID, -0.1, 0.1)) }
}

/// What a call gives: per row the output (bf16 bits) and, with an own selection, its list.
struct Got {
    out: Vec<Vec<u16>>,
    sel: Vec<Vec<i32>>,
}

/// One `sublayer` call for `rows` = (slot, position, salt). `shared` takes a selection instead of running the class's indexer.
fn call(
    st: &Stream,
    c: &mut Class,
    t: &BlockTable,
    nm: &Norm,
    rows: &[(usize, usize, u64)],
    shared: Option<&DsaSelection>,
    sel_out: &mut DsaSelection,
) -> Got {
    let n = rows.len();
    let ins: Vec<RowIn> = rows.iter().map(|&(s, p, x)| row_in(s, p, x)).collect();
    let cat = |f: fn(&RowIn) -> &Vec<u16>| dev(&ins.iter().flat_map(|r| f(r).clone()).collect::<Vec<u16>>());
    let (q, k, v, ik, iw, iq) = (cat(|r| &r.q), cat(|r| &r.k), cat(|r| &r.v), cat(|r| &r.ik), cat(|r| &r.iw), cat(|r| &r.iq));
    let r = Rows::from_host(
        &rows.iter().map(|x| x.0 as i32).collect::<Vec<_>>(),
        &rows.iter().map(|x| x.1 as i32).collect::<Vec<_>>(),
    )
    .unwrap();
    let inputs = DsaInputs {
        q: (&q, NQ * HD),
        k: (&k, HD),
        v: (&v, HD),
        indexer: Some(IndexerInputs { ik: (&ik, ID), iw: (&iw, IH), iq: (&iq, IH * ID), ln_w: &nm.w, ln_b: &nm.b, eps: EPS }),
    };
    let mut scratch = DsaScratch::new(n, MAX_CONTEXT).unwrap();
    let mut out = DevBuf::zeroed(n * OUT * 2).unwrap();
    let pages = DsaPages { kv: &mut c.kv, ik: c.ik.as_mut() };
    let select = match shared {
        Some(s) => Select::Shared(s),
        None => Select::Own(sel_out),
    };
    sublayer(st, pages, t, &r, &inputs, select, &mut scratch, &mut out, OUT).unwrap();
    st.sync().unwrap();
    let o = out.to_vec::<u16>().unwrap();
    let mut sel = Vec::new();
    if shared.is_none() {
        let idx = sel_out.idx.to_vec::<i32>().unwrap();
        let cnt = sel_out.count.to_vec::<i32>().unwrap();
        sel = (0..n).map(|i| idx[i * TOPK..i * TOPK + cnt[i] as usize].to_vec()).collect();
    }
    Got { out: (0..n).map(|i| o[i * OUT..(i + 1) * OUT].to_vec()).collect(), sel }
}

/// Prefill `slot` over `0..len` in chunks of 128 rows.
fn prefill(st: &Stream, c: &mut Class, t: &BlockTable, nm: &Norm, slot: usize, len: usize, sel: &mut DsaSelection) {
    for s in (0..len).step_by(MAX_ROWS) {
        let rows: Vec<_> = (s..len.min(s + MAX_ROWS)).map(|p| (slot, p, 0)).collect();
        call(st, c, t, nm, &rows, None, sel);
    }
}

/// Draft rows written at p + 1..p + 3 (other inputs), then rejected: the real rows at those positions, in one verify call or one
/// at a time, give the bits of a cache that never saw the drafts. Positions straddle the dense/sparse edge and a page edge.
#[test]
fn rejected_drafts_leave_no_trace() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(11);
    let (t, n_pages) = table(&mut rng);
    let nm = norm(&mut rng);
    let mut sel = DsaSelection::new(MAX_ROWS).unwrap();
    for p in [2045usize, 2046, 2302, 3000] {
        let (mut clean, mut drafted) = (Class::new(n_pages, true), Class::new(n_pages, true));
        for c in [&mut clean, &mut drafted] {
            prefill(&st, c, &t, &nm, 1, p + 1, &mut sel);
        }
        let drafts: Vec<_> = (p + 1..=p + 3).map(|q| (1, q, 7)).collect();
        call(&st, &mut drafted, &t, &nm, &drafts, None, &mut sel);
        let real: Vec<_> = (p + 1..=p + 3).map(|q| (1, q, 0)).collect();
        // verify-style: all three rows in one call
        let a = call(&st, &mut clean.clone_pages(), &t, &nm, &real, None, &mut sel);
        let b = call(&st, &mut drafted.clone_pages(), &t, &nm, &real, None, &mut sel);
        assert!(a.out == b.out && a.sel == b.sel, "p={p}: verify call after rejected drafts differs");
        // serial: one row at a time (the rows above each are still the drafts')
        for (i, &row) in real.iter().enumerate() {
            let a = call(&st, &mut clean, &t, &nm, &[row], None, &mut sel);
            let b = call(&st, &mut drafted, &t, &nm, &[row], None, &mut sel);
            assert!(a.out == b.out && a.sel == b.sel, "p={p}: serial row {i} sees a rejected draft");
        }
    }
}

impl Class {
    /// A device copy of the class's pages.
    fn clone_pages(&self) -> Class {
        let cp = |b: &DevBuf| dev(&b.to_vec::<u8>().unwrap());
        Class { kv: cp(&self.kv), ik: self.ik.as_ref().map(cp) }
    }
}

/// One call holding a prefill chunk (slot 0), a decode row (slot 1) and three draft rows (slot 2) equals the same rows one call
/// each, in position order: no row depends on the others of its call.
#[test]
fn mixed_call_equals_rows_one_at_a_time() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(12);
    let (t, n_pages) = table(&mut rng);
    let nm = norm(&mut rng);
    let mut sel = DsaSelection::new(MAX_ROWS).unwrap();
    let mut base = Class::new(n_pages, true);
    for (slot, len) in [(0usize, 2500usize), (1, 2600), (2, 100)] {
        prefill(&st, &mut base, &t, &nm, slot, len, &mut sel);
    }
    let mut rows: Vec<_> = (2500..2540).map(|p| (0, p, 0)).collect();
    rows.push((1, 2600, 0));
    rows.extend((100..103).map(|p| (2, p, 3)));
    let mut whole = base.clone_pages();
    let a = call(&st, &mut whole, &t, &nm, &rows, None, &mut sel);
    let mut one = base;
    for (i, &row) in rows.iter().enumerate() {
        let b = call(&st, &mut one, &t, &nm, &[row], None, &mut sel);
        assert!(a.out[i] == b.out[0] && a.sel[i] == b.sel[0], "row {i} {row:?}: batched != alone");
    }
    assert_eq!(whole.kv.to_vec::<u8>().unwrap(), one.kv.to_vec::<u8>().unwrap(), "K/V pages differ");
    assert_eq!(whole.ik.unwrap().to_vec::<u8>().unwrap(), one.ik.unwrap().to_vec::<u8>().unwrap(), "indexer pages differ");
}

/// A `shared` sublayer (no indexer pages) given a `full` sublayer's selection equals `kv_write` + `attn` on that selection, and
/// the second class's call leaves the first class's pages untouched (one block table, two classes).
#[test]
fn shared_class_equals_direct_attention_and_classes_are_apart() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(13);
    let (t, n_pages) = table(&mut rng);
    let nm = norm(&mut rng);
    let mut sel = DsaSelection::new(MAX_ROWS).unwrap();
    let (mut full, mut shared) = (Class::new(n_pages, true), Class::new(n_pages, false));
    let mut none = DsaSelection::new(1).unwrap();
    for s0 in (0..2900).step_by(MAX_ROWS) {
        let rows: Vec<_> = (s0..2900.min(s0 + MAX_ROWS)).map(|p| (0, p, 0)).collect();
        call(&st, &mut full, &t, &nm, &rows, None, &mut sel);
        call(&st, &mut shared, &t, &nm, &rows.iter().map(|&(s, p, _)| (s, p, 5)).collect::<Vec<_>>(), Some(&sel), &mut none);
    }
    let rows: Vec<_> = (2900..2932).map(|p| (0, p, 0)).collect();
    call(&st, &mut full, &t, &nm, &rows, None, &mut sel);
    let before = (full.kv.to_vec::<u8>().unwrap(), full.ik.as_ref().unwrap().to_vec::<u8>().unwrap());
    let mut direct = shared.clone_pages();
    let got =
        call(&st, &mut shared, &t, &nm, &rows.iter().map(|&(s, p, _)| (s, p, 5)).collect::<Vec<_>>(), Some(&sel), &mut none);
    assert_eq!(before.0, full.kv.to_vec::<u8>().unwrap(), "the shared class's call wrote the full class's K/V pages");
    assert_eq!(before.1, full.ik.as_ref().unwrap().to_vec::<u8>().unwrap(), "the shared class's call wrote indexer pages");
    // the same rows by hand
    let ins: Vec<RowIn> = rows.iter().map(|&(s, p, _)| row_in(s, p, 5)).collect();
    let (q, k, v) = (
        dev(&ins.iter().flat_map(|r| r.q.clone()).collect::<Vec<u16>>()),
        dev(&ins.iter().flat_map(|r| r.k.clone()).collect::<Vec<u16>>()),
        dev(&ins.iter().flat_map(|r| r.v.clone()).collect::<Vec<u16>>()),
    );
    let r = Rows::from_host(&vec![0; rows.len()], &rows.iter().map(|x| x.1 as i32).collect::<Vec<_>>()).unwrap();
    let mut out = DevBuf::zeroed(rows.len() * OUT * 2).unwrap();
    let mut ws = AttnWorkspace::new(rows.len()).unwrap();
    kv_write(&st, &k, HD, &v, HD, &mut direct.kv, &t, &r).unwrap();
    attn(&st, &q, NQ * HD, &direct.kv, &t, &r, &sel.idx, &sel.count, &mut ws, &mut out, OUT).unwrap();
    st.sync().unwrap();
    let o = out.to_vec::<u16>().unwrap();
    for i in 0..rows.len() {
        assert!(got.out[i] == o[i * OUT..(i + 1) * OUT], "row {i}: shared sublayer != direct attention");
    }
    assert_eq!(direct.kv.to_vec::<u8>().unwrap(), shared.kv.to_vec::<u8>().unwrap(), "K/V pages differ");
}

/// `Select::Own` without indexer inputs or indexer pages is refused, not launched.
#[test]
fn own_selection_without_an_indexer_is_refused() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(14);
    let (t, n_pages) = table(&mut rng);
    let mut c = Class::new(n_pages, false);
    let x = row_in(0, 0, 0);
    let (q, k, v) = (dev(&x.q), dev(&x.k), dev(&x.v));
    let r = Rows::from_host(&[0], &[0]).unwrap();
    let inputs = DsaInputs { q: (&q, NQ * HD), k: (&k, HD), v: (&v, HD), indexer: None };
    let mut sel = DsaSelection::new(1).unwrap();
    let mut scratch = DsaScratch::new(1, MAX_CONTEXT).unwrap();
    let mut out = DevBuf::zeroed(OUT * 2).unwrap();
    let pages = DsaPages { kv: &mut c.kv, ik: c.ik.as_mut() };
    assert!(sublayer(&st, pages, &t, &r, &inputs, Select::Own(&mut sel), &mut scratch, &mut out, OUT).is_err());
}

#[test]
fn shape_check_and_row_bytes() {
    assert!(supports(16, 1, 256, 2048, 4, 128));
    assert!(!supports(16, 1, 256, 2048, 4, 64) && !supports(32, 1, 256, 2048, 4, 128) && !supports(16, 1, 256, 1024, 4, 128));
    assert_eq!(bytes_per_token(true), 660);
    assert_eq!(bytes_per_token(false), 528);
}
