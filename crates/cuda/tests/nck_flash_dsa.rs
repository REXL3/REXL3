//! NemoChonk's sparse attention at Flash's sizes: 32 query heads, an indexer of 8 heads, a query norm over 5632. Scores,
//! selection and attention against the host reference bit for bit on contexts past 2,048 positions; prefill calls (both sides of
//! 16 rows) against one row at a time; and 16 + 16 query heads over the whole KV against the 32-head call. The same for a cache
//! whose K/V rows are kept in BF16.
//! Synthetic seeded inputs. (Nano's sizes: tests/nck_index.rs, nck_attn.rs, nck_layer.rs.)
#![cfg(not(gb_no_cuda))]

mod common;

use common::Rng;
use gb_cuda::nck_dsa::reference as host;
use gb_cuda::nck_dsa::*;
use gb_cuda::nck_geom::Geom;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};

const G: Geom = Geom::FLASH;
const H: usize = G.attn_heads;
const IHF: usize = G.index_heads;
const EPS: f32 = 1e-5;
const CONTEXT: usize = 4096;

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

/// A position's projections, a function of the position alone. Neighbouring positions share their indexer key, so every score
/// ties with another one.
struct RowIn {
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
    ik: Vec<u16>,
    iw: Vec<u16>,
    iq: Vec<u16>,
}

fn row_in(pos: usize) -> RowIn {
    let mut rng = Rng(0x4644_5341 ^ (pos as u64) << 12);
    let mut pair = Rng(0x4644_5342 ^ (pos as u64 / 2) << 12);
    let amp = [0.3f32, 2.0, 9.0][pos % 3];
    RowIn {
        q: bf(&rng.vec(H * HD, -amp, amp)),
        k: bf(&rng.vec(HD, -amp, amp)),
        v: bf(&rng.vec(HD, -amp, amp)),
        ik: bf(&pair.vec(ID, -4.0, 4.0)),
        iw: bf(&rng.vec(IHF, -2.0, 2.0)),
        iq: bf(&rng.vec(IHF * ID, -3.0, 3.0)),
    }
}

/// One slot's cache on scrambled pages, and its indexer norm.
struct Cache {
    kind: KvRows,
    context: usize,
    st: Stream,
    table: BlockTable,
    kv: DevBuf,
    ik: DevBuf,
    ln: (Vec<f32>, Vec<f32>),
    ln_d: (DevBuf, DevBuf),
}

/// The rows' outputs (bf16 `[rows][heads * 256]`) and selections.
type Got = (Vec<u16>, Vec<Vec<i32>>);

impl Cache {
    fn new() -> Self {
        Self::kept_as(KvRows::Fp8)
    }
    fn kept_as(kind: KvRows) -> Self {
        Self::sized(kind, CONTEXT)
    }
    fn sized(kind: KvRows, context: usize) -> Self {
        let mut rng = Rng(0x4644_5343);
        let n = context / PAGE;
        let ids: Vec<i32> = (0..n).map(|i| ((i * 7 + 3) % n) as i32).collect();
        let ln = (rng.vec(ID, 0.5, 1.5), rng.vec(ID, -0.1, 0.1));
        Self {
            kind,
            context,
            st: Stream::new().unwrap(),
            table: BlockTable::from_host(&ids, n).unwrap(),
            kv: DevBuf::zeroed(n * kind.page_bytes()).unwrap(),
            ik: DevBuf::zeroed(n * IK_PAGE_BYTES).unwrap(),
            ln_d: (dev(&ln.0), dev(&ln.1)),
            ln,
        }
    }
    /// The sublayer over positions `p0..p1` with query heads `h0..h0 + heads`.
    fn call(&mut self, p0: usize, p1: usize, h0: usize, heads: usize) -> Got {
        self.call_with(&row_in, p0, p1, h0, heads)
    }
    fn call_with(&mut self, row: &dyn Fn(usize) -> RowIn, p0: usize, p1: usize, h0: usize, heads: usize) -> Got {
        let ins: Vec<RowIn> = (p0..p1).map(row).collect();
        let n = ins.len();
        let cat = |f: &dyn Fn(&RowIn) -> Vec<u16>| dev(&ins.iter().flat_map(f).collect::<Vec<u16>>());
        let q = cat(&|r| r.q[h0 * HD..(h0 + heads) * HD].to_vec());
        let (k, v, ik) = (cat(&|r| r.k.clone()), cat(&|r| r.v.clone()), cat(&|r| r.ik.clone()));
        let (iw, iq) = (cat(&|r| r.iw.clone()), cat(&|r| r.iq.clone()));
        let rows = Rows::from_host(&vec![0; n], &(p0 as i32..p1 as i32).collect::<Vec<_>>()).unwrap();
        let inputs = DsaInputs {
            q: (&q, heads * HD),
            k: (&k, HD),
            v: (&v, HD),
            indexer: Some(IndexerInputs {
                ik: (&ik, ID),
                iw: (&iw, IHF),
                iq: (&iq, IHF * ID),
                ln_w: &self.ln_d.0,
                ln_b: &self.ln_d.1,
                eps: EPS,
            }),
        };
        let mut scratch = DsaScratch::new_for(G, heads, n, self.context).unwrap();
        let mut sel = DsaSelection::new(n).unwrap();
        let mut out = DevBuf::zeroed(n * heads * HD * 2).unwrap();
        let pages = DsaPages { kv: &mut self.kv, ik: Some(&mut self.ik) };
        let own = Select::Own(&mut sel);
        let (st, table) = (&self.st, &self.table);
        if self.kind == KvRows::Fp8 {
            sublayer_for(G, heads, st, pages, table, &rows, &inputs, own, &mut scratch, &mut out, heads * HD).unwrap();
        } else {
            sublayer_as(self.kind, G, heads, st, pages, table, &rows, &inputs, own, &mut scratch, &mut out, heads * HD).unwrap();
        }
        self.st.sync().unwrap();
        let (idx, cnt) = (sel.idx.to_vec::<i32>().unwrap(), sel.count.to_vec::<i32>().unwrap());
        (out.to_vec().unwrap(), (0..n).map(|i| idx[i * TOPK..i * TOPK + cnt[i] as usize].to_vec()).collect())
    }
    fn fill(&mut self, n: usize) {
        for p in (0..n).step_by(MAX_ROWS) {
            self.call(p, (p + MAX_ROWS).min(n), 0, H);
        }
    }
    fn pages(&self) -> (Vec<u8>, Vec<u8>) {
        (self.kv.to_vec().unwrap(), self.ik.to_vec().unwrap())
    }
}

/// Dense and sparse rows, in calls of 1, 15, 16 and 40 rows, against the host's scores, selection and attention.
#[test]
fn selection_and_attention_match_the_host_bit_for_bit() {
    need_gpu!();
    let mut c = Cache::new();
    let last = 2700;
    let kv: Vec<Vec<u8>> = (0..last).map(row_in).map(|r| host::kv_row(&f(&r.k), &f(&r.v))).collect();
    let keys: Vec<([u8; ID], f32)> = (0..last).map(row_in).map(|r| host::ik_row(&f(&r.ik), &c.ln.0, &c.ln.1, EPS)).collect();
    c.fill(2030);
    let mut p = 2030;
    for n in [40usize, 1, 15, 16, 200, 40, 1] {
        for p0 in (p..p + n).step_by(MAX_ROWS) {
            let p1 = (p0 + MAX_ROWS).min(p + n);
            let (out, sel) = c.call(p0, p1, 0, H);
            for pos in (p0..p1).step_by(if n > 16 { 13 } else { 5 }) {
                let r = row_in(pos);
                let (q8, wq) = host::iq_row_for(IHF, &f(&r.iq), &f(&r.iw));
                let sc: Vec<u32> = if row_sparse(pos) {
                    keys[..=pos].iter().map(|(k8, ks)| host::order_key(host::score(&q8, &wq, k8, *ks))).collect()
                } else {
                    vec![0; pos + 1]
                };
                let want = host::select(&sc, pos);
                assert_eq!(sel[pos - p0], want, "position {pos} in a call of {}: selection", p1 - p0);
                let rows: Vec<&[u8]> = want.iter().map(|&j| &kv[j as usize][..]).collect();
                let got = &out[(pos - p0) * H * HD..(pos - p0 + 1) * H * HD];
                assert_eq!(got, &bf(&host::attention(&f(&r.q), &rows))[..], "position {pos}: attention");
            }
        }
        p += n;
    }
    assert!(p < last && p > TOPK + 256);
}

/// Prefill calls of 128 and of 7 rows leave the outputs, selections and pages of one row at a time.
#[test]
fn prefill_equals_serial_decode_bit_for_bit() {
    need_gpu!();
    let (p0, p1) = (2040usize, 2170usize);
    let mut runs: Vec<(Got, (Vec<u8>, Vec<u8>))> = Vec::new();
    for step in [1usize, 7, 16, 128] {
        let mut c = Cache::new();
        c.fill(p0);
        let mut all: Got = (Vec::new(), Vec::new());
        for p in (p0..p1).step_by(step) {
            let (o, s) = c.call(p, (p + step).min(p1), 0, H);
            all.0.extend(o);
            all.1.extend(s);
        }
        runs.push((all, c.pages()));
    }
    for (i, r) in runs.iter().enumerate().skip(1) {
        assert!(r.0 .0 == runs[0].0 .0, "chunking {i}: outputs");
        assert!(r.0 .1 == runs[0].0 .1, "chunking {i}: selections");
        assert!(r.1 == runs[0].1, "chunking {i}: pages");
    }
}

/// Two ranks: each writes the whole KV and index, runs the whole indexer and attends with its 16 of the 32 query heads.
#[test]
fn sixteen_heads_have_the_bits_of_the_thirty_two_head_call() {
    need_gpu!();
    let mut whole = Cache::new();
    whole.fill(2060);
    let filled = whole.pages(); // before the calls below write further positions
    for h0 in [0usize, 16] {
        let mut rank = Cache::new();
        for p in (0..2060).step_by(MAX_ROWS) {
            rank.call(p, (p + MAX_ROWS).min(2060), h0, 16);
        }
        assert!(rank.pages() == filled, "heads {h0}..: pages");
        for (p0, p1) in [(2060usize, 2061usize), (2061, 2065), (2065, 2105), (100, 130)] {
            let (o, sel) = whole.call(p0, p1, 0, H);
            let (oh, sh) = rank.call(p0, p1, h0, 16);
            assert!(sel == sh, "heads {h0}.. rows {p0}..{p1}: selection");
            let half: Vec<u16> = o.chunks(H * HD).flat_map(|r| r[h0 * HD..(h0 + 16) * HD].to_vec()).collect();
            assert!(half == oh, "heads {h0}.. rows {p0}..{p1}: attention");
        }
        assert!(rank.pages() == whole.pages(), "heads {h0}..: pages after the calls");
    }
}

/// `n` records of `codes` random FP8 codes, none of them NaN, and `scales` fp32 powers of two: an index page is one, and so is a
/// K/V row.
fn random_records(rng: &mut Rng, n: usize, codes: usize, scales: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> =
        (0..n * (codes + scales * 4) / 4).flat_map(|_| ((rng.next_u64() >> 16) as u32).to_le_bytes()).collect();
    for r in bytes.chunks_mut(codes + scales * 4) {
        let (c, s) = r.split_at_mut(codes);
        c.iter_mut().filter(|c| **c & 0x7f == 0x7f).for_each(|c| *c ^= 1);
        s.chunks_mut(4).for_each(|v| v.copy_from_slice(&2f32.powi((rng.next_u64() % 9) as i32 - 12).to_le_bytes()));
    }
    bytes
}

/// The last rows of both served windows, over a slot with a random key and K/V row at every position: a call of 16 rows (the
/// many-row scan), the last row alone (the other scan), and the last row with a rank's half of the query heads. Selection and
/// attention against the host, whose scores cover all 262,144 and 1,048,576 keys.
#[test]
fn the_last_rows_of_the_served_windows_match_the_host() {
    need_gpu!();
    for context in [262_144usize, 1_048_576] {
        let mut c = Cache::sized(KvRows::Fp8, context);
        let mut rng = Rng(0x4644_5348 ^ context as u64);
        c.kv = dev(&random_records(&mut rng, context, 2 * HD, 4));
        // small stored keys, so that the rows a call writes at the very end are among those it selects
        let mut keys = random_records(&mut rng, context / PAGE, PAGE * ID, PAGE);
        for s in keys.chunks_mut(IK_PAGE_BYTES).flat_map(|page| page[PAGE * ID..].chunks_mut(4)) {
            s.copy_from_slice(&(f32::from_le_bytes([s[0], s[1], s[2], s[3]]) / 64.0).to_le_bytes());
        }
        c.ik = dev(&keys);
        assert_eq!((c.kv.bytes(), c.ik.bytes()), (context / PAGE * KV_PAGE_BYTES, context / PAGE * IK_PAGE_BYTES));
        let last = context - 1;
        let calls = [(context - 16, 0usize, H), (last, 0, H), (last, 16, 16)];
        let got: Vec<Got> = calls.iter().map(|&(p0, h0, heads)| c.call(p0, context, h0, heads)).collect();
        // the first call wrote every row the others write again, so all three saw these pages
        let ((kv, ik), ids) = (c.pages(), c.table.ids.to_vec::<i32>().unwrap());
        let of = |j: usize, page: usize| ids[j / PAGE] as usize * page;
        let list = |pos: usize| {
            let r = row_in(pos);
            let (q8, wq) = host::iq_row_for(IHF, &f(&r.iq), &f(&r.iw));
            let mut scores = vec![0u32; pos + 1];
            std::thread::scope(|s| {
                for (t, part) in scores.chunks_mut((pos + 1).div_ceil(8)).enumerate() {
                    let (q8, wq, ik, of) = (&q8, &wq, &ik, &of);
                    s.spawn(move || {
                        for (i, out) in part.iter_mut().enumerate() {
                            let j = t * (pos + 1).div_ceil(8) + i;
                            let (page, o) = (&ik[of(j, IK_PAGE_BYTES)..][..IK_PAGE_BYTES], j % PAGE);
                            let ks = f32::from_le_bytes(page[PAGE * ID + 4 * o..][..4].try_into().unwrap());
                            *out = host::order_key(host::score(q8, wq, &page[o * ID..][..ID], ks));
                        }
                    });
                }
            });
            host::select(&scores, pos)
        };
        for pos in [context - 16, context - 9, last] {
            let want = list(pos);
            assert_eq!(want.len(), TOPK);
            let rows: Vec<&[u8]> =
                want.iter().map(|&j| &kv[of(j as usize, KV_PAGE_BYTES) + j as usize % PAGE * KV_ROW..][..KV_ROW]).collect();
            for (&(p0, h0, heads), (out, sel)) in calls.iter().zip(&got).filter(|(c, _)| c.0 <= pos) {
                let what = format!("window {context}, position {pos} in a call of {}, heads {h0}+{heads}", context - p0);
                assert!(sel[pos - p0] == want, "{what}: selection");
                let q = f(&row_in(pos).q[h0 * HD..(h0 + heads) * HD]);
                let row = &out[(pos - p0) * heads * HD..(pos - p0 + 1) * heads * HD];
                assert!(row == &bf(&host::attention(&q, &rows))[..], "{what}: attention");
            }
            let written = want.iter().filter(|&&j| j as usize >= context - 16).count();
            eprintln!(
                "window {context}, position {pos}: selected {}..={}, {written} of them written by the calls",
                want[0],
                want[TOPK - 1]
            );
            assert!(pos < last || written > 0, "window {context}, position {pos}: no row of the window's end was read");
        }
    }
}

/// The indexer over many 4,096-key tiles and two slots: a row of a call of 16, 40 or 128 rows (the many-row scan and the compacted
/// selection) gives the list, count and padding of its own one-row call (the other scan, the five-pass selection), and rows of
/// both slots at every depth give the host's. Rows of the two slots alternate, at positions on both sides of the tile edges.
#[test]
fn deep_mixed_slot_index_calls_match_one_row_calls_and_the_host() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4644_5345);
    let max = 73_728usize; // 18 tiles
    let per = max / PAGE;
    let n = 2 * per;
    // slot s's block b sits at a scrambled physical page (7 is coprime to 2 * 288)
    let ids: Vec<i32> = (0..n).map(|i| ((i * 7 + 5) % n) as i32).collect();
    let table = BlockTable::from_host(&ids, per).unwrap();
    let host = random_records(&mut rng, n, PAGE * ID, PAGE);
    let pages = dev(&host);
    let edge = [2048usize, 4094, 4095, 4096, 4097, 8190, 8191, 8192, 8193, 12_287, 12_288, 70_001, max - 1];
    let q = bf(&rng.vec(128 * IHF * ID, -4.0, 4.0));
    let hw = bf(&rng.vec(128 * IHF, -2.0, 2.0));
    let run = |rows: std::ops::Range<usize>, at: &[(i32, i32)]| -> (Vec<i32>, Vec<i32>) {
        let m = at.len();
        let (qd, wd) = (dev(&q[rows.start * IHF * ID..rows.end * IHF * ID]), dev(&hw[rows.start * IHF..rows.end * IHF]));
        let (mut q8, mut wq) = (DevBuf::zeroed(m * IHF * ID).unwrap(), DevBuf::zeroed(m * IHF * 4).unwrap());
        iq_quant_for(G, &st, &qd, IHF * ID, &wd, IHF, &mut q8, &mut wq, m).unwrap();
        let (slots, pos): (Vec<i32>, Vec<i32>) = at.iter().copied().unzip();
        let r = Rows::from_host(&slots, &pos).unwrap();
        let mut ws = IndexWorkspace::new(m, max).unwrap();
        let (mut out, mut cnt) = (DevBuf::zeroed(m * TOPK * 4).unwrap(), DevBuf::zeroed(m * 4).unwrap());
        index_for(G, &st, &q8, &wq, &pages, &table, &r, &mut ws, &mut out, &mut cnt).unwrap();
        st.sync().unwrap();
        (out.to_vec().unwrap(), cnt.to_vec().unwrap())
    };
    let key = |slot: usize, j: usize| {
        let page = &host[ids[slot * per + j / PAGE] as usize * IK_PAGE_BYTES..][..IK_PAGE_BYTES];
        let o = j % PAGE;
        let ks = f32::from_le_bytes(page[PAGE * ID + 4 * o..PAGE * ID + 4 * o + 4].try_into().unwrap());
        (&page[o * ID..(o + 1) * ID], ks)
    };
    for m in [16usize, 40, 128] {
        // edges first, then positions anywhere, one dense row among them
        let mut at: Vec<(i32, i32)> = (0..m)
            .map(|i| {
                let p = edge.get(i / 2).copied().unwrap_or_else(|| 2048 + (rng.next_u64() % (max as u64 - 2048)) as usize);
                ((i % 2) as i32, p as i32)
            })
            .collect();
        at[5].1 = 900;
        let (out, cnt) = run(0..m, &at);
        for i in 0..m {
            let (o1, c1) = run(i..i + 1, &at[i..i + 1]);
            assert_eq!(c1[0], cnt[i], "{m} rows, row {i} {:?}: count", at[i]);
            assert!(o1 == out[i * TOPK..(i + 1) * TOPK], "{m} rows, row {i} {:?}: list differs from the one-row call", at[i]);
        }
        for i in (0..m).filter(|i| *i < 2 * edge.len() && (m == 40 || i % 7 == 1)) {
            let (slot, pos) = (at[i].0 as usize, at[i].1 as usize);
            let (q8, wq) = host::iq_row_for(IHF, &f(&q[i * IHF * ID..(i + 1) * IHF * ID]), &f(&hw[i * IHF..(i + 1) * IHF]));
            let keys: Vec<u32> = (0..=pos)
                .map(|j| {
                    if row_sparse(pos) {
                        let (k8, ks) = key(slot, j);
                        host::order_key(host::score(&q8, &wq, k8, ks))
                    } else {
                        0
                    }
                })
                .collect();
            let want = host::select(&keys, pos);
            assert_eq!(&out[i * TOPK..i * TOPK + cnt[i] as usize], &want[..], "{m} rows, row {i} {:?}: host", at[i]);
        }
    }
}

#[test]
fn query_norm_and_quant_match_the_host() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x4644_5344);
    let (d, rows) = (G.dim, 6usize);
    let x: Vec<u16> = (0..rows).flat_map(|r| bf(&rng.vec(d, -[0.01f32, 1.0, 50.0][r % 3], 1.0))).collect();
    let (w, b) = (rng.vec(d, 0.5, 1.5), rng.vec(d, -0.1, 0.1));
    let run = |x: &[u16]| {
        let n = x.len() / d;
        let mut y = DevBuf::zeroed(n * d * 2).unwrap();
        q_norm_for(G, &st, &dev(x), d, &dev(&w), &dev(&b), EPS, &mut y, d, n).unwrap();
        st.sync().unwrap();
        y.to_vec::<u16>().unwrap()
    };
    let got = run(&x);
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        assert_eq!(&got[r * d..(r + 1) * d], &bf(&host::q_norm(&f(row), &w, &b, EPS))[..], "row {r}");
        assert_eq!(&run(row)[..], &got[r * d..(r + 1) * d], "row {r} alone");
    }
    assert_eq!(weights_scale(8), 0.03125);
    assert_eq!(weights_scale(4).to_bits(), WEIGHTS_SCALE.to_bits());
    let (q, hw) = (bf(&rng.vec(rows * IHF * ID, -5.0, 5.0)), bf(&rng.vec(rows * IHF, -2.0, 2.0)));
    let (mut q8, mut wq) = (DevBuf::zeroed(rows * IHF * ID).unwrap(), DevBuf::zeroed(rows * IHF * 4).unwrap());
    iq_quant_for(G, &st, &dev(&q), IHF * ID, &dev(&hw), IHF, &mut q8, &mut wq, rows).unwrap();
    st.sync().unwrap();
    let (q8, wq) = (q8.to_vec::<u8>().unwrap(), wq.to_vec::<f32>().unwrap());
    for r in 0..rows {
        let (a, b) = host::iq_row_for(IHF, &f(&q[r * IHF * ID..(r + 1) * IHF * ID]), &f(&hw[r * IHF..(r + 1) * IHF]));
        assert_eq!(&q8[r * IHF * ID..(r + 1) * IHF * ID], &a[..], "row {r}: codes");
        assert_eq!(&wq[r * IHF..(r + 1) * IHF], &b[..], "row {r}: folded weights");
    }
}

#[test]
fn unbuilt_head_counts_are_refused() {
    need_gpu!();
    assert!(AttnWorkspace::new_for(24, 1).is_err());
    assert!(DsaScratch::new_for(G, 8, 1, CONTEXT).is_err());
    assert!(supports_for(G, 32, 1, 256, 2048, 8, 128) && !supports_for(G, 16, 1, 256, 2048, 4, 128));
}

/// FNV-1a of the values' bytes.
fn fnv<T: Copy>(v: &[T]) -> u64 {
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    b.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// The gate (`scripts/gpu_gate.sh`) names a file in REXL3_GOLDEN_OUT and compares it itself; run by hand, the test compares.
fn check_golden(name: &str, text: &str) {
    if let Ok(out) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&out, text).unwrap_or_else(|e| panic!("{out}: {e}"));
        return;
    }
    let (path, want) = common::golden::check_file(name, text);
    assert_eq!(text, want, "golden {}", path.display());
}

// ---- a cache kept in BF16 (Flash's drafter: `mtp.dsa.fp8_kv_cache` false; its indexer keys stay FP8)

/// The attention in f64 over plain K and V values: softmax of q.k / sqrt(256), then the weighted mean of V. It shares nothing
/// with the kernels or their host mirror but the formula.
fn attention_f64(q: &[f32], keys: &[(Vec<f32>, Vec<f32>)]) -> Vec<f64> {
    q.chunks(HD)
        .flat_map(|qh| {
            let s: Vec<f64> =
                keys.iter().map(|(k, _)| qh.iter().zip(k).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() / 16.0).collect();
            let m = s.iter().fold(f64::NEG_INFINITY, |a, &x| a.max(x));
            let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let l: f64 = p.iter().sum();
            (0..HD).map(|i| p.iter().zip(keys).map(|(p, (_, v))| p * v[i] as f64).sum::<f64>() / l).collect::<Vec<f64>>()
        })
        .collect()
}

/// Rows whose 128-value groups each hold one value 2^20 times the others: FP8's one scale a group flushes the others to
/// zero, BF16 keeps them. The large K values meet a zero of q, so the logits are the small values' own.
fn outlier_row(pos: usize) -> RowIn {
    let mut r = row_in(pos);
    let mut rng = Rng(0x4644_5347 ^ (pos as u64) << 12);
    r.q = bf(&rng.vec(H * HD, -2.0, 2.0));
    (r.k, r.v) = (bf(&rng.vec(HD, -1.0, 1.0)), bf(&rng.vec(HD, -1.0, 1.0)));
    for g in [0usize, 128] {
        r.k[g + 5] = f32_to_bf16(2f32.powi(20));
        r.v[g + 9] = f32_to_bf16(2f32.powi(20));
        (0..H).for_each(|h| r.q[h * HD + g + 5] = 0);
    }
    r
}

/// The bytes of the pages are the values as they came; outputs match the host at every fill of the last chunk around the two
/// 64-key windows its V is read in, and at sparse rows.
#[test]
fn bf16_rows_match_the_host_bit_for_bit() {
    need_gpu!();
    let mut c = Cache::kept_as(KvRows::Bf16);
    assert_eq!((KvRows::Bf16.page_bytes(), KvRows::Bf16.bytes_per_token(true)), (262_144, 1156));
    assert_eq!((KvRows::Fp8.page_bytes(), KvRows::Fp8.bytes_per_token(true)), (KV_PAGE_BYTES, bytes_per_token(true)));
    let last = 2420;
    let ins: Vec<RowIn> = (0..last).map(row_in).collect();
    let kv: Vec<Vec<u8>> = ins.iter().map(|r| host::kv_row_bf16(&r.k, &r.v)).collect();
    c.fill(last);
    let (pages, _) = c.pages();
    let ids: Vec<i32> = c.table.ids.to_vec().unwrap();
    for (pos, want) in kv.iter().enumerate() {
        let at = ids[pos / PAGE] as usize * KV_PAGE_BYTES_BF16 + pos % PAGE * KV_ROW_BF16;
        assert!(&pages[at..at + KV_ROW_BF16] == want.as_slice(), "position {pos}: row");
    }
    for count in [1usize, 2, 63, 64, 65, 127, 128, 129, 191, 192, 193, 2047, 2048, 2049, 2300, last] {
        let pos = count - 1;
        for (h0, heads) in [(0usize, H), (16, 16)] {
            let (out, sel) = c.call(pos, pos + 1, h0, heads);
            assert_eq!(sel[0].len(), count.min(TOPK));
            let rows: Vec<&[u8]> = sel[0].iter().map(|&j| &kv[j as usize][..]).collect();
            let q = f(&ins[pos].q[h0 * HD..(h0 + heads) * HD]);
            assert!(out == bf(&host::attention(&q, &rows)), "{count} keys, heads {h0}+{heads}");
        }
    }
}

/// Calls of 7, 16 and 128 rows, and each rank's 16 of the 32 heads, give the bits of one row at a time.
#[test]
fn bf16_rows_do_not_depend_on_the_call() {
    need_gpu!();
    let (p0, p1) = (1990usize, 2120usize);
    let run = |step: usize, h0: usize, heads: usize| {
        let mut c = Cache::kept_as(KvRows::Bf16);
        let mut all: Got = (Vec::new(), Vec::new());
        c.fill(p0);
        for p in (p0..p1).step_by(step) {
            let (o, s) = c.call(p, (p + step).min(p1), h0, heads);
            all.0.extend(o);
            all.1.extend(s);
        }
        (all, c.pages())
    };
    let one = run(1, 0, H);
    for step in [7usize, 16, 128] {
        assert!(run(step, 0, H) == one, "calls of {step} rows");
    }
    for h0 in [0usize, 16] {
        let (got, pages) = run(40, h0, 16);
        let half: Vec<u16> = one.0 .0.chunks(H * HD).flat_map(|r| r[h0 * HD..(h0 + 16) * HD].to_vec()).collect();
        assert!(got.0 == half && got.1 == one.0 .1 && pages == one.1, "heads {h0}+16");
    }
}

/// FP8 rows decoded (code x scale, a power of two, is exact in BF16) and kept in BF16 give the FP8 cache's outputs: the BF16
/// path against the one that serves the trunk, with no host arithmetic between them.
#[test]
fn bf16_rows_of_decoded_fp8_values_give_the_fp8_outputs() {
    need_gpu!();
    let decoded = |pos: usize| {
        let mut r = row_in(pos);
        let row = host::kv_row(&f(&r.k), &f(&r.v));
        let val = |i: usize| {
            let o = 512 + 4 * (i / 128);
            f32_to_bf16(host::e4m3_decode(row[i]) * f32::from_le_bytes(row[o..o + 4].try_into().unwrap()))
        };
        r.k = (0..HD).map(val).collect();
        r.v = (HD..2 * HD).map(val).collect();
        r
    };
    let (mut a, mut b) = (Cache::new(), Cache::kept_as(KvRows::Bf16));
    for p in (0..2176).step_by(MAX_ROWS) {
        let (x, y) = (a.call(p, p + MAX_ROWS, 0, H), b.call_with(&decoded, p, p + MAX_ROWS, 0, H));
        assert!(x == y, "positions {p}..");
    }
    assert!(a.pages().1 == b.pages().1, "indexer pages");
}

/// Negative control. On rows FP8 cannot hold, the BF16 cache is close to the f64 attention over the values as they came, the
/// FP8 cache is not; selections and indexer pages are the same for both. A buffer of FP8 pages is refused as BF16 ones.
#[test]
fn bf16_rows_keep_what_fp8_rows_lose() {
    need_gpu!();
    let n = 300usize;
    let ins: Vec<RowIn> = (0..n).map(outlier_row).collect();
    let keys: Vec<(Vec<f32>, Vec<f32>)> = ins.iter().map(|r| (f(&r.k), f(&r.v))).collect();
    let run = |kind: KvRows| {
        let mut c = Cache::kept_as(kind);
        let mut all: Got = (Vec::new(), Vec::new());
        for p in (0..n).step_by(MAX_ROWS) {
            let (o, s) = c.call_with(&outlier_row, p, (p + MAX_ROWS).min(n), 0, H);
            all.0.extend(o);
            all.1.extend(s);
        }
        (all, c.pages().1)
    };
    let ((bf_out, bf_sel), bf_ik) = run(KvRows::Bf16);
    let ((fp_out, fp_sel), fp_ik) = run(KvRows::Fp8);
    assert!(bf_sel == fp_sel && bf_ik == fp_ik, "the indexer does not depend on the K/V rows");
    let err = |out: &[u16]| {
        let (mut e, mut m) = (0f64, 0f64);
        for pos in [0usize, 70, 200, n - 1] {
            let want = attention_f64(&f(&ins[pos].q), &keys[..=pos]);
            for (i, (g, w)) in f(&out[pos * H * HD..(pos + 1) * H * HD]).iter().zip(&want).enumerate() {
                if i % 128 != 9 {
                    e += (*g as f64 - w).powi(2);
                    m += w * w;
                }
            }
        }
        (e / m).sqrt()
    };
    let (eb, ef) = (err(&bf_out), err(&fp_out));
    eprintln!("relative error to f64 beside the outliers: bf16 rows {eb:.2e}, fp8 rows {ef:.2e}");
    assert!(eb < 1e-2, "bf16 rows: {eb}");
    assert!(ef > 0.5, "fp8 rows: {ef}");

    let mut c = Cache::new(); // FP8 pages
    let (k, v) = (dev(&ins[0].k), dev(&ins[0].v));
    let rows = Rows::from_host(&[0], &[0]).unwrap();
    assert!(kv_write_as(KvRows::Bf16, &c.st, &k, HD, &v, HD, &mut c.kv, &c.table, &rows).is_err());
    let (idx, count) = (DevBuf::zeroed(TOPK * 4).unwrap(), dev(&[1i32]));
    let (mut ws, mut out) = (AttnWorkspace::new_for(H, 1).unwrap(), DevBuf::zeroed(H * HD * 2).unwrap());
    let q = dev(&ins[0].q);
    let mut attn = |kind| attn_as(kind, H, &c.st, &q, H * HD, &c.kv, &c.table, &rows, &idx, &count, &mut ws, &mut out, H * HD);
    assert!(attn(KvRows::Bf16).is_err() && attn(KvRows::Fp8).is_ok());
    c.st.sync().unwrap();
}

/// Regenerate: REXL3_GOLDEN_WRITE=1 cargo test --release -p gb-cuda --test nck_flash_dsa golden_nck_flash_dsa_bf16_hashes -- --ignored
#[test]
#[ignore]
fn golden_nck_flash_dsa_bf16_hashes() {
    need_gpu!();
    let mut text = String::new();
    let mut c = Cache::kept_as(KvRows::Bf16);
    c.fill(2030);
    let mut p = 2030;
    for (n, h0, heads) in [(1usize, 0usize, H), (4, 0, H), (40, 0, H), (1, 16, 16), (40, 0, 16), (128, 0, H)] {
        let (o, sel) = c.call(p, p + n, h0, heads);
        text += &format!("rows {n} at {p} heads {h0}+{heads} out {:016x} sel {:016x}\n", fnv(&o), fnv(&sel.concat()));
        p += n;
    }
    let (kv, ik) = c.pages();
    text += &format!("pages kv {:016x} index {:016x}\n", fnv(&kv), fnv(&ik));
    check_golden("golden_nck_flash_dsa_bf16.txt", &text);
}

/// Four or sixteen query heads a block: the same bits for both kinds of row and for 16 and 32 heads, at every fill of a chunk around
/// the windows its V is read in, in one call whose rows differ in length.
#[test]
fn heads_a_block_do_not_change_bits() {
    need_gpu!();
    let counts = [1usize, 2, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 161, 193, 1000, 2047, 2048];
    let n = counts.len();
    let mut rng = Rng(0x4644_5348);
    for kind in [KvRows::Fp8, KvRows::Bf16] {
        let mut c = Cache::kept_as(kind);
        c.fill(2300);
        let idx: Vec<i32> = counts
            .iter()
            .flat_map(|&m| {
                // m ascending positions of 0..2300, the rest unused
                let mut v: Vec<i32> = (0..m).map(|i| (i * 2300 / m) as i32).collect();
                v.resize(TOPK, 0);
                v
            })
            .collect();
        let (idx, count) = (dev(&idx), dev(&counts.map(|m| m as i32)));
        let rows = Rows::from_host(&vec![0; n], &vec![2299; n]).unwrap();
        for heads in [16usize, H] {
            let q = dev(&bf(&rng.vec(n * heads * HD, -2.0, 2.0)));
            let mut run = |tile| {
                let (mut ws, mut out) = (AttnWorkspace::new_for(heads, n).unwrap(), DevBuf::zeroed(n * heads * HD * 2).unwrap());
                let w = heads * HD;
                attn_tiled(kind, heads, tile, &c.st, &q, w, &c.kv, &c.table, &rows, &idx, &count, &mut ws, &mut out, w).unwrap();
                c.st.sync().unwrap();
                out.to_vec::<u16>().unwrap()
            };
            let four = run(AttnTile::Heads4);
            let sixteen = run(AttnTile::Heads16);
            for (r, m) in counts.iter().enumerate() {
                let row = r * heads * HD..(r + 1) * heads * HD;
                assert!(four[row.clone()] == sixteen[row], "{kind:?} rows, {heads} heads, {m} keys");
            }
            assert!(four.iter().any(|&v| v != 0));
        }
    }
}

/// Regenerate: REXL3_GOLDEN_WRITE=1 cargo test --release -p gb-cuda --test nck_flash_dsa golden_nck_flash_dsa_hashes -- --ignored
#[test]
#[ignore]
fn golden_nck_flash_dsa_hashes() {
    need_gpu!();
    let mut text = String::new();
    let mut c = Cache::new();
    c.fill(2030);
    let mut p = 2030;
    for (n, h0, heads) in [(1usize, 0usize, H), (4, 0, H), (40, 0, H), (1, 16, 16), (40, 0, 16), (128, 0, H)] {
        let (o, sel) = c.call(p, p + n, h0, heads);
        text += &format!("rows {n} at {p} heads {h0}+{heads} out {:016x} sel {:016x}\n", fnv(&o), fnv(&sel.concat()));
        p += n;
    }
    let (kv, ik) = c.pages();
    text += &format!("pages kv {:016x} index {:016x}\n", fnv(&kv), fnv(&ik));
    check_golden("golden_nck_flash_dsa.txt", &text);
}
