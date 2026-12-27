//! NemoChonk DSA indexer (crates/cuda/csrc/nck_index.cu): the host reference bit for bit (key write, query quantisation, scores,
//! selection), ties built to straddle the 2048th slot and a selection tile, the regime boundary, row invariance, a verify window
//! against serial decode, chunked against whole prefill, and a golden. Synthetic seeded inputs; no pack needed.
#![cfg(not(gb_no_cuda))]

mod common;

use common::Rng;
use gb_cuda::nck_dsa::reference as host;
use gb_cuda::nck_dsa::*;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};
use std::time::Instant;

const EPS: f32 = 1e-6;
const KW_STRIDE: usize = 132; // the fused [k 128 | w 4] projection
const Q_STRIDE: usize = 512;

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

/// LayerNorm parameters and a slot's paged indexer cache, mirrored on the host.
struct Cache {
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    ln_w_d: DevBuf,
    ln_b_d: DevBuf,
    pages: DevBuf,
    table: BlockTable,
    table_host: Vec<i32>,
    max_blocks: usize,
}

impl Cache {
    /// `slots` slots of `max_context` positions each; physical pages in a scrambled order.
    fn new(rng: &mut Rng, slots: usize, max_context: usize) -> Self {
        let max_blocks = max_context.div_ceil(PAGE);
        let n = slots * max_blocks;
        let mut ids: Vec<i32> = (0..n as i32).collect();
        for i in (1..n).rev() {
            ids.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        let ln_w: Vec<f32> = rng.vec(ID, 0.5, 1.5).iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let ln_b: Vec<f32> = rng.vec(ID, -0.2, 0.2).iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        Self {
            ln_w_d: dev(&ln_w),
            ln_b_d: dev(&ln_b),
            ln_w,
            ln_b,
            pages: DevBuf::zeroed(n * IK_PAGE_BYTES).unwrap(),
            table: BlockTable::from_host(&ids, max_blocks).unwrap(),
            table_host: ids,
            max_blocks,
        }
    }

    /// Key bytes and scale of position `pos` of `slot` from a host copy of the pages.
    fn key(&self, host_pages: &[u8], slot: usize, pos: usize) -> (Vec<u8>, f32) {
        let blk = self.table_host[slot * self.max_blocks + pos / PAGE] as usize;
        let page = &host_pages[blk * IK_PAGE_BYTES..(blk + 1) * IK_PAGE_BYTES];
        let off = pos % PAGE;
        let s = f32::from_le_bytes(page[PAGE * ID + 4 * off..PAGE * ID + 4 * off + 4].try_into().unwrap());
        (page[off * ID..(off + 1) * ID].to_vec(), s)
    }

    /// Fills positions `0..n` of `slot` directly with random valid e4m3 codes and power-of-two scales (for depth tests).
    fn fill_random(&mut self, st: &Stream, rng: &mut Rng, slot: usize, n: usize) {
        let mut host_pages = self.pages.to_vec::<u8>().unwrap();
        for p in 0..n {
            let blk = self.table_host[slot * self.max_blocks + p / PAGE] as usize;
            let base = blk * IK_PAGE_BYTES;
            let off = p % PAGE;
            for i in 0..ID {
                let mut c = (rng.next_u64() & 0xff) as u8;
                if c & 0x7f == 0x7f {
                    c ^= 1; // never NaN
                }
                host_pages[base + off * ID + i] = c;
            }
            let s = 2f32.powi((rng.next_u64() % 9) as i32 - 12);
            host_pages[base + PAGE * ID + 4 * off..base + PAGE * ID + 4 * off + 4].copy_from_slice(&s.to_le_bytes());
        }
        self.pages.upload(&host_pages).unwrap();
        st.sync().unwrap();
    }
}

fn bf(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}

/// Raw key projections `[rows][132]` (bf16), magnitudes varied by row.
fn random_kw(rng: &mut Rng, rows: usize) -> Vec<u16> {
    let mut v = Vec::new();
    for r in 0..rows {
        let amp = [0.05f32, 1.0, 20.0, 700.0][r % 4];
        v.extend(bf(&rng.vec(KW_STRIDE, -amp, amp)));
    }
    v
}

fn random_q(rng: &mut Rng, rows: usize) -> (Vec<u16>, Vec<u16>) {
    let mut q = Vec::new();
    for r in 0..rows {
        let amp = [0.3f32, 4.0, 60.0][r % 3];
        q.extend(bf(&rng.vec(Q_STRIDE, -amp, amp)));
    }
    let w = bf(&rng.vec(rows * KW_STRIDE, -2.0, 2.0)); // the head weights sit at [128..132] of the fused row
    (q, w)
}

fn write_keys(st: &Stream, c: &mut Cache, kw: &[u16], slot: i32, pos0: usize) {
    let rows = kw.len() / KW_STRIDE;
    for s in (0..rows).step_by(MAX_ROWS) {
        let n = (rows - s).min(MAX_ROWS);
        let r = Rows::from_host(&vec![slot; n], &(0..n).map(|i| (pos0 + s + i) as i32).collect::<Vec<_>>()).unwrap();
        let kd = dev(&kw[s * KW_STRIDE..(s + n) * KW_STRIDE]);
        ik_write(st, &kd, KW_STRIDE, &c.ln_w_d, &c.ln_b_d, EPS, &mut c.pages, &c.table, &r).unwrap();
    }
    st.sync().unwrap();
}

/// q8, wq of rows (device) and their host values.
fn queries(st: &Stream, q: &[u16], w: &[u16]) -> (DevBuf, DevBuf, Vec<u8>, Vec<f32>) {
    let rows = q.len() / Q_STRIDE;
    let mut q8 = DevBuf::zeroed(rows * IH * ID).unwrap();
    let mut wq = DevBuf::zeroed(rows * IH * 4).unwrap();
    let wd = dev(&w[ID..]); // head weights start at value 128 of each fused row
    iq_quant(st, &dev(q), Q_STRIDE, &wd, KW_STRIDE, &mut q8, &mut wq, rows).unwrap();
    st.sync().unwrap();
    let (h8, hw) = (q8.to_vec::<u8>().unwrap(), wq.to_vec::<f32>().unwrap());
    (q8, wq, h8, hw)
}

struct Sel {
    /// per row: 1 when the selection took the five-pass path (a tile's candidates overflowed), 0 when it was compacted
    fallback: Vec<u32>,
    idx: Vec<i32>,
    count: Vec<i32>,
    keys: Vec<u32>,
    s_stride: usize,
}

fn run_index(st: &Stream, c: &Cache, q8: &DevBuf, wq: &DevBuf, slots: &[i32], pos: &[i32], max_context: usize) -> Sel {
    let rows = Rows::from_host(slots, pos).unwrap();
    let mut ws = IndexWorkspace::new(slots.len(), max_context).unwrap();
    let mut out = DevBuf::zeroed(slots.len() * TOPK * 4).unwrap();
    let mut count = DevBuf::zeroed(slots.len() * 4).unwrap();
    index(st, q8, wq, &c.pages, &c.table, &rows, &mut ws, &mut out, &mut count).unwrap();
    st.sync().unwrap();
    // only the keys a sparse row scored (0 ..= pos) are copied back; the rest of the workspace is never written
    let mut keys = vec![0u32; slots.len() * ws.s_stride];
    for (r, &p) in pos.iter().enumerate() {
        if row_sparse(p as usize) {
            let n = p as usize + 1;
            let part = ws.buf.slice(r * ws.s_stride * 4, n * 4).to_vec::<u32>().unwrap();
            keys[r * ws.s_stride..r * ws.s_stride + n].copy_from_slice(&part);
        }
    }
    let rows_n = slots.len();
    let tiles = ws.s_stride / SELECT_TILE;
    let fb_off = (rows_n * ws.s_stride + rows_n * (2048 + 2048 + 1024) + rows_n * tiles) * 4;
    let fallback = ws.buf.slice(fb_off, rows_n * 4).to_vec::<u32>().unwrap();
    Sel { fallback, idx: out.to_vec().unwrap(), count: count.to_vec().unwrap(), keys, s_stride: ws.s_stride }
}

/// Checks a call's selections (and the scores of its sparse rows) against the host reference.
fn check_against_host(c: &Cache, sel: &Sel, h8: &[u8], hw: &[f32], slots: &[i32], pos: &[i32], what: &str) {
    let host_pages = c.pages.to_vec::<u8>().unwrap();
    for (r, (&slot, &p)) in slots.iter().zip(pos).enumerate() {
        let p = p as usize;
        let mut keys = vec![0u32; p + 1];
        if row_sparse(p) {
            for (j, k) in keys.iter_mut().enumerate() {
                let (k8, ks) = c.key(&host_pages, slot as usize, j);
                *k = host::order_key(host::score(&h8[r * IH * ID..(r + 1) * IH * ID], &hw[r * IH..(r + 1) * IH], &k8, ks));
            }
            let got = &sel.keys[r * sel.s_stride..r * sel.s_stride + p + 1];
            if let Some(j) = (0..=p).find(|&j| got[j] != keys[j]) {
                panic!("{what}: row {r} score key {j}: device {:#x} host {:#x}", got[j], keys[j]);
            }
        }
        let want = host::select(&keys, p);
        assert_eq!(sel.count[r] as usize, want.len(), "{what}: row {r} count");
        let row = &sel.idx[r * TOPK..(r + 1) * TOPK];
        assert_eq!(&row[..want.len()], &want[..], "{what}: row {r} selection");
        assert!(row[want.len()..].iter().all(|&x| x == -1), "{what}: row {r} padding");
    }
}

/// A finite e4m3 code with its exponent field in `lo..=hi` and a random sign (0x7f / 0xff, NaN, never).
fn code(rng: &mut Rng, lo: u64, hi: u64) -> u8 {
    let e = lo + rng.next_u64() % (hi - lo + 1);
    let mut m = rng.next_u64() & 7;
    if e == 15 && m == 7 {
        m = 6;
    }
    ((rng.next_u64() & 1) << 7 | e << 3 | m) as u8
}

/// The host's MMA step (`reference::mma_step`, which the score's dot chains four times) equals the instruction itself, bit for
/// bit, over inputs chosen to separate it from its neighbours: the full e4m3 range, one large product among small ones, exact
/// cancelling pairs, e4m3 subnormals, and accumulators of zero, modest, large and tiny size.
#[test]
fn mma_step_matches_the_instruction() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let n = 2048usize;
    let mut rng = Rng(0x6d6d61);
    let (mut a, mut bt, mut c) = (vec![0u8; n * 512], vec![0u8; n * 256], vec![0f32; n * 128]);
    for i in 0..n {
        let kind = i % 5;
        for r in 0..16 {
            for k in 0..32 {
                a[i * 512 + r * 32 + k] = match kind {
                    0 => code(&mut rng, 1, 15),
                    1 if k == r % 32 => code(&mut rng, 13, 15),
                    1 => code(&mut rng, 1, 6),
                    2 => code(&mut rng, 6, 10),
                    3 if k < 2 => code(&mut rng, 14, 15),
                    3 => code(&mut rng, 1, 4),
                    _ => code(&mut rng, 0, 15),
                };
            }
            if kind == 3 {
                a[i * 512 + r * 32 + 1] = a[i * 512 + r * 32] ^ 0x80;
            }
        }
        for col in 0..8 {
            for k in 0..32 {
                bt[i * 256 + col * 32 + k] = if kind == 1 || kind == 3 { code(&mut rng, 8, 15) } else { code(&mut rng, 0, 15) };
            }
            if kind == 3 {
                bt[i * 256 + col * 32 + 1] = bt[i * 256 + col * 32];
            }
        }
        for j in 0..128 {
            // multiples of 2^-18, as every accumulator of the dot is
            let m = (rng.next_u64() % 2_000_001) as f64 - 1_000_000.0;
            c[i * 128 + j] = match (i / 5) % 4 {
                0 => 0.0,
                1 => (m * 2f64.powi(-((rng.next_u64() % 19) as i32))) as f32,
                2 => (m * 2f64.powi((rng.next_u64() % 20) as i32)) as f32,
                _ => (m.signum() * 2f64.powi(-18)) as f32,
            };
            let u = c[i * 128 + j] as f64 * 262_144.0;
            if u.fract() != 0.0 {
                c[i * 128 + j] = (u.trunc() / 262_144.0) as f32;
            }
        }
    }
    let mut d = DevBuf::zeroed(n * 512).unwrap();
    mma_probe(&st, &dev(&a), &dev(&bt), &dev(&c), &mut d, n).unwrap();
    st.sync().unwrap();
    let got: Vec<f32> = d.to_vec().unwrap();
    let mut bad = 0usize;
    for i in 0..n {
        for r in 0..16 {
            for col in 0..8 {
                let want = host::mma_step_f32(
                    c[i * 128 + r * 8 + col],
                    &a[i * 512 + r * 32..i * 512 + r * 32 + 32],
                    &bt[i * 256 + col * 32..i * 256 + col * 32 + 32],
                );
                let g = got[i * 128 + r * 8 + col];
                if g.to_bits() != want.to_bits() && !(g == 0.0 && want == 0.0) {
                    if bad < 5 {
                        eprintln!("case {i} row {r} col {col}: instruction {g:e}, host {want:e}");
                    }
                    bad += 1;
                }
            }
        }
    }
    assert_eq!(bad, 0, "{bad} of {} MMA outputs differ from reference::mma_step", n * 128);
}

#[test]
fn key_write_matches_host_bit_for_bit() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(11);
    let mut c = Cache::new(&mut rng, 2, 1024);
    let mut kw = random_kw(&mut rng, 300);
    for v in kw[5 * KW_STRIDE..6 * KW_STRIDE].iter_mut() {
        *v = 0; // a zero row: variance 0, output = bias
    }
    write_keys(&st, &mut c, &kw, 1, 17);
    let hp = c.pages.to_vec::<u8>().unwrap();
    for r in 0..300 {
        let k: Vec<f32> = kw[r * KW_STRIDE..r * KW_STRIDE + ID].iter().map(|&b| bf16_to_f32(b)).collect();
        let (want, ws) = host::ik_row(&k, &c.ln_w, &c.ln_b, EPS);
        let (got, gs) = c.key(&hp, 1, 17 + r);
        assert_eq!(gs.to_bits(), ws.to_bits(), "row {r} scale");
        assert_eq!(got, want.to_vec(), "row {r} codes");
    }
    // a LayerNorm with weight and bias 0: every output is 0; no amax floor, so scale 0 and zero codes
    c.set_ln((vec![0.0; ID], vec![0.0; ID]));
    write_keys(&st, &mut c, &kw[..4 * KW_STRIDE], 0, 0);
    let hp = c.pages.to_vec::<u8>().unwrap();
    for r in 0..4 {
        let k: Vec<f32> = kw[r * KW_STRIDE..r * KW_STRIDE + ID].iter().map(|&b| bf16_to_f32(b)).collect();
        let (want, ws) = host::ik_row(&k, &c.ln_w, &c.ln_b, EPS);
        assert_eq!(ws.to_bits(), 0, "no floor: scale 0");
        let (got, gs) = c.key(&hp, 0, r);
        assert_eq!(gs.to_bits(), ws.to_bits(), "zero-LN row {r} scale");
        assert_eq!(got, want.to_vec(), "zero-LN row {r} codes");
    }
}

#[test]
fn query_quant_matches_host_bit_for_bit() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(12);
    let (mut q, w) = random_q(&mut rng, 37);
    for v in q[3 * Q_STRIDE..3 * Q_STRIDE + ID].iter_mut() {
        *v = 0; // a zero head: no amax floor, so scale 0, codes 0, weight 0
    }
    for v in q[5 * Q_STRIDE..5 * Q_STRIDE + ID].iter_mut() {
        *v = f32_to_bf16(3e-12); // a tiny head: its own (subnormal-range) scale, no floor
    }
    // values at and around e4m3 rounding ties and in the subnormal range of the scaled value
    for (i, v) in q[4 * Q_STRIDE..5 * Q_STRIDE].iter_mut().enumerate() {
        *v = f32_to_bf16(((i % 64) as f32 * 0.0625 + 1.0) * if i % 2 == 0 { 1.0 } else { -1e-3 });
    }
    let (_, _, h8, hw) = queries(&st, &q, &w);
    for r in 0..37 {
        let qf: Vec<f32> = q[r * Q_STRIDE..r * Q_STRIDE + IH * ID].iter().map(|&b| bf16_to_f32(b)).collect();
        let wf: Vec<f32> = w[r * KW_STRIDE + ID..r * KW_STRIDE + ID + IH].iter().map(|&b| bf16_to_f32(b)).collect();
        let (want8, wantw) = host::iq_row(&qf, &wf);
        assert_eq!(&h8[r * IH * ID..(r + 1) * IH * ID], &want8[..], "row {r} codes");
        assert_eq!(
            hw[r * IH..(r + 1) * IH].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            wantw.map(|x| x.to_bits()),
            "row {r} weights"
        );
    }
}

/// LayerNorm weight 1 on dims 0..64 and 1/4 on 64..128, bias 0: with all-one queries, the dot of a +-1 pattern is
/// sum(first half) - sum(second half) / 4 after the norm.
fn tie_ln() -> (Vec<f32>, Vec<f32>) {
    ((0..ID).map(|i| if i < 64 { 1.0 } else { 0.25 }).collect(), vec![0.0; ID])
}

#[test]
fn q_norm_matches_host_bit_for_bit() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(18);
    let rows = 9;
    let mut x = Vec::new();
    for r in 0..rows {
        let amp = [0.01f32, 1.0, 50.0][r % 3];
        x.extend(bf(&rng.vec(DIM, -amp, amp)));
    }
    let w: Vec<f32> = rng.vec(DIM, 0.5, 1.5).iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
    let b: Vec<f32> = rng.vec(DIM, -0.1, 0.1).iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
    let mut y = DevBuf::zeroed(rows * DIM * 2).unwrap();
    q_norm(&st, &dev(&x), DIM, &dev(&w), &dev(&b), EPS, &mut y, DIM, rows).unwrap();
    st.sync().unwrap();
    let got = y.to_vec::<u16>().unwrap();
    for r in 0..rows {
        let xf: Vec<f32> = x[r * DIM..(r + 1) * DIM].iter().map(|&v| bf16_to_f32(v)).collect();
        let want = bf(&host::q_norm(&xf, &w, &b, EPS));
        assert_eq!(&got[r * DIM..(r + 1) * DIM], &want[..], "row {r}");
    }
}

/// Keys built from three +-1 patterns (each of mean 0): A scores high, B lower (a tie group), C has a negative dot in every head
/// (relu 0: score 0, another tie group). All-one queries, positive head weights.
fn tie_kw(rng: &mut Rng, n: usize, a_every: usize, b_from: usize, b_to: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let a: Vec<f32> = (0..ID).map(|i| if i < 64 { 1.0 } else { -1.0 }).collect();
    let b: Vec<f32> = (0..ID).map(|i| if i < 40 || (64..88).contains(&i) { 1.0 } else { -1.0 }).collect();
    let cc: Vec<f32> = a.iter().map(|x| -x).collect();
    let mut kw = Vec::with_capacity(n * KW_STRIDE);
    for j in 0..n {
        let src = if j % a_every == 0 {
            &a
        } else if (b_from..b_to).contains(&j) {
            &b
        } else {
            &cc
        };
        kw.extend(bf(src));
        kw.extend([0u16; 4]);
    }
    let q = bf(&vec![1.0; Q_STRIDE]);
    let w = bf(&rng.vec(KW_STRIDE, 0.5, 1.0));
    (kw, q, w)
}

/// Keys of three classes (0 = A, 1 = B, 2 = the rest; A > B > rest under `tie_ln` and all-one queries), as `tie_kw`.
fn tie_kw_by(rng: &mut Rng, n: usize, class: impl Fn(usize) -> u8) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let (kw, q, w) = tie_kw(rng, 3, 3, 1, 2); // rows 0, 1, 2 are A, B and the rest
    let mut out = Vec::with_capacity(n * KW_STRIDE);
    for j in 0..n {
        let c = class(j) as usize;
        out.extend_from_slice(&kw[c * KW_STRIDE..(c + 1) * KW_STRIDE]);
    }
    (out, q, w)
}

impl Cache {
    fn set_ln(&mut self, (w, b): (Vec<f32>, Vec<f32>)) {
        self.ln_w_d = dev(&w);
        self.ln_b_d = dev(&b);
        self.ln_w = w;
        self.ln_b = b;
    }
}

#[test]
fn index_matches_host_with_ties_and_boundaries() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(13);
    let max_ctx = 12_288;
    let mut c = Cache::new(&mut rng, 1, max_ctx);
    // n = 9001: A at every 7th position (1,286 keys), B over 3,000..6,000 (crosses the 4,096 tile boundary); the 2048th slot
    // falls inside the B tie group, so only its lowest positions are taken
    let (kw, q, w) = tie_kw(&mut rng, 9001, 7, 3000, 6000);
    c.set_ln(tie_ln());
    write_keys(&st, &mut c, &kw, 0, 0);
    let poss = [0i32, 1, 2046, 2047, 2048, 2049, 4095, 4096, 4097, 9000];
    let mut qq = Vec::new();
    let mut ww = Vec::new();
    for _ in poss {
        qq.extend(&q);
        ww.extend(&w);
    }
    let (q8, wq, h8, hw) = queries(&st, &qq, &ww);
    let slots = vec![0i32; poss.len()];
    let sel = run_index(&st, &c, &q8, &wq, &slots, &poss, max_ctx);
    check_against_host(&c, &sel, &h8, &hw, &slots, &poss, "ties");
    // the last row's selection: all A keys, then the lowest B positions
    let r = poss.len() - 1;
    // the construction really ties: every A key has one score, every B key one lower score, and the B group straddles the cut
    let keys = &sel.keys[r * sel.s_stride..r * sel.s_stride + 9001];
    let (ka, kb) = (keys[0], keys[3001]);
    assert!((0..9001).filter(|j| j % 7 == 0).all(|j| keys[j] == ka), "A keys tie");
    assert!((3000..6000).filter(|j| j % 7 != 0).all(|j| keys[j] == kb), "B keys tie");
    assert!((0..9001).filter(|j| j % 7 != 0 && !(3000..6000).contains(j)).all(|j| keys[j] < kb), "the rest rank below B");
    assert!(ka > kb, "A ranks above B");
    let n_b = (3000..6000).filter(|j| j % 7 != 0).count();
    assert!(n_b > TOPK - (0..9001).filter(|j| j % 7 == 0).count(), "the B tie group straddles the 2,048 cut");
    let row = &sel.idx[r * TOPK..(r + 1) * TOPK];
    let n_a = (0..9001).filter(|j| j % 7 == 0).count();
    let mut want: Vec<i32> = (0..9001).filter(|j| j % 7 == 0).collect();
    want.extend((3000..6000).filter(|j| j % 7 != 0).take(TOPK - n_a));
    want.sort_unstable();
    assert_eq!(row, &want[..], "tie rule");
    assert_ne!(sel.fallback[r], 0, "five-pass path (few rows)");
    // the same rows twice (20 rows: the compacted path): the B group overflows a tile's slab, so that row falls back to the
    // five-pass path inside the call; every selection is unchanged
    let p2: Vec<i32> = poss.iter().chain(poss.iter()).copied().collect();
    let h82: Vec<u8> = h8.iter().chain(h8.iter()).copied().collect();
    let hw2: Vec<f32> = hw.iter().chain(hw.iter()).copied().collect();
    let sel2 = run_index(&st, &c, &dev(&h82), &dev(&hw2), &vec![0; 20], &p2, max_ctx);
    assert_eq!(sel2.fallback[r], 1, "overflowing row: five-pass path");
    for i in 0..20 {
        let k = i % poss.len();
        assert_eq!(
            &sel2.idx[i * TOPK..(i + 1) * TOPK],
            &sel.idx[k * TOPK..(k + 1) * TOPK],
            "row {i}: 20-row call vs 10-row call"
        );
    }
}

/// Ties at the 2,048 cut on the compacted path: A keys every 37th position (all selected), B keys every 11th (one tie group that
/// straddles the cut, spread so no tile's slab overflows), the rest below. The selection is all A plus the lowest-position B keys,
/// as on the five-pass path (`index_matches_host_with_ties_and_boundaries`), and equals the host for every row.
#[test]
fn compacted_selection_keeps_the_tie_rule() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(19);
    let max_ctx = 40_960;
    let n = 40_000;
    let mut c = Cache::new(&mut rng, 1, max_ctx);
    let class = |j: usize| {
        if j % 37 == 0 {
            0
        } else if j % 11 == 0 {
            1
        } else {
            2
        }
    };
    let (kw, q, w) = tie_kw_by(&mut rng, n, class);
    c.set_ln(tie_ln());
    write_keys(&st, &mut c, &kw, 0, 0);
    // 20 rows (the compacted path serves calls of 16 rows or more); the last is the full-depth row checked below
    let poss: Vec<i32> =
        (0..20).map(|i| if i == 19 { 39_999 } else { [2048, 4095, 4096, 12_000, 20_480][i % 5] + i as i32 }).collect();
    let mut qq = Vec::new();
    let mut ww = Vec::new();
    for _ in &poss {
        qq.extend(&q);
        ww.extend(&w);
    }
    let (q8, wq, h8, hw) = queries(&st, &qq, &ww);
    let slots = vec![0i32; poss.len()];
    let sel = run_index(&st, &c, &q8, &wq, &slots, &poss, max_ctx);
    check_against_host(&c, &sel, &h8, &hw, &slots, &poss, "compacted ties");
    // the same rows one at a time take the five-pass path: same selections, bit for bit
    for (i, &p) in poss.iter().enumerate() {
        let one =
            run_index(&st, &c, &dev(&h8[i * IH * ID..(i + 1) * IH * ID]), &dev(&hw[i * IH..(i + 1) * IH]), &[0], &[p], max_ctx);
        assert_eq!(one.fallback[0] != 0, true, "one row: five-pass path");
        assert_eq!(&one.idx[..], &sel.idx[i * TOPK..(i + 1) * TOPK], "row {i}: compacted vs five-pass");
    }
    let r = poss.len() - 1;
    assert_eq!(sel.fallback[r], 0, "compacted path");
    let n_a = (0..n).filter(|&j| class(j) == 0).count();
    let n_b = (0..n).filter(|&j| class(j) == 1).count();
    assert!(n_a < TOPK && n_a + n_b > TOPK, "the B group straddles the cut");
    let keys = &sel.keys[r * sel.s_stride..r * sel.s_stride + n];
    let (ka, kb) = (keys[0], keys[11]);
    assert!((0..n).all(|j| keys[j] == [ka, kb][class(j).min(1) as usize] || class(j) == 2), "A and B tie within themselves");
    assert!(ka > kb && (0..n).filter(|&j| class(j) == 2).all(|j| keys[j] < kb), "A > B > rest");
    let mut want: Vec<i32> = (0..n as i32).filter(|&j| class(j as usize) == 0).collect();
    want.extend((0..n as i32).filter(|&j| class(j as usize) == 1).take(TOPK - n_a));
    want.sort_unstable();
    assert_eq!(&sel.idx[r * TOPK..(r + 1) * TOPK], &want[..], "tie rule on the compacted path");
}

#[test]
fn index_matches_host_at_depth() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(14);
    let max_ctx = 70_000; // past one selection tile and past 65,536
    let mut c = Cache::new(&mut rng, 2, max_ctx);
    c.fill_random(&st, &mut rng, 0, 69_999);
    c.fill_random(&st, &mut rng, 1, 20_000);
    let (q, w) = random_q(&mut rng, 5);
    let (q8, wq, h8, hw) = queries(&st, &q, &w);
    let slots = [0i32, 1, 0, 1, 0];
    let pos = [69_998i32, 19_999, 40_000, 3_000, 2_047];
    let sel = run_index(&st, &c, &q8, &wq, &slots, &pos, max_ctx);
    check_against_host(&c, &sel, &h8, &hw, &slots, &pos, "depth");
}

/// The shipping window: a slot filled past 262,144 positions, rows at the window's edge and inside it, against the host.
#[test]
fn index_matches_host_at_the_shipping_window() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(18);
    let max_ctx = 262_144 + 512;
    let mut c = Cache::new(&mut rng, 1, max_ctx);
    c.fill_random(&st, &mut rng, 0, 262_400);
    let (q, w) = random_q(&mut rng, 4);
    let (q8, wq, h8, hw) = queries(&st, &q, &w);
    let slots = [0i32; 4];
    let pos = [262_143i32, 262_399, 131_071, 262_144];
    let sel = run_index(&st, &c, &q8, &wq, &slots, &pos, max_ctx);
    check_against_host(&c, &sel, &h8, &hw, &slots, &pos, "shipping window");
}

/// The wrappers refuse what the kernels would read or write out of bounds: bad row lists and tables, a slot outside the table,
/// a position past the table's blocks, a page buffer smaller than the pages the table names, a key stride under 128 values, and
/// a workspace too small.
#[test]
fn wrappers_refuse_out_of_range() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(19);
    let c = Cache::new(&mut rng, 2, 1024); // 2 slots x 4 blocks
    assert!(Rows::from_host(&[], &[]).is_err(), "empty");
    assert!(Rows::from_host(&[0, 1], &[5]).is_err(), "lengths");
    assert!(Rows::from_host(&[0], &[-1]).is_err() && Rows::from_host(&[-1], &[0]).is_err(), "negative");
    assert!(Rows::from_host(&vec![0; MAX_ROWS + 1], &vec![0; MAX_ROWS + 1]).is_err(), "129 rows");
    assert!(BlockTable::from_host(&[0, 1, 2], 2).is_err() && BlockTable::from_host(&[0, -1], 2).is_err(), "table");
    let kd = dev(&random_kw(&mut rng, 1));
    let ok = Rows::from_host(&[1], &[1023]).unwrap();
    let slot_out = Rows::from_host(&[2], &[0]).unwrap();
    let pos_out = Rows::from_host(&[0], &[1024]).unwrap();
    let mut pages = DevBuf::zeroed(c.pages.bytes()).unwrap();
    let ikw = |rows: &Rows, stride: usize, pages: &mut DevBuf| {
        ik_write(&st, &kd, stride, &c.ln_w_d, &c.ln_b_d, EPS, pages, &c.table, rows)
    };
    assert!(ikw(&ok, KW_STRIDE, &mut pages).is_ok());
    assert!(ikw(&slot_out, KW_STRIDE, &mut pages).is_err(), "slot outside the table");
    assert!(ikw(&pos_out, KW_STRIDE, &mut pages).is_err(), "position past the blocks");
    assert!(ikw(&ok, ID - 4, &mut pages).is_err(), "key stride");
    let mut small = DevBuf::zeroed(c.pages.bytes() - IK_PAGE_BYTES).unwrap();
    assert!(ikw(&ok, KW_STRIDE, &mut small).is_err(), "page buffer smaller than the table's pages");
    let (q, w) = random_q(&mut rng, 1);
    let (q8, wq, _, _) = queries(&st, &q, &w);
    let mut out = DevBuf::zeroed(TOPK * 4).unwrap();
    let mut cnt = DevBuf::zeroed(4).unwrap();
    let mut ws = IndexWorkspace::new(1, 1024).unwrap();
    assert!(index(&st, &q8, &wq, &c.pages, &c.table, &ok, &mut ws, &mut out, &mut cnt).is_ok());
    assert!(index(&st, &q8, &wq, &c.pages, &c.table, &slot_out, &mut ws, &mut out, &mut cnt).is_err(), "index slot");
    let deep = Rows::from_host(&[0], &[5000]).unwrap();
    assert!(
        index(&st, &q8, &wq, &c.pages, &c.table, &deep, &mut IndexWorkspace::new(1, 8192).unwrap(), &mut out, &mut cnt).is_err(),
        "index position"
    );
    assert!(index(&st, &q8, &wq, &c.pages, &c.table, &deep, &mut ws, &mut out, &mut cnt).is_err(), "index workspace");
    assert!(index(&st, &q8, &wq, &small, &c.table, &ok, &mut ws, &mut out, &mut cnt).is_err(), "index pages");
    st.sync().unwrap();
}

#[test]
fn rows_do_not_change_bits() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(15);
    let max_ctx = 16_384;
    let mut c = Cache::new(&mut rng, 3, max_ctx);
    for s in 0..3 {
        c.fill_random(&st, &mut rng, s, 12_000 + 1000 * s);
    }
    let n = 9;
    let (q, w) = random_q(&mut rng, n);
    let (q8, wq, _, _) = queries(&st, &q, &w);
    let slots: Vec<i32> = (0..n as i32).map(|i| i % 3).collect();
    let pos: Vec<i32> = (0..n as i32).map(|i| 1500 + 1300 * i).collect();
    let all = run_index(&st, &c, &q8, &wq, &slots, &pos, max_ctx);
    // each row alone (its own q8 / wq copied out) and the call reversed
    let h8 = q8.to_vec::<u8>().unwrap();
    let hw = wq.to_vec::<f32>().unwrap();
    for r in 0..n {
        let one = run_index(
            &st,
            &c,
            &dev(&h8[r * IH * ID..(r + 1) * IH * ID]),
            &dev(&hw[r * IH..(r + 1) * IH]),
            &slots[r..=r],
            &pos[r..=r],
            max_ctx,
        );
        assert_eq!(&one.idx[..], &all.idx[r * TOPK..(r + 1) * TOPK], "row {r} alone");
        assert_eq!(one.count[0], all.count[r], "row {r} count");
    }
    let rev: Vec<usize> = (0..n).rev().collect();
    let r8: Vec<u8> = rev.iter().flat_map(|&r| h8[r * IH * ID..(r + 1) * IH * ID].to_vec()).collect();
    let rw: Vec<f32> = rev.iter().flat_map(|&r| hw[r * IH..(r + 1) * IH].to_vec()).collect();
    let rs: Vec<i32> = rev.iter().map(|&r| slots[r]).collect();
    let rp: Vec<i32> = rev.iter().map(|&r| pos[r]).collect();
    let back = run_index(&st, &c, &dev(&r8), &dev(&rw), &rs, &rp, max_ctx);
    for (k, &r) in rev.iter().enumerate() {
        assert_eq!(&back.idx[k * TOPK..(k + 1) * TOPK], &all.idx[r * TOPK..(r + 1) * TOPK], "row {r} reversed");
    }
}

/// A verify window of 4 rows (keys written for all 4, then one indexer call) against serial decode (write one key, index one row),
/// with ties straddling the 2048th slot so that a changed order or bound would flip the set.
#[test]
fn window_equals_serial_decode() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(16);
    let max_ctx = 8192;
    let (kw, q, w) = tie_kw(&mut rng, 5000, 5, 2500, 4500);
    let base = 4990; // the window covers 4990..4993; serial runs 4990, 4991, 4992, 4993
    let mut qw = Vec::new();
    let mut wwin = Vec::new();
    for i in 0..4 {
        let mut qi = q.clone();
        qi[i] = f32_to_bf16(bf16_to_f32(qi[i]) * 1.5); // distinct queries per row
        qw.extend(qi);
        wwin.extend(&w);
    }
    let mut a = Cache::new(&mut Rng(99), 1, max_ctx);
    let mut b = Cache::new(&mut Rng(99), 1, max_ctx);
    a.set_ln(tie_ln());
    b.set_ln(tie_ln());
    write_keys(&st, &mut a, &kw[..base * KW_STRIDE], 0, 0);
    write_keys(&st, &mut b, &kw[..base * KW_STRIDE], 0, 0);
    let (q8, wq, h8, hw) = queries(&st, &qw, &wwin);
    // window
    write_keys(&st, &mut a, &kw[base * KW_STRIDE..(base + 4) * KW_STRIDE], 0, base);
    let pos: Vec<i32> = (0..4).map(|i| (base + i) as i32).collect();
    let win = run_index(&st, &a, &q8, &wq, &[0; 4], &pos, max_ctx);
    // serial
    for i in 0..4 {
        write_keys(&st, &mut b, &kw[(base + i) * KW_STRIDE..(base + i + 1) * KW_STRIDE], 0, base + i);
        let one = run_index(
            &st,
            &b,
            &dev(&h8[i * IH * ID..(i + 1) * IH * ID]),
            &dev(&hw[i * IH..(i + 1) * IH]),
            &[0],
            &pos[i..=i],
            max_ctx,
        );
        assert_eq!(&one.idx[..], &win.idx[i * TOPK..(i + 1) * TOPK], "window row {i} vs serial");
        assert_eq!(
            &one.keys[..base + i + 1],
            &win.keys[i * win.s_stride..i * win.s_stride + base + i + 1],
            "window row {i} scores"
        );
    }
    assert_eq!(a.pages.to_vec::<u8>().unwrap(), b.pages.to_vec::<u8>().unwrap(), "cache bytes");
    check_against_host(&a, &win, &h8, &hw, &[0; 4], &pos, "window");
}

/// Prefill of 3,000 positions in slices of 128 rows (keys written, then indexed) against one pass over the same rows.
/// The many-row scan (16 rows or more) gives the one-row scan's bits: 45 rows over 3 slots (groups of 8 mix slots), positions on
/// both sides of page and half-page edges and of the 2,048 boundary; every row's scores and selection equal the row run alone (the
/// one-row kernel) and the host.
#[test]
fn many_rows_equal_one_row_and_host() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(18);
    let max_ctx = 12_288;
    let mut c = Cache::new(&mut rng, 3, max_ctx);
    for s in 0..3 {
        c.fill_random(&st, &mut rng, s, 9000 + 1000 * s);
    }
    let n = 45;
    let (q, w) = random_q(&mut rng, n);
    let (q8, wq, h8, hw) = queries(&st, &q, &w);
    let edges = [2047, 2048, 2049, 2175, 2176, 2303, 2304, 4095, 4096, 4097, 8999];
    let slots: Vec<i32> = (0..n as i32).map(|i| (i * 7 / 3) % 3).collect();
    let pos: Vec<i32> = (0..n).map(|i| if i < edges.len() { edges[i] } else { 2100 + 151 * i as i32 }).collect();
    let all = run_index(&st, &c, &q8, &wq, &slots, &pos, max_ctx);
    check_against_host(&c, &all, &h8, &hw, &slots, &pos, "many rows");
    for r in 0..n {
        let one = run_index(
            &st,
            &c,
            &dev(&h8[r * IH * ID..(r + 1) * IH * ID]),
            &dev(&hw[r * IH..(r + 1) * IH]),
            &slots[r..=r],
            &pos[r..=r],
            max_ctx,
        );
        let p = pos[r] as usize;
        assert_eq!(&one.keys[..p + 1], &all.keys[r * all.s_stride..r * all.s_stride + p + 1], "row {r} keys: many vs one");
        assert_eq!(&one.idx[..], &all.idx[r * TOPK..(r + 1) * TOPK], "row {r} selection: many vs one");
    }
}

/// Two ranks share a scan: each scores a contiguous part of a call's rows, a view that keeps the call's `n_max`, in the call's own
/// output. The parts together are the whole call bit for bit, with a tie group across the cut, a slot of fewer than 2,048 keys in the
/// same call, and even and odd row counts; a part alone is not the call.
#[test]
fn a_call_in_two_parts_equals_the_whole() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(23);
    let max_ctx = 20_480;
    let mut c = Cache::new(&mut rng, 3, max_ctx);
    c.set_ln(tie_ln());
    let (kw, q, w) = tie_kw_by(&mut rng, 20_000, |j| if j % 37 == 0 { 0 } else { (j % 7 != 0) as u8 + 1 });
    write_keys(&st, &mut c, &kw, 0, 0);
    write_keys(&st, &mut c, &kw[..1500 * KW_STRIDE], 1, 0);
    // random keys beside the ties
    c.fill_random(&st, &mut rng, 2, 9000);
    for n in [2usize, 32, 33, 127, 128] {
        let slots: Vec<i32> = (0..n).map(|i| [0, 0, 2, 0, 1][i % 5]).collect();
        let pos: Vec<i32> = (0..n).map(|i| [19_999, 16_384, 8_999, 2_048, 1_499][i % 5] - (i / 5) as i32).collect();
        let (qq, ww) = (q.repeat(n), w.repeat(n));
        let (q8, wq, h8, hw) = queries(&st, &qq, &ww);
        let whole = run_index(&st, &c, &q8, &wq, &slots, &pos, max_ctx);
        check_against_host(&c, &whole, &h8, &hw, &slots, &pos, "the whole call");
        let rows = Rows::from_host(&slots, &pos).unwrap();
        let mut ws = IndexWorkspace::new(n, max_ctx).unwrap();
        let (out, count) = (dev(&vec![-7i32; n * TOPK]), dev(&vec![-7i32; n]));
        let cut = n.div_ceil(2);
        for part in [0..cut, cut..n] {
            let of = |b: &DevBuf, row: usize| b.slice(part.start * row, part.len() * row);
            let (q8, wq) = (of(&q8, IH * ID), of(&wq, IH * 4));
            let (mut o, mut k) = (of(&out, TOPK * 4), of(&count, 4));
            index(&st, &q8, &wq, &c.pages, &c.table, &rows.part(part.clone()), &mut ws, &mut o, &mut k).unwrap();
            st.sync().unwrap();
            let same = out.to_vec::<i32>().unwrap() == whole.idx && count.to_vec::<i32>().unwrap() == whole.count;
            assert_eq!(same, part.end == n, "{n} rows after the part {part:?}");
        }
    }
}

/// The level-1 counts a call leaves for row `r` (bits 31..21 of every key it scored), from its workspace.
fn level1(st: &Stream, c: &Cache, q8: &DevBuf, wq: &DevBuf, slots: &[i32], pos: &[i32], max_context: usize) -> (Sel, Vec<u32>) {
    let rows = Rows::from_host(slots, pos).unwrap();
    let mut ws = IndexWorkspace::new(slots.len(), max_context).unwrap();
    let mut out = DevBuf::zeroed(slots.len() * TOPK * 4).unwrap();
    let mut count = DevBuf::zeroed(slots.len() * 4).unwrap();
    index(st, q8, wq, &c.pages, &c.table, &rows, &mut ws, &mut out, &mut count).unwrap();
    st.sync().unwrap();
    let h1 = ws.buf.slice(slots.len() * ws.s_stride * 4, slots.len() * 2048 * 4).to_vec::<u32>().unwrap();
    (run_index(st, c, q8, wq, slots, pos, max_context), h1)
}

/// The many-row scan (it walks a 4,096-key tile a block and counts level 1 itself) gives the one-row scan's bits at depth: keys,
/// level-1 counts and selections of 20 rows over 2 slots, at positions on both sides of the tile, page and half-page edges and past
/// 131,072 (where a slot's keys no longer fit the L2), each against the row run alone; two of them against the host.
#[test]
fn many_rows_equal_one_row_at_depth() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(23);
    let max_ctx = 200_704;
    let mut c = Cache::new(&mut rng, 2, max_ctx);
    c.fill_random(&st, &mut rng, 0, 200_000);
    c.fill_random(&st, &mut rng, 1, 140_000);
    let edges = [
        2_048, 4_095, 4_096, 4_097, 8_191, 8_192, 8_319, 131_071, 131_072, 131_200, 139_999, 150_000, 163_839, 163_840, 199_999,
        65_535, 65_536, 2_200, 100_000, 123_456,
    ];
    let n = edges.len();
    let slots: Vec<i32> = (0..n).map(|i| if edges[i] >= 140_000 { 0 } else { (i % 2) as i32 }).collect();
    let pos: Vec<i32> = edges.iter().map(|&p| p as i32).collect();
    let (q, w) = random_q(&mut rng, n);
    let (q8, wq, h8, hw) = queries(&st, &q, &w);
    let (all, h_all) = level1(&st, &c, &q8, &wq, &slots, &pos, max_ctx);
    for r in 0..n {
        let (one, h_one) = level1(
            &st,
            &c,
            &dev(&h8[r * IH * ID..(r + 1) * IH * ID]),
            &dev(&hw[r * IH..(r + 1) * IH]),
            &slots[r..=r],
            &pos[r..=r],
            max_ctx,
        );
        let p = pos[r] as usize;
        assert_eq!(&one.keys[..p + 1], &all.keys[r * all.s_stride..r * all.s_stride + p + 1], "row {r} keys: many vs one");
        assert_eq!(&h_one[..], &h_all[r * 2048..(r + 1) * 2048], "row {r} level-1 counts: many vs one");
        assert_eq!(&one.idx[..], &all.idx[r * TOPK..(r + 1) * TOPK], "row {r} selection: many vs one");
        assert_eq!(h_one.iter().map(|&x| x as usize).sum::<usize>(), p + 1, "row {r}: every key counted once");
    }
    // the host on two rows (one past 131,072): the scores and the selection
    for r in [8usize, 14] {
        let one_slot = [slots[r]];
        let one_pos = [pos[r]];
        let sel = run_index(
            &st,
            &c,
            &dev(&h8[r * IH * ID..(r + 1) * IH * ID]),
            &dev(&hw[r * IH..(r + 1) * IH]),
            &one_slot,
            &one_pos,
            max_ctx,
        );
        check_against_host(&c, &sel, &h8[r * IH * ID..], &hw[r * IH..], &one_slot, &one_pos, "depth, host");
    }
}

#[test]
fn chunked_prefill_equals_whole() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(17);
    let max_ctx = 4096;
    let n = 3000;
    let kw = random_kw(&mut rng, n);
    let (q, w) = random_q(&mut rng, n);
    let (q8, wq, h8, hw) = queries(&st, &q, &w);
    let mut a = Cache::new(&mut Rng(5), 1, max_ctx);
    let mut b = Cache::new(&mut Rng(5), 1, max_ctx);
    write_keys(&st, &mut a, &kw, 0, 0); // whole: every key first
    let mut whole = Vec::new();
    let mut chunked = Vec::new();
    for s in (0..n).step_by(MAX_ROWS) {
        let m = (n - s).min(MAX_ROWS);
        let pos: Vec<i32> = (s..s + m).map(|p| p as i32).collect();
        let q8s = dev(&h8[s * IH * ID..(s + m) * IH * ID]);
        let wqs = dev(&hw[s * IH..(s + m) * IH]);
        whole.extend(run_index(&st, &a, &q8s, &wqs, &vec![0; m], &pos, max_ctx).idx);
        write_keys(&st, &mut b, &kw[s * KW_STRIDE..(s + m) * KW_STRIDE], 0, s);
        // chunked slices of 37 rows
        for c0 in (0..m).step_by(37) {
            let k = (m - c0).min(37);
            let p2 = &pos[c0..c0 + k];
            let q2 = dev(&h8[(s + c0) * IH * ID..(s + c0 + k) * IH * ID]);
            let w2 = dev(&hw[(s + c0) * IH..(s + c0 + k) * IH]);
            chunked.extend(run_index(&st, &b, &q2, &w2, &vec![0; k], p2, max_ctx).idx);
        }
    }
    let _ = (&q8, &wq);
    assert_eq!(a.pages.to_vec::<u8>().unwrap(), b.pages.to_vec::<u8>().unwrap(), "cache bytes");
    assert_eq!(whole, chunked, "selections");
}

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}
fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Regenerate: REXL3_GOLDEN_WRITE=1 cargo test --release -p gb-cuda --test nck_index golden_nck_index_hashes -- --ignored
/// The gate: REXL3_GOLDEN_OUT=<file> with the same command writes the hashes to <file> instead of comparing them.
#[test]
#[ignore]
fn golden_nck_index_hashes() {
    need_gpu!();
    let st = Stream::new().unwrap();
    let mut text = String::new();
    for (case, (n, rows)) in [(3000usize, 1usize), (9001, 4), (40_000, 3)].into_iter().enumerate() {
        let mut rng = Rng(1000 + case as u64);
        let mut c = Cache::new(&mut rng, 1, n);
        let kw = random_kw(&mut rng, n);
        write_keys(&st, &mut c, &kw, 0, 0);
        let (q, w) = random_q(&mut rng, rows);
        let (q8, wq, h8, hw) = queries(&st, &q, &w);
        let pos: Vec<i32> = (0..rows).map(|i| (n - 1 - 3 * i) as i32).collect();
        let sel = run_index(&st, &c, &q8, &wq, &vec![0; rows], &pos, n);
        text += &format!(
            "case {case} n {n} rows {rows} cache {:016x} q8 {:016x} wq {:016x} scores {:016x} sel {:016x}\n",
            fnv64(&c.pages.to_vec::<u8>().unwrap()),
            fnv64(&h8),
            fnv64(bytes_of(&hw)),
            fnv64(bytes_of(&sel.keys)), // the score order keys of every scored position: the score's bits, not only the set
            fnv64(bytes_of(&sel.idx))
        );
    }
    // the GPU gate (`scripts/gpu_gate.sh`) runs this with REXL3_GOLDEN_OUT and diffs the file it names against the committed one;
    // run by hand, the test compares itself
    if let Ok(out) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&out, &text).unwrap_or_else(|e| panic!("{out}: {e}"));
        return;
    }
    let (path, want) = common::golden::check_file("golden_nck_index.txt", &text);
    assert_eq!(text, want, "golden {}", path.display());
}

/// Decode-shaped timing of the indexer (scores + selection) at several depths, 1 and 4 rows, against the byte roof of the key
/// scan (132 bytes a key a layer). Each step runs the 8 sparse layers back to back over 8 separate caches (as a decoded token
/// does), so the keys are not served from L2 between layers; the figure is a layer's share. Run with --ignored --nocapture.
#[test]
#[ignore]
fn bench_index_depths() {
    need_gpu!();
    const LAYERS: usize = 8;
    let st = Stream::new().unwrap();
    let mut rng = Rng(21);
    let depths: Vec<usize> = std::env::var("NCK_DEPTHS")
        .ok()
        .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![4096, 32_768, 131_072, 262_144]);
    let max_ctx = *depths.iter().max().unwrap();
    let mut c = Cache::new(&mut rng, 1, max_ctx);
    c.fill_random(&st, &mut rng, 0, max_ctx);
    let host_pages = c.pages.to_vec::<u8>().unwrap();
    let layers: Vec<DevBuf> = (0..LAYERS).map(|_| dev(&host_pages)).collect();
    let (q, w) = random_q(&mut rng, 128);
    let (q8, wq, _, _) = queries(&st, &q, &w);
    let bw = std::env::var("NCK_BW_GBS").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(235.0);
    println!("depth rows  us_a_layer  us_a_row  roof_us  frac   (8 layers a step, median of 10 steps; roof: one scan, 132 B a key at {bw} GB/s)");
    for &d in &depths {
        for rows in [1usize, 4, 128] {
            let pos: Vec<i32> = (0..rows).map(|i| (d - rows + i) as i32).collect();
            let r = Rows::from_host(&vec![0; rows], &pos).unwrap();
            let mut ws = IndexWorkspace::new(rows, max_ctx).unwrap();
            let mut out = DevBuf::zeroed(rows * TOPK * 4).unwrap();
            let mut count = DevBuf::zeroed(rows * 4).unwrap();
            let mut ts = Vec::new();
            for it in 0..12 {
                st.sync().unwrap();
                let t0 = Instant::now();
                for pages in &layers {
                    index(&st, &q8, &wq, pages, &c.table, &r, &mut ws, &mut out, &mut count).unwrap();
                }
                st.sync().unwrap();
                if it >= 2 {
                    ts.push(t0.elapsed().as_secs_f64() * 1e6 / LAYERS as f64);
                }
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = ts[ts.len() / 2];
            let roof = d as f64 * 132.0 / (bw * 1e3);
            println!("{d:>7} {rows:>4} {med:>11.1} {:>9.1} {roof:>8.1} {:>5.2}", med / rows as f64, roof / med);
        }
    }
}
