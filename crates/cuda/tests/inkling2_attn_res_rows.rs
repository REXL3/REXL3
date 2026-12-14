//! Row invariance of `gb_cuda::inkling2_loop::block_attn_res`: decode-sized calls (rows <= 8: the one-launch `bar_one_k` by default,
//! the three-kernel path with `REXL3_INKLING2_BAR_FAST=1`) give every row the bits of the one-CTA-per-row kernel that wider calls
//! run, for every live block count and query count the loop uses. Run once per path, each in its own process (the choice is read once):
//!
//!     for f in 2 1; do REXL3_INKLING2_BAR_FAST=$f cargo test -p gb-cuda --release --test inkling2_attn_res_rows; done
#![cfg(not(gb_no_cuda))]

use gb_cuda::inkling2_loop::block_attn_res;
use gb_cuda::{device_available, DevBuf, Stream};

const HIDDEN: usize = 2304;
const SLOTS: usize = 8;
const WIDE: usize = 12;

/// With `REXL3_INKLING2_BAR_FAST=1` decode-sized calls pass through module-scope device memory (`g_bar_*`, one per process), so the
/// tests (own streams, own threads) take turns.
static G_BAR: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| (((self.next() * scale).to_bits()) >> 16) as u16).collect()
    }
    fn f32s(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

#[test]
fn decode_sized_block_attn_res_matches_the_wide_kernel_bit_for_bit() {
    let _turn = G_BAR.lock().unwrap_or_else(|e| e.into_inner());
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    let mut rng = Lcg(0x6261_7231);
    let blocks = DevBuf::from_slice(&rng.bf16s(WIDE * SLOTS * HIDDEN, 3.0)).unwrap();
    let partial = DevBuf::from_slice(&rng.f32s(WIDE * HIDDEN, 2.0)).unwrap();
    let mut checked = 0usize;
    for &nq in &[1usize, 3, 4, 2] {
        // learned pseudo-queries are O(1) per element in the checkpoint; 2 is a shape the loop does not use (falls back)
        let query = DevBuf::from_slice(&rng.f32s(nq * HIDDEN, 1.0)).unwrap();
        for kb in 0..=6usize {
            let bl = if kb > 0 { Some(&blocks) } else { None };
            let mut wide = DevBuf::alloc(nq * WIDE * HIDDEN * 4).unwrap();
            block_attn_res(bl, &partial, &query, &mut wide, WIDE, kb, nq, SLOTS, HIDDEN, &st).unwrap();
            st.sync().unwrap();
            let mut want = vec![0f32; nq * WIDE * HIDDEN];
            wide.download(&mut want).unwrap();
            for &rows in &[1usize, 2, 3, 8] {
                let mut o = DevBuf::alloc(nq * rows * HIDDEN * 4).unwrap();
                block_attn_res(bl, &partial, &query, &mut o, rows, kb, nq, SLOTS, HIDDEN, &st).unwrap();
                st.sync().unwrap();
                let mut got = vec![0f32; nq * rows * HIDDEN];
                o.download(&mut got).unwrap();
                for q in 0..nq {
                    for r in 0..rows {
                        let g = &got[(q * rows + r) * HIDDEN..(q * rows + r + 1) * HIDDEN];
                        let w = &want[(q * WIDE + r) * HIDDEN..(q * WIDE + r + 1) * HIDDEN];
                        let bad = g.iter().zip(w).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        assert_eq!(
                            bad, 0,
                            "nq={nq} kb={kb} rows={rows} q={q} row {r}: {bad} of {HIDDEN} differ from the wide kernel"
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    eprintln!("block_attn_res rows: {checked} (query, row) vectors bit-equal to the wide kernel");
}

/// `block_attn_res_multi` (the 12 message reads of a loop pass in one launch) gives every query set the bits of its own
/// `block_attn_res` call, decode-sized and wide.
#[test]
fn multi_set_block_attn_res_matches_single_calls_bit_for_bit() {
    let _turn = G_BAR.lock().unwrap_or_else(|e| e.into_inner());
    use gb_cuda::inkling2_loop::block_attn_res_multi;
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    let mut rng = Lcg(0x6d75_6c74);
    let blocks = DevBuf::from_slice(&rng.bf16s(WIDE * SLOTS * HIDDEN, 3.0)).unwrap();
    let partial = DevBuf::from_slice(&rng.f32s(WIDE * HIDDEN, 2.0)).unwrap();
    let nq = 4;
    let queries: Vec<DevBuf> = (0..12).map(|_| DevBuf::from_slice(&rng.f32s(nq * HIDDEN, 1.0)).unwrap()).collect();
    let qrefs: Vec<&DevBuf> = queries.iter().collect();
    for kb in 0..=2usize {
        let bl = if kb > 0 { Some(&blocks) } else { None };
        for &rows in &[1usize, 3, 8, WIDE] {
            let n = nq * rows * HIDDEN;
            let mut outs: Vec<DevBuf> = (0..12).map(|_| DevBuf::alloc(n * 4).unwrap()).collect();
            block_attn_res_multi(bl, &partial, &qrefs, &mut outs, rows, kb, nq, SLOTS, HIDDEN, &st).unwrap();
            for z in 0..12 {
                let mut one = DevBuf::alloc(n * 4).unwrap();
                block_attn_res(bl, &partial, &queries[z], &mut one, rows, kb, nq, SLOTS, HIDDEN, &st).unwrap();
                st.sync().unwrap();
                let (mut a, mut b) = (vec![0f32; n], vec![0f32; n]);
                outs[z].download(&mut a).unwrap();
                one.download(&mut b).unwrap();
                let bad = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                assert_eq!(bad, 0, "kb={kb} rows={rows} set {z}: {bad} of {n} differ from the single call");
            }
        }
    }
}
