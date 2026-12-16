//! Row invariance of `gb_cuda::inkling2_loop::message_gate`: a pass of N rows (the row-tiled prompt kernel above 8 rows, the
//! one-CTA-per-row kernel with `REXL3_INKLING2_MG_TILE=0`) gives every row the same bits as a one-row call (the decode path). Run once
//! per tile choice, each in its own process (the choice is read once):
//!
//!     for t in 0 2 4 8; do REXL3_INKLING2_MG_TILE=$t cargo test -p gb-cuda --release --test inkling2_message_gate_rows; done
#![cfg(not(gb_no_cuda))]

use gb_cuda::inkling2_loop::message_gate;
use gb_cuda::{device_available, DevBuf, Stream};

const HIDDEN: usize = 2304;
const RANK: usize = 64;

/// The decode-sized gate path keeps its rank values in module-scope device memory (`g_mg`, one per process), so tests that launch
/// it from different threads (own streams) take turns.
static G_MG: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
fn message_gate_rows_match_one_row_calls_bit_for_bit() {
    let _turn = G_MG.lock().unwrap_or_else(|e| e.into_inner());
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    let mut rng = Lcg(0x6d67_7469);
    let down = DevBuf::from_slice(&rng.bf16s(RANK * 2 * HIDDEN, 0.05)).unwrap();
    let fg = DevBuf::from_slice(&rng.bf16s(HIDDEN * RANK, 0.05)).unwrap();
    let gn = DevBuf::from_slice(&rng.bf16s(HIDDEN * RANK, 0.05)).unwrap();
    let mut one_h = DevBuf::alloc(HIDDEN * 4).unwrap();
    let mut one_m = DevBuf::alloc(HIDDEN * 4).unwrap();
    let mut one_o = DevBuf::alloc(HIDDEN * 4).unwrap();
    // Row counts on both sides of the 8-row switch, tails of every tile size, and a full 512-row prompt pass.
    for &rows in &[1usize, 7, 8, 9, 13, 17, 64, 255, 512] {
        let hv = rng.f32s(rows * HIDDEN, 1.5);
        let mv = rng.f32s(rows * HIDDEN, 0.7);
        let h = DevBuf::from_slice(&hv).unwrap();
        let msg = DevBuf::from_slice(&mv).unwrap();
        let mut out = DevBuf::alloc(rows * HIDDEN * 4).unwrap();
        message_gate(&h, &msg, &down, &fg, &gn, &mut out, rows, HIDDEN, RANK, 1e-6, &st).unwrap();
        st.sync().unwrap();
        let mut got = vec![0f32; rows * HIDDEN];
        out.download(&mut got).unwrap();
        for r in 0..rows {
            one_h.upload(&hv[r * HIDDEN..(r + 1) * HIDDEN]).unwrap();
            one_m.upload(&mv[r * HIDDEN..(r + 1) * HIDDEN]).unwrap();
            message_gate(&one_h, &one_m, &down, &fg, &gn, &mut one_o, 1, HIDDEN, RANK, 1e-6, &st).unwrap();
            st.sync().unwrap();
            let mut want = vec![0f32; HIDDEN];
            one_o.download(&mut want).unwrap();
            let row = &got[r * HIDDEN..(r + 1) * HIDDEN];
            let bad = row.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(bad, 0, "rows={rows} row {r}: {bad} of {HIDDEN} outputs differ from the one-row call");
        }
    }
}

/// `message_gate_n` (the q/k/v gates of a layer visit in one launch pair) and `rmsnorm_f32in_n` give every gate and norm the bits of
/// its own single call, for decode-sized row counts (one launch) and prompt widths (one call per gate).
#[test]
fn batched_gates_and_norms_match_single_calls_bit_for_bit() {
    use gb_cuda::inkling2_loop::{message_gate_n, rmsnorm_f32in, rmsnorm_f32in_n, GateIo};
    let _turn = G_MG.lock().unwrap_or_else(|e| e.into_inner());
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    let mut rng = Lcg(0x6733_6e72);
    let w: Vec<[DevBuf; 4]> = (0..3)
        .map(|_| {
            [
                DevBuf::from_slice(&rng.bf16s(RANK * 2 * HIDDEN, 0.05)).unwrap(),
                DevBuf::from_slice(&rng.bf16s(HIDDEN * RANK, 0.05)).unwrap(),
                DevBuf::from_slice(&rng.bf16s(HIDDEN * RANK, 0.05)).unwrap(),
                DevBuf::from_slice(&rng.bf16s(HIDDEN, 1.0)).unwrap(),
            ]
        })
        .collect();
    let bits = |b: &DevBuf, n: usize| -> Vec<u32> {
        st.sync().unwrap();
        let mut v = vec![0f32; n];
        b.download(&mut v).unwrap();
        v.iter().map(|x| x.to_bits()).collect()
    };
    let bits16 = |b: &DevBuf, n: usize| -> Vec<u16> {
        st.sync().unwrap();
        let mut v = vec![0u16; n];
        b.download(&mut v).unwrap();
        v
    };
    for &rows in &[1usize, 2, 5, 8, 9, 33] {
        for n in 1..=3usize {
            let hs: Vec<DevBuf> = (0..n).map(|_| DevBuf::from_slice(&rng.f32s(rows * HIDDEN, 1.5)).unwrap()).collect();
            let ms: Vec<DevBuf> = (0..n).map(|_| DevBuf::from_slice(&rng.f32s(rows * HIDDEN, 0.7)).unwrap()).collect();
            let mut outs: Vec<DevBuf> = (0..n).map(|_| DevBuf::alloc(rows * HIDDEN * 4).unwrap()).collect();
            {
                let mut gates: Vec<GateIo<'_>> = outs
                    .iter_mut()
                    .enumerate()
                    .map(|(z, o)| GateIo { h: &hs[z], msg: &ms[z], down: &w[z][0], forget: &w[z][1], gain: &w[z][2], out: o })
                    .collect();
                message_gate_n(&mut gates, rows, HIDDEN, RANK, 1e-6, &st).unwrap();
            }
            let mut ys: Vec<DevBuf> = (0..n).map(|_| DevBuf::alloc(rows * HIDDEN * 2).unwrap()).collect();
            {
                let mut calls: Vec<(&DevBuf, &DevBuf, &mut DevBuf)> =
                    ys.iter_mut().enumerate().map(|(z, y)| (&outs[z], &w[z][3], y)).collect();
                rmsnorm_f32in_n(&mut calls, rows, HIDDEN, 1e-6, &st).unwrap();
            }
            for z in 0..n {
                let mut want = DevBuf::alloc(rows * HIDDEN * 4).unwrap();
                message_gate(&hs[z], &ms[z], &w[z][0], &w[z][1], &w[z][2], &mut want, rows, HIDDEN, RANK, 1e-6, &st).unwrap();
                let mut want_y = DevBuf::alloc(rows * HIDDEN * 2).unwrap();
                rmsnorm_f32in(&want, &w[z][3], &mut want_y, rows, HIDDEN, 1e-6, &st).unwrap();
                assert_eq!(bits(&outs[z], rows * HIDDEN), bits(&want, rows * HIDDEN), "gate rows={rows} n={n} z={z}");
                assert_eq!(bits16(&ys[z], rows * HIDDEN), bits16(&want_y, rows * HIDDEN), "norm rows={rows} n={n} z={z}");
            }
        }
    }
}
