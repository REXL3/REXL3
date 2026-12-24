//! GPU parity across Nemotron Decision's EXL3 row-count crossover.
//!
//! Serving runs EXL3 projections through the decode kernel in 128-row chunks at or below
//! `DECODE_CROSSOVER_ROWS` (1024), and through `forward_prefill_pinned_any_io` above it. This test uses the
//! decision model's square 4096 x 4096 projection shape at 3 bpw, an F16 activation input and an F32 output — the
//! serving call's dtypes — at 1031 rows, so the tail chunk is neither empty nor aligned. The two paths implement the
//! same effective matrix but accumulate in different orders, so the gate is the existing EXL3 tests' scaled error.
//!
//! Run: `cargo +1.89.0 test --release -p gb-model --test nemotron_decision_prefill_crossover -- --nocapture`.
//! Expected: one line `prefill/decode rows=1031 ...` and `ok. 1 passed` (the test returns early only on a host
//! without a CUDA device).

use gb_cuda::exl3_linear::{Dtype, Exl3Weights, MAX_DECODE_ROWS};
use gb_cuda::rt::DevBuf;
use gb_cuda::{device_available, Stream};
use gb_exl3::checkpoint::Group;
use gb_exl3::f16::f64_to_f16;
use gb_exl3::{Bits, Codebook};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + (hi - lo) * u
    }
}

fn synth(k: usize, n: usize, bits: usize, seed: u64) -> Exl3Weights {
    let mut r = Rng(seed);
    let k2 = 2 * bits;
    let words = k * n * k2 / 32;
    let trellis: Vec<i16> = (0..words).map(|_| r.next_u64() as i16).collect();
    let suh: Vec<u16> = (0..k).map(|_| f64_to_f16(r.uniform(0.2, 0.3) as f64)).collect();
    let svh: Vec<u16> = (0..n).map(|_| f64_to_f16(r.uniform(0.2, 0.3) as f64)).collect();
    let group = Group {
        prefix: String::new(),
        bits: Bits::from_twice(k2 as u8).expect("bits"),
        codebook: Codebook::Mul1,
        k,
        n,
        in_scales: "suh",
        out_scales: "svh",
        bias: false,
        files: vec![],
        bytes: 0,
    };
    Exl3Weights::from_parts(
        &group,
        DevBuf::from_slice(&trellis).expect("trellis"),
        DevBuf::from_slice(&suh).expect("suh"),
        DevBuf::from_slice(&svh).expect("svh"),
        None,
    )
    .expect("from_parts")
}

fn scaled_err(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6) as f64;
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((*x as f64 - *y as f64).abs())) / scale
}

#[test]
fn pinned_prefill_over_1024_rows_matches_the_decode_chunks() {
    if !device_available() {
        println!("not run: no device");
        return;
    }
    let st = Stream::new_nonblocking().expect("stream");
    let (rows, k, n, bits) = (1031usize, 4096usize, 4096usize, 3usize);
    assert!(rows > gb_model::families::nemotron_decision::device::DECODE_CROSSOVER_ROWS);
    let w = synth(k, n, bits, 0xd31c10);

    let mut r = Rng(0x1031);
    let x: Vec<u16> = (0..rows * k).map(|_| f64_to_f16(r.uniform(-1.0, 1.0) as f64)).collect();
    let x = DevBuf::from_slice(&x).expect("x");
    let decode_y = DevBuf::zeroed(rows * n * 4).expect("decode output");
    let mut prefill_y = DevBuf::zeroed(rows * n * 4).expect("prefill output");
    let mut decode_ws = DevBuf::zeroed(w.workspace_bytes(MAX_DECODE_ROWS).max(4 << 20)).expect("decode workspace");
    gb_cuda::rt::device_sync().expect("setup landed");

    // The serving decode side of the crossover: independent 128-row chunks over the flat input/output.
    let mut done = 0usize;
    while done < rows {
        let m = (rows - done).min(MAX_DECODE_ROWS);
        let xb = x.slice(done * k * 2, m * k * 2);
        let mut yb = decode_y.slice(done * n * 4, m * n * 4);
        w.forward_any(&xb, &mut yb, m, Dtype::F16, Dtype::F32, &mut decode_ws, &st).expect("decode chunk");
        done += m;
    }

    // The serving prefill side: one pinned reconstruct + cuBLAS GEMM call, with separate F16 input and F32 output.
    let mut scratch = DevBuf::zeroed_view(w.prefill_scratch_bytes(rows)).expect("prefill scratch");
    w.forward_prefill_pinned_any_io(&x, &mut prefill_y, rows, Dtype::F16, Dtype::F32, &mut scratch, &st).expect("pinned prefill");
    st.sync().expect("sync");

    let decode = decode_y.to_vec::<f32>().expect("decode d2h");
    let prefill = prefill_y.to_vec::<f32>().expect("prefill d2h");
    let err = scaled_err(&prefill, &decode);
    let max_abs = prefill.iter().zip(&decode).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("prefill/decode rows={rows} k={k} n={n} bits={bits}: err/scale {err:.3e}, max_abs {max_abs:.3e}");
    assert!(err < 5e-3, "prefill/decode parity err/scale {err:.3e}");
}
