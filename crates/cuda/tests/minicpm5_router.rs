//! MiniCPM5-MoE's strict-fp32 router against its bit-exact host mirror: random and adversarial logits, correction-bias
//! semantics, exact ties, row invariance up to prefill-sized batches, and a pinned golden hash. GPU tests skip when there
//! is no device.
#![cfg(not(gb_no_cuda))]
mod common;

use common::Rng;
use core::ffi::c_void;
use gb_cuda::minicpm5_router as m5r;
use gb_cuda::num::f32_to_bf16;
use gb_cuda::{device_available, DevBuf, Stream};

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
fn cp(b: &DevBuf) -> *const c_void {
    b.ptr() as *const c_void
}

fn run_route(st: &Stream, x: &[u16], gate: &[f32], bias: &[f32], rows: usize) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    assert_eq!((x.len(), gate.len(), bias.len()), (rows * m5r::HIDDEN, m5r::EXPERTS * m5r::HIDDEN, m5r::EXPERTS));
    let xd = up(x);
    let gd = up(gate);
    let bd = up(bias);
    let logits = DevBuf::zeroed(rows * m5r::EXPERTS * 4).unwrap();
    let pick = DevBuf::zeroed(rows * m5r::TOP_K * 4).unwrap();
    let wts = DevBuf::zeroed(rows * m5r::TOP_K * 4).unwrap();
    unsafe {
        m5r::route(cp(&xd), cp(&gd), cp(&bd), rows, m5r::ROUTE_SCALE, logits.ptr(), pick.ptr(), wts.ptr(), st).unwrap();
    }
    st.sync().unwrap();
    (logits.to_vec().unwrap(), pick.to_vec().unwrap(), wts.to_vec().unwrap())
}

fn run_select(st: &Stream, logits: &[f32], bias: &[f32], rows: usize) -> (Vec<i32>, Vec<f32>) {
    assert_eq!(logits.len(), rows * m5r::EXPERTS);
    let ld = up(logits);
    let bd = up(bias);
    let pick = DevBuf::zeroed(rows * m5r::TOP_K * 4).unwrap();
    let wts = DevBuf::zeroed(rows * m5r::TOP_K * 4).unwrap();
    unsafe {
        m5r::select(cp(&ld), cp(&bd), rows, m5r::EXPERTS, m5r::TOP_K, m5r::ROUTE_SCALE, pick.ptr(), wts.ptr(), st).unwrap();
    }
    st.sync().unwrap();
    (pick.to_vec().unwrap(), wts.to_vec().unwrap())
}

fn bits_f32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_same_row(what: &str, got: &(Vec<f32>, Vec<i32>, Vec<f32>), want: &(Vec<f32>, Vec<i32>, Vec<f32>)) {
    assert_eq!(bits_f32(&got.0), bits_f32(&want.0), "{what}: logits bits");
    assert_eq!(got.1, want.1, "{what}: picks");
    assert_eq!(bits_f32(&got.2), bits_f32(&want.2), "{what}: weight bits");
}

fn random_case(rng: &mut Rng, rows: usize) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
    // Activation-sized bf16 values and a small fp32 gate, so logits cover the sigmoid's sensitive range without all
    // saturating. Occasional larger values exercise saturation too.
    let x: Vec<u16> = (0..rows * m5r::HIDDEN)
        .map(|i| {
            let heavy = if i % 997 == 0 { 20.0 } else { 1.0 };
            f32_to_bf16(rng.uniform(-0.7, 0.7) * heavy)
        })
        .collect();
    let gate: Vec<f32> = (0..m5r::EXPERTS * m5r::HIDDEN).map(|_| rng.uniform(-0.025, 0.025)).collect();
    let bias: Vec<f32> = (0..m5r::EXPERTS).map(|_| rng.uniform(-0.15, 0.15)).collect();
    (x, gate, bias)
}

#[test]
fn random_rows_match_the_host_mirror_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x5150_1550);
    let rows = 7;
    let (x, gate, bias) = random_case(&mut rng, rows);
    let host = m5r::route_host(&x, &gate, &bias, rows, m5r::HIDDEN, m5r::EXPERTS, m5r::TOP_K, m5r::ROUTE_SCALE);
    let dev = run_route(&st, &x, &gate, &bias, rows);
    assert_same_row("random router rows", &dev, &host);
}

#[test]
fn adversarial_selection_matches_the_host_mirror_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    let rows = 4;
    let mut logits = vec![0.0f32; rows * m5r::EXPERTS];
    // row 0: all zero, an exact 160-way tie; row 1: the same scores but expert 159 biased into first place
    for e in 0..m5r::EXPERTS {
        logits[m5r::EXPERTS + e] = 0.0;
    }
    // row 2: repeated high keys at exact bit equality, with lower ids expected first
    for e in 0..m5r::EXPERTS {
        logits[2 * m5r::EXPERTS + e] = -30.0 + (e % 19) as f32 * 0.01;
    }
    for e in [7, 23, 100, 159] {
        logits[2 * m5r::EXPERTS + e] = 3.0;
    }
    // row 3: saturated positive and negative logits
    for e in 0..m5r::EXPERTS {
        logits[3 * m5r::EXPERTS + e] = if e % 2 == 0 { 80.0 } else { -80.0 };
    }
    let mut bias = vec![0.0f32; m5r::EXPERTS];
    bias[159] = 1.0;
    let (pick, wts) = run_select(&st, &logits, &bias, rows);
    let mut hp = vec![0i32; rows * m5r::TOP_K];
    let mut hw = vec![0.0f32; rows * m5r::TOP_K];
    for r in 0..rows {
        m5r::select_mirror(
            &logits[r * m5r::EXPERTS..(r + 1) * m5r::EXPERTS],
            &bias,
            m5r::TOP_K,
            m5r::ROUTE_SCALE,
            &mut hp[r * m5r::TOP_K..(r + 1) * m5r::TOP_K],
            &mut hw[r * m5r::TOP_K..(r + 1) * m5r::TOP_K],
        );
    }
    assert_eq!(pick, hp, "adversarial picks");
    assert_eq!(bits_f32(&wts), bits_f32(&hw), "adversarial weight bits");

    // Explicit semantic checks: the shared bias chooses expert 159 first on both all-zero rows, but every sigmoid score,
    // therefore every weight, is the same as if the bias had not been there. A zero-bias all-zero row ties upward by id.
    assert_eq!(pick[0], 159);
    assert_eq!(&pick[1..m5r::TOP_K], &(0..15).collect::<Vec<i32>>()[..]);
    assert_eq!(pick[m5r::TOP_K], 159);
    assert_eq!(bits_f32(&wts[..m5r::TOP_K]), bits_f32(&wts[m5r::TOP_K..2 * m5r::TOP_K]));
    assert_eq!(&pick[2 * m5r::TOP_K..2 * m5r::TOP_K + 4], &[159, 7, 23, 100]);
    assert!(wts[3 * m5r::TOP_K..4 * m5r::TOP_K].iter().all(|w| w.is_finite()));
    let zero_bias = vec![0.0f32; m5r::EXPERTS];
    let (zero_pick, _) = run_select(&st, &logits[..m5r::EXPERTS], &zero_bias, 1);
    assert_eq!(zero_pick, (0..m5r::TOP_K as i32).collect::<Vec<_>>());
    let tied = 2 * m5r::EXPERTS;
    let (tie_pick, _) = run_select(&st, &logits[tied..tied + m5r::EXPERTS], &zero_bias, 1);
    assert_eq!(&tie_pick[..4], &[7, 23, 100, 159]);
}

#[test]
fn rows_one_through_2048_are_bit_invariant() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x2048_5160);
    let (_, gate, bias) = random_case(&mut rng, 1);
    let target_row: Vec<u16> = (0..m5r::HIDDEN).map(|_| f32_to_bf16(rng.uniform(-0.7, 0.7))).collect();
    let mut pinned: Option<(Vec<u32>, Vec<i32>, Vec<u32>)> = None;
    for rows in [1usize, 2, 7, 16, 64, 512, 2048] {
        let at = (rows * 5 + 3) % rows;
        let mut x: Vec<u16> = (0..rows * m5r::HIDDEN).map(|_| f32_to_bf16(rng.uniform(-0.7, 0.7))).collect();
        x[at * m5r::HIDDEN..(at + 1) * m5r::HIDDEN].copy_from_slice(&target_row);
        let got = run_route(&st, &x, &gate, &bias, rows);
        let row = (
            bits_f32(&got.0[at * m5r::EXPERTS..(at + 1) * m5r::EXPERTS]),
            got.1[at * m5r::TOP_K..(at + 1) * m5r::TOP_K].to_vec(),
            bits_f32(&got.2[at * m5r::TOP_K..(at + 1) * m5r::TOP_K]),
        );
        if let Some(want) = &pinned {
            assert_eq!(&row, want, "row {at} moved when rows became {rows}");
        } else {
            pinned = Some(row);
        }
    }
}

fn fnv1a_bits(parts: &[&[u8]]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for part in parts {
        for &b in *part {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}
fn bytes_i32(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

// Printed on sm_121 with REXL3_GOLDEN_WRITE=1, then pinned here. This catches an accidental arithmetic-order change even
// when the deterministic host mirror was changed alongside the kernel.
const GOLDEN: &[(&str, u64)] = &[("sm_121", 0x579a_ae55_37c2_81c4)];

#[test]
fn the_router_golden_hash_is_pinned() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x60_1d_e5);
    let rows = 5;
    let (x, gate, bias) = random_case(&mut rng, rows);
    let got = run_route(&st, &x, &gate, &bias, rows);
    let (lb, pb, wb) = (bytes_f32(&got.0), bytes_i32(&got.1), bytes_f32(&got.2));
    let h = fnv1a_bits(&[&lb, &pb, &wb]);
    common::golden::check_pin(GOLDEN, "the MiniCPM5 router's logits, picks and weights hash", h);
}
