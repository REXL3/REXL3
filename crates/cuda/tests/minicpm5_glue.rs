//! MiniCPM5-MoE attention glue against bit-exact host mirrors: T5 RMSNorm, q|gate split + rotate-half RoPE, row
//! invariance, the 524,287-position table end, invalid-position fail-safe behaviour, and a pinned golden hash. GPU tests
//! skip when there is no device.
#![cfg(not(gb_no_cuda))]
mod common;

use common::Rng;
use core::ffi::c_void;
use gb_cuda::minicpm5_glue as m5g;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, glue, DevBuf, Stream};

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
fn zeros(bytes: usize) -> DevBuf {
    DevBuf::zeroed(bytes).unwrap()
}

fn run_norm(st: &Stream, x: &[u16], w: &[u16], rows: usize, hidden: usize, eps: f32) -> Vec<u16> {
    assert_eq!((x.len(), w.len()), (rows * hidden, hidden));
    let xd = up(x);
    let wd = up(w);
    let out = zeros(rows * hidden * 2);
    unsafe { m5g::rmsnorm_t5(cp(&xd), cp(&wd), rows, hidden, eps, out.ptr(), st).unwrap() };
    st.sync().unwrap();
    out.to_vec().unwrap()
}

#[allow(clippy::too_many_arguments)]
fn run_rope(
    st: &Stream,
    table: &m5g::RopeTable,
    qg: &[u16],
    k: &[u16],
    positions: &[i32],
    rows: usize,
    heads: usize,
    kv_heads: usize,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let dim = table.head_dim();
    assert_eq!(qg.len(), rows * heads * 2 * dim);
    assert_eq!(k.len(), rows * kv_heads * dim);
    assert_eq!(positions.len(), rows);
    let qgd = up(qg);
    let kd = up(k);
    let pd = up(positions);
    let q = zeros(rows * heads * dim * 2);
    let gate = zeros(rows * heads * dim * 2);
    let ko = zeros(rows * kv_heads * dim * 2);
    unsafe {
        m5g::qgate_split_rope(cp(&qgd), cp(&kd), table, cp(&pd), rows, heads, kv_heads, q.ptr(), gate.ptr(), ko.ptr(), st)
            .unwrap();
    }
    st.sync().unwrap();
    (q.to_vec().unwrap(), gate.to_vec().unwrap(), ko.to_vec().unwrap())
}

fn rand_bf16(rng: &mut Rng, n: usize) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let heavy = if i % 991 == 0 { 25.0 } else { 1.0 };
            f32_to_bf16(rng.uniform(-0.8, 0.8) * heavy)
        })
        .collect()
}

#[test]
fn t5_rmsnorm_matches_the_host_mirror_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x5eed_2048);
    let hidden = 2048;
    let rows = 7;
    let x = rand_bf16(&mut rng, rows * hidden);
    let w: Vec<u16> = (0..hidden).map(|_| f32_to_bf16(rng.uniform(0.4, 1.6))).collect();
    let got = run_norm(&st, &x, &w, rows, hidden, 1e-6);
    for r in 0..rows {
        let want = m5g::rmsnorm_t5_mirror_row(&x[r * hidden..(r + 1) * hidden], &w, 1e-6);
        assert_eq!(&got[r * hidden..(r + 1) * hidden], &want[..], "row {r} bits");
    }
}

#[test]
fn t5_rmsnorm_rows_are_bit_invariant() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x5151_2048);
    let hidden = 2048;
    let target = rand_bf16(&mut rng, hidden);
    let w: Vec<u16> = (0..hidden).map(|_| f32_to_bf16(rng.uniform(0.4, 1.6))).collect();
    let want = m5g::rmsnorm_t5_mirror_row(&target, &w, 1e-6);
    for rows in [1usize, 2, 7, 16, 64] {
        let at = (rows * 3 + 1) % rows;
        let mut x = rand_bf16(&mut rng, rows * hidden);
        x[at * hidden..(at + 1) * hidden].copy_from_slice(&target);
        let got = run_norm(&st, &x, &w, rows, hidden, 1e-6);
        assert_eq!(&got[at * hidden..(at + 1) * hidden], &want[..], "row moved at rows={rows}");
    }
}

fn rope_case(rng: &mut Rng, rows: usize) -> (Vec<u16>, Vec<u16>) {
    let qg = rand_bf16(rng, rows * m5g::HEADS * 2 * m5g::HEAD_DIM);
    let k = rand_bf16(rng, rows * m5g::KV_HEADS * m5g::HEAD_DIM);
    (qg, k)
}

#[test]
fn qgate_rope_matches_the_host_mirror_bit_for_bit() {
    gpu!();
    let st = Stream::new().unwrap();
    let table = m5g::RopeTable::build(1024, m5g::HEAD_DIM, m5g::ROPE_THETA).unwrap();
    let positions = [0, 1, 127, 255, 256, 513, 1023];
    let rows = positions.len();
    let mut rng = Rng(0x5eed_204e);
    let (qg, k) = rope_case(&mut rng, rows);
    let got = run_rope(&st, &table, &qg, &k, &positions, rows, m5g::HEADS, m5g::KV_HEADS);
    let (cos, sin) = m5g::rope_values(1024, m5g::HEAD_DIM, m5g::ROPE_THETA);
    let want = m5g::qgate_split_rope_mirror(&qg, &k, &cos, &sin, &positions, rows, m5g::HEADS, m5g::KV_HEADS, m5g::HEAD_DIM);
    assert_eq!(got, want);
}

#[test]
fn qgate_rope_rows_are_bit_invariant() {
    gpu!();
    let st = Stream::new().unwrap();
    let table = m5g::RopeTable::build(1024, m5g::HEAD_DIM, m5g::ROPE_THETA).unwrap();
    let mut rng = Rng(0x524b_524b);
    let target_q = rand_bf16(&mut rng, m5g::HEADS * 2 * m5g::HEAD_DIM);
    let target_k = rand_bf16(&mut rng, m5g::KV_HEADS * m5g::HEAD_DIM);
    let target_pos = 771i32;
    let mut pinned = None;
    for rows in [1usize, 3, 16, 64, 128, 513] {
        let at = (rows * 7 + 2) % rows;
        let (mut qg, mut k) = rope_case(&mut rng, rows);
        qg[at * target_q.len()..(at + 1) * target_q.len()].copy_from_slice(&target_q);
        k[at * target_k.len()..(at + 1) * target_k.len()].copy_from_slice(&target_k);
        let mut positions: Vec<i32> = (0..rows).map(|r| ((r * 37 + 11) % 1024) as i32).collect();
        positions[at] = target_pos;
        let got = run_rope(&st, &table, &qg, &k, &positions, rows, m5g::HEADS, m5g::KV_HEADS);
        let qlen = m5g::HEADS * m5g::HEAD_DIM;
        let klen = m5g::KV_HEADS * m5g::HEAD_DIM;
        let row = (
            got.0[at * qlen..(at + 1) * qlen].to_vec(),
            got.1[at * qlen..(at + 1) * qlen].to_vec(),
            got.2[at * klen..(at + 1) * klen].to_vec(),
        );
        if let Some(want) = &pinned {
            assert_eq!(&row, want, "rope row moved at rows={rows}");
        } else {
            pinned = Some(row);
        }
    }
}

#[test]
fn rope_table_end_at_524287_matches_f64_reference_math() {
    gpu!();
    let st = Stream::new().unwrap();
    let table = m5g::RopeTable::build(m5g::MAX_POSITIONS, m5g::HEAD_DIM, m5g::ROPE_THETA).unwrap();
    assert_eq!(table.bytes(), 268_435_456);
    let mut rng = Rng(0x524287);
    let (qg, k) = rope_case(&mut rng, 1);
    let positions = [524_287i32];
    let (q, gate, ko) = run_rope(&st, &table, &qg, &k, &positions, 1, m5g::HEADS, m5g::KV_HEADS);
    assert_eq!(gate.len(), m5g::HEADS * m5g::HEAD_DIM);
    assert_eq!(ko.len(), m5g::KV_HEADS * m5g::HEAD_DIM);

    // Check every rotated output against the f64 angle formula at the final supported position, without keeping a second
    // 256 MiB host table alive. The operation order here is the kernel's exact fp32 order once c/s are read.
    let half = m5g::HEAD_DIM / 2;
    for d in 0..half {
        let inv = 1.0 / m5g::ROPE_THETA.powf((2 * d) as f64 / m5g::HEAD_DIM as f64);
        let angle = 524_287.0f64 * inv;
        let (c, s) = (angle.cos() as f32, angle.sin() as f32);
        for h in 0..m5g::HEADS {
            let src = &qg[h * 2 * m5g::HEAD_DIM..h * 2 * m5g::HEAD_DIM + m5g::HEAD_DIM];
            let a = gb_cuda::num::bf16_to_f32(src[d]);
            let b = gb_cuda::num::bf16_to_f32(src[d + half]);
            assert_eq!(q[h * m5g::HEAD_DIM + d], f32_to_bf16(a * c - b * s), "q head {h} pair {d}");
            assert_eq!(q[h * m5g::HEAD_DIM + d + half], f32_to_bf16(b * c + a * s));
        }
    }
}

fn ulp_diff(a: u16, b: u16) -> u32 {
    let ord = |u: u16| -> i32 {
        if u & 0x8000 != 0 {
            -((u & 0x7FFF) as i32)
        } else {
            u as i32
        }
    };
    (ord(a) - ord(b)).unsigned_abs()
}

// MiniCPM5 reuses the existing shape-generic output gate rather than carrying a second implementation. Exercise it in
// exactly the model's [row, head, head_dim] population and compare against the mathematically rounded bf16 result; the
// f64 mirror may differ from CUDA expf by at most one output ulp on rare elements.
#[test]
fn the_reused_gate_mul_matches_sigmoid_gating_at_minicpm5_shape() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x6a7e_512);
    let n = 5 * m5g::HEADS * m5g::HEAD_DIM;
    let attn = rand_bf16(&mut rng, n);
    let gate = rand_bf16(&mut rng, n);
    let (da, dg) = (up(&attn), up(&gate));
    let out = zeros(n * 2);
    unsafe { glue::gate_mul(cp(&da), cp(&dg), out.ptr(), n, &st).unwrap() };
    st.sync().unwrap();
    let got: Vec<u16> = out.to_vec().unwrap();
    let want: Vec<u16> = (0..n)
        .map(|i| {
            let x = bf16_to_f32(attn[i]) as f64;
            let g = bf16_to_f32(gate[i]) as f64;
            f32_to_bf16((x * (1.0 / (1.0 + (-g).exp()))) as f32)
        })
        .collect();
    let mut worst = 0;
    let mut diffs = 0;
    for (&g, &w) in got.iter().zip(&want) {
        worst = worst.max(ulp_diff(g, w));
        diffs += (g != w) as usize;
    }
    assert!(worst <= 1 && diffs * 100 <= n, "gate_mul: worst {worst} ulp, {diffs}/{n} differ");
}

#[test]
fn out_of_range_positions_write_zero_rotated_rows_without_faulting() {
    gpu!();
    let st = Stream::new().unwrap();
    let table = m5g::RopeTable::build(16, m5g::HEAD_DIM, m5g::ROPE_THETA).unwrap();
    let mut rng = Rng(0xbad_05);
    let (qg, k) = rope_case(&mut rng, 2);
    let positions = [-1i32, 16];
    let (q, gate, ko) = run_rope(&st, &table, &qg, &k, &positions, 2, m5g::HEADS, m5g::KV_HEADS);
    assert!(q.iter().all(|&v| v == 0));
    assert!(ko.iter().all(|&v| v == 0));
    assert!(gate.iter().any(|&v| v != 0), "the unrotated gate half is still copied");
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
fn bytes_u16(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

// Printed on sm_121 with REXL3_GOLDEN_WRITE=1, then pinned here.
const GOLDEN: &[(&str, u64)] = &[("sm_121", 0xf4b6_38ca_1aa9_1f90)];

#[test]
fn the_attention_glue_golden_hash_is_pinned() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut rng = Rng(0x60_1d_e5);
    let rows = 5;
    let hidden = 2048;
    let x = rand_bf16(&mut rng, rows * hidden);
    let w: Vec<u16> = (0..hidden).map(|_| f32_to_bf16(rng.uniform(0.4, 1.6))).collect();
    let norm = run_norm(&st, &x, &w, rows, hidden, 1e-6);

    let table = m5g::RopeTable::build(1024, m5g::HEAD_DIM, m5g::ROPE_THETA).unwrap();
    let positions = [0, 1, 127, 513, 1023];
    let (qg, k) = rope_case(&mut rng, rows);
    let rope = run_rope(&st, &table, &qg, &k, &positions, rows, m5g::HEADS, m5g::KV_HEADS);
    let parts = [bytes_u16(&norm), bytes_u16(&rope.0), bytes_u16(&rope.1), bytes_u16(&rope.2)];
    let h = fnv1a_bytes(&[&parts[0], &parts[1], &parts[2], &parts[3]]);
    common::golden::check_pin(GOLDEN, "the MiniCPM5 attention glue hash", h);
}
