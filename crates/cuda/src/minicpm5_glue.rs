//! MiniCPM5-MoE attention glue (kernels in `csrc/minicpm5_glue.cu`): exact T5-style RMSNorm and the gated q projection
//! split + 524k-position rotate-half RoPE. MiniCPM5 has no q/k RMSNorms, so the shape-generic `glue::attn_prep` cannot be
//! reused; the attention output gate itself is the existing shape-generic `glue::gate_mul` and intentionally has no copy here.
//!
//! T5 RMSNorm is not the same rounding sequence as the engine's fp32-weight norm: the variance and scaling are fp32, the
//! scaled activation is rounded to bf16, and only then is it multiplied by the bf16 weight. [`rmsnorm_t5_mirror_row`]
//! implements the same fixed reduction and rounding order as the device kernel.
//!
//! The RoPE table is built on the host in f64 exactly as `rope_parameters.rope_theta = 5e6` requires, stored as fp32
//! `[max_pos, head_dim / 2]` cosine and sine tables on device, and read by the kernel. Rotate-half pairs are `(d, d + 64)`
//! for MiniCPM5's `head_dim = 128`, not adjacent pairs. The q projection's 256 columns per head are split as first-128
//! query / second-128 gate, matching the checkpoint's `q_proj` layout after it is dequantized.
//!
//! Row invariance: no output bit depends on its row index, on `rows`, or on how rows are split across launches.
//!
//! # Safety
//! As in `glue`: raw pointers must address device memory of the size implied by the shapes and stay alive until the
//! stream has run the launch. The launchers return without synchronising. Zero rows is a successful no-op. A position
//! outside `[0, max_pos)` cannot be reported synchronously by a device kernel; it writes zero rotated q/k values rather
//! than reading outside the table. Engine position generation must reject such a row before launch.
#![allow(clippy::missing_safety_doc)]

use core::ffi::c_void;

use crate::num::{bf16_to_f32, f32_to_bf16};
use crate::rt::{CudaError, DevBuf, Stream};

pub const HEADS: usize = 32;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const MAX_POSITIONS: usize = 524_288;
pub const ROPE_THETA: f64 = 5_000_000.0;
const NORM_THREADS: usize = 256;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_m5_rmsnorm_t5(
            x: *const c_void,
            w: *const c_void,
            out: *mut c_void,
            rows: i32,
            hidden: i32,
            eps: f32,
            s: *mut c_void,
        ) -> i32;
        pub fn gb_m5_qgate_split_rope(
            qg: *const c_void,
            k: *const c_void,
            cos_t: *const c_void,
            sin_t: *const c_void,
            positions: *const c_void,
            q_out: *mut c_void,
            gate_out: *mut c_void,
            k_out: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            head_dim: i32,
            max_pos: i32,
            s: *mut c_void,
        ) -> i32;
    }
}

fn i(v: usize) -> Result<i32, CudaError> {
    i32::try_from(v).map_err(|_| CudaError(1))
}

/// Host fp32 cosine and sine tables `[max_pos, head_dim / 2]`: inverse frequencies in f64,
/// `1 / theta^((2i) / head_dim)`, angles in f64, results rounded once to fp32.
pub fn rope_values(max_pos: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    assert!(head_dim >= 2 && head_dim % 2 == 0, "head_dim must be even");
    assert!(theta.is_finite() && theta > 0.0, "theta must be positive");
    let half = head_dim / 2;
    let mut inv = vec![0.0f64; half];
    for (i, v) in inv.iter_mut().enumerate() {
        *v = 1.0 / theta.powf((2 * i) as f64 / head_dim as f64);
    }
    let mut cos = vec![0.0f32; max_pos * half];
    let mut sin = vec![0.0f32; max_pos * half];
    for pos in 0..max_pos {
        for (i, f) in inv.iter().enumerate() {
            let angle = pos as f64 * *f;
            cos[pos * half + i] = angle.cos() as f32;
            sin[pos * half + i] = angle.sin() as f32;
        }
    }
    (cos, sin)
}

/// Device bytes held by a RoPE table (`cos` plus `sin`, fp32). MiniCPM5's full table is 256 MiB.
pub fn rope_table_bytes(max_pos: usize, head_dim: usize) -> usize {
    max_pos * (head_dim / 2) * 4 * 2
}

/// The fp32 RoPE tables on device. Build once at boot; the full MiniCPM5 table is `MAX_POSITIONS x 64` per side.
pub struct RopeTable {
    cos: DevBuf,
    sin: DevBuf,
    max_pos: usize,
    head_dim: usize,
}

impl RopeTable {
    pub fn build(max_pos: usize, head_dim: usize, theta: f64) -> Result<Self, CudaError> {
        let (cos, sin) = rope_values(max_pos, head_dim, theta);
        Ok(Self { cos: DevBuf::from_slice(&cos)?, sin: DevBuf::from_slice(&sin)?, max_pos, head_dim })
    }

    pub fn cos_ptr(&self) -> *const c_void {
        self.cos.ptr() as *const c_void
    }
    pub fn sin_ptr(&self) -> *const c_void {
        self.sin.ptr() as *const c_void
    }
    pub fn max_pos(&self) -> usize {
        self.max_pos
    }
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
    pub fn bytes(&self) -> usize {
        rope_table_bytes(self.max_pos, self.head_dim)
    }
}

/// T5 RMSNorm of bf16 `x`/`w` rows into bf16 `out`.
pub unsafe fn rmsnorm_t5(
    x: *const c_void,
    w: *const c_void,
    rows: usize,
    hidden: usize,
    eps: f32,
    out: *mut c_void,
    stream: &Stream,
) -> Result<(), CudaError> {
    CudaError::check(ffi::gb_m5_rmsnorm_t5(x, w, out, i(rows)?, i(hidden)?, eps, stream.raw()))
}

/// Split q|gate and apply rotate-half RoPE. See the module documentation for the exact layouts.
#[allow(clippy::too_many_arguments)]
pub unsafe fn qgate_split_rope(
    qg: *const c_void,
    k: *const c_void,
    table: &RopeTable,
    positions: *const c_void,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    q_out: *mut c_void,
    gate_out: *mut c_void,
    k_out: *mut c_void,
    stream: &Stream,
) -> Result<(), CudaError> {
    CudaError::check(ffi::gb_m5_qgate_split_rope(
        qg,
        k,
        table.cos_ptr(),
        table.sin_ptr(),
        positions,
        q_out,
        gate_out,
        k_out,
        i(rows)?,
        i(heads)?,
        i(kv_heads)?,
        i(table.head_dim())?,
        i(table.max_pos())?,
        stream.raw(),
    ))
}

/// The device kernel's sum-of-squares order for one row: thread `t` owns columns `t, t + 256, ...`; partial sums fold
/// pairwise over 256 threads. This is a function of the row length alone, so the same row reduces identically in any batch.
fn sum_squares_mirror(x: &[f32]) -> f32 {
    let mut part = [0.0f32; NORM_THREADS];
    for (t, acc) in part.iter_mut().enumerate() {
        let mut i = t;
        while i < x.len() {
            *acc += x[i] * x[i];
            i += NORM_THREADS;
        }
    }
    for width in [128usize, 64, 32, 16, 8, 4, 2, 1] {
        let old = part;
        for t in 0..width {
            part[t] = old[t] + old[t + width];
        }
    }
    part[0]
}

/// One row of exact T5 RMSNorm in the device kernel's order. `x` and `w` are bf16 bits of the same length.
pub fn rmsnorm_t5_mirror_row(x: &[u16], w: &[u16], eps: f32) -> Vec<u16> {
    assert_eq!(x.len(), w.len());
    let xf: Vec<f32> = x.iter().map(|&v| bf16_to_f32(v)).collect();
    let inv = 1.0 / (sum_squares_mirror(&xf) / x.len() as f32 + eps).sqrt();
    x.iter()
        .zip(w)
        .map(|(&xv, &wv)| {
            let pre = f32_to_bf16(bf16_to_f32(xv) * inv);
            f32_to_bf16(bf16_to_f32(pre) * bf16_to_f32(wv))
        })
        .collect()
}

/// The full q|gate split + RoPE on host memory, in exactly the kernel's arithmetic order. Shapes are the device wrapper's:
/// `qg [rows, heads, 2*head_dim]`, `k [rows, kv_heads, head_dim]`, tables `[max_pos, head_dim/2]`.
#[allow(clippy::too_many_arguments)]
pub fn qgate_split_rope_mirror(
    qg: &[u16],
    k: &[u16],
    cos: &[f32],
    sin: &[f32],
    positions: &[i32],
    rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    assert!(head_dim >= 2 && head_dim % 2 == 0);
    let half = head_dim / 2;
    assert_eq!(qg.len(), rows * heads * 2 * head_dim);
    assert_eq!(k.len(), rows * kv_heads * head_dim);
    assert_eq!(positions.len(), rows);
    assert_eq!(cos.len(), sin.len());
    assert!(cos.len() % half == 0);
    let max_pos = cos.len() / half;
    let mut q_out = vec![0u16; rows * heads * head_dim];
    let mut gate_out = vec![0u16; rows * heads * head_dim];
    let mut k_out = vec![0u16; rows * kv_heads * head_dim];
    for (row, &pos) in positions.iter().enumerate().take(rows) {
        assert!(0 <= pos && (pos as usize) < max_pos, "position {pos} outside the table");
        for hh in 0..heads + kv_heads {
            let is_q = hh < heads;
            let (src, dst) = if is_q {
                let head = row * heads + hh;
                (&qg[head * 2 * head_dim..head * 2 * head_dim + head_dim], &mut q_out[head * head_dim..(head + 1) * head_dim])
            } else {
                let head = row * kv_heads + (hh - heads);
                (&k[head * head_dim..(head + 1) * head_dim], &mut k_out[head * head_dim..(head + 1) * head_dim])
            };
            for d in 0..half {
                if is_q {
                    let head = row * heads + hh;
                    let gs = &qg[head * 2 * head_dim + head_dim..head * 2 * head_dim + 2 * head_dim];
                    gate_out[head * head_dim + d] = gs[d];
                    gate_out[head * head_dim + d + half] = gs[d + half];
                }
                let c = cos[pos as usize * half + d];
                let s = sin[pos as usize * half + d];
                let a = bf16_to_f32(src[d]);
                let b = bf16_to_f32(src[d + half]);
                dst[d] = f32_to_bf16(a * c - b * s);
                dst[d + half] = f32_to_bf16(b * c + a * s);
            }
        }
    }
    (q_out, gate_out, k_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minicpm5_glue_rope_table_shape_and_f64_values() {
        assert_eq!(rope_table_bytes(MAX_POSITIONS, HEAD_DIM), 268_435_456);
        let (cos, sin) = rope_values(4, HEAD_DIM, ROPE_THETA);
        assert_eq!((cos.len(), sin.len()), (4 * 64, 4 * 64));
        assert_eq!((cos[0], sin[0]), (1.0, 0.0));
        assert_eq!(cos[64], (1.0f64).cos() as f32);
        assert_eq!(sin[64], (1.0f64).sin() as f32);
        let angle = 3.0f64 / ROPE_THETA.powf(126.0 / 128.0);
        assert_eq!(cos[3 * 64 + 63], angle.cos() as f32);
        assert_eq!(sin[3 * 64 + 63], angle.sin() as f32);
    }

    #[test]
    fn minicpm5_glue_rmsnorm_t5_simple_rows_are_exact() {
        let one = f32_to_bf16(1.0);
        let x = vec![one; 8];
        let w = vec![one; 8];
        assert_eq!(rmsnorm_t5_mirror_row(&x, &w, 0.0), x);
        let zero = vec![f32_to_bf16(0.0); 8];
        assert_eq!(rmsnorm_t5_mirror_row(&zero, &w, 1e-6), zero);
    }

    #[test]
    fn minicpm5_glue_rope_split_pairs_rotate_half_and_copies_the_gate() {
        let head_dim = 4;
        let half = 2;
        let vals: Vec<u16> = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].iter().map(|&v| f32_to_bf16(v)).collect();
        let k = vals[..4].to_vec();
        let mut cos = vec![0.0; 2 * half];
        let mut sin = vec![0.0; 2 * half];
        // position 1: cos = 0, sin = 1 exactly, so the rotation is (a, b) -> (-b, a)
        cos[half] = 0.0;
        sin[half] = 1.0;
        cos[half + 1] = 0.0;
        sin[half + 1] = 1.0;
        let (q, gate, ko) = qgate_split_rope_mirror(&vals, &k, &cos, &sin, &[1], 1, 1, 1, head_dim);
        let f = |v: u16| bf16_to_f32(v);
        assert_eq!((f(q[0]), f(q[1]), f(q[2]), f(q[3])), (-3.0, -4.0, 1.0, 2.0));
        assert_eq!(gate, vals[4..]);
        assert_eq!(ko, q, "one head with the same input rotates the same way");
    }

    #[test]
    fn minicpm5_glue_rope_position_zero_is_the_identity() {
        let (cos, sin) = rope_values(1, HEAD_DIM, ROPE_THETA);
        let qg: Vec<u16> = (0..HEADS * 2 * HEAD_DIM).map(|i| f32_to_bf16((i % 37) as f32 * 0.01 - 0.18)).collect();
        let k: Vec<u16> = (0..KV_HEADS * HEAD_DIM).map(|i| f32_to_bf16((i % 19) as f32 * 0.02 - 0.17)).collect();
        let (q, gate, ko) = qgate_split_rope_mirror(&qg, &k, &cos, &sin, &[0], 1, HEADS, KV_HEADS, HEAD_DIM);
        for h in 0..HEADS {
            let src = &qg[h * 2 * HEAD_DIM..h * 2 * HEAD_DIM + HEAD_DIM];
            assert_eq!(&q[h * HEAD_DIM..(h + 1) * HEAD_DIM], src);
            assert_eq!(&gate[h * HEAD_DIM..(h + 1) * HEAD_DIM], &qg[h * 2 * HEAD_DIM + HEAD_DIM..(h + 1) * 2 * HEAD_DIM]);
        }
        assert_eq!(ko, k);
    }
}
