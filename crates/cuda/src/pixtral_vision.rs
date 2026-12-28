//! Kernels of the NemoChonk vision tower (`csrc/pixtral_vision.cu`): 30 pre-norm blocks of width 2048 with 16 heads of 128, a 2-D rotary on q and
//! k, full attention among the patches of one image, and a SwiGLU of 6144. Here are the rotary, the attention and the feed-forward's gated product; the
//! tower's other GEMMs, its norms, uploads and the adapter's activation are kernels of the other towers (`nemotron_vit`, `dsv4_vision`, `glm_vision`,
//! `vision`).
//!
//! Patches are in block order everywhere: the four patches of a 28-pixel cell together ([`patch_position`]), the cells in reading order, which is the
//! order the merger reads. Channels are in the checkpoint's order. The host computes the rotary's cosines and sines in f64 ([`turn_table`]).
//!
//! Reuse: the attention keeps the shape of `nemotron_vit.cu`'s (queries of a warp in registers, keys and values streamed through shared memory, no stored
//! scores) at the head width of 128, where it holds twelve warps a block. `glm_vision.cu`'s rotary turns pairs `(p, p + d/2)` with two halves of one
//! frequency set; this tower turns adjacent pairs, each axis with its own frequencies. The gated product has the tile, the stages and the shared layout of
//! `nemotron_vit.cu`'s GEMM; that one makes one product a call, and two calls and `dsv4_vision.cu`'s activation after them take 1.3 to 1.4 times as long.
//! Ceiling: `docs/NEMOCHONK_VISION_CEILING.md`.
//!
//! Every function launches on `stream` and returns without synchronising; a short buffer panics instead of faulting on the device.

use crate::{CudaError, DevBuf, Stream};

/// Width of the tower.
pub const HIDDEN: usize = 2048;
/// Attention heads.
pub const HEADS: usize = 16;
/// Channels of a head.
pub const HEAD_DIM: usize = HIDDEN / HEADS;
/// Rotary pairs of a head: the first half turns by the patch's row, the second half by its column.
pub const PAIRS: usize = HEAD_DIM / 2;
/// Width of the gated feed-forward.
pub const INTER: usize = 6144;
/// Base of the rotary's frequencies.
pub const ROPE_THETA: f64 = 10_000.0;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_pxv_rope(qkv: *mut c_void, turn: *const c_void, rows: i32, cols: i32, s: *mut c_void) -> i32;
        pub fn gb_pxv_attention(qkv: *const c_void, out: *mut c_void, p: i32, s: *mut c_void) -> i32;
        pub fn gb_pxv_gated(x: *const c_void, w1: *const c_void, w3: *const c_void, y: *mut c_void, rows: i32, s: *mut c_void) -> i32;
    }
}

fn i(v: usize) -> Result<i32, CudaError> {
    i32::try_from(v).map_err(|_| CudaError(1))
}

fn need(b: &DevBuf, bytes: usize, what: &str) {
    assert!(bytes <= b.bytes(), "pixtral_vision {what}: buffer of {} bytes, need {bytes}", b.bytes());
}

/// Row and column of patch `p` in block order, on a grid `cols` patches wide (an even number).
pub fn patch_position(p: usize, cols: usize) -> (usize, usize) {
    let (cell, dy, dx) = (p / 4, p % 4 / 2, p % 2);
    (2 * (cell / (cols / 2)) + dy, 2 * (cell % (cols / 2)) + dx)
}

/// The angle by which pair `pair` of a head turns at row `at` (the first 32 pairs) or column `at` (the other 32). With `f(i) = theta^(-2i / 128)`
/// the row's pairs take the even `i` and the column's pairs the odd `i`.
pub fn turn_angle(at: usize, pair: usize) -> f64 {
    let half = PAIRS / 2;
    let i = 2 * (pair % half) + pair / half;
    at as f64 * ROPE_THETA.powf(-2.0 * i as f64 / HEAD_DIM as f64)
}

/// What [`rope`] reads: `(cos, sin)` of [`turn_angle`] for rows or columns `0..side`, `[side][PAIRS][2]`.
pub fn turn_table(side: usize) -> Vec<f32> {
    let mut t = Vec::with_capacity(side * PAIRS * 2);
    for at in 0..side {
        for pair in 0..PAIRS {
            let (s, c) = turn_angle(at, pair).sin_cos();
            t.extend([c as f32, s as f32]);
        }
    }
    t
}

/// Turns q and k of `qkv` (fp16 `[rows * cols, 3 * HIDDEN]`, block order) in place; `turn` is [`turn_table`] of at least `max(rows, cols)` positions.
pub fn rope(qkv: &mut DevBuf, turn: &DevBuf, rows: usize, cols: usize, stream: &Stream) -> Result<(), CudaError> {
    need(qkv, rows * cols * 3 * HIDDEN * 2, "rope qkv");
    need(turn, rows.max(cols) * PAIRS * 8, "rope turn");
    CudaError::check(unsafe { ffi::gb_pxv_rope(qkv.ptr(), turn.ptr(), i(rows)?, i(cols)?, stream.raw()) })
}

/// `softmax(q k^T / sqrt(128)) v` over the `patches` patches of one image: `qkv` fp16 `[patches, 3 * HIDDEN]` after [`rope`], `out` fp16
/// `[patches, HIDDEN]`.
pub fn attention(qkv: &DevBuf, out: &mut DevBuf, patches: usize, stream: &Stream) -> Result<(), CudaError> {
    need(qkv, patches * 3 * HIDDEN * 2, "attention qkv");
    need(out, patches * HIDDEN * 2, "attention out");
    CudaError::check(unsafe { ffi::gb_pxv_attention(qkv.ptr(), out.ptr(), i(patches)?, stream.raw()) })
}

/// `y = silu(x w1^T) * (x w3^T)`: `x` fp16 `[rows, HIDDEN]`, `w1` and `w3` fp16 `[INTER, HIDDEN]`, `y` fp16 `[rows, INTER]`. Rounded once, at the end.
pub fn gated(x: &DevBuf, w1: &DevBuf, w3: &DevBuf, y: &mut DevBuf, rows: usize, stream: &Stream) -> Result<(), CudaError> {
    need(x, rows * HIDDEN * 2, "gated x");
    need(w1, INTER * HIDDEN * 2, "gated w1");
    need(w3, INTER * HIDDEN * 2, "gated w3");
    need(y, rows * INTER * 2, "gated y");
    CudaError::check(unsafe { ffi::gb_pxv_gated(x.ptr(), w1.ptr(), w3.ptr(), y.ptr(), i(rows)?, stream.raw()) })
}
