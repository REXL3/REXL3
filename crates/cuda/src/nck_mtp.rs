//! The NemoChonk MTP drafter's glue on the device (`csrc/nck_mtp.cu`): its plain RMS norms with the sums around them
//! ([`norm`]), the head's argmax with the gap to the runner-up ([`argmax`]) and a row gather over the shared kernel
//! ([`gather`]), so a draft round runs with no host step between its parts. The host glue (`gb_model::families::nemochonk::mtp::rms_plain` and
//! `mtp_device::argmax_margin`) is the specification; the tests there hold these kernels to it bit for bit.

use crate::nck_geom::{self, Geom};
use crate::rt::{CudaError, DevBuf, Stream};

/// The model widths a norm is compiled for.
pub const DIMS: [usize; 2] = [3072, 5632];
/// Model width (Nano).
pub const DIM: usize = 3072;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_nck_mtp_norm(
            dim: i32,
            mode: i32,
            a: *const c_void,
            a_stride: i64,
            src: *const i32,
            b: *const c_void,
            c: *const c_void,
            w: *const f32,
            eps: f32,
            out: *mut c_void,
            out_stride: i64,
            aux: *mut c_void,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_nck_mtp_argmax(
            logits: *const f32,
            vocab: i32,
            rows: i32,
            pick: *mut i32,
            margin: *mut f32,
            stride: i32,
            next: *mut i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

fn need(buf: &DevBuf, bytes: usize, what: &str) {
    need_bytes(buf.bytes(), bytes, what);
}

fn need_bytes(held: usize, bytes: usize, what: &str) {
    assert!(held >= bytes, "nck_mtp: {what} holds {held} bytes, needs {bytes}");
}

/// The sizes of a [`NormIn::Rows`] of `rows` rows: `a_bytes` of `a`, rows `stride` values apart; `src` is the index's bytes and
/// the rows of `a` its entries may name.
fn check_rows_for(dim: usize, a_bytes: usize, stride: usize, src: Option<(usize, usize)>, rows: usize) {
    assert!(stride >= dim, "nck_mtp: a row stride of {stride}");
    let a_rows = match src {
        Some((src_bytes, a_rows)) => {
            need_bytes(src_bytes, rows * 4, "src");
            assert!(a_rows > 0, "nck_mtp: an index into no rows of a");
            a_rows
        }
        None => rows,
    };
    need_bytes(a_bytes, ((a_rows - 1) * stride + dim) * 2, "a");
}

/// What a [`norm`] normalises, row by row (every operand bf16 `[rows][3072]` unless said).
pub enum NormIn<'a> {
    /// Row `src[r]` (or `r`) of `a`, whose rows are `stride` values apart (an embedding table, the trunk's hidden rows).
    /// `src` is the index and the rows of `a` its entries may name: every entry is below that count (the caller checked them on
    /// the host, the kernel does not), and `a` must hold that many rows.
    Rows { a: &'a DevBuf, stride: usize, src: Option<(&'a DevBuf, usize)> },
    /// `a + b` in fp32; `bf16(a + b)` is also written to `rounded`.
    Sum { a: &'a DevBuf, b: &'a DevBuf, rounded: &'a mut DevBuf },
    /// `bf16(a + b) + c` in fp32.
    SumThenAdd { a: &'a DevBuf, b: &'a DevBuf, c: &'a DevBuf },
}

/// `out = bf16(bf16(x * r) * w)`, `r = 1 / sqrt(sum(x^2) / 3072 + eps)` with the sum taken in order (the host's
/// `rms_plain`), `x` as [`NormIn`] says; `w` f32 `[3072]`; `out` rows `out_stride` values apart starting `out_at` values in.
#[allow(clippy::too_many_arguments)]
pub fn norm(
    st: &Stream,
    x: NormIn<'_>,
    w: &DevBuf,
    eps: f32,
    out: &mut DevBuf,
    out_at: usize,
    out_stride: usize,
    rows: usize,
) -> Result<(), CudaError> {
    norm_for(Geom::NANO, st, x, w, eps, out, out_at, out_stride, rows)
}

/// [`norm`] at the geometry's model width (every operand `[rows][dim]`).
#[allow(clippy::too_many_arguments)]
pub fn norm_for(
    g: Geom,
    st: &Stream,
    x: NormIn<'_>,
    w: &DevBuf,
    eps: f32,
    out: &mut DevBuf,
    out_at: usize,
    out_stride: usize,
    rows: usize,
) -> Result<(), CudaError> {
    nck_geom::check("nck_mtp::norm", "model width", g.dim, &DIMS)?;
    let dim = g.dim;
    if rows == 0 {
        return Ok(());
    }
    need(w, dim * 4, "w");
    assert!(out_stride >= dim, "nck_mtp: an output stride of {out_stride}");
    need(out, (out_at + (rows - 1) * out_stride + dim) * 2, "out");
    let null = core::ptr::null_mut();
    let (mode, a, a_stride, src, b, c, aux) = match x {
        NormIn::Rows { a, stride, src } => {
            check_rows_for(dim, a.bytes(), stride, src.map(|(s, a_rows)| (s.bytes(), a_rows)), rows);
            (0, a.ptr(), stride, src.map_or(core::ptr::null(), |(s, _)| s.ptr() as *const i32), null, null, null)
        }
        NormIn::Sum { a, b, rounded } => {
            for (buf, what) in [(a, "a"), (b, "b"), (&*rounded, "rounded")] {
                need(buf, rows * dim * 2, what);
            }
            (1, a.ptr(), dim, core::ptr::null(), b.ptr(), null, rounded.ptr())
        }
        NormIn::SumThenAdd { a, b, c } => {
            for (buf, what) in [(a, "a"), (b, "b"), (c, "c")] {
                need(buf, rows * dim * 2, what);
            }
            (2, a.ptr(), dim, core::ptr::null(), b.ptr(), c.ptr(), null)
        }
    };
    CudaError::check(unsafe {
        ffi::gb_nck_mtp_norm(
            dim as i32,
            mode,
            a,
            a_stride as i64,
            src,
            b,
            c,
            w.ptr() as *const f32,
            eps,
            out.ptr_at(out_at * 2),
            out_stride as i64,
            aux,
            rows as i32,
            st.raw(),
        )
    })
}

/// Per row `r` of `logits` (f32 `[rows][vocab]`): the largest non-NaN value's lowest index (0 when none exceeds -inf) into
/// `pick[at + r * stride]` (i32) and its gap to the largest value at any other index into `margin[at + r * stride]` (f32);
/// `next` (i32 `[rows]`), when given, also takes the pick (the next depth's token).
#[allow(clippy::too_many_arguments)]
pub fn argmax(
    st: &Stream,
    logits: &DevBuf,
    vocab: usize,
    rows: usize,
    pick: &mut DevBuf,
    margin: &mut DevBuf,
    at: usize,
    stride: usize,
    next: Option<&mut DevBuf>,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    assert!(stride >= 1, "nck_mtp: a pick stride of 0");
    need(logits, rows * vocab * 4, "logits");
    need(pick, (at + (rows - 1) * stride + 1) * 4, "pick");
    need(margin, (at + (rows - 1) * stride + 1) * 4, "margin");
    if let Some(n) = &next {
        need(n, rows * 4, "next");
    }
    CudaError::check(unsafe {
        ffi::gb_nck_mtp_argmax(
            logits.ptr() as *const f32,
            vocab as i32,
            rows as i32,
            pick.ptr_at(at * 4) as *mut i32,
            margin.ptr_at(at * 4) as *mut f32,
            stride as i32,
            next.map_or(core::ptr::null_mut(), |n| n.ptr() as *mut i32),
            st.raw(),
        )
    })
}

/// `dst[r] = src[idx[r]]`: bf16 rows of `width` values, contiguous on both sides. The shared row gather
/// (`glue::gather_rows`, a byte copy) with the sizes checked.
pub fn gather(st: &Stream, src: &DevBuf, idx: &DevBuf, width: usize, dst: &mut DevBuf, rows: usize) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    need(idx, rows * 4, "idx");
    need(dst, rows * width * 2, "dst");
    // SAFETY: the index and destination buffers hold `rows` entries (checked above); every index names a row of `src`
    // (callers pass token ids below the vocabulary or row indices below the rows written).
    unsafe { crate::glue::gather_rows(src.ptr(), idx.ptr(), dst.ptr(), rows, width, st) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_rows(a_bytes: usize, stride: usize, src: Option<(usize, usize)>, rows: usize) {
        check_rows_for(DIM, a_bytes, stride, src, rows)
    }

    fn refused(a_bytes: usize, stride: usize, src: Option<(usize, usize)>, rows: usize) -> bool {
        std::panic::catch_unwind(|| check_rows(a_bytes, stride, src, rows)).is_err()
    }

    #[test]
    fn a_gathered_norm_checks_the_rows_its_index_may_name() {
        let row = DIM * 2;
        // five entries over a table of nine rows
        check_rows(9 * row, DIM, Some((5 * 4, 9)), 5);
        assert!(refused(9 * row - 2, DIM, Some((5 * 4, 9)), 5), "a table a value short of the rows the index may name");
        assert!(refused(5 * row, DIM, Some((5 * 4, 9)), 5), "a table of the call's rows, not of the index's");
        assert!(refused(9 * row, DIM, Some((5 * 4 - 1, 9)), 5), "a short index");
        assert!(refused(9 * row, DIM, Some((5 * 4, 0)), 5), "an index into no rows");
        // rows two widths apart: the last row needs only its own width
        check_rows((8 * 2 * DIM + DIM) * 2, 2 * DIM, Some((4, 9)), 1);
        assert!(refused((8 * 2 * DIM + DIM) * 2 - 2, 2 * DIM, Some((4, 9)), 1));
        // without an index, the call's rows
        check_rows(5 * row, DIM, None, 5);
        assert!(refused(5 * row - 2, DIM, None, 5));
    }
}
