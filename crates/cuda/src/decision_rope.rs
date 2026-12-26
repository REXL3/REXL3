//! YaRN rotate-half RoPE for Nemotron 3.5 Decision (`csrc/decision_rope.cu`).
//!
//! The host builds the tables with `gb_model::families::nemotron_decision::yarn` (the inverse frequencies, the cos/sin
//! rows with YaRN's attention factor in them, and Ministral 3's Llama-4 query gain per row); this module checks the
//! buffers and launches the device transform. Q is fp32 `[rows][32][128]`, K fp32 `[rows][8][128]`, both rotated in
//! place with the rotate-half pairing `(j, j + 64)`; Q is then multiplied by its row's gain, K is not.
//!
//! [`rope_host`] is the kernel's twin and is bit-exact (products and sums round once each, in the kernel's order, and
//! there is no reduction and no math-library call). A development GB10 run compared the kernel with its twin;
//! the component stays ungated until a maintainer run on this head.

use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_decision_rope_yarn_h128(q: *mut c_void, k: *mut c_void, positions: *const c_void, gains: *const c_void,
                                          cost: *const c_void, sint: *const c_void, rows: i32, stream: *mut c_void) -> i32;
    }
}

pub const HEAD_DIM: usize = 128;
pub const HALF: usize = HEAD_DIM / 2;

/// Rotate `q` `[rows][32][128]` and `k` `[rows][8][128]` (fp32) in place. `positions` is i32 `[rows]` on the device,
/// `gains` fp32 `[rows]`, and `cos`/`sin` are fp32 `[table_rows][64]`. Every position must be below `table_rows`: the
/// caller checks that on the host before the upload (the kernel indexes the tables with it).
#[allow(clippy::too_many_arguments)]
pub fn rope(
    q: &mut DevBuf,
    k: &mut DevBuf,
    positions: &DevBuf,
    gains: &DevBuf,
    cos: &DevBuf,
    sin: &DevBuf,
    rows: usize,
    table_rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 || rows > i32::MAX as usize || table_rows == 0 {
        return Err(CudaError(1));
    }
    let table = table_rows * HALF * 4;
    if q.bytes() < rows * 32 * HEAD_DIM * 4
        || k.bytes() < rows * 8 * HEAD_DIM * 4
        || positions.bytes() < rows * 4
        || gains.bytes() < rows * 4
        || cos.bytes() < table
        || sin.bytes() < table
    {
        return Err(CudaError(1));
    }
    unsafe {
        CudaError::check(ffi::gb_decision_rope_yarn_h128(
            q.ptr(),
            k.ptr(),
            positions.ptr(),
            gains.ptr(),
            cos.ptr(),
            sin.ptr(),
            rows as i32,
            st.raw(),
        ))
    }
}

/// The kernel's twin for any head width: rotate `x` `[rows][heads][head_dim]` in place, pair `(j, j + head_dim / 2)` with
/// the table row of the row's position, then multiply by the row's gain when one is given (Q) and not otherwise (K).
pub fn rope_host(
    x: &mut [f32],
    heads: usize,
    head_dim: usize,
    positions: &[i32],
    gains: Option<&[f32]>,
    cos: &[f32],
    sin: &[f32],
) -> Result<(), String> {
    let half = head_dim / 2;
    let rows = positions.len();
    if head_dim == 0 || head_dim % 2 != 0 || heads == 0 || x.len() != rows * heads * head_dim {
        return Err(format!("decision rope: {} values for {rows} rows of {heads} heads of {head_dim}", x.len()));
    }
    if cos.len() != sin.len() || cos.len() % half != 0 || gains.is_some_and(|g| g.len() != rows) {
        return Err("decision rope: the tables or the gains do not match the rows".into());
    }
    let table_rows = cos.len() / half;
    for (row, &pos) in positions.iter().enumerate() {
        if pos < 0 || pos as usize >= table_rows {
            return Err(format!("decision rope: position {pos} of row {row} is outside the {table_rows} table rows"));
        }
        let at = pos as usize * half;
        for h in 0..heads {
            let v = &mut x[(row * heads + h) * head_dim..(row * heads + h + 1) * head_dim];
            for j in 0..half {
                let (c, s) = (cos[at + j], sin[at + j]);
                let (a, b) = (v[j], v[j + half]);
                let mut o0 = a * c - b * s;
                let mut o1 = b * c + a * s;
                if let Some(g) = gains {
                    o0 *= g[row];
                    o1 *= g[row];
                }
                v[j] = o0;
                v[j + half] = o1;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_twin_is_rotate_half_with_the_gain_on_the_query_only() {
        // one head of four dimensions: pairs (0, 2) and (1, 3); two table rows
        let cos = [1.0f32, 1.0, 0.5, 0.25];
        let sin = [0.0f32, 0.0, 0.75, 0.125];
        let x0 = [1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
        let mut k = x0;
        rope_host(&mut k, 1, 4, &[0, 1], None, &cos, &sin).unwrap();
        assert_eq!(k[..4], [1.0, 2.0, 3.0, 4.0], "position 0 is the identity");
        // out[j] = x[j] cos - x[j + half] sin, out[j + half] = x[j + half] cos + x[j] sin
        assert_eq!(k[4..], [1.0 * 0.5 - 3.0 * 0.75, 2.0 * 0.25 - 4.0 * 0.125, 3.0 * 0.5 + 1.0 * 0.75, 4.0 * 0.25 + 2.0 * 0.125]);
        let mut q = x0;
        rope_host(&mut q, 1, 4, &[0, 1], Some(&[1.0, 1.5]), &cos, &sin).unwrap();
        assert_eq!(q[..4], k[..4]);
        for j in 0..4 {
            assert_eq!(q[4 + j], k[4 + j] * 1.5);
        }
    }

    #[test]
    fn every_head_of_a_row_takes_the_rows_position() {
        let cos = [1.0f32, 0.0];
        let sin = [0.0f32, 1.0];
        // two heads of two dimensions at position 1: a quarter turn, (a, b) -> (-b, a)
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        rope_host(&mut x, 2, 2, &[1], None, &cos, &sin).unwrap();
        assert_eq!(x, [-2.0, 1.0, -4.0, 3.0]);
    }

    #[test]
    fn a_position_outside_the_table_is_refused_before_it_is_read() {
        let mut x = [0.0f32; 4];
        assert!(rope_host(&mut x, 1, 4, &[2], None, &[1.0; 4], &[0.0; 4]).unwrap_err().contains("outside the 2 table rows"));
        assert!(rope_host(&mut x, 1, 4, &[-1], None, &[1.0; 4], &[0.0; 4]).is_err());
        assert!(rope_host(&mut x, 1, 4, &[0], Some(&[1.0, 1.0]), &[1.0; 4], &[0.0; 4]).is_err(), "one gain per row");
        assert!(rope_host(&mut x[..3], 1, 4, &[0], None, &[1.0; 4], &[0.0; 4]).is_err());
    }

    #[test]
    fn table_bytes_are_rows_times_half_dim_times_f32() {
        assert_eq!(131_072usize * HALF * 4, 33_554_432);
    }
}
