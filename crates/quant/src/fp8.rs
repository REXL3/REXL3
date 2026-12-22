//! Block-scaled FP8 (E4M3FN) source weights, as DeepSeek-style checkpoints store them: one f32 scale per block of
//! `block_rows x block_cols` weights (the checkpoint calls it `weight_scale_inv`; it multiplies). They are decoded to
//! fp32 on the device before quantization. The code-to-value table is computed on the host ([`e4m3fn_table`]), so the
//! decode itself is tested on the CPU over all 256 codes; the kernel only looks it up and applies the block scale.

use crate::core::dev::{upload, Gpu, Mat, QuantError, Result};
use crate::gpu::GpuError;
use gb_cuda::rt::DevBuf;

mod ffi {
    use core::ffi::c_void;
    crate::gpu::foreign! { 100;
        pub fn rq_dequant_fp8_blocks(
            out: *mut f32, fp8: *const u8, table: *const f32, scale: *const f32, rows: i64, cols: i64, block_rows: i64,
            block_cols: i64, stream: *mut c_void,
        ) -> i32;
    }
}

/// The value of one E4M3FN code: a sign bit, 4 exponent bits (bias 7) and 3 mantissa bits, subnormals at exponent 0,
/// no infinities, and NaN at 0x7f and 0xff only (the largest finite magnitude is 448).
pub fn e4m3fn_to_f32(b: u8) -> f32 {
    let (e, m) = (((b >> 3) & 0x0f) as i32, (b & 0x07) as f32);
    let v = if e == 0x0f && b & 0x07 == 0x07 {
        f32::NAN
    } else if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if b & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// [`e4m3fn_to_f32`] of every code, indexed by the code.
pub fn e4m3fn_table() -> [f32; 256] {
    std::array::from_fn(|b| e4m3fn_to_f32(b as u8))
}

/// Decodes a block-scaled E4M3FN weight with UE8M0 (power-of-two) scales on the host, the DeepSeek-V4.1 layout: `values`
/// row-major `b.rows x b.cols`, `scales` row-major over the block grid (`32 x 32` blocks for the dense projections, `1 x 32`
/// for the engram tables; [`crate::fp4::Blocks::from_shapes`] derives which). value = e4m3(code) x 2^(scale - 127), exact
/// in f32. The device decode ([`dequant_e4m3_blocks`]) takes the same layout once the scales are
/// [`crate::fp4::ue8m0_scales`].
pub fn decode_e4m3_ue8m0_host(
    values: &[u8],
    scales: &[u8],
    b: crate::fp4::Blocks,
) -> std::result::Result<Vec<f32>, crate::fp4::BlockError> {
    b.check(crate::fp4::Format::Fp8E4m3, values.len(), scales.len())?;
    let scale = crate::fp4::ue8m0_scales(scales)?;
    let table = e4m3fn_table();
    let mut out = Vec::with_capacity(b.rows * b.cols);
    for (i, row) in values.chunks_exact(b.cols).enumerate() {
        out.extend(row.iter().enumerate().map(|(j, &v)| table[v as usize] * scale[b.scale_index(i, j)]));
    }
    Ok(out)
}

/// The number of scales a (rows x cols) weight in (block_rows x block_cols) blocks has, row-major (rows of blocks).
pub fn scale_count(rows: usize, cols: usize, block_rows: usize, block_cols: usize) -> usize {
    rows.div_ceil(block_rows) * cols.div_ceil(block_cols)
}

/// Decodes a (rows x cols) row-major E4M3FN weight into `out`: `out[i, j] = value(fp8[i, j]) * scale[i / block_rows,
/// j / block_cols]`, the scales row-major with `cols.div_ceil(block_cols)` per row of blocks. Asynchronous on the
/// context's stream.
///
/// # Safety
/// `fp8` addresses `rows * cols` device bytes, `scale` [`scale_count`] device f32 values and `out` `rows * cols`
/// writable device f32 values, all live until the stream has run the decode.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dequant_e4m3_blocks_raw(
    g: &Gpu,
    out: *mut f32,
    fp8: *const u8,
    scale: *const f32,
    rows: usize,
    cols: usize,
    block_rows: usize,
    block_cols: usize,
) -> Result<()> {
    if rows == 0 || cols == 0 || block_rows == 0 || block_cols == 0 || out.is_null() || fp8.is_null() || scale.is_null() {
        return Err(QuantError::Shape(format!("FP8 decode of {rows} x {cols} in {block_rows} x {block_cols} blocks")));
    }
    let table = upload(&e4m3fn_table())?;
    let rc = unsafe {
        ffi::rq_dequant_fp8_blocks(
            out,
            fp8,
            table.ptr() as *const f32,
            scale,
            rows as i64,
            cols as i64,
            block_rows as i64,
            block_cols as i64,
            g.s(),
        )
    };
    if rc != 0 {
        return Err(QuantError::Gpu(if cfg!(gb_quant_no_cuda) { GpuError::NoCuda } else { GpuError::Cuda(rc) }));
    }
    // the table must outlive the kernel
    g.sync()
}

/// [`dequant_e4m3_blocks_raw`] from device buffers, into a new (rows x cols) matrix; checks the buffers' sizes.
pub fn dequant_e4m3_blocks(
    g: &Gpu,
    fp8: &DevBuf,
    scale: &DevBuf,
    rows: usize,
    cols: usize,
    block_rows: usize,
    block_cols: usize,
) -> Result<Mat> {
    if block_rows == 0
        || block_cols == 0
        || fp8.bytes() < rows * cols
        || scale.bytes() < scale_count(rows, cols, block_rows, block_cols) * 4
    {
        return Err(QuantError::Shape(format!(
            "FP8 decode of {rows} x {cols} in {block_rows} x {block_cols} blocks from {} code and {} scale bytes",
            fp8.bytes(),
            scale.bytes()
        )));
    }
    let out = Mat::alloc(rows, cols)?;
    unsafe {
        dequant_e4m3_blocks_raw(
            g,
            out.ptr(),
            fp8.ptr() as *const u8,
            scale.ptr() as *const f32,
            rows,
            cols,
            block_rows,
            block_cols,
        )?
    };
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp4::{BlockError, Blocks, Format};

    #[test]
    fn the_e4m3_table_matches_the_other_decoder_on_every_code() {
        for b in 0u8..=255 {
            let (x, y) = (e4m3fn_to_f32(b), crate::lowp::e4m3fn(b));
            assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()), "code {b:#04x}: {x} vs {y}");
        }
    }

    #[test]
    fn ue8m0_blocks_of_32_by_32_scale_their_own_tile() {
        // a 64 x 64 weight of 1.0 (0x38) with four 32 x 32 tiles scaled 2^0, 2^1, 2^-2, 2^5
        let b = Blocks::from_shapes(Format::Fp8E4m3, &[64, 64], &[2, 2]).unwrap();
        let mut values = vec![0x38u8; 64 * 64];
        values[33 * 64 + 31] = 0xc4; // -3.0 in the bottom-left tile
        let v = decode_e4m3_ue8m0_host(&values, &[127, 128, 125, 132], b).unwrap();
        assert_eq!((v[0], v[31], v[32], v[63]), (1.0, 1.0, 2.0, 2.0));
        assert_eq!((v[32 * 64], v[32 * 64 + 32], v[63 * 64 + 63]), (0.25, 32.0, 32.0));
        assert_eq!(v[33 * 64 + 31], -0.75);
        // the device decode's f32 scales are the same powers of two
        assert_eq!(crate::fp4::ue8m0_scales(&[127, 128, 125, 132]).unwrap(), vec![1.0, 2.0, 0.25, 32.0]);
        assert_eq!(scale_count(64, 64, 32, 32), b.scale_count());
    }

    #[test]
    fn ue8m0_rows_of_32_scale_each_row_on_its_own() {
        // an engram-table layout: [rows, 64] with scales [rows, 2]
        let b = Blocks::from_shapes(Format::Fp8E4m3, &[3, 64], &[3, 2]).unwrap();
        let v = decode_e4m3_ue8m0_host(&[0x38u8; 3 * 64], &[127, 126, 128, 129, 0, 254], b).unwrap();
        assert_eq!((v[0], v[32], v[64], v[96]), (1.0, 0.5, 2.0, 4.0));
        assert_eq!((v[128], v[191]), (2f32.powi(-127), 2f32.powi(127)));
        assert_eq!(decode_e4m3_ue8m0_host(&[0x38u8; 3 * 64], &[127, 255, 1, 1, 1, 1], b), Err(BlockError::NanScale { index: 1 }));
        assert!(matches!(decode_e4m3_ue8m0_host(&[0x38u8; 3 * 63], &[127; 6], b), Err(BlockError::Shape(_))));
    }
}
