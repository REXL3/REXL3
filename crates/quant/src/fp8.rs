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
