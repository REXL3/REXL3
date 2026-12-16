//! A C ABI over the quantizer for callers that keep their tensors on the GPU (for example a Python pipeline through
//! ctypes): decode block-FP8 source weights, prepare Hessians, and quantize batches of tensors from device pointers,
//! with the packed tensors, scales, errors, the uncalibrated reason and optionally the decoded weight written back.
//! `crates/quant/include/rexl3_quant.h` declares it; the library is `libgb_quant.so`.
//!
//! Conventions:
//! - Every function returns 0 (or a non-null handle) on success and -1 (or null) on failure, and never unwinds: a panic
//!   is caught and reported as a failure. After a failure, [`rexl3_quant_last_error`] has the reason.
//! - A call that returns 0 has written every output it was given a non-null pointer for. A call that fails may have
//!   written some outputs; treat them all as unwritten.
//! - Each call synchronizes the device first (so the caller's own work on its inputs is complete) and waits for its own
//!   work before it returns, so every input may be reused and every output read when it returns.
//! - A context belongs to one thread at a time; it selects its device on the thread that creates it.
//! - Ownership: the caller owns every buffer it passes and keeps it alive for the call. The library owns contexts and
//!   prepared Hessians and frees them only in [`rexl3_quant_ctx_destroy`] and [`rexl3_quant_prepared_destroy`].

use crate::core::dev::{bf16_into, Gpu, Mat};
use crate::core::{self, Options, Prepared, Uncalibrated};
use std::ffi::c_char;
use std::fmt::Display;
use std::os::raw::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// The ABI's version: [`rexl3_quant_abi_version`]. Raised on any change to a signature or a meaning.
pub const ABI_VERSION: u32 = 1;

/// A device context: one CUDA stream with its cuBLAS and cuSOLVER handles and the tile encoder, and the last error.
pub struct QuantCtx {
    gpu: Gpu,
    last_error: String,
}

fn guarded<T>(fail: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fail)
}

/// Writes `msg` into a caller buffer of `len` bytes as a NUL-terminated string (cut to fit); returns `msg`'s length.
///
/// # Safety
/// `buf` is null or addresses `len` writable bytes.
unsafe fn write_cstr(msg: &str, buf: *mut c_char, len: usize) -> usize {
    if !buf.is_null() && len > 0 {
        let n = msg.len().min(len - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(msg.as_ptr().cast::<c_char>(), buf, n);
            *buf.add(n) = 0;
        }
    }
    msg.len()
}

impl QuantCtx {
    fn fail(&mut self, e: impl Display) -> i32 {
        self.last_error = e.to_string();
        -1
    }
}

/// The reason code of an uncalibrated tensor: 0 calibrated, 1 no calibration rows, 2 a degenerate Hessian diagonal,
/// 3 a Hessian that is not positive definite.
pub fn uncalibrated_code(u: Option<&Uncalibrated>) -> i32 {
    match u {
        None => 0,
        Some(Uncalibrated::NoRows) => 1,
        Some(Uncalibrated::DegenerateDiagonal) => 2,
        Some(Uncalibrated::NotPositiveDefinite(_)) => 3,
    }
}

/// The ABI version this library implements ([`ABI_VERSION`]).
#[no_mangle]
pub extern "C" fn rexl3_quant_abi_version() -> u32 {
    ABI_VERSION
}

/// The rates the format stores, as a bit mask over twice the rate: bit `t` is set when `t / 2` bits per weight is a
/// rate (`core::bits_of`), for `t` in 2..=16.
#[no_mangle]
pub extern "C" fn rexl3_quant_rate_mask() -> u32 {
    (2u32..=16).filter(|t| core::bits_of(*t as f64 / 2.0).is_some()).fold(0, |m, t| m | (1 << t))
}

/// Creates a context on CUDA device `device`. On failure returns null and writes the reason to `err` (`err_len` bytes,
/// NUL-terminated, cut to fit; `err` may be null).
///
/// # Safety
/// `err` is null or addresses `err_len` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn rexl3_quant_ctx_create(device: i32, err: *mut c_char, err_len: usize) -> *mut QuantCtx {
    let made = guarded(Err("panic while creating the context".to_string()), || {
        let rc = unsafe { crate::gpu::rt::cudaSetDevice(device) };
        if rc != 0 {
            return Err(format!("cudaSetDevice({device}) failed: CUDA error {rc}"));
        }
        // cuBLAS default math (no TF32), as #435's ABI had it; `rexl3-quant --default-math` is the same setting
        Gpu::new(crate::gpu::cublas::MathMode::Default).map_err(|e| e.to_string())
    });
    match made {
        Ok(gpu) => Box::into_raw(Box::new(QuantCtx { gpu, last_error: String::new() })),
        Err(e) => {
            unsafe { write_cstr(&e, err, err_len) };
            std::ptr::null_mut()
        }
    }
}

/// Frees a context (null is a no-op).
///
/// # Safety
/// `ctx` is null or a context from [`rexl3_quant_ctx_create`] not yet destroyed, used by no other call.
#[no_mangle]
pub unsafe extern "C" fn rexl3_quant_ctx_destroy(ctx: *mut QuantCtx) {
    guarded((), || {
        if !ctx.is_null() {
            drop(unsafe { Box::from_raw(ctx) });
        }
    })
}

/// Copies the context's last error into `buf` (`len` bytes, NUL-terminated, cut to fit) and returns its full length in
/// bytes; 0 when the context's last call succeeded. The copy is the caller's: nothing the library does later changes it.
///
/// # Safety
/// `ctx` is a live context or null; `buf` is null or addresses `len` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn rexl3_quant_last_error(ctx: *const QuantCtx, buf: *mut c_char, len: usize) -> usize {
    guarded(0, || match unsafe { ctx.as_ref() } {
        Some(c) => unsafe { write_cstr(&c.last_error, buf, len) },
        None => unsafe { write_cstr("null context", buf, len) },
    })
}

/// Runs `f` on a context (None: a null one) with the panic guard, the error recording and the device synchronization
/// the ABI promises; `f` returns 0 or an error.
fn with_ctx(ctx: Option<&mut QuantCtx>, f: impl FnOnce(&mut QuantCtx) -> Result<i32, String>) -> i32 {
    let Some(c) = ctx else { return -1 };
    c.last_error.clear();
    let r = catch_unwind(AssertUnwindSafe(|| {
        gb_cuda::rt::device_sync().map_err(|e| format!("device synchronization before the call: {e}"))?;
        f(c)
    }));
    match r {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => c.fail(e),
        Err(_) => c.fail("panic inside the quantizer"),
    }
}

/// Decodes a (rows x cols) row-major block-scaled E4M3FN weight on the device:
/// `out[i, j] = value(fp8[i, j]) * scale[i / block_rows, j / block_cols]`, the scales f32 and row-major with
/// `ceil(cols / block_cols)` per row of blocks (a checkpoint's `weight_scale_inv`). Returns 0 or -1.
///
/// # Safety
/// `ctx` is a live context; `fp8` addresses `rows * cols` device bytes, `scale` `ceil(rows / block_rows) *
/// ceil(cols / block_cols)` device f32 values and `out` `rows * cols` writable device f32 values.
#[no_mangle]
pub unsafe extern "C" fn rexl3_quant_dequant_fp8_dev(
    ctx: *mut QuantCtx,
    fp8: *const u8,
    scale: *const f32,
    out: *mut f32,
    rows: usize,
    cols: usize,
    block_rows: usize,
    block_cols: usize,
) -> i32 {
    with_ctx(unsafe { ctx.as_mut() }, |c| {
        unsafe { crate::fp8::dequant_e4m3_blocks_raw(&c.gpu, out, fp8, scale, rows, cols, block_rows, block_cols) }
            .map_err(|e| e.to_string())?;
        Ok(0)
    })
}

/// Prepares an input Hessian of `k` inputs (k a multiple of 128) once for every tensor that reads the same activation:
/// `h_sum` is the (k x k) f32 sum of x^T x over `count` rows on the device (null, or `count` 0: no calibration rows),
/// `su` the k input signs (+1 / -1) on the host (null: all +1). `sigma_reg` is the damping share (the quantizer's default is 0.025);
/// `energy_order` and `refit` (0 or 1) must match the options the tensors are quantized with. Returns a handle, or
/// null on failure. A Hessian that cannot calibrate is not a failure: see [`rexl3_quant_prepared_uncalibrated`].
///
/// # Safety
/// `ctx` is a live context; `h_sum` is null or addresses `k * k` device f32 values; `su` is null or addresses `k` host
/// f32 values.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rexl3_quant_prepare_dev(
    ctx: *mut QuantCtx,
    h_sum: *const f32,
    k: usize,
    count: u64,
    su: *const f32,
    sigma_reg: f64,
    energy_order: i32,
    refit: i32,
) -> *mut Prepared {
    let mut made = None;
    let rc = with_ctx(unsafe { ctx.as_mut() }, |c| {
        if k == 0 || k % 128 != 0 || !sigma_reg.is_finite() || sigma_reg < 0.0 {
            return Err(format!("prepare: k {k} (a multiple of 128), sigma_reg {sigma_reg} (>= 0)"));
        }
        let mut opts = Options::new(4.0);
        opts.sigma_reg = sigma_reg;
        opts.energy_order = energy_order != 0;
        opts.refit = refit != 0;
        let su = if su.is_null() { vec![1.0; k] } else { unsafe { std::slice::from_raw_parts(su, k) }.to_vec() };
        let h = if h_sum.is_null() {
            None
        } else {
            let m = unsafe { Mat::copy_from_device(&c.gpu, h_sum, k, k) }.map_err(|e| e.to_string())?;
            Some(m.to_host(&c.gpu).map_err(|e| e.to_string())?)
        };
        made = Some(core::prepare(&c.gpu, h.as_deref(), k, count, &su, &opts).map_err(|e| e.to_string())?);
        Ok(0)
    });
    match (rc, made) {
        (0, Some(p)) => Box::into_raw(Box::new(p)),
        _ => std::ptr::null_mut(),
    }
}

/// The uncalibrated reason code of a prepared Hessian (see [`uncalibrated_code`]); -1 for null.
///
/// # Safety
/// `p` is null or a live prepared Hessian.
#[no_mangle]
pub unsafe extern "C" fn rexl3_quant_prepared_uncalibrated(p: *const Prepared) -> i32 {
    guarded(-1, || unsafe { p.as_ref() }.map_or(-1, |p| uncalibrated_code(p.uncalibrated.as_ref())))
}

/// Frees a prepared Hessian (null is a no-op).
///
/// # Safety
/// `p` is null or a handle from [`rexl3_quant_prepare_dev`] not yet destroyed, used by no other call.
#[no_mangle]
pub unsafe extern "C" fn rexl3_quant_prepared_destroy(p: *mut Prepared) {
    guarded((), || {
        if !p.is_null() {
            drop(unsafe { Box::from_raw(p) });
        }
    })
}

/// Quantizes `batch` tensors W (k x n, row-major f32, `in_features x out_features`) at `bits` per weight. Tensors of one
/// shape are rounded together, each exactly as alone. `ptrs_are_device` (0/1) says whether the weights and the trellis
/// outputs are device or host memory. Per tensor b:
/// - inputs: `preps[b]` (from [`rexl3_quant_prepare_dev`]), `w[b]`, `sv[b]` (n output signs, host; `sv` null: all +1);
/// - outputs (any array may be null, and any entry of a non-null array, to skip that output):
///   `out_trellis[b]` (k/16 * n/16 * 16 * bits int16 words, where `ptrs_are_device` says), `out_suh[b]` (k fp16 bits, host), `out_svh[b]` (n fp16 bits, host), `out_proxy_err[b]` (host),
///   `out_uncalibrated[b]` ([`uncalibrated_code`], host), `out_decoded_bf16[b]` (device: the weight the stored tensor
///   decodes to, bf16, k x n, or n x k when `decoded_transpose` is 1).
///
/// Options: `buf_rows` (a multiple of 16; the quantizer's default is 128), and 0/1 flags `refit`, `refit_guard`,
/// `gscale`, `energy_order` (both as the Hessians were prepared), `fast_sweep` (a cheaper encoder for trial runs only),
/// with `refit_rounds` rounds. The call holds one f32 copy of every weight on the device. Returns 0 or -1.
///
/// # Safety
/// `ctx` is a live context; `preps` and `w` address `batch` pointers each; every non-null pointer array addresses
/// `batch` pointers, and every non-null entry the memory described above, live and not written by anything else during
/// the call.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rexl3_quant_encode_batch_dev(
    ctx: *mut QuantCtx,
    batch: usize,
    preps: *const *const Prepared,
    w: *const *const f32,
    sv: *const *const f32,
    k: usize,
    n: usize,
    bits: f64,
    buf_rows: usize,
    refit: i32,
    refit_rounds: usize,
    refit_guard: i32,
    gscale: i32,
    energy_order: i32,
    fast_sweep: i32,
    out_trellis: *const *mut i16,
    out_suh: *const *mut u16,
    out_svh: *const *mut u16,
    out_decoded_bf16: *const *mut u16,
    out_proxy_err: *mut f64,
    ptrs_are_device: i32,
    decoded_transpose: i32,
    out_uncalibrated: *mut i32,
) -> i32 {
    with_ctx(unsafe { ctx.as_mut() }, |c| {
        if batch == 0 || preps.is_null() || w.is_null() || k == 0 || n == 0 || buf_rows == 0 || buf_rows % 16 != 0 {
            return Err(format!("encode: batch {batch}, k {k}, n {n}, buf_rows {buf_rows}, preps/w non-null"));
        }
        let mut opts = Options::new(bits);
        opts.buf_rows = buf_rows;
        opts.refit = refit != 0;
        opts.refit_rounds = refit_rounds;
        opts.refit_guard = refit_guard != 0;
        opts.gscale = gscale != 0;
        opts.energy_order = energy_order != 0;
        opts.fast_sweep = fast_sweep != 0;
        let b_bits = opts.bits().map_err(|e| e.to_string())?;
        let entry = |arr: *const *mut u16, b: usize| if arr.is_null() { std::ptr::null_mut() } else { unsafe { *arr.add(b) } };
        let mut prep_refs: Vec<&Prepared> = Vec::with_capacity(batch);
        let mut weights: Vec<Mat> = Vec::with_capacity(batch);
        let mut signs: Vec<Vec<f32>> = Vec::with_capacity(batch);
        for b in 0..batch {
            let p = unsafe { (*preps.add(b)).as_ref() }.ok_or_else(|| format!("encode: preps[{b}] is null"))?;
            prep_refs.push(p);
            let wp = unsafe { *w.add(b) };
            let m = if ptrs_are_device != 0 {
                unsafe { Mat::copy_from_device(&c.gpu, wp, k, n) }
            } else if wp.is_null() {
                Err(crate::core::dev::QuantError::Shape("null weight pointer".into()))
            } else {
                Mat::from_host(unsafe { std::slice::from_raw_parts(wp, k * n) }, k, n)
            };
            weights.push(m.map_err(|e| format!("encode: w[{b}]: {e}"))?);
            let sp = if sv.is_null() { std::ptr::null() } else { unsafe { *sv.add(b) } };
            signs.push(if sp.is_null() { vec![1.0; n] } else { unsafe { std::slice::from_raw_parts(sp, n) }.to_vec() });
        }
        let decode = (0..batch).any(|b| !entry(out_decoded_bf16, b).is_null());
        let items: Vec<core::DeviceItem> = (0..batch).map(|b| (prep_refs[b], &weights[b], signs[b].as_slice())).collect();
        let outs = core::quantize_batch_device(&mut c.gpu, &items, &opts, decode).map_err(|e| e.to_string())?;
        let words = k / 16 * (n / 16) * b_bits.tile_words();
        for (b, (out, dec)) in outs.iter().enumerate() {
            debug_assert_eq!(out.trellis.len(), words);
            let tp = if out_trellis.is_null() { std::ptr::null_mut() } else { unsafe { *out_trellis.add(b) } };
            if !tp.is_null() {
                if ptrs_are_device != 0 {
                    let rc = unsafe {
                        crate::gpu::rt::cudaMemcpyAsync(
                            tp as *mut c_void,
                            out.trellis.as_ptr() as *const c_void,
                            words * 2,
                            crate::gpu::rt::HOST_TO_DEVICE,
                            c.gpu.s(),
                        )
                    };
                    if rc != 0 {
                        return Err(format!("encode: trellis {b} to the device: CUDA error {rc}"));
                    }
                } else {
                    unsafe { std::ptr::copy_nonoverlapping(out.trellis.as_ptr(), tp, words) };
                }
            }
            let up = entry(out_suh, b);
            if !up.is_null() {
                unsafe { std::ptr::copy_nonoverlapping(out.suh.as_ptr(), up, k) };
            }
            let vp = entry(out_svh, b);
            if !vp.is_null() {
                unsafe { std::ptr::copy_nonoverlapping(out.svh.as_ptr(), vp, n) };
            }
            if !out_proxy_err.is_null() {
                unsafe { *out_proxy_err.add(b) = out.proxy_err };
            }
            if !out_uncalibrated.is_null() {
                unsafe { *out_uncalibrated.add(b) = uncalibrated_code(out.uncalibrated.as_ref()) };
            }
            let dp = entry(out_decoded_bf16, b);
            if !dp.is_null() {
                let m = dec.as_ref().ok_or_else(|| format!("encode: tensor {b}: no decoded weight"))?;
                unsafe { bf16_into(&c.gpu, m, dp, decoded_transpose != 0) }.map_err(|e| format!("encode: decoded {b}: {e}"))?;
            }
        }
        // the host trellis copies and the conversions read buffers this call frees: wait for them
        c.gpu.sync().map_err(|e| format!("encode: final synchronization: {e}"))?;
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rate_mask_is_the_formats_rates() {
        let m = rexl3_quant_rate_mask();
        for t in 0..32u32 {
            let rate = (2..=16).contains(&t) && core::bits_of(t as f64 / 2.0).is_some();
            assert_eq!((m >> t) & 1 == 1, rate, "twice-rate {t}");
        }
        // 1..8 bits and 1.5 / 2.5 / 3.5
        assert_eq!(m, (2..=16).step_by(2).chain([3, 5, 7]).fold(0, |m, t| m | (1u32 << t)));
    }

    #[test]
    fn errors_are_copied_into_the_callers_buffer() {
        let mut buf: [c_char; 8] = [0; 8];
        assert_eq!(unsafe { write_cstr("a longer message", buf.as_mut_ptr(), buf.len()) }, 16);
        let got: Vec<u8> = buf.iter().take_while(|c| **c != 0).map(|c| c.to_ne_bytes()[0]).collect();
        assert_eq!(got, b"a longe");
        assert_eq!(unsafe { write_cstr("x", std::ptr::null_mut(), 0) }, 1);
        assert_eq!(unsafe { rexl3_quant_last_error(std::ptr::null(), buf.as_mut_ptr(), buf.len()) }, "null context".len());
        assert_eq!(rexl3_quant_abi_version(), ABI_VERSION);
    }

    #[test]
    fn the_reason_codes_are_stable() {
        assert_eq!(uncalibrated_code(None), 0);
        assert_eq!(uncalibrated_code(Some(&Uncalibrated::NoRows)), 1);
        assert_eq!(uncalibrated_code(Some(&Uncalibrated::DegenerateDiagonal)), 2);
        assert_eq!(uncalibrated_code(Some(&Uncalibrated::NotPositiveDefinite(String::new()))), 3);
    }

    #[test]
    fn null_handles_fail_without_touching_memory() {
        unsafe {
            assert_eq!(rexl3_quant_prepared_uncalibrated(std::ptr::null()), -1);
            rexl3_quant_prepared_destroy(std::ptr::null_mut());
            rexl3_quant_ctx_destroy(std::ptr::null_mut());
            let rc = rexl3_quant_encode_batch_dev(
                std::ptr::null_mut(),
                1,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                128,
                128,
                4.0,
                128,
                1,
                2,
                0,
                1,
                1,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                1,
                0,
                std::ptr::null_mut(),
            );
            assert_eq!(rc, -1);
        }
    }
}
