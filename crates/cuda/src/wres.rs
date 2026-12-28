//! Wide residual (NemoChonk): three bf16 streams a token, read as a learned mix through an RMS norm and written with a
//! learned gain and decay per stream; and the model's dynamic FP8 activation rounding.
//!
//! One launch does a sublayer boundary: an optional write of the previous sublayer's update, then up to two reads of the
//! streams as written ([`step`]). A model block needs three launches a token: reads A and B; the mixer's write with read
//! C; the feed-forward's write (joined with the next block's reads). Everything is row-local, so decode, a verify window
//! and prefill run the same arithmetic.
//!
//! ```text
//! write   u = update (+ extra, in fp32);  x[s] = bf16(fma(u, wf[s], x[s] * rf[s]))
//! read    m = bf16(fma(f[2], x[2], fma(f[1], x[1], fma(f[0], x[0], 0))))
//!         y = bf16((m * (1 / sqrt(sum(m^2) / 3072 + eps))) * w)        sum order: [`reference::sum_sq`]
//! fp8     per 32 values: y = e4m3(y * 2^(127 - byte)) * 2^(byte - 127), byte from the block's largest magnitude
//! ```
//!
//! [`reference`] is the same arithmetic on the host; every operation is a correctly rounded IEEE one, so the device is
//! tested against it bit for bit. The factors are constants of a sublayer, computed once on the host ([`Factors`]).
//!
//! Two widths are compiled: 3072 ([`step`], [`fill`]) and the widths of a [`Geom`] ([`step_for`], [`fill_for`]: 3072 or 5632).
//! A 5632-wide row has the same arithmetic with 22 warp sums in place of 12. A model that does not round its linears' inputs to
//! FP8 reads with [`Read::fp8`] off, which leaves the bf16 value.
//!
//! Layouts: streams bf16 `[rows][3][3072]`, updates and outputs bf16 `[rows][3072]`, norm weights f32 `[3072]`.
//! Bytes a token moves: a write reads and writes 18,432 B of streams and reads 6,144 B an update; a read writes 6,144 B.

use crate::nck_geom::{self, Geom};
use crate::rt::{CudaError, DevBuf, Stream};

/// The stream widths a kernel is compiled for.
pub const DIMS: [usize; 2] = [3072, 5632];
/// Width of a stream (Nano).
pub const DIM: usize = 3072;
pub const STREAMS: usize = 3;
/// Values of a row's streams.
pub const ROW_ELEMS: usize = STREAMS * DIM;
/// Values one FP8 activation scale covers.
pub const ACT_BLOCK: usize = 32;

/// A write of `update` (plus `extra` when the sublayer has two outputs, added in fp32) into the streams.
pub struct Write<'a> {
    pub update: &'a DevBuf,
    pub extra: Option<&'a DevBuf>,
    /// `2 * sigmoid(write_logit)` per stream.
    pub gain: [f32; STREAMS],
    /// `1 - max_forget * sigmoid(-retention_logit)` per stream.
    pub retention: [f32; STREAMS],
}

/// A read of the streams through a sublayer's norm.
pub struct Read<'a> {
    /// `bf16(sigmoid(read_logit))` per stream.
    pub factor: [f32; STREAMS],
    /// Norm weight, f32 `[3072]`.
    pub weight: &'a DevBuf,
    pub eps: f32,
    /// Apply the FP8 activation rounding to the output (the input of an FP8-target linear).
    pub fp8: bool,
    pub out: &'a mut DevBuf,
}

/// The per-sublayer constants, from the checkpoint's logits.
pub struct Factors;

impl Factors {
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }
    pub fn read(logit: [f32; STREAMS]) -> [f32; STREAMS] {
        logit.map(|l| crate::num::round_bf16(Self::sigmoid(l)))
    }
    pub fn gain(logit: [f32; STREAMS]) -> [f32; STREAMS] {
        logit.map(|l| Self::sigmoid(l) * 2.0)
    }
    pub fn retention(logit: [f32; STREAMS], max_forget: f32) -> [f32; STREAMS] {
        logit.map(|l| Self::sigmoid(-l).mul_add(-max_forget, 1.0))
    }
}

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_wres_step(
            dim: i32,
            streams: *mut c_void,
            update: *const c_void,
            extra: *const c_void,
            wf: *const f32,
            rf: *const f32,
            n_reads: i32,
            y0: *mut c_void,
            w0: *const f32,
            f0: *const f32,
            eps0: f32,
            fp8_0: i32,
            y1: *mut c_void,
            w1: *const f32,
            f1: *const f32,
            eps1: f32,
            fp8_1: i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_wres_fill(dim: i32, x: *const c_void, streams: *mut c_void, rows: i32, stream: *mut c_void) -> i32;
        pub fn gb_wres_act_quant(x: *mut c_void, rows: i32, width: i32, stream: *mut c_void) -> i32;
    }
}

fn need(buf: &DevBuf, bytes: usize, what: &str) {
    assert!(buf.bytes() >= bytes, "wres: {what} holds {} bytes, needs {bytes}", buf.bytes());
}

/// One sublayer boundary on `rows` rows: the write (if any), then the reads (at most two) of the streams as written.
pub fn step(
    stream: &Stream,
    streams: &mut DevBuf,
    rows: usize,
    write: Option<&Write>,
    reads: &mut [Read],
) -> Result<(), CudaError> {
    step_for(Geom::NANO, stream, streams, rows, write, reads)
}

/// [`step`] at the geometry's stream width.
pub fn step_for(
    g: Geom,
    stream: &Stream,
    streams: &mut DevBuf,
    rows: usize,
    write: Option<&Write>,
    reads: &mut [Read],
) -> Result<(), CudaError> {
    nck_geom::check("wres::step", "stream width", g.dim, &DIMS)?;
    let dim = g.dim;
    assert!(reads.len() <= 2, "wres::step: at most two reads a launch");
    assert!(write.is_some() || !reads.is_empty(), "wres::step: nothing to do");
    need(streams, rows * STREAMS * dim * 2, "streams");
    let null = core::ptr::null_mut();
    let (mut update, mut extra) = (null as *const _, null as *const _);
    let (mut wf, mut rf) = ([0f32; STREAMS], [0f32; STREAMS]);
    if let Some(w) = write {
        need(w.update, rows * dim * 2, "update");
        update = w.update.ptr() as *const _;
        if let Some(e) = w.extra {
            need(e, rows * dim * 2, "extra");
            extra = e.ptr() as *const _;
        }
        (wf, rf) = (w.gain, w.retention);
    }
    for r in reads.iter() {
        need(r.weight, dim * 4, "norm weight");
        need(r.out, rows * dim * 2, "read output");
    }
    let arg = |k: usize| match reads.get(k) {
        Some(r) => (r.out.ptr(), r.weight.ptr() as *const f32, r.factor.as_ptr(), r.eps, r.fp8 as i32),
        None => (null, core::ptr::null(), core::ptr::null(), 0.0, 0),
    };
    let (a, b) = (arg(0), arg(1));
    CudaError::check(unsafe {
        ffi::gb_wres_step(
            dim as i32,
            streams.ptr(),
            update,
            extra,
            wf.as_ptr(),
            rf.as_ptr(),
            reads.len() as i32,
            a.0,
            a.1,
            a.2,
            a.3,
            a.4,
            b.0,
            b.1,
            b.2,
            b.3,
            b.4,
            rows as i32,
            stream.raw(),
        )
    })
}

/// The embedding rows (bf16 `[rows][3072]`) copied into the three streams.
pub fn fill(stream: &Stream, x: &DevBuf, streams: &mut DevBuf, rows: usize) -> Result<(), CudaError> {
    fill_for(Geom::NANO, stream, x, streams, rows)
}

/// [`fill`] at the geometry's stream width.
pub fn fill_for(g: Geom, stream: &Stream, x: &DevBuf, streams: &mut DevBuf, rows: usize) -> Result<(), CudaError> {
    nck_geom::check("wres::fill", "stream width", g.dim, &DIMS)?;
    need(x, rows * g.dim * 2, "x");
    need(streams, rows * STREAMS * g.dim * 2, "streams");
    CudaError::check(unsafe { ffi::gb_wres_fill(g.dim as i32, x.ptr(), streams.ptr(), rows as i32, stream.raw()) })
}

/// The FP8 activation rounding alone, in place: bf16 `[rows][width]`, `width` a multiple of 32.
pub fn act_quant(stream: &Stream, x: &mut DevBuf, rows: usize, width: usize) -> Result<(), CudaError> {
    assert!(width > 0 && width % ACT_BLOCK == 0, "wres::act_quant: width {width} is not a multiple of {ACT_BLOCK}");
    need(x, rows * width * 2, "x");
    CudaError::check(unsafe { ffi::gb_wres_act_quant(x.ptr(), rows as i32, width as i32, stream.raw()) })
}

/// The wide-residual arithmetic on the host, operation for operation what the kernels do.
pub mod reference {
    use super::{ACT_BLOCK, DIM, STREAMS};
    use crate::num::{bf16_to_f32, f32_to_bf16, round_bf16};

    /// `x` clamped to +-448 and rounded to the E4M3 grid (3 mantissa bits, ties to even; steps of 2^-9 below 2^-6).
    pub fn e4m3(x: f32) -> f32 {
        let a = x.abs().min(448.0);
        let e = ((a.to_bits() >> 23) as i32 - 127).max(-6);
        let step = f32::from_bits(((e - 3 + 127) as u32) << 23);
        ((a / step).round_ties_even() * step).copysign(x)
    }

    /// The scale byte of a block whose largest magnitude is `amax`: the smallest power of two `2^(byte - 127)` that is at
    /// least `amax / 448`, read from the bits of `fl32(amax * fl32(1/448))`; 0 for a block written as zeros; at most 254.
    pub fn act_scale_byte(amax: f32) -> u8 {
        let bits = (amax * (1.0f32 / 448.0)).to_bits();
        let (ex, man) = ((bits >> 23) & 0xff, bits & 0x7f_ffff);
        (ex + (man != 0 && (ex != 0 || man > 0x40_0000)) as u32).min(254) as u8
    }

    /// The FP8 activation rounding of bf16 values in consecutive blocks of 32, in place.
    pub fn act_quant(x: &mut [u16]) {
        assert_eq!(x.len() % ACT_BLOCK, 0);
        for b in x.chunks_mut(ACT_BLOCK) {
            let amax = b.iter().fold(0f32, |m, &v| m.max(bf16_to_f32(v).abs()));
            let byte = act_scale_byte(amax) as u32;
            let (inv, scale) = (f32::from_bits((254 - byte) << 23), f32::from_bits(byte << 23));
            for v in b {
                *v = f32_to_bf16(if byte == 0 { 0.0 } else { e4m3(bf16_to_f32(*v) * inv) * scale });
            }
        }
    }

    /// The sum of squares of a row's values (a multiple of 256: 3072 or 5632) in the kernels' order: runs of 8 left to right, 32 runs a warp reduced
    /// by the butterfly (`p[l] += p[l ^ b]`, b = 16, 8, 4, 2, 1), the warp sums (12 or 22) left to right.
    pub fn sum_sq(m: &[f32]) -> f32 {
        assert_eq!(m.len() % 256, 0);
        let mut total = 0f32;
        for (w, warp) in m.chunks(256).enumerate() {
            let mut p = [0f32; 32];
            for (l, run) in warp.chunks(8).enumerate() {
                let mut t = run[0] * run[0];
                for v in &run[1..] {
                    t += v * v;
                }
                p[l] = t;
            }
            let mut b = 16;
            while b > 0 {
                for l in 0..32 {
                    if l & b == 0 {
                        let t = p[l] + p[l ^ b];
                        p[l] = t;
                        p[l ^ b] = t;
                    }
                }
                b >>= 1;
            }
            total = if w == 0 { p[0] } else { total + p[0] };
        }
        total
    }

    /// A write into `streams` (bf16 `[rows][3][3072]`).
    pub fn write(streams: &mut [u16], update: &[u16], extra: Option<&[u16]>, gain: [f32; STREAMS], retention: [f32; STREAMS]) {
        write_dim(DIM, streams, update, extra, gain, retention)
    }

    /// [`write`] on streams `dim` wide.
    pub fn write_dim(
        dim: usize,
        streams: &mut [u16],
        update: &[u16],
        extra: Option<&[u16]>,
        gain: [f32; STREAMS],
        retention: [f32; STREAMS],
    ) {
        for (t, row) in streams.chunks_mut(STREAMS * dim).enumerate() {
            for c in 0..dim {
                let mut u = bf16_to_f32(update[t * dim + c]);
                if let Some(e) = extra {
                    u += bf16_to_f32(e[t * dim + c]);
                }
                for s in 0..STREAMS {
                    let x = bf16_to_f32(row[s * dim + c]);
                    row[s * dim + c] = f32_to_bf16(u.mul_add(gain[s], x * retention[s]));
                }
            }
        }
    }

    /// A read of `streams`: bf16 `[rows][weight.len()]`, the streams' width taken from the norm weight.
    pub fn read(streams: &[u16], factor: [f32; STREAMS], weight: &[f32], eps: f32, fp8: bool) -> Vec<u16> {
        let dim = weight.len();
        let mut out = Vec::with_capacity(streams.len() / STREAMS);
        let mut m = vec![0f32; dim];
        for row in streams.chunks(STREAMS * dim) {
            for c in 0..dim {
                let mut v = 0f32;
                for s in 0..STREAMS {
                    v = factor[s].mul_add(bf16_to_f32(row[s * dim + c]), v);
                }
                m[c] = round_bf16(v);
            }
            let r = 1.0 / (sum_sq(&m) / dim as f32 + eps).sqrt();
            let mut y: Vec<u16> = m.iter().zip(weight).map(|(m, w)| f32_to_bf16((m * r) * w)).collect();
            if fp8 {
                act_quant(&mut y);
            }
            out.extend(y);
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::super::ROW_ELEMS;
        use super::*;

        #[test]
        fn e4m3_grid_ties_and_clamp() {
            assert_eq!(e4m3(448.0), 448.0);
            assert_eq!(e4m3(1e9), 448.0);
            assert_eq!(e4m3(-500.0), -448.0);
            assert_eq!(e4m3(1.0), 1.0);
            assert_eq!(e4m3(1.0625), 1.0); // a tie between 1.0 and 1.125: to the even mantissa
            assert_eq!(e4m3(1.1875), 1.25); // a tie between 1.125 and 1.25
            assert_eq!(e4m3(-1.07), -1.125);
            assert_eq!(e4m3(416.0), 416.0); // 1.625 * 2^8
            assert_eq!(e4m3(432.0), 448.0); // a tie between 416 and 448 (mantissas 5 and 6): to the even one
            let sub = 2f32.powi(-9);
            assert_eq!(e4m3(sub), sub);
            assert_eq!(e4m3(sub * 0.5), 0.0); // a tie between 0 and the smallest step
            assert_eq!(e4m3(sub * 1.5), sub * 2.0);
            assert_eq!(e4m3(0.0156), 0.015625); // 2^-6
            assert!(e4m3(-0.0).is_sign_negative() && e4m3(-0.0) == 0.0);
        }

        #[test]
        fn scale_byte_is_the_smallest_power_of_two_that_fits() {
            assert_eq!(act_scale_byte(0.0), 0);
            assert_eq!(act_scale_byte(448.0), 127); // fl(448 * fl(1/448)) is exactly 1
            assert_eq!(act_scale_byte(896.0), 128);
            assert_eq!(act_scale_byte(224.0), 126);
            assert_eq!(act_scale_byte(300.0), 127);
            assert_eq!(act_scale_byte(449.0), 128);
            assert_eq!(act_scale_byte(1.0), 119); // 1/448 lies in [2^-9, 2^-8): rounded up to 2^-8
            assert_eq!(act_scale_byte(f32::MAX), 247); // 2^128 / 448 lies in (2^119, 2^120)
                                                       // a subnormal product rounds up to the smallest normal only past half of it
            assert_eq!(act_scale_byte(f32::MIN_POSITIVE * 448.0 * 0.25), 0);
            assert_eq!(act_scale_byte(f32::MIN_POSITIVE * 448.0 * 0.75), 1);
        }

        #[test]
        fn act_quant_blocks_scale_alone() {
            let mut x = vec![0u16; 96];
            for i in 0..32 {
                x[32 + i] = f32_to_bf16(i as f32 * 0.37 - 5.0);
                x[64 + i] = f32_to_bf16(if i == 7 { 448.0 * 4.0 } else { 3.0 });
            }
            let before = x.clone();
            act_quant(&mut x);
            assert!(x[..32].iter().all(|&v| v == 0));
            // block 1: amax 6.47 -> scale 2^-6; values are multiples of the grid step at that scale
            for i in 0..32 {
                let (a, b) = (bf16_to_f32(before[32 + i]), bf16_to_f32(x[32 + i]));
                assert!((a - b).abs() <= a.abs() / 16.0 + 2f32.powi(-15), "{a} -> {b}");
            }
            // block 2: scale 4; 3.0 = 0.75 * 4 stays, the peak stays
            assert_eq!(bf16_to_f32(x[64 + 7]), 1792.0);
            assert_eq!(bf16_to_f32(x[64]), 3.0);
            let again = {
                let mut y = x.clone();
                act_quant(&mut y);
                y
            };
            assert_eq!(again, x, "the rounding is idempotent");
        }

        #[test]
        fn a_read_of_equal_streams_is_the_rms_norm() {
            let x: Vec<u16> = (0..ROW_ELEMS).map(|i| f32_to_bf16(((i % DIM) as f32 * 0.01).sin())).collect();
            let y = read(&x, [0.25, 0.25, 0.5], &vec![1.0; DIM], 0.0, false);
            let ms: f64 = y.iter().map(|&v| (bf16_to_f32(v) as f64).powi(2)).sum::<f64>() / DIM as f64;
            assert!((ms - 1.0).abs() < 2e-3, "mean square {ms}");
        }

        #[test]
        fn a_write_decays_then_adds() {
            let mut s: Vec<u16> = vec![f32_to_bf16(2.0); ROW_ELEMS];
            let u: Vec<u16> = vec![f32_to_bf16(0.5); DIM];
            write(&mut s, &u, Some(&u), [1.0, 2.0, 0.0], [1.0, 0.5, 0.25]);
            assert_eq!(bf16_to_f32(s[0]), 3.0);
            assert_eq!(bf16_to_f32(s[DIM]), 3.0);
            assert_eq!(bf16_to_f32(s[2 * DIM]), 0.5);
        }
    }
}
