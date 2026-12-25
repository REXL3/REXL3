//! The plain bf16-linear `gb_bf16_linear` / `gb_bf16_linear_gemv` (`csrc/dsv4_bf16.cu`): `x` fp16 `[m, k]`, `w` bf16 `[n, k]`
//! (row-major), `y` fp16 (`y_f32 = 0`) or f32 (`y_f32 = 1`) `[m, n]`, fp32 accumulation.
//!
//! Two entries, two dispatches. [`forward`] never runs the warp GEMV: DSv4 and Bailing Moe V3 keep the bits they had before wave 5.
//! [`forward_gemv`] runs the m <= 8 warp GEMV for `k % 8 == 0`: the one-column `bf16_gemv_vec_k`. Hy4 is its only caller. A Hy4
//! row can differ in its low fp32 bits between a window of 8 rows and one of 9 or more (the GEMV reduces in another order than the
//! mma path). Hy4 accepts that boundary for its engram and bf16 linears.
#![allow(clippy::too_many_arguments)]

use crate::rt::{CudaError, DevBuf, Stream};

fn need(b: &DevBuf, bytes: usize, what: &str) -> Result<(), CudaError> {
    if b.bytes() < bytes {
        eprintln!("{what}: buffer of {} bytes, the launch touches {bytes}", b.bytes());
        return Err(CudaError(1));
    }
    Ok(())
}

#[cfg(not(gb_no_cuda))]
extern "C" {
    fn gb_bf16_linear(
        x: *const core::ffi::c_void,
        w: *const core::ffi::c_void,
        y: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        n: i32,
        y_f32: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn gb_bf16_linear_gemv(
        x: *const core::ffi::c_void,
        w: *const core::ffi::c_void,
        y: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        n: i32,
        y_f32: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn gb_bf16_linear_pair_gemv(
        x: *const core::ffi::c_void,
        w0: *const core::ffi::c_void,
        w1: *const core::ffi::c_void,
        y0: *mut core::ffi::c_void,
        y1: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        n0: i32,
        n1: i32,
        y_f32: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn gb_bf16_linear_gemv_gated(
        x: *const core::ffi::c_void,
        w: *const core::ffi::c_void,
        y: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        n: i32,
        y_f32: i32,
        active: *const core::ffi::c_void,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn gb_bf16_linear_gate_up_swiglu_gated(
        x: *const core::ffi::c_void,
        w_gate: *const core::ffi::c_void,
        w_up: *const core::ffi::c_void,
        y: *mut core::ffi::c_void,
        m: i32,
        k: i32,
        n: i32,
        active: *const core::ffi::c_void,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

/// `y [m, n] = x [m, k] @ w^T [n, k]` (`x` fp16, `w` bf16, `y` fp16 or f32). Asynchronous on `st`. No warp GEMV: the DSv4 and
/// Bailing Moe V3 dispatch.
pub fn forward(
    x: &DevBuf,
    w: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    k: usize,
    n: usize,
    y_f32: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    launch(x, w, y, m, k, n, y_f32, st, false)
}

/// As [`forward`], but `m <= 8` with `k % 8 == 0` takes the vectorized warp GEMV (the one-column `bf16_gemv_vec_k`). The Hy4 dispatch.
pub fn forward_gemv(
    x: &DevBuf,
    w: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    k: usize,
    n: usize,
    y_f32: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    launch(x, w, y, m, k, n, y_f32, st, true)
}

/// As [`forward_gemv`], with a device-predicated early-stop word: `active` is null (ungated, identical to
/// [`forward_gemv`]) or points at a device `u32` that the GEMV kernel checks before any weight load. When it reads 0
/// the launch returns in a few cycles (the captured DFly2.1 tail skips steps the confidence gate already cut).
pub fn forward_gemv_gated(
    x: &DevBuf,
    w: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    k: usize,
    n: usize,
    y_f32: bool,
    active: *const u8,
    st: &Stream,
) -> Result<(), CudaError> {
    if m > 65535 || k == 0 || n == 0 || k % 8 != 0 || n % 4 != 0 {
        return Err(CudaError(1));
    }
    let yb = m * n * if y_f32 { 4 } else { 2 };
    need(x, m * k * 2, "bf16_linear_gemv_gated x")?;
    need(w, n * k * 2, "bf16_linear_gemv_gated w")?;
    need(y, yb, "bf16_linear_gemv_gated y")?;
    #[cfg(not(gb_no_cuda))]
    unsafe {
        let rc = gb_bf16_linear_gemv_gated(
            x.ptr(),
            w.ptr(),
            y.ptr(),
            m as i32,
            k as i32,
            n as i32,
            y_f32 as i32,
            active.cast(),
            st.raw(),
        );
        CudaError::check(rc)
    }
    #[cfg(gb_no_cuda)]
    {
        let _ = (x, w, y, m, k, n, y_f32, active, st);
        Err(CudaError(-1))
    }
}

/// DFly2.1's one-launch score path: `y [m, n] = swiglu(gate(x @ w_gate^T), up(x @ w_up^T))` with `x` fp16 and `y`
/// fp16. The fast shape (`m == 1`, `k % 8 == 0`, `k / 8 >= 16`, `n % 4 == 0`, `n <= 3072`) is 0-ULP bit-identical to
/// [`forward_gemv`] for `w_gate`, [`forward_gemv`] for `w_up` and the swiglu kernel. `active` is a nullable device
/// gate word checked before any weight load, as in [`forward_gemv_gated`].
pub fn forward_gate_up_swiglu_gated(
    x: &DevBuf,
    w_gate: &DevBuf,
    w_up: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    k: usize,
    n: usize,
    active: *const u8,
    st: &Stream,
) -> Result<(), CudaError> {
    if m != 1 || k == 0 || n == 0 || k % 8 != 0 || n % 4 != 0 || k / 8 < 16 || n > 3072 {
        return Err(CudaError(1));
    }
    need(x, m * k * 2, "bf16_linear_gate_up_swiglu_gated x")?;
    need(w_gate, n * k * 2, "bf16_linear_gate_up_swiglu_gated w_gate")?;
    need(w_up, n * k * 2, "bf16_linear_gate_up_swiglu_gated w_up")?;
    need(y, m * n * 2, "bf16_linear_gate_up_swiglu_gated y")?;
    #[cfg(not(gb_no_cuda))]
    unsafe {
        let rc = gb_bf16_linear_gate_up_swiglu_gated(
            x.ptr(),
            w_gate.ptr(),
            w_up.ptr(),
            y.ptr(),
            m as i32,
            k as i32,
            n as i32,
            active.cast(),
            st.raw(),
        );
        CudaError::check(rc)
    }
    #[cfg(gb_no_cuda)]
    {
        let _ = (x, w_gate, w_up, y, m, k, n, active, st);
        Err(CudaError(-1))
    }
}

/// As [`forward_gemv`], but two bf16 linears `w0` [n0, k] and `w1` [n1, k] on the same activation `x` in ONE launch (the Hy4
/// `q_a` + `kv_a` decode pair). For the fast shape (`m <= 8`, `k % 8 == 0`, `k / 8 >= 16`, `n0`/`n1` multiples of 4,
/// `n0 + n1 <= 3072`) the pair kernel is 0-ULP bit-identical to two separate [`forward_gemv`] calls; any other shape falls back
/// to exactly those two calls in the C launcher.
pub fn forward_pair_gemv(
    x: &DevBuf,
    w0: &DevBuf,
    w1: &DevBuf,
    y0: &mut DevBuf,
    y1: &mut DevBuf,
    m: usize,
    k: usize,
    n0: usize,
    n1: usize,
    y_f32: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    if m > 65535 || k == 0 || n0 == 0 || n1 == 0 || k % 8 != 0 || n0 % 4 != 0 || n1 % 4 != 0 {
        return Err(CudaError(1));
    }
    let eb = if y_f32 { 4 } else { 2 };
    need(x, m * k * 2, "bf16_linear_pair x")?;
    need(w0, n0 * k * 2, "bf16_linear_pair w0")?;
    need(w1, n1 * k * 2, "bf16_linear_pair w1")?;
    need(y0, m * n0 * eb, "bf16_linear_pair y0")?;
    need(y1, m * n1 * eb, "bf16_linear_pair y1")?;
    #[cfg(not(gb_no_cuda))]
    unsafe {
        let rc = gb_bf16_linear_pair_gemv(
            x.ptr(),
            w0.ptr(),
            w1.ptr(),
            y0.ptr(),
            y1.ptr(),
            m as i32,
            k as i32,
            n0 as i32,
            n1 as i32,
            y_f32 as i32,
            st.raw(),
        );
        CudaError::check(rc)
    }
    #[cfg(gb_no_cuda)]
    {
        let _ = (x, w0, w1, y0, y1, m, k, n0, n1, y_f32, st);
        Err(CudaError(-1))
    }
}

fn launch(
    x: &DevBuf,
    w: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    k: usize,
    n: usize,
    y_f32: bool,
    st: &Stream,
    gemv: bool,
) -> Result<(), CudaError> {
    if m > 65535 || k == 0 || n == 0 || k % 8 != 0 || n % 4 != 0 {
        return Err(CudaError(1));
    }
    let yb = m * n * if y_f32 { 4 } else { 2 };
    need(x, m * k * 2, "bf16_linear x")?;
    need(w, n * k * 2, "bf16_linear w")?;
    need(y, yb, "bf16_linear y")?;
    #[cfg(not(gb_no_cuda))]
    unsafe {
        let rc = if gemv {
            gb_bf16_linear_gemv(x.ptr(), w.ptr(), y.ptr(), m as i32, k as i32, n as i32, y_f32 as i32, st.raw())
        } else {
            gb_bf16_linear(x.ptr(), w.ptr(), y.ptr(), m as i32, k as i32, n as i32, y_f32 as i32, st.raw())
        };
        CudaError::check(rc)
    }
    #[cfg(gb_no_cuda)]
    {
        let _ = (x, w, y, m, k, n, y_f32, st, gemv);
        Err(CudaError(-1))
    }
}

/// CPU models of the m <= 8 warp GEMV and of the `bf16_mma_k` arithmetic it replaces. CI has no device, so these pin the
/// arithmetic the kernel is written to: a change to its lane walk or its reduction order fails here.
#[cfg(test)]
mod tests {
    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn f16_to_f32(h: u16) -> f32 {
        gb_exl3::f16::f16_to_f64(h) as f32
    }

    /// The GEMV kernel's arithmetic, one column. Lane `l` folds the 8-element chunks `l, l + 32, ...` of the weight row into one
    /// accumulator per activation row, element by element, with a fused multiply-add. The xor butterfly (16, 8, 4, 2, 1) then
    /// sums the lanes, and lane 0 keeps the result.
    fn gemv_vec_column(x: &[u16], wrow: &[u16], m: usize, k: usize) -> Vec<f32> {
        let chunks = k / 8;
        let mut y = vec![0f32; m];
        for (r, out) in y.iter_mut().enumerate() {
            let xrow = &x[r * k..(r + 1) * k];
            let mut lanes = [0f32; 32];
            for (l, lane) in lanes.iter_mut().enumerate() {
                let mut acc = 0f32;
                for c in (l..chunks).step_by(32) {
                    for j in c * 8..c * 8 + 8 {
                        acc = f16_to_f32(xrow[j]).mul_add(bf16_to_f32(wrow[j]), acc);
                    }
                }
                *lane = acc;
            }
            for s in [16usize, 8, 4, 2, 1] {
                let old = lanes;
                for (l, v) in lanes.iter_mut().enumerate() {
                    *v = old[l] + old[l ^ s];
                }
            }
            *out = lanes[0];
        }
        y
    }

    /// `bf16_gemv_vec_k` over every column: `gemv_vec_column` for each weight row, laid out as y [m, n].
    fn gemv_vec_model(x: &[u16], w: &[u16], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut y = vec![0f32; m * n];
        for col in 0..n {
            let column = gemv_vec_column(x, &w[col * k..(col + 1) * k], m, k);
            for (r, v) in column.into_iter().enumerate() {
                y[r * n + col] = v;
            }
        }
        y
    }

    /// The `bf16_gemv_col2_k` warp for the column pair (`col0`, `col0 + 1`) of an n-column product, as the kernel runs it. Lane `l`
    /// walks the same chunks for both columns and loads each activation chunk once for both, so every column keeps its own
    /// fma chain. The second column is skipped when it is past n. Returns (column, row, value) for the columns the warp owns.
    fn gemv_col2_warp(
        x: &[u16],
        weight_row: &dyn Fn(usize) -> Vec<u16>,
        m: usize,
        k: usize,
        n: usize,
        col0: usize,
    ) -> Vec<(usize, usize, f32)> {
        if col0 >= n {
            return Vec::new(); // the kernel's `if (col0 >= n) return;`: a warp past n writes nothing
        }
        let two = col0 + 1 < n;
        let w0 = weight_row(col0);
        let w1 = if two { weight_row(col0 + 1) } else { w0.clone() };
        let chunks = k / 8;
        let mut out = Vec::new();
        for r in 0..m {
            let xrow = &x[r * k..(r + 1) * k];
            let mut lanes0 = [0f32; 32];
            let mut lanes1 = [0f32; 32];
            for l in 0..32 {
                let (mut a0, mut a1) = (0f32, 0f32);
                for c in (l..chunks).step_by(32) {
                    for j in c * 8..c * 8 + 8 {
                        let xv = f16_to_f32(xrow[j]);
                        a0 = xv.mul_add(bf16_to_f32(w0[j]), a0);
                        if two {
                            a1 = xv.mul_add(bf16_to_f32(w1[j]), a1);
                        }
                    }
                }
                lanes0[l] = a0;
                lanes1[l] = a1;
            }
            let reduce = |mut lanes: [f32; 32]| {
                for s in [16usize, 8, 4, 2, 1] {
                    let old = lanes;
                    for (l, v) in lanes.iter_mut().enumerate() {
                        *v = old[l] + old[l ^ s];
                    }
                }
                lanes[0]
            };
            out.push((col0, r, reduce(lanes0)));
            if two {
                out.push((col0 + 1, r, reduce(lanes1)));
            }
        }
        out
    }

    /// One weight row for column `col`, as bf16 bits with the magnitude of a trained linear. Deterministic per column, so a
    /// large product can be checked column by column without holding all of its weights.
    fn weight_row(col: usize, k: usize) -> Vec<u16> {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ ((col as u64 + 1) << 17));
        (0..k).map(|_| (((rng.next_unit() * 0.05).to_bits()) >> 16) as u16).collect()
    }

    #[test]
    fn gemv_col2_schedule_is_bit_identical_to_gemv_vec() {
        // The two-column warp keeps each column's chunk walk, fma order and butterfly, so every output bit equals
        // `bf16_gemv_vec_k`'s. Checked for every row capacity m = 1..=8 over the Hy4 widths and k, and for odd n (the second column
        // of the last warp is past n). Each block covers 8 columns. For the large widths, the first two and last two blocks are
        // checked, which covers the grid's start, its end and its tail.
        let mut rng = Rng(0x5eed_0011);
        for &(k, n) in &[(1536usize, 512usize), (3072, 3072), (1536, 12288), (3072, 16384), (1536, 13), (3072, 17)] {
            let blocks = n.div_ceil(8);
            let picked: Vec<usize> = if blocks <= 8 { (0..blocks).collect() } else { vec![0, 1, blocks - 2, blocks - 1] };
            for m in 1..=8usize {
                let x: Vec<u16> = (0..m * k).map(|_| gb_exl3::f16::f64_to_f16(rng.next_unit() as f64)).collect();
                let mut checked = 0usize;
                for &b in &picked {
                    for wi in 0..4 {
                        let col0 = (b * 4 + wi) * 2;
                        if col0 >= n {
                            continue;
                        }
                        for (col, r, got) in gemv_col2_warp(&x, &|c| weight_row(c, k), m, k, n, col0) {
                            let want = gemv_vec_column(&x, &weight_row(col, k), m, k)[r];
                            assert_eq!(got.to_bits(), want.to_bits(), "m={m} k={k} n={n} col={col} row={r}: {got} vs {want}");
                            checked += 1;
                        }
                    }
                }
                assert!(checked > 0);
            }
        }
    }

    #[test]
    fn gemv_col2_odd_tail_skips_the_column_past_n_and_keeps_the_last_one() {
        // n = 13: block 1 covers columns 8..16. Its warps own pairs (8, 9), (10, 11), (12, 13) and (14, 15); the last pair's first
        // column (12) is the last real column and runs alone, and the warp for 14 does nothing.
        let (m, k, n) = (3usize, 1000usize, 13usize);
        let mut rng = Rng(0x5eed_0012);
        let x: Vec<u16> = (0..m * k).map(|_| gb_exl3::f16::f64_to_f16(rng.next_unit() as f64)).collect();
        let warp12 = gemv_col2_warp(&x, &|c| weight_row(c, k), m, k, n, 12);
        assert_eq!(warp12.len(), m, "one column past n is skipped");
        assert!(warp12.iter().all(|&(col, _, _)| col == 12));
        assert!(gemv_col2_warp(&x, &|c| weight_row(c, k), m, k, n, 14).is_empty(), "a warp past n writes nothing");
        // A pair entirely below n keeps both columns.
        assert_eq!(gemv_col2_warp(&x, &|c| weight_row(c, k), m, k, n, 10).len(), 2 * m);
    }

    /// The `bf16_mma_k` arithmetic as the host can state it: weights rounded to fp16 (what `cvt8_bf16_to_f16_b` does),
    /// products exact, summed in f64 and rounded once to f32. Tensor-core accumulation rounds differently, so the gap to
    /// the GPU is that mma's own fp32 error on top of this.
    fn mma_model(x: &[u16], w: &[u16], m: usize, k: usize, n: usize) -> Vec<f32> {
        let wh: Vec<f64> = w.iter().map(|&b| gb_exl3::f16::f16_to_f64(gb_exl3::f16::f64_to_f16(bf16_to_f32(b) as f64))).collect();
        let mut y = vec![0f32; m * n];
        for r in 0..m {
            for col in 0..n {
                let mut acc = 0f64;
                for j in 0..k {
                    acc += f16_to_f32(x[r * k + j]) as f64 * wh[col * k + j];
                }
                y[r * n + col] = acc as f32;
            }
        }
        y
    }

    /// xorshift64, uniform in [-1, 1).
    struct Rng(u64);
    impl Rng {
        fn next_unit(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// Activations in [-1, 1) as fp16 bits; weights around the magnitude of a trained linear, as bf16 bits.
    fn operands(rng: &mut Rng, m: usize, k: usize, n: usize) -> (Vec<u16>, Vec<u16>) {
        let x = (0..m * k).map(|_| gb_exl3::f16::f64_to_f16(rng.next_unit() as f64)).collect();
        let w = (0..n * k).map(|_| (((rng.next_unit() * 0.05).to_bits()) >> 16) as u16).collect();
        (x, w)
    }

    #[test]
    fn gemv_vec_matches_the_mma_arithmetic_within_1e5() {
        // Every row-capacity instance (1, 2, 4, 8). k is a multiple of 8 but not of 256, so lanes get uneven chunk
        // counts; k = 64 leaves lanes 8..32 idle.
        let mut rng = Rng(0x5eed_0005);
        for &(m, k, n) in &[(1usize, 3072usize, 37usize), (2, 1536, 9), (3, 1000, 5), (4, 64, 6), (5, 2056, 7), (8, 5120, 12)] {
            let (x, w) = operands(&mut rng, m, k, n);
            let got = gemv_vec_model(&x, &w, m, k, n);
            let want = mma_model(&x, &w, m, k, n);
            let worst = got.iter().zip(&want).map(|(g, v)| (g - v).abs()).fold(0f32, f32::max);
            assert!(worst < 1e-5, "m={m} k={k} n={n}: max abs diff {worst:e}");
        }
    }

    /// The 2-warp K-split GEMV's arithmetic, one column (`bf16_gemv_ksplit2_k` / `bf16_gemv_ksplit2_pair_k`): lane `l` of warp
    /// `ks` walks the 8-element chunks `l + 32 ks, l + 32 ks + 64, ...`, folds each with a fused multiply-add, the xor butterfly
    /// reduces the lanes, and the two split sums are added once in the fixed order part[0] + part[1].
    fn gemv_ksplit2_column(x: &[u16], wrow: &[u16], m: usize, k: usize) -> Vec<f32> {
        let chunks = k / 8;
        let mut y = vec![0f32; m];
        for (r, out) in y.iter_mut().enumerate() {
            let xrow = &x[r * k..(r + 1) * k];
            let mut part = [0f32; 2];
            for (ks, slot) in part.iter_mut().enumerate() {
                let mut lanes = [0f32; 32];
                for (l, lane) in lanes.iter_mut().enumerate() {
                    let mut acc = 0f32;
                    for c in ((l + ks * 32)..chunks).step_by(64) {
                        for j in c * 8..c * 8 + 8 {
                            acc = f16_to_f32(xrow[j]).mul_add(bf16_to_f32(wrow[j]), acc);
                        }
                    }
                    *lane = acc;
                }
                for s in [16usize, 8, 4, 2, 1] {
                    let old = lanes;
                    for (l, v) in lanes.iter_mut().enumerate() {
                        *v = old[l] + old[l ^ s];
                    }
                }
                *slot = lanes[0];
            }
            *out = part[0] + part[1];
        }
        y
    }

    /// `bf16_gemv_ksplit2_pair_k`'s grid mapping: block `b` owns columns `4b..4b+4` of the concatenated `(w0, w1)` range; a
    /// column below `n0` is `w0` column `col` with stride `n0`, the rest is `w1` column `col - n0` with stride `n1`.
    fn gemv_pair_model(x: &[u16], w0: &[u16], w1: &[u16], m: usize, k: usize, n0: usize, n1: usize) -> (Vec<f32>, Vec<f32>) {
        let mut y0 = vec![0f32; m * n0];
        let mut y1 = vec![0f32; m * n1];
        for block in 0..(n0 + n1) / 4 {
            for col_in_blk in 0..4 {
                let colg = block * 4 + col_in_blk;
                let is0 = colg < n0;
                let (col, n, w, y) = if is0 { (colg, n0, w0, &mut y0) } else { (colg - n0, n1, w1, &mut y1) };
                if col >= n {
                    continue;
                }
                let column = gemv_ksplit2_column(x, &w[col * k..(col + 1) * k], m, k);
                for (r, v) in column.into_iter().enumerate() {
                    y[r * n + col] = v;
                }
            }
        }
        (y0, y1)
    }

    #[test]
    fn gemv_ksplit2_pair_is_bit_identical_to_two_separate_gemvs() {
        // Hy4 decode geometry contract: the fused pair launch covers exactly the columns of the two separate K-split GEMVs,
        // with the same per-column arithmetic, output strides and row results (0-ULP), for every row capacity m = 1..=8.
        let mut rng = Rng(0x5eed_0013);
        let (k, n0, n1) = (512usize, 16usize, 12usize);
        for m in 1..=8usize {
            let x: Vec<u16> = (0..m * k).map(|_| gb_exl3::f16::f64_to_f16(rng.next_unit() as f64)).collect();
            let w0: Vec<u16> = (0..n0).flat_map(|c| weight_row(c, k)).collect();
            let w1: Vec<u16> = (0..n1).flat_map(|c| weight_row(100 + c, k)).collect();
            let (py0, py1) = gemv_pair_model(&x, &w0, &w1, m, k, n0, n1);
            for col in 0..n0 {
                let want = gemv_ksplit2_column(&x, &w0[col * k..(col + 1) * k], m, k);
                for r in 0..m {
                    assert_eq!(py0[r * n0 + col].to_bits(), want[r].to_bits(), "w0 m={m} col={col} row={r}");
                }
            }
            for col in 0..n1 {
                let want = gemv_ksplit2_column(&x, &w1[col * k..(col + 1) * k], m, k);
                for r in 0..m {
                    assert_eq!(py1[r * n1 + col].to_bits(), want[r].to_bits(), "w1 m={m} col={col} row={r}");
                }
            }
            // A row's bits are the same at m rows and at one row (serial decode == drafted verify).
            let one = gemv_pair_model(&x[..k], &w0, &w1, 1, k, n0, n1);
            for col in 0..n0 {
                assert_eq!(py0[col].to_bits(), one.0[col].to_bits(), "row 0 invariance w0 col {col}");
            }
            for col in 0..n1 {
                assert_eq!(py1[col].to_bits(), one.1[col].to_bits(), "row 0 invariance w1 col {col}");
            }
        }
    }

    #[test]
    fn gemv_vec_row_result_does_not_depend_on_m() {
        // A verify window (m rows) and serial decode (m = 1) must produce the same bits for the same row.
        let mut rng = Rng(0x5eed_0006);
        let (m, k, n) = (8usize, 2048usize, 11usize);
        let (x, w) = operands(&mut rng, m, k, n);
        let all = gemv_vec_model(&x, &w, m, k, n);
        for r in 0..m {
            let one = gemv_vec_model(&x[r * k..(r + 1) * k], &w, 1, k, n);
            for col in 0..n {
                assert_eq!(all[r * n + col].to_bits(), one[col].to_bits(), "row {r} col {col}");
            }
        }
    }
}
