//! One-sided LDLQ rounding in the regularized domain.
//!
//! 16-row blocks from the last up to row 0, in spans of `buf_rows` (the span that ends at row 0 is shorter when
//! `buf_rows` does not divide k). The input of block b is X_b + sum over r > b of L[r, b]^T (X_r - Q_r): within a span
//! it is accumulated block by block, and the finished spans' contribution comes from a cache updated once per span.
//!
//! Energy order: the blocks are visited in descending tr(H_bb) of the rotated input Hessian (ties: the higher block
//! index first). H and X are permuted block-wise, the recursion runs on the permuted problem, and Q's rows and the
//! states' block rows are put back afterwards; the stored format does not change.

use super::dev::{
    add_rows_to_tiles_batched, binary, gather_blocks_i16, gather_rows, gather_sym, rows_to_tiles, sub_rows_batched,
    tiles_to_rows, tiles_to_rows_and_states_batched, upload, Bin, Gpu, Mat, MatBatch, QuantError, Result,
};
use super::ldl::block_ldl;
use crate::encode::encode_into;
use crate::exl3_trellis::{Encoded, Options as EncodeOptions};
use crate::gpu::cublas::Op;
use gb_cuda::rt::DevBuf;
use gb_exl3::Bits;

/// A block permutation: position i of the permuted problem holds original block `blocks[i]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockOrder {
    pub blocks: Vec<usize>,
}

impl BlockOrder {
    /// Ascending tr(H_bb) (fp64), stable: the recursion visits the last position first, so the highest-energy block
    /// goes first and ties keep the reference order.
    pub fn by_energy(diag: &[f32]) -> BlockOrder {
        let m = diag.len() / 16;
        let energy: Vec<f64> = (0..m).map(|b| diag[16 * b..16 * b + 16].iter().map(|v| *v as f64).sum()).collect();
        let mut blocks: Vec<usize> = (0..m).collect();
        blocks.sort_by(|a, b| energy[*a].total_cmp(&energy[*b]));
        BlockOrder { blocks }
    }
    pub fn is_identity(&self) -> bool {
        self.blocks.iter().enumerate().all(|(i, b)| i == *b)
    }
    pub(crate) fn inverse(&self) -> Vec<usize> {
        let mut inv = vec![0; self.blocks.len()];
        for (i, b) in self.blocks.iter().enumerate() {
            inv[*b] = i;
        }
        inv
    }
    pub(crate) fn rows(blocks: &[usize]) -> Vec<i32> {
        blocks.iter().flat_map(|b| (0..16).map(move |r| (16 * b + r) as i32)).collect()
    }
}

/// The energy order of a rotated H (None when it is the identity) and the factor of the permuted H.
pub fn energy_factor(g: &Gpu, h_rot: &Mat, retries: usize, retry_damping: f64) -> Result<(Option<BlockOrder>, Option<Mat>)> {
    let d = super::dev::reduce(g, h_rot.ptr(), h_rot.ptr(), h_rot.rows, 1, 1, h_rot.cols + 1, super::dev::Red::Sum)?;
    let diag: Vec<f32> = d.iter().map(|v| *v as f32).collect();
    let order = BlockOrder::by_energy(&diag);
    if order.is_identity() {
        return Ok((None, None));
    }
    let idx = upload(&BlockOrder::rows(&order.blocks))?;
    let mut hp = gather_sym(g, h_rot, &idx)?;
    let l = block_ldl(g, &mut hp, retries, retry_damping)?;
    Ok((Some(order), Some(l)))
}

/// Rounds X (k x n) with the zero-diagonal factor L (k x k): (Q, states [k/16, n/16, 256] int16 on the device).
/// `buf_rows` is any positive multiple of 16; `enc` sets the tile encoder (the default for packs).
pub fn one_sided(g: &mut Gpu, x: &Mat, l: &Mat, bits: Bits, buf_rows: usize, enc: &EncodeOptions) -> Result<(Mat, DevBuf)> {
    let (k, n) = (x.rows, x.cols);
    if k % 16 != 0 || n % 128 != 0 || buf_rows == 0 || buf_rows % 16 != 0 || l.rows != k || l.cols != k {
        return Err(QuantError::Shape(format!("one-sided rounding of {k} x {n} (buf_rows {buf_rows}, L {}x{})", l.rows, l.cols)));
    }
    let tn = n / 16;
    let cache = Mat::zeros(k, n)?;
    let q = Mat::zeros(k, n)?;
    let states = DevBuf::zeroed(k / 16 * tn * 256 * 2)?;
    let err = Mat::alloc(buf_rows, n)?;
    let inp = Mat::alloc(16, n)?;
    let tiles = DevBuf::alloc(tn * 256 * 4)?;
    let mut enc_out = Encoded::alloc(tn)?;
    let mut states_out = states;
    let mut j = k;
    while j > 0 {
        let span = j.min(buf_rows);
        let i = j - span;
        for bj in (16..=span).rev().step_by(16) {
            let bi = bj - 16;
            let r = span - bj;
            if r > 0 {
                binary(g, err.ptr(), n, x.at(i + bj, 0), n, q.at(i + bj, 0), n, r, n, Bin::Sub)?;
                unsafe {
                    g.sgemm(Op::N, Op::T, n, 16, r, 1.0, err.ptr(), n, l.at(i + bj, i + bi), k, 1.0, cache.at(i + bi, 0), n)?;
                }
            }
            binary(g, inp.ptr(), n, x.at(i + bi, 0), n, cache.at(i + bi, 0), n, 16, n, Bin::Add)?;
            rows_to_tiles(g, &tiles, inp.ptr(), n, tn)?;
            encode_into(g, &tiles, tn, bits, enc, &mut enc_out)?;
            tiles_to_rows(g, q.at(i + bi, 0), n, &enc_out.values, tn)?;
            states_out.copy_from_at((i + bi) / 16 * tn * 512, &enc_out.states, 0, tn * 512, &g.stream)?;
        }
        // the whole cache, as before spans could be shorter: a GEMM over only the rows still to be rounded saves under 1%
        // of the time and changes the summation (and so some tiles); after the span at row 0 nothing reads the cache
        if i > 0 {
            binary(g, err.ptr(), n, x.at(i, 0), n, q.at(i, 0), n, span, n, Bin::Sub)?;
            unsafe { g.sgemm(Op::N, Op::T, n, k, span, 1.0, err.ptr(), n, l.at(i, 0), k, 1.0, cache.ptr(), n)? };
        }
        j = i;
    }
    g.sync()?;
    Ok((q, states_out))
}

/// [`one_sided`] in an optional block order (`l` the factor of the permuted H); results in the original row order.
pub fn one_sided_ordered(
    g: &mut Gpu,
    x: &Mat,
    l: &Mat,
    order: Option<&BlockOrder>,
    bits: Bits,
    buf_rows: usize,
    enc: &EncodeOptions,
) -> Result<(Mat, DevBuf)> {
    let Some(order) = order else {
        return one_sided(g, x, l, bits, buf_rows, enc);
    };
    let xp = gather_rows(g, x, &upload(&BlockOrder::rows(&order.blocks))?)?;
    let (qp, sp) = one_sided(g, &xp, l, bits, buf_rows, enc)?;
    let inv = order.inverse();
    let q = gather_rows(g, &qp, &upload(&BlockOrder::rows(&inv))?)?;
    let width = x.cols / 16 * 256;
    let states = DevBuf::alloc(sp.bytes())?;
    let inv32: Vec<i32> = inv.iter().map(|v| *v as i32).collect();
    gather_blocks_i16(g, &states, &sp, &upload(&inv32)?, inv.len(), width)?;
    g.sync()?;
    Ok((q, states))
}

/// Rounds every 16 x 16 tile of X (k x n) on its own, with no feedback between blocks: the rounding of a tensor whose
/// Hessian cannot calibrate it. (Q, states) as [`one_sided`] returns them.
pub fn round_tiles(g: &mut Gpu, x: &Mat, bits: Bits, enc: &EncodeOptions) -> Result<(Mat, DevBuf)> {
    let (k, n) = (x.rows, x.cols);
    if k % 16 != 0 || n % 128 != 0 {
        return Err(QuantError::Shape(format!("tile rounding of {k} x {n}")));
    }
    let tn = n / 16;
    let q = Mat::zeros(k, n)?;
    let mut states = DevBuf::zeroed(k / 16 * tn * 256 * 2)?;
    let tiles = DevBuf::alloc(tn * 256 * 4)?;
    let mut enc_out = Encoded::alloc(tn)?;
    for b in 0..k / 16 {
        rows_to_tiles(g, &tiles, x.at(16 * b, 0), n, tn)?;
        encode_into(g, &tiles, tn, bits, enc, &mut enc_out)?;
        tiles_to_rows(g, q.at(16 * b, 0), n, &enc_out.values, tn)?;
        states.copy_from_at(b * tn * 512, &enc_out.states, 0, tn * 512, &g.stream)?;
    }
    g.sync()?;
    Ok((q, states))
}

/// [`one_sided`] for `x.batch` matrices of one shape in one pass: `l` holds each matrix's factor, `k * k` values apart
/// (`shared_factor` false), or one factor every matrix uses (`shared_factor` true). Each matrix gets the arithmetic
/// [`one_sided`] gives it alone; the tiles of the whole batch go to the encoder in one call per block row. Returns the
/// batch's Q and its states ([batch, k/16, n/16, 256] int16).
pub fn one_sided_batched(
    g: &mut Gpu,
    x: &MatBatch,
    l: &DevBuf,
    shared_factor: bool,
    bits: Bits,
    buf_rows: usize,
    enc: &EncodeOptions,
) -> Result<(MatBatch, DevBuf)> {
    let (b, k, n) = (x.batch, x.rows, x.cols);
    let factors = if shared_factor { 1 } else { b };
    if b == 0 || k % 16 != 0 || n % 128 != 0 || buf_rows == 0 || buf_rows % 16 != 0 || l.bytes() < factors * k * k * 4 {
        return Err(QuantError::Shape(format!(
            "batched one-sided rounding of {b} x {k} x {n} (buf_rows {buf_rows}, {} factor bytes)",
            l.bytes()
        )));
    }
    let l_stride = if shared_factor { 0 } else { k * k };
    let tn = n / 16;
    let cache = MatBatch::zeros(b, k, n)?;
    let q = MatBatch::zeros(b, k, n)?;
    let states = DevBuf::zeroed(b * k * n * 2)?;
    let err = MatBatch::alloc(b, buf_rows, n)?;
    let tiles = DevBuf::alloc(b * tn * 256 * 4)?;
    let mut enc_out = Encoded::alloc(b * tn)?;
    let lp = l.ptr() as *const f32;
    let mut j = k;
    while j > 0 {
        let span = j.min(buf_rows);
        let i = j - span;
        for bj in (16..=span).rev().step_by(16) {
            let bi = bj - 16;
            let r = span - bj;
            if r > 0 {
                sub_rows_batched(g, &err, x, &q, i + bj, r)?;
                // in bounds: (i + bj) * k + i + bi + (r - 1) * k + 15 < k * k for every factor of the batch
                unsafe {
                    g.sgemm_strided_batched(
                        Op::N,
                        Op::T,
                        n,
                        16,
                        r,
                        1.0,
                        err.ptr(),
                        n,
                        err.stride(),
                        lp.add((i + bj) * k + i + bi),
                        k,
                        l_stride,
                        1.0,
                        cache.at(i + bi, 0),
                        n,
                        cache.stride(),
                        b,
                    )?;
                }
            }
            add_rows_to_tiles_batched(g, &tiles, x, &cache, i + bi)?;
            encode_into(g, &tiles, b * tn, bits, enc, &mut enc_out)?;
            tiles_to_rows_and_states_batched(g, &q, &states, &enc_out, i + bi)?;
        }
        // the whole cache, as one_sided updates it
        if i > 0 {
            sub_rows_batched(g, &err, x, &q, i, span)?;
            unsafe {
                g.sgemm_strided_batched(
                    Op::N,
                    Op::T,
                    n,
                    k,
                    span,
                    1.0,
                    err.ptr(),
                    n,
                    err.stride(),
                    lp.add(i * k),
                    k,
                    l_stride,
                    1.0,
                    cache.ptr(),
                    n,
                    cache.stride(),
                    b,
                )?;
            }
        }
        j = i;
    }
    g.sync()?;
    Ok((q, states))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::core::dev::download;
    use crate::core::{prepare, signs, Options};

    /// A CUDA device to run on (a stub build or a host without one skips the device tests).
    pub(crate) fn device() -> Option<Gpu> {
        if cfg!(gb_quant_no_cuda) || !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: not run");
            return None;
        }
        Some(Gpu::new(crate::gpu::cublas::MathMode::Pedantic).expect("device context"))
    }

    /// Uniform values in [-1, 1) from a 64-bit LCG (fixed seeds, so every run sees the same problem).
    pub(crate) fn uniform(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0
            })
            .collect()
    }

    /// A dense, positive definite H sum = A A^T over `m` rows (A k x m), the rows of A scaled by a factor that changes
    /// from block to block, so the blocks' energies differ and the energy order is not the identity.
    pub(crate) fn dense_h_sum(seed: u64, k: usize, m: usize) -> Vec<f32> {
        let mut a = uniform(seed, k * m);
        for r in 0..k {
            let f = 1.0 + 0.35 * ((r / 16 * 7) % 5) as f32;
            for v in &mut a[r * m..(r + 1) * m] {
                *v *= f;
            }
        }
        let mut h = vec![0f32; k * k];
        for i in 0..k {
            for j in 0..=i {
                let d: f64 = (0..m).map(|t| a[i * m + t] as f64 * a[j * m + t] as f64).sum();
                h[i * k + j] = d as f32;
                h[j * k + i] = d as f32;
            }
        }
        h
    }

    /// The largest |L| outside the zero diagonal blocks: the feedback the rounding has to carry.
    pub(crate) fn off_block_max(l: &[f32], k: usize) -> f32 {
        let mut m = 0f32;
        for r in 0..k {
            for c in 0..k {
                if r / 16 != c / 16 {
                    m = m.max(l[r * k + c].abs());
                }
            }
        }
        m
    }

    /// The rounding loop as it was before spans could be shorter than `buf_rows` (it needs `buf_rows | k`): the reference
    /// the span loop must match bit for bit wherever both run.
    fn one_sided_whole_cache(g: &mut Gpu, x: &Mat, l: &Mat, bits: Bits, buf_rows: usize) -> Result<(Mat, DevBuf)> {
        let (k, n) = (x.rows, x.cols);
        assert_eq!(k % buf_rows, 0);
        let tn = n / 16;
        let cache = Mat::zeros(k, n)?;
        let q = Mat::zeros(k, n)?;
        let mut states_out = DevBuf::zeroed(k / 16 * tn * 256 * 2)?;
        let err = Mat::alloc(buf_rows, n)?;
        let inp = Mat::alloc(16, n)?;
        let tiles = DevBuf::alloc(tn * 256 * 4)?;
        let mut enc = Encoded::alloc(tn)?;
        let opts = EncodeOptions::default();
        for j in (buf_rows..=k).rev().step_by(buf_rows) {
            let i = j - buf_rows;
            for bj in (16..=buf_rows).rev().step_by(16) {
                let bi = bj - 16;
                let r = buf_rows - bj;
                if r > 0 {
                    binary(g, err.ptr(), n, x.at(i + bj, 0), n, q.at(i + bj, 0), n, r, n, Bin::Sub)?;
                    unsafe {
                        g.sgemm(Op::N, Op::T, n, 16, r, 1.0, err.ptr(), n, l.at(i + bj, i + bi), k, 1.0, cache.at(i + bi, 0), n)?;
                    }
                }
                binary(g, inp.ptr(), n, x.at(i + bi, 0), n, cache.at(i + bi, 0), n, 16, n, Bin::Add)?;
                rows_to_tiles(g, &tiles, inp.ptr(), n, tn)?;
                encode_into(g, &tiles, tn, bits, &opts, &mut enc)?;
                tiles_to_rows(g, q.at(i + bi, 0), n, &enc.values, tn)?;
                states_out.copy_from_at((i + bi) / 16 * tn * 512, &enc.states, 0, tn * 512, &g.stream)?;
            }
            binary(g, err.ptr(), n, x.at(i, 0), n, q.at(i, 0), n, buf_rows, n, Bin::Sub)?;
            unsafe { g.sgemm(Op::N, Op::T, n, k, buf_rows, 1.0, err.ptr(), n, l.at(i, 0), k, 1.0, cache.ptr(), n)? };
        }
        g.sync()?;
        Ok((q, states_out))
    }

    fn bits(twice: u8) -> Bits {
        Bits::from_twice(twice).unwrap()
    }

    /// A prepared dense Hessian of `k` inputs, with the energy order and refit as `opts` asks.
    pub(crate) fn dense_prepared(g: &Gpu, seed: u64, k: usize, opts: &Options) -> crate::core::Prepared {
        let m = 2 * k;
        prepare(g, Some(&dense_h_sum(seed, k, m)), k, m as u64, &signs(seed, 0, k), opts).unwrap()
    }

    #[test]
    fn the_span_loop_keeps_the_bits_of_whole_buffers() {
        let Some(mut g) = device() else { return };
        let (k, n) = (512, 256);
        let x = Mat::from_host(&uniform(11, k * n), k, n).unwrap();
        let plain = dense_prepared(&g, 3, k, &Options::parity(2.0));
        let ordered = dense_prepared(&g, 3, k, &Options::new(2.0));
        let Some((Some(order), Some(l_ordered))) = &ordered.energy else { panic!("no energy order") };
        assert!(!order.is_identity(), "the test Hessian must give a non-identity block order");
        let xp = gather_rows(&g, &x, &upload(&BlockOrder::rows(&order.blocks)).unwrap()).unwrap();
        for (label, xm, l) in [("reference order", &x, plain.l.as_ref().unwrap()), ("energy order", &xp, l_ordered)] {
            let lh = l.to_host(&g).unwrap();
            assert!(off_block_max(&lh, k) > 1e-2, "{label}: the factor must carry feedback");
            for twice in [4u8, 7] {
                for buf_rows in [128usize, 256] {
                    let (q_old, s_old) = one_sided_whole_cache(&mut g, xm, l, bits(twice), buf_rows).unwrap();
                    let (q_new, s_new) = one_sided(&mut g, xm, l, bits(twice), buf_rows, &EncodeOptions::default()).unwrap();
                    let (a, b) = (q_old.to_host(&g).unwrap(), q_new.to_host(&g).unwrap());
                    assert!(a.iter().zip(&b).all(|(u, v)| u.to_bits() == v.to_bits()), "{label} K/2={twice} buf {buf_rows}: Q");
                    let cnt = k / 16 * (n / 16) * 256;
                    let (sa, sb) = (download::<i16>(&g, &s_old, cnt).unwrap(), download::<i16>(&g, &s_new, cnt).unwrap());
                    assert_eq!(sa, sb, "{label} K/2={twice} buf {buf_rows}: states");
                }
            }
        }
    }

    #[test]
    fn energy_order_is_ascending_and_stable() {
        let mut diag = vec![0f32; 64];
        for (b, e) in [3.0f32, 1.0, 3.0, 2.0].iter().enumerate() {
            for v in &mut diag[16 * b..16 * b + 16] {
                *v = *e / 16.0;
            }
        }
        let o = BlockOrder::by_energy(&diag);
        // visited from the last position: block 2 (3.0, the later of the tie) first, then block 0, 3, 1
        assert_eq!(o.blocks, vec![1, 3, 0, 2]);
        assert!(!o.is_identity());
        let inv = o.inverse();
        for (i, b) in o.blocks.iter().enumerate() {
            assert_eq!(inv[*b], i);
        }
        assert_eq!(&BlockOrder::rows(&[1, 0])[..3], &[16, 17, 18]);
        assert_eq!(BlockOrder::rows(&[1, 0])[16], 0);
        let flat = vec![1f32; 64];
        assert!(BlockOrder::by_energy(&flat).is_identity());
    }
}
