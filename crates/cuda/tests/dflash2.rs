//! Draft-only Hadamard-space Q4/Q3 `lm_head` (`gb_dflash_qhead_pack`, `gb_dflash_qhead_gemm`):
//! * the packed words and scales match a host reference of the exact layout bit for bit, for both widths;
//! * the GEMM matches an fp64 matmul of the dequantized weights (`cos > 0.995` for Q4, `> 0.98` for Q3);
//! * packing columns in 128-aligned chunks at a column offset gives the same bytes as one-shot packing;
//! * the GEMM is row invariant across `m` and across 16-row tiles (a row's bits are the same alone, in a batch, or
//!   in a later tile);
//! * the widened row-tile kernels (32 rows per CTA at `m = 17..=32`, 64 above) are bit-for-bit equal to calling the
//!   GEMM on each 16-row slice individually.

use gb_cuda::dflash2::{qhead_gemm, qhead_pack, qhead_packed_bytes, qhead_scales_bytes, qhead_words};
use gb_cuda::{device_available, DevBuf, Stream};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
}

/// A small value exactly representable in fp16: an integer in [-1024, 1023] over 1024.
fn draw(r: &mut Lcg) -> f32 {
    ((r.next() % 2048) as i32 - 1024) as f32 / 1024.0
}

fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e <= 0 {
        return sign;
    }
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        let mut m = m;
        let mut ee = -14i32;
        while m & 0x400 == 0 {
            m <<= 1;
            ee -= 1;
        }
        return f32::from_bits(s | (((ee + 127) as u32) << 23) | ((m & 0x3ff) << 13));
    }
    if e == 31 {
        return f32::from_bits(s | 0x7f80_0000 | (m << 13));
    }
    f32::from_bits(s | (((e - 15 + 127) as u32) << 23) | (m << 13))
}

/// The exact packed layout the kernels produce: `[n/32, k/128, words, 32]` words and `[n/32, k/128, 32]` scales.
fn ref_pack(w: &[f32], k: usize, n: usize, bits: u8) -> (Vec<u32>, Vec<u16>) {
    let words = qhead_words(bits).expect("3 or 4 bits");
    let blocks = n / 32;
    let groups = k / 128;
    let maxq = if bits == 4 { 7 } else { 3 };
    let mut packed = vec![0u32; blocks * groups * words * 32];
    let mut scales = vec![0u16; blocks * groups * 32];
    for blk in 0..blocks {
        for g in 0..groups {
            for lane in 0..32 {
                let col = blk * 32 + lane;
                let k0 = g * 128;
                let mut amax = 0f32;
                for j in 0..128 {
                    amax = amax.max(w[(k0 + j) * n + col].abs());
                }
                let sc_h = f16_bits(amax / maxq as f32);
                scales[(blk * groups + g) * 32 + lane] = sc_h;
                let sc = f16_to_f32(sc_h);
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                let mut wd = vec![0u32; words];
                for j in 0..128 {
                    let v = w[(k0 + j) * n + col];
                    let q = ((v * inv).round_ties_even() as i32).clamp(-maxq, maxq);
                    if bits == 4 {
                        let code = ((q + 8) as u32) & 0xF;
                        wd[j >> 3] |= code << ((j & 7) * 4);
                    } else {
                        let code = ((q + 4) as u32) & 0x7;
                        let bit = j * 3;
                        let wi = bit >> 5;
                        let off = bit & 31;
                        wd[wi] |= code << off;
                        if off > 29 {
                            wd[wi + 1] |= code >> (32 - off);
                        }
                    }
                }
                let base = (blk * groups + g) * words * 32 + lane;
                for wi in 0..words {
                    packed[base + wi * 32] = wd[wi];
                }
            }
        }
    }
    (packed, scales)
}

/// Dequantize the packed layout to `W_dq [k, n]` (fp32: `q * f16_scale`).
fn ref_dequant(packed: &[u32], scales: &[u16], k: usize, n: usize, bits: u8) -> Vec<f32> {
    let words = qhead_words(bits).expect("3 or 4 bits");
    let blocks = n / 32;
    let groups = k / 128;
    let mut wd = vec![0f32; k * n];
    for blk in 0..blocks {
        for g in 0..groups {
            for lane in 0..32 {
                let col = blk * 32 + lane;
                let sc = f16_to_f32(scales[(blk * groups + g) * 32 + lane]);
                let base = (blk * groups + g) * words * 32 + lane;
                let u: Vec<u32> = (0..words).map(|wi| packed[base + wi * 32]).collect();
                for j in 0..128 {
                    let q = if bits == 4 {
                        ((u[j >> 3] >> ((j & 7) * 4)) & 0xF) as i32 - 8
                    } else {
                        let t = j / 32;
                        let jj = j % 32;
                        let (u0, u1, u2) = (u[3 * t], u[3 * t + 1], u[3 * t + 2]);
                        let code = if jj < 10 {
                            (u0 >> (3 * jj)) & 7
                        } else if jj == 10 {
                            ((u0 >> 30) | ((u1 & 1) << 2)) & 7
                        } else if jj < 21 {
                            (u1 >> (1 + 3 * (jj - 11))) & 7
                        } else if jj == 21 {
                            ((u1 >> 31) | ((u2 & 3) << 1)) & 7
                        } else {
                            (u2 >> (2 + 3 * (jj - 22))) & 7
                        };
                        code as i32 - 4
                    };
                    wd[(g * 128 + j) * n + col] = q as f32 * sc;
                }
            }
        }
    }
    wd
}

fn ref_matmul(x: &[f32], wd: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut y = vec![0f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0f64;
            for j in 0..k {
                acc += x[r * k + j] as f64 * wd[j * n + c] as f64;
            }
            y[r * n + c] = acc;
        }
    }
    y
}

fn cosine(a: &[f32], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y;
        aa += (x as f64) * (x as f64);
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt())
}

fn run(bits: u8, k: usize, n: usize, m: usize, cos_min: f64, seed: u64) {
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let st = Stream::new().unwrap();
    let mut rng = Lcg(seed);
    let w: Vec<f32> = (0..k * n).map(|_| draw(&mut rng)).collect();
    let w_h: Vec<u16> = w.iter().map(|&v| f16_bits(v)).collect();
    let x: Vec<f32> = (0..m * k).map(|_| draw(&mut rng)).collect();
    let x_h: Vec<u16> = x.iter().map(|&v| f16_bits(v)).collect();

    let dw: DevBuf = DevBuf::from_slice(&w_h).unwrap();
    let dx: DevBuf = DevBuf::from_slice(&x_h).unwrap();
    let mut packed = DevBuf::zeroed(qhead_packed_bytes(k, n, bits).unwrap()).unwrap();
    let mut scales = DevBuf::zeroed(qhead_scales_bytes(k, n)).unwrap();
    qhead_pack(&dw, &mut packed, &mut scales, k, n, 0, bits, &st).unwrap();
    st.sync().unwrap();

    // 1. packed words and scales are the host layout bit for bit
    let (rp, rs) = ref_pack(&w, k, n, bits);
    assert_eq!(packed.to_vec::<u32>().unwrap(), rp, "Q{bits} packed words differ from the reference layout");
    assert_eq!(scales.to_vec::<u16>().unwrap(), rs, "Q{bits} scales differ from the reference layout");

    // 2. gemm matches an fp64 matmul of the dequantized weights
    let wd = ref_dequant(&rp, &rs, k, n, bits);
    let yref = ref_matmul(&x, &wd, m, k, n);
    let mut c = DevBuf::zeroed(m * n * 4).unwrap();
    qhead_gemm(&dx, &packed, &scales, &mut c, m, k, n, bits, &st).unwrap();
    st.sync().unwrap();
    let y = c.to_vec::<f32>().unwrap();
    let cs = cosine(&y, &yref);
    assert!(cs > cos_min, "Q{bits} cosine {cs} <= {cos_min}");
    eprintln!("Q{bits} {k}x{n} m={m}: cosine {cs:.6}");

    // 3. chunked packing at a column offset equals one-shot packing, and so does its gemm
    let mid = n / 2; // multiple of 128
    let mut chunk_wd = vec![0f32; k * mid];
    for j in 0..k {
        chunk_wd[j * mid..(j + 1) * mid].copy_from_slice(&w[j * n..j * n + mid]);
    }
    let dw0: DevBuf = DevBuf::from_slice(&chunk_wd.iter().map(|&v| f16_bits(v)).collect::<Vec<_>>()).unwrap();
    let mut chunk_w2 = vec![0f32; k * (n - mid)];
    for j in 0..k {
        chunk_w2[j * (n - mid)..(j + 1) * (n - mid)].copy_from_slice(&w[j * n + mid..(j + 1) * n]);
    }
    let dw1: DevBuf = DevBuf::from_slice(&chunk_w2.iter().map(|&v| f16_bits(v)).collect::<Vec<_>>()).unwrap();
    let mut packed2 = DevBuf::zeroed(qhead_packed_bytes(k, n, bits).unwrap()).unwrap();
    let mut scales2 = DevBuf::zeroed(qhead_scales_bytes(k, n)).unwrap();
    qhead_pack(&dw0, &mut packed2, &mut scales2, k, mid, 0, bits, &st).unwrap();
    qhead_pack(&dw1, &mut packed2, &mut scales2, k, n - mid, mid, bits, &st).unwrap();
    st.sync().unwrap();
    assert_eq!(packed2.to_vec::<u32>().unwrap(), rp, "Q{bits} chunked packed words differ");
    assert_eq!(scales2.to_vec::<u16>().unwrap(), rs, "Q{bits} chunked scales differ");
    let mut c2 = DevBuf::zeroed(m * n * 4).unwrap();
    qhead_gemm(&dx, &packed2, &scales2, &mut c2, m, k, n, bits, &st).unwrap();
    st.sync().unwrap();
    assert_eq!(c.to_vec::<u32>().unwrap(), c2.to_vec::<u32>().unwrap(), "Q{bits} chunked gemm differs");

    // 4. row invariance: a row's bits are the same alone as inside m rows across 16-row tiles
    let rows = [0usize, 3, 15, 16, 19, m - 1];
    let mut seen = Vec::new();
    for &r in &rows {
        if seen.contains(&r) {
            continue;
        }
        seen.push(r);
        let xrow: DevBuf = DevBuf::from_slice(&x_h[r * k..(r + 1) * k]).unwrap();
        let mut c1 = DevBuf::zeroed(n * 4).unwrap();
        qhead_gemm(&xrow, &packed, &scales, &mut c1, 1, k, n, bits, &st).unwrap();
        st.sync().unwrap();
        let y1 = c1.to_vec::<u32>().unwrap();
        let ym = c.to_vec::<u32>().unwrap();
        assert_eq!(&ym[r * n..(r + 1) * n], &y1[..], "Q{bits} row {r} is not row invariant");
    }
}

#[test]
fn q4_pack_and_gemm_match_the_reference_and_are_row_invariant() {
    run(4, 512, 512, 20, 0.995, 0x51f1_0004);
}

#[test]
fn q3_pack_and_gemm_match_the_reference_and_are_row_invariant() {
    run(3, 512, 512, 20, 0.98, 0x51f1_0003);
}

/// The widened row-tile kernels (`RT = 1` for `m <= 16`, `RT = 2` for `17..=32`, `RT = 4` above) run each row's
/// arithmetic exactly as the 16-row kernel does, so `qhead_gemm` at any `m` is bit-for-bit the concatenation of its
/// 16-row slices called individually (each of those takes the `RT = 1` path). Checked at the tile boundaries and at
/// the batched sizes (`C = 2` -> `m = 30` rows, `C = 4` -> `m = 60` rows) for both widths.
fn run_row_tiles(bits: u8, k: usize, n: usize, ms: &[usize]) {
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let st = Stream::new().unwrap();
    let m_max = *ms.iter().max().unwrap();
    let mut rng = Lcg(0x51f1_7000 ^ bits as u64);
    let w: Vec<f32> = (0..k * n).map(|_| draw(&mut rng)).collect();
    let w_h: Vec<u16> = w.iter().map(|&v| f16_bits(v)).collect();
    let x: Vec<f32> = (0..m_max * k).map(|_| draw(&mut rng)).collect();
    let x_h: Vec<u16> = x.iter().map(|&v| f16_bits(v)).collect();
    let dw: DevBuf = DevBuf::from_slice(&w_h).unwrap();
    let mut packed = DevBuf::zeroed(qhead_packed_bytes(k, n, bits).unwrap()).unwrap();
    let mut scales = DevBuf::zeroed(qhead_scales_bytes(k, n)).unwrap();
    qhead_pack(&dw, &mut packed, &mut scales, k, n, 0, bits, &st).unwrap();
    st.sync().unwrap();

    for &m in ms {
        let dx: DevBuf = DevBuf::from_slice(&x_h[..m * k]).unwrap();
        let mut c = DevBuf::zeroed(m * n * 4).unwrap();
        qhead_gemm(&dx, &packed, &scales, &mut c, m, k, n, bits, &st).unwrap();
        st.sync().unwrap();
        let got = c.to_vec::<u32>().unwrap();

        // every 16-row slice through its own m <= 16 call (the RT = 1 kernel)
        let mut want: Vec<u32> = Vec::with_capacity(m * n);
        let mut r = 0usize;
        while r < m {
            let len = (m - r).min(16);
            let ds: DevBuf = DevBuf::from_slice(&x_h[r * k..(r + len) * k]).unwrap();
            let mut cs = DevBuf::zeroed(len * n * 4).unwrap();
            qhead_gemm(&ds, &packed, &scales, &mut cs, len, k, n, bits, &st).unwrap();
            st.sync().unwrap();
            want.extend_from_slice(&cs.to_vec::<u32>().unwrap());
            r += len;
        }
        let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(bad, 0, "Q{bits} m={m}: {bad} of {} fp32 words differ from the 16-row-slice calls", m * n);

        // the last row on its own (m = 1): row invariance across the widest tile
        let dlast: DevBuf = DevBuf::from_slice(&x_h[(m - 1) * k..m * k]).unwrap();
        let mut clast = DevBuf::zeroed(n * 4).unwrap();
        qhead_gemm(&dlast, &packed, &scales, &mut clast, 1, k, n, bits, &st).unwrap();
        st.sync().unwrap();
        let yl = clast.to_vec::<u32>().unwrap();
        assert_eq!(&got[(m - 1) * n..m * n], &yl[..], "Q{bits} m={m}: last row differs when run alone");
    }
    eprintln!("Q{bits} {k}x{n}: bit-identical across m = {ms:?}");
}

#[test]
fn q4_row_tiles_are_bit_identical_to_sixteen_row_slices() {
    // tile boundaries around 16 / 32 / 64, plus the batched draft sizes C=2 (30 rows) and C=4 (60 rows)
    run_row_tiles(4, 384, 384, &[1, 15, 16, 17, 30, 32, 33, 45, 60, 64, 75]);
}

#[test]
fn q3_row_tiles_are_bit_identical_to_sixteen_row_slices() {
    run_row_tiles(3, 384, 384, &[1, 15, 16, 17, 30, 32, 33, 45, 60, 64, 75]);
}

#[test]
fn qhead_layout_bytes_are_the_expected_sizes_for_the_muse_head() {
    let (k, n) = (6656usize, 202112usize);
    let q4_w = qhead_packed_bytes(k, n, 4).unwrap();
    let s = qhead_scales_bytes(k, n);
    // Exact byte counts of the 6656 x 202112 head at each width (scales 32 x 2 bytes per 32 x 128 block).
    assert_eq!(s, 21_019_648);
    assert_eq!(q4_w, 672_628_736);
    assert_eq!(q4_w + s, 693_648_384);
    let q3_w = qhead_packed_bytes(k, n, 3).unwrap();
    assert_eq!(q3_w, 504_471_552);
    assert_eq!(q3_w + s, 525_491_200);
    assert!(qhead_words(2).is_none() && qhead_words(5).is_none());
}
