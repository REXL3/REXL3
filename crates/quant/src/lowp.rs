//! The low-precision expert formats of ModelOpt checkpoints (Inkling-2-Mini ships both), decoded to f32.
//!
//! - NVFP4: two E2M1 codes per byte, the even element in the low nibble; one E4M3 scale per 16 values; one f32 factor
//!   per expert, `amax / outer_scale_denominator`. value = (e2m1 * scale) * factor, each product rounded to f32 once.
//! - MXFP8: E4M3 values with one E8M0 scale per 32 values: value = e4m3 * 2^(scale - 127), exact in f32.
//!
//! The arithmetic is the reference loader's (`Inkling2LoopDequantizeExperts` in transformers' core_model_loading.py,
//! commit 046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3) evaluated in f32 without its final cast to the parameter dtype.

/// E2M1 code -> value (sign in bit 3).
pub const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// float8_e4m3fn (`F8_E4M3` in safetensors) -> f32: bias 7, subnormals, no infinities, NaN at S.1111.111.
pub fn e4m3fn(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let man = (b & 0x07) as f32;
    if exp == 0x0f && b & 0x07 == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * man * 2f32.powi(-9) // 2^-6 * man / 8, exact
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    }
}

/// E8M0 scale byte -> 2^(s - 127) as f32 (s = 255 gives +inf, as the reference's `exp2`).
pub fn e8m0(s: u8) -> f32 {
    (s as f32 - 127.0).exp2()
}

#[derive(Debug, PartialEq)]
pub enum LowpError {
    /// The byte counts do not describe `rows x cols` values of the format.
    Shape(String),
}

/// One NVFP4 expert matrix `[rows, cols]`: `codes` is `rows * cols / 2` bytes, `scales` `rows * cols / 16` E4M3 bytes.
pub fn nvfp4(codes: &[u8], scales: &[u8], factor: f32, rows: usize, cols: usize) -> Result<Vec<f32>, LowpError> {
    if cols % 16 != 0 || codes.len() != rows * cols / 2 || scales.len() != rows * cols / 16 {
        return Err(LowpError::Shape(format!(
            "nvfp4 [{rows}, {cols}]: {} code bytes and {} scales (want {} and {})",
            codes.len(),
            scales.len(),
            rows * cols / 2,
            rows * cols / 16
        )));
    }
    let mut out = Vec::with_capacity(rows * cols);
    for (block, &s) in codes.chunks_exact(8).zip(scales) {
        let scale = e4m3fn(s);
        for &byte in block {
            out.push((E2M1[(byte & 0x0f) as usize] * scale) * factor);
            out.push((E2M1[(byte >> 4) as usize] * scale) * factor);
        }
    }
    Ok(out)
}

/// One MXFP8 expert matrix `[rows, cols]`: `values` is `rows * cols` E4M3 bytes, `scales` `rows * cols / 32` E8M0 bytes.
pub fn mxfp8(values: &[u8], scales: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>, LowpError> {
    if cols % 32 != 0 || values.len() != rows * cols || scales.len() != rows * cols / 32 {
        return Err(LowpError::Shape(format!(
            "mxfp8 [{rows}, {cols}]: {} values and {} scales (want {} and {})",
            values.len(),
            scales.len(),
            rows * cols,
            rows * cols / 32
        )));
    }
    let mut out = Vec::with_capacity(rows * cols);
    for (block, &s) in values.chunks_exact(32).zip(scales) {
        let scale = e8m0(s);
        out.extend(block.iter().map(|&v| e4m3fn(v) * scale));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3fn_decodes_normals_subnormals_and_nan() {
        assert_eq!(e4m3fn(0x38), 1.0); // exp 7, man 0
        assert_eq!(e4m3fn(0x7e), 448.0); // the largest finite
        assert_eq!(e4m3fn(0xfe), -448.0);
        assert_eq!(e4m3fn(0x01), 2f32.powi(-9)); // the smallest subnormal
        assert_eq!(e4m3fn(0x08), 2f32.powi(-6)); // the smallest normal
        assert_eq!(e4m3fn(0x3c), 1.5);
        assert!(e4m3fn(0x7f).is_nan() && e4m3fn(0xff).is_nan());
        assert_eq!(e4m3fn(0x80).to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn e8m0_is_a_power_of_two() {
        assert_eq!(e8m0(127), 1.0);
        assert_eq!(e8m0(128), 2.0);
        assert_eq!(e8m0(120), 2f32.powi(-7));
        assert_eq!(e8m0(255), f32::INFINITY);
    }

    #[test]
    fn nvfp4_puts_the_low_nibble_first_and_applies_both_scales() {
        // one row of 16 values: bytes 0x21 -> (0.5, 1.0), 0xf7 -> (6.0, -6.0), then zeros; scale 1.5; factor 0.25
        let mut codes = vec![0u8; 8];
        codes[0] = 0x21;
        codes[1] = 0xf7;
        let v = nvfp4(&codes, &[0x3c], 0.25, 1, 16).unwrap();
        assert_eq!(&v[..4], &[0.5 * 1.5 * 0.25, 1.0 * 1.5 * 0.25, 6.0 * 1.5 * 0.25, -6.0 * 1.5 * 0.25]);
        assert!(v[4..].iter().all(|x| *x == 0.0));
        assert_eq!(v.len(), 16);
    }

    #[test]
    fn nvfp4_rounds_like_the_reference_order() {
        // (e2m1 * scale) is exact; the factor product rounds once: compare against f64 rounded to f32
        let factor = 0.1f32;
        let v = nvfp4(&[0x77; 8], &[0x3d], factor, 1, 16).unwrap(); // every code 6.0, scale 1.625
        let want = ((6.0f64 * 1.625) as f32) * factor;
        assert!(v.iter().all(|x| x.to_bits() == want.to_bits()));
    }

    #[test]
    fn mxfp8_scales_each_block_of_32() {
        let mut values = vec![0x38u8; 64]; // 1.0
        values[32] = 0xb8; // -1.0
        let v = mxfp8(&values, &[128, 125], 1, 64).unwrap();
        assert!(v[..32].iter().all(|x| *x == 2.0));
        assert_eq!(v[32], -0.25);
        assert!(v[33..].iter().all(|x| *x == 0.25));
    }

    #[test]
    fn wrong_byte_counts_are_refused_by_name() {
        assert!(matches!(nvfp4(&[0; 7], &[0], 1.0, 1, 16), Err(LowpError::Shape(_))));
        assert!(matches!(nvfp4(&[0; 8], &[0], 1.0, 1, 15), Err(LowpError::Shape(_))));
        assert!(matches!(mxfp8(&[0; 32], &[0, 0], 1, 32), Err(LowpError::Shape(_))));
    }
}
