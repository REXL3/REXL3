//! Block-scaled source weights with power-of-two (UE8M0) scales, as DeepSeek-V4.1 checkpoints store them, decoded to f32
//! on the host:
//!
//! - **FP4 (E2M1)**, the routed experts: two codes a byte along a row, the even element in the low nibble; the byte is
//!   stored as `I8` (DeepSeek) or `U8`. One UE8M0 scale per block of `1 x 32` values (scale shape `[rows, cols / 32]`).
//! - **FP8 (E4M3FN)**, the dense projections and the engram tables (decoded by [`crate::fp8::decode_e4m3_ue8m0_host`]):
//!   one UE8M0 scale per `32 x 32` block (`[rows / 32, cols / 32]`), or per `1 x 32` run of a row for the engram tables
//!   (`[rows, cols / 32]`).
//!
//! value = code value x 2^(scale - 127). Both factors are exact in f32 and so is their product for every scale the
//! checkpoints use, so the decode has no rounding of its own. The block shape is never assumed: [`Blocks::from_shapes`]
//! derives it from the stored weight and scale shapes and refuses shapes that do not tile.
//!
//! The formats follow the OCP Microscaling (MX) v1.0 element and scale encodings; code 0xFF of a UE8M0 scale is NaN there,
//! and a NaN scale is refused by name rather than decoded.

use crate::lowp::E2M1;

/// The UE8M0 code the MX specification reserves for NaN.
pub const UE8M0_NAN: u8 = 0xff;
/// The safetensors dtype of a UE8M0 scale.
pub const SCALE_DTYPE: &str = "F8_E8M0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockError {
    /// The shapes or byte counts do not describe a tiled block-scaled matrix.
    Shape(String),
    /// A scale byte is the NaN code.
    NanScale { index: usize },
}

impl std::fmt::Display for BlockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BlockError::Shape(m) => f.write_str(m),
            BlockError::NanScale { index } => write!(f, "scale {index} is the UE8M0 NaN code 0xff"),
        }
    }
}

impl std::error::Error for BlockError {}

/// The value of one E2M1 code (the low four bits of `code`): sign in bit 3, two exponent bits (bias 1), one mantissa bit;
/// code 8 is -0.0.
pub fn e2m1(code: u8) -> f32 {
    E2M1[(code & 0x0f) as usize]
}

/// The value of one UE8M0 scale, 2^(s - 127), built from its bits so it is exact down to 2^-127; 0xff (NaN) is refused.
pub fn ue8m0(s: u8) -> Option<f32> {
    match s {
        UE8M0_NAN => None,
        // 2^-127 is the f32 subnormal with only mantissa bit 22 set
        0 => Some(f32::from_bits(1 << 22)),
        s => Some(f32::from_bits((s as u32) << 23)),
    }
}

/// [`ue8m0`] of every scale, in order, for a caller that applies them itself (the device FP8 decode takes f32 scales).
pub fn ue8m0_scales(scales: &[u8]) -> Result<Vec<f32>, BlockError> {
    scales.iter().enumerate().map(|(index, &s)| ue8m0(s).ok_or(BlockError::NanScale { index })).collect()
}

/// The element format of a block-scaled weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Two E2M1 codes a byte, low nibble first.
    Fp4E2m1,
    /// One E4M3FN code a byte.
    Fp8E4m3,
}

impl Format {
    /// The name an inventory records (`fp4_e2m1_ue8m0`, `fp8_e4m3_ue8m0`).
    pub fn name(self) -> &'static str {
        match self {
            Format::Fp4E2m1 => "fp4_e2m1_ue8m0",
            Format::Fp8E4m3 => "fp8_e4m3_ue8m0",
        }
    }
    /// Values a stored byte holds along a row.
    pub fn per_byte(self) -> usize {
        match self {
            Format::Fp4E2m1 => 2,
            Format::Fp8E4m3 => 1,
        }
    }
    /// The format of a weight stored as `weight_dtype` beside a UE8M0 scale, if any: `I8`/`U8` codes are FP4 (an 8-bit
    /// integer weight with power-of-two block scales is the packed form), `F8_E4M3` is FP8.
    pub fn of(weight_dtype: &str, scale_dtype: &str) -> Option<Self> {
        if scale_dtype != SCALE_DTYPE {
            return None;
        }
        match weight_dtype {
            "I8" | "U8" => Some(Format::Fp4E2m1),
            "F8_E4M3" => Some(Format::Fp8E4m3),
            _ => None,
        }
    }
}

/// The logical `rows x cols` of a block-scaled weight and the block each scale covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blocks {
    pub rows: usize,
    pub cols: usize,
    pub block_rows: usize,
    pub block_cols: usize,
}

impl Blocks {
    /// The blocks of a 2-D `weight` (as stored) in `format` with a 2-D `scale`: every dimension a whole number of blocks,
    /// and a block a whole number of stored bytes along a row.
    pub fn from_shapes(format: Format, weight: &[usize], scale: &[usize]) -> Result<Self, BlockError> {
        let ([r, stored], [sr, sc]) = (weight, scale) else {
            return Err(BlockError::Shape(format!("weight {weight:?} and scale {scale:?} are not both 2-D")));
        };
        let (rows, cols) = (*r, stored * format.per_byte());
        if rows == 0 || cols == 0 || *sr == 0 || *sc == 0 || rows % sr != 0 || cols % sc != 0 {
            return Err(BlockError::Shape(format!(
                "a {} weight of {rows} x {cols} values is not tiled by a {sr} x {sc} scale grid",
                format.name()
            )));
        }
        let (block_rows, block_cols) = (rows / sr, cols / sc);
        if block_cols % format.per_byte() != 0 {
            return Err(BlockError::Shape(format!("a {block_cols}-value block splits a packed byte")));
        }
        Ok(Blocks { rows, cols, block_rows, block_cols })
    }
    /// Scales in the grid, row-major.
    pub fn scale_count(&self) -> usize {
        (self.rows / self.block_rows) * (self.cols / self.block_cols)
    }
    /// The scale index of value `(i, j)`.
    pub fn scale_index(&self, i: usize, j: usize) -> usize {
        (i / self.block_rows) * (self.cols / self.block_cols) + j / self.block_cols
    }
    pub(crate) fn check(&self, format: Format, bytes: usize, scales: usize) -> Result<(), BlockError> {
        if self.cols % format.per_byte() != 0
            || bytes != self.rows * self.cols / format.per_byte()
            || scales != self.scale_count()
        {
            return Err(BlockError::Shape(format!(
                "{} [{}, {}] in {} x {} blocks: {bytes} code bytes and {scales} scales (want {} and {})",
                format.name(),
                self.rows,
                self.cols,
                self.block_rows,
                self.block_cols,
                self.rows * self.cols / format.per_byte(),
                self.scale_count()
            )));
        }
        Ok(())
    }
}

/// Decodes an FP4 (E2M1) weight, `codes` row-major two values a byte (low nibble first), to `rows x cols` f32.
pub fn decode_e2m1(codes: &[u8], scales: &[u8], b: Blocks) -> Result<Vec<f32>, BlockError> {
    b.check(Format::Fp4E2m1, codes.len(), scales.len())?;
    let scale = ue8m0_scales(scales)?;
    let mut out = Vec::with_capacity(b.rows * b.cols);
    for (i, row) in codes.chunks_exact(b.cols / 2).enumerate() {
        for (jb, &byte) in row.iter().enumerate() {
            let s = scale[b.scale_index(i, 2 * jb)];
            out.push(e2m1(byte) * s);
            out.push(e2m1(byte >> 4) * s);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The E2M1 code table from its definition (sign, 2-bit exponent with bias 1, 1-bit mantissa, subnormal at exponent 0),
    /// independent of [`E2M1`].
    fn e2m1_from_bits(c: u8) -> f32 {
        let (e, m) = (((c >> 1) & 0x3) as i32, (c & 1) as f32);
        let mag = if e == 0 { m * 0.5 } else { (1.0 + m / 2.0) * 2f32.powi(e - 1) };
        if c & 0x8 != 0 {
            -mag
        } else {
            mag
        }
    }

    #[test]
    fn every_e2m1_code_decodes_to_its_definition() {
        let want: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        for c in 0u8..16 {
            assert_eq!(e2m1(c).to_bits(), want[c as usize].to_bits(), "code {c}");
            assert_eq!(e2m1(c).to_bits(), e2m1_from_bits(c).to_bits(), "code {c}");
            // only the low nibble is read
            assert_eq!(e2m1(c | 0xa0).to_bits(), e2m1(c).to_bits());
        }
        // code 8 is negative zero (DeepSeek's reference table writes +0.0; the two are equal and both decode to zero)
        assert!(e2m1(8) == 0.0 && e2m1(8).is_sign_negative());
    }

    #[test]
    fn ue8m0_is_an_exact_power_of_two_and_nan_is_refused() {
        for s in 0u8..=254 {
            assert_eq!(ue8m0(s), Some(2f64.powi(s as i32 - 127) as f32), "scale {s}");
        }
        assert_eq!(ue8m0(127), Some(1.0));
        assert_eq!(ue8m0(0).unwrap(), 2f32.powi(-127));
        assert_eq!(ue8m0(254), Some(2f32.powi(127)));
        assert_eq!(ue8m0(UE8M0_NAN), None);
        assert_eq!(ue8m0_scales(&[127, 255, 1]), Err(BlockError::NanScale { index: 1 }));
    }

    #[test]
    fn the_block_shape_comes_from_the_stored_shapes() {
        // a routed expert: I8 [2304, 2560] codes = [2304, 5120] values, scales [2304, 160]: 1 x 32 blocks
        let b = Blocks::from_shapes(Format::Fp4E2m1, &[2304, 2560], &[2304, 160]).unwrap();
        assert_eq!(b, Blocks { rows: 2304, cols: 5120, block_rows: 1, block_cols: 32 });
        // a dense projection: F8 [1280, 5120], scales [40, 160]: 32 x 32
        let b = Blocks::from_shapes(Format::Fp8E4m3, &[1280, 5120], &[40, 160]).unwrap();
        assert_eq!((b.block_rows, b.block_cols, b.scale_count()), (32, 32, 6400));
        // an engram table: F8 [rows, 256], scales [rows, 8]: 1 x 32
        let b = Blocks::from_shapes(Format::Fp8E4m3, &[1000, 256], &[1000, 8]).unwrap();
        assert_eq!((b.block_rows, b.block_cols), (1, 32));
        // shapes that do not tile are refused
        assert!(Blocks::from_shapes(Format::Fp8E4m3, &[1280, 5120], &[41, 160]).is_err());
        assert!(Blocks::from_shapes(Format::Fp4E2m1, &[4, 3], &[4, 2]).is_err());
        assert!(Blocks::from_shapes(Format::Fp4E2m1, &[4, 8], &[4]).is_err());
        assert_eq!(Format::of("I8", "F8_E8M0"), Some(Format::Fp4E2m1));
        assert_eq!(Format::of("F8_E4M3", "F8_E8M0"), Some(Format::Fp8E4m3));
        assert_eq!(Format::of("F8_E4M3", "F32"), None);
        assert_eq!(Format::of("BF16", "F8_E8M0"), None);
    }

    #[test]
    fn fp4_puts_the_low_nibble_first_and_scales_each_block_of_its_row() {
        // 2 rows of 64 values, 1 x 32 blocks: scales (row 0) 2^0, 2^-3, (row 1) 2^2, 2^-127
        let b = Blocks::from_shapes(Format::Fp4E2m1, &[2, 32], &[2, 2]).unwrap();
        let mut codes = vec![0u8; 64];
        codes[0] = 0x71; // values 0, 1: 0.5, 6.0
        codes[16] = 0x9f; // values 32, 33: -6.0, -0.5
        codes[32] = 0x2c; // row 1, values 0, 1: -2.0, 1.0
        codes[63] = 0x10; // row 1, values 62, 63: 0.0, 0.5
        let v = decode_e2m1(&codes, &[127, 124, 129, 0], b).unwrap();
        assert_eq!(v.len(), 128);
        assert_eq!(&v[..2], &[0.5, 6.0]);
        assert_eq!(&v[32..34], &[-6.0 / 8.0, -0.5 / 8.0]);
        assert_eq!(&v[64..66], &[-8.0, 4.0]);
        assert_eq!(v[127], 0.5 * 2f32.powi(-127));
        assert_eq!(v.iter().filter(|x| **x != 0.0).count(), 7);
    }

    #[test]
    fn every_code_under_every_scale_is_exact() {
        // one row of all 16 codes twice (32 values, one block), under a spread of scales: value == table x 2^(s-127) in f64
        let codes: Vec<u8> = (0u8..16).map(|c| c | (c << 4)).chain((0u8..16).map(|c| c | (c << 4))).collect();
        let b = Blocks::from_shapes(Format::Fp4E2m1, &[1, 32], &[1, 2]).unwrap();
        for s in [1u8, 64, 120, 127, 133, 200, 252] {
            let v = decode_e2m1(&codes, &[s, s], b).unwrap();
            for (j, x) in v.iter().enumerate() {
                let c = codes[j / 2] >> (4 * (j % 2));
                let want = (e2m1_from_bits(c & 0xf) as f64 * 2f64.powi(s as i32 - 127)) as f32;
                assert_eq!(x.to_bits(), want.to_bits(), "scale {s} value {j}");
            }
        }
    }

    #[test]
    fn wrong_byte_counts_and_nan_scales_are_refused_by_name() {
        let b = Blocks::from_shapes(Format::Fp4E2m1, &[1, 16], &[1, 1]).unwrap();
        assert!(matches!(decode_e2m1(&[0; 15], &[127], b), Err(BlockError::Shape(_))));
        assert!(matches!(decode_e2m1(&[0; 16], &[127, 127], b), Err(BlockError::Shape(_))));
        assert_eq!(decode_e2m1(&[0; 16], &[255], b), Err(BlockError::NanScale { index: 0 }));
    }
}
