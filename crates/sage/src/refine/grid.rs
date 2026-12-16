//! The grid encoder: a CPU encoder for running and verifying a refine pass without a GPU.
//!
//! Each output column is rounded to 8-bit codes on its own scale (`svh`, stored as fp16); `suh` is all ones. The decode
//! is that product. This is not the REXL3 encoder and its output is not a pack: the command's report says so
//! (`pack_compatible: false`). The GB10 core encoder is the production encoder and is not wired to refine yet.

use super::Decode;
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_exl3::Bits;
use gb_quant::hy_v4_flash::experts::Linear;
use gb_quant::hy_v4_flash::layer::{Encoded, Encoder, InputStat};
use serde_json::{json, Value};

/// The largest code magnitude: symmetric 8-bit codes.
pub const CODE_MAX: f64 = 127.0;

/// Rounds a `[k, n]` linear to 8-bit codes, one fp16 scale per output column.
#[derive(Clone, Copy, Debug, Default)]
pub struct GridEncoder;

impl Encoder for GridEncoder {
    type Prepared = ();

    fn prepare(&mut self, _label: &str, _stat: &InputStat) -> Result<(), String> {
        Ok(())
    }

    fn encode(&mut self, _prep: &(), key: &str, w: &Linear) -> Result<Encoded, String> {
        let (k, n) = (w.k, w.n);
        if k == 0 || n == 0 {
            return Err(format!("{key}: a {k} x {n} linear has no values"));
        }
        if w.w.len() != k * n {
            return Err(format!("{key}: {} values for a {k} x {n} linear", w.w.len()));
        }
        if let Some(i) = w.w.iter().position(|v| !v.is_finite()) {
            return Err(format!("{key}: value {i} is not finite"));
        }
        let mut amax = vec![0f64; n];
        for i in 0..k {
            for (j, m) in amax.iter_mut().enumerate() {
                *m = m.max(f64::from(w.w[i * n + j]).abs());
            }
        }
        let mut svh = Vec::with_capacity(n);
        let mut scale = Vec::with_capacity(n);
        for a in &amax {
            // the scale is stored as fp16, so the codes are rounded against the stored value
            let s16 = f64_to_f16(if *a > 0.0 { a / CODE_MAX } else { 1.0 });
            let s = f16_to_f64(s16);
            let (s16, s) = if s > 0.0 && s.is_finite() {
                (s16, s)
            } else {
                let one = f64_to_f16(1.0);
                (one, f16_to_f64(one))
            };
            svh.push(s16);
            scale.push(s);
        }
        let mut codes = vec![0i16; k * n];
        for i in 0..k {
            for (j, s) in scale.iter().enumerate() {
                codes[i * n + j] = (f64::from(w.w[i * n + j]) / s).round().clamp(-CODE_MAX, CODE_MAX) as i16;
            }
        }
        let bits = Bits::from_twice(16).ok_or_else(|| format!("{key}: the 8-bit width is not a valid width"))?;
        Ok(Encoded { bits, suh: vec![f64_to_f16(1.0); k], svh, trellis: codes, proxy_err: None })
    }

    fn describe(&self) -> Value {
        json!({
            "encoder": "grid",
            "pack_compatible": false,
            "codes": "int8, symmetric, one fp16 scale per output column (svh); suh is one",
            "code_max": CODE_MAX,
        })
    }
}

/// The decode of [`GridEncoder`]: `suh[i] * code[i, j] * svh[j]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GridDecode;

impl Decode for GridDecode {
    fn decode(&self, _key: &str, enc: &Encoded, k: usize, n: usize) -> Vec<f64> {
        let mut out = vec![0f64; k * n];
        for i in 0..k {
            let row = enc.suh.get(i).map_or(0.0, |b| f16_to_f64(*b));
            for j in 0..n {
                let idx = i * n + j;
                let code = enc.trellis.get(idx).copied().unwrap_or(0);
                let col = enc.svh.get(j).map_or(0.0, |b| f16_to_f64(*b));
                out[idx] = row * f64::from(code) * col;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lin(k: usize, n: usize, f: impl Fn(usize, usize) -> f32) -> Linear {
        let w = (0..k).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| f(i, j)).collect();
        Linear { k, n, w }
    }

    #[test]
    fn a_decode_is_within_half_a_step_of_the_weight_per_column() {
        let w = lin(6, 4, |i, j| ((i * 7 + j * 3) as f32 * 0.37).sin() * (1.0 + j as f32));
        let enc = GridEncoder.encode(&(), "t", &w).unwrap();
        let back = GridDecode.decode("t", &enc, w.k, w.n);
        for j in 0..w.n {
            let step = f16_to_f64(enc.svh[j]);
            for i in 0..w.k {
                let err = (back[i * w.n + j] - f64::from(w.w[i * w.n + j])).abs();
                assert!(err <= 0.5 * step + 1e-9, "column {j} row {i}: error {err} over half a step {step}");
            }
        }
    }

    #[test]
    fn the_encoder_is_deterministic_and_describes_itself_as_not_a_pack() {
        let w = lin(5, 3, |i, j| (i as f32 - j as f32) * 0.1);
        let a = GridEncoder.encode(&(), "t", &w).unwrap();
        let b = GridEncoder.encode(&(), "t", &w).unwrap();
        assert_eq!((a.suh, a.svh, a.trellis), (b.suh, b.svh, b.trellis));
        assert_eq!(GridEncoder.describe()["pack_compatible"], json!(false));
    }

    #[test]
    fn a_zero_column_gets_a_unit_scale_and_zero_codes() {
        let w = lin(4, 2, |_, j| if j == 0 { 0.0 } else { 0.5 });
        let enc = GridEncoder.encode(&(), "t", &w).unwrap();
        assert_eq!(f16_to_f64(enc.svh[0]), 1.0);
        assert!((0..4).all(|i| enc.trellis[i * 2] == 0));
    }

    #[test]
    fn non_finite_and_empty_linears_are_refused_by_name() {
        let mut w = lin(2, 2, |_, _| 1.0);
        w.w[3] = f32::NAN;
        let err = GridEncoder.encode(&(), "lm_head", &w).err().expect("a non-finite value is refused");
        assert!(err.contains("lm_head: value 3 is not finite"), "{err}");
        let empty = Linear { k: 0, n: 2, w: vec![] };
        let err = GridEncoder.encode(&(), "x", &empty).err().expect("an empty linear is refused");
        assert!(err.contains("has no values"), "{err}");
        let short = Linear { k: 2, n: 2, w: vec![1.0] };
        let err = GridEncoder.encode(&(), "y", &short).err().expect("a short linear is refused");
        assert!(err.contains("1 values for a 2 x 2"), "{err}");
    }
}
