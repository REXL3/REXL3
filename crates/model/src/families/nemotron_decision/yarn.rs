//! Host-side YaRN math for Nemotron Decision.
//!
//! The device rotates Q and K with precomputed cos/sin tables and multiplies Q by a per-row gain; this module builds
//! both. It implements Transformers' generic YaRN inverse-frequency construction (`_compute_yarn_parameters` in
//! `modeling_rope_utils.py`) and Ministral 3's Llama-4 query gain (`get_llama_4_attn_scale` in `modeling_ministral3.py`).
//!
//! Two forms of the same math live here:
//!
//! - [`inverse_frequencies`], [`angles`], [`rotate_half_reference`]: the definition in f64, for the unit tests;
//! - [`inverse_frequencies_f32`], [`rope_tables`], [`query_gains`]: what the serving tables hold. They follow the
//!   reference's own arithmetic, because that arithmetic is part of the function the checkpoint was trained with: the
//!   frequencies, the angle `position * inv_freq` and its cosine and sine are fp32, and the tables and the gain are then
//!   cast to the model's dtype, bf16. At position 100,000 an fp32 angle is 0.004 rad coarse and a bf16 cosine has eight
//!   significant bits; a table computed in f64 would be more exact and less like the reference. (`powf`, `cos` and
//!   `sin` are this machine's; another math library can differ from PyTorch's in the last fp32 place, which the bf16
//!   cast absorbs except at a rounding boundary.)

use super::config::YarnRope;

/// A complete inverse-frequency vector for one rotary dimension (the half-dimension `head_dim / 2` pairs).
#[derive(Clone, Debug, PartialEq)]
pub struct YarnInverseFrequencies {
    pub inv_freq: Vec<f64>,
    pub attention_factor: f64,
}

fn find_correction_dim(num_rotations: f64, dim: usize, base: f64, max_position_embeddings: usize) -> f64 {
    (dim as f64 * (max_position_embeddings as f64 / (num_rotations * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln())
}

/// Transformers' correction-range calculation (`truncate: true`, the default the checkpoint uses).
pub fn correction_range(
    beta_fast: f64,
    beta_slow: f64,
    dim: usize,
    base: f64,
    original_max_position_embeddings: usize,
) -> (usize, usize) {
    let low = find_correction_dim(beta_fast, dim, base, original_max_position_embeddings).floor();
    let high = find_correction_dim(beta_slow, dim, base, original_max_position_embeddings).ceil();
    (low.max(0.0) as usize, (high.min((dim - 1) as f64)) as usize)
}

/// Build the exact YaRN inverse frequencies for a full rotary dimension `dim` (128 for this checkpoint).
pub fn inverse_frequencies(rope: &YarnRope, dim: usize) -> Result<YarnInverseFrequencies, String> {
    if dim == 0 || dim % 2 != 0 {
        return Err(format!("YaRN dimension {dim}: only a positive even dimension is built"));
    }
    if !(rope.theta.is_finite() && rope.theta > 0.0 && rope.factor.is_finite() && rope.factor > 0.0) {
        return Err("YaRN rope_theta/factor must be finite and positive".into());
    }
    let half = dim / 2;
    let (low, high) = correction_range(rope.beta_fast, rope.beta_slow, dim, rope.theta, rope.original_max_position_embeddings);
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let exponent = (2 * i) as f64 / dim as f64;
        let pos_freq = rope.theta.powf(exponent);
        let extrapolation = 1.0 / pos_freq;
        let interpolation = 1.0 / (rope.factor * pos_freq);
        // `linear_ramp_factor(low, high, half)` clamped to [0, 1]. The denominator singularity guard matches
        // Transformers, although this checkpoint's range is wide.
        let mut max = high as f64;
        let min = low as f64;
        if min == max {
            max += 0.001;
        }
        let ramp = ((i as f64 - min) / (max - min)).clamp(0.0, 1.0);
        let extrapolation_factor = 1.0 - ramp;
        inv_freq.push(interpolation * (1.0 - extrapolation_factor) + extrapolation * extrapolation_factor);
    }
    Ok(YarnInverseFrequencies { inv_freq, attention_factor: rope.attention_factor() })
}

/// `(cos, sin)` angles of one pair at `position`, before the YaRN attention factor is applied.
pub fn angles(inv_freq: &[f64], position: usize) -> (Vec<f64>, Vec<f64>) {
    let pos = position as f64;
    inv_freq.iter().map(|f| ((pos * f).cos(), (pos * f).sin())).unzip()
}

/// Apply rotate-half RoPE to one head vector and return the result. `cos`/`sin` are the half-dimension pair angles;
/// the attention factor is applied to the rotary result as Transformers' cos/sin tensors already carry it.
pub fn rotate_half_reference(x: &[f64], cos: &[f64], sin: &[f64], attention_factor: f64) -> Result<Vec<f64>, String> {
    if x.len() != cos.len() * 2 || sin.len() != cos.len() {
        return Err("rotate-half reference shape mismatch".into());
    }
    let half = cos.len();
    let mut out = vec![0.0; x.len()];
    for i in 0..half {
        let a = x[i];
        let b = x[i + half];
        out[i] = (a * cos[i] - b * sin[i]) * attention_factor;
        out[i + half] = (b * cos[i] + a * sin[i]) * attention_factor;
    }
    Ok(out)
}

/// The inverse frequencies in the reference's fp32 arithmetic, operation for operation:
/// `pos_freqs = base ** (arange(0, dim, 2) / dim)`, `1 / pos_freqs` and `1 / (factor * pos_freqs)`, the fp32 ramp, and
/// `interpolation * (1 - e) + extrapolation * e`.
pub fn inverse_frequencies_f32(rope: &YarnRope, dim: usize) -> Result<Vec<f32>, String> {
    if dim == 0 || dim % 2 != 0 {
        return Err(format!("YaRN dimension {dim}: only a positive even dimension is built"));
    }
    if !(rope.theta.is_finite() && rope.theta > 0.0 && rope.factor.is_finite() && rope.factor > 0.0) {
        return Err("YaRN rope_theta/factor must be finite and positive".into());
    }
    let (low, high) = correction_range(rope.beta_fast, rope.beta_slow, dim, rope.theta, rope.original_max_position_embeddings);
    let (min, mut max) = (low as f32, high as f32);
    if low == high {
        max += 0.001;
    }
    let (base, factor) = (rope.theta as f32, rope.factor as f32);
    Ok((0..dim / 2)
        .map(|i| {
            let pos_freq = base.powf((2 * i) as f32 / dim as f32);
            let extrapolation = 1.0f32 / pos_freq;
            let interpolation = 1.0f32 / (factor * pos_freq);
            let ramp = ((i as f32 - min) / (max - min)).clamp(0.0, 1.0);
            let extrapolation_factor = 1.0f32 - ramp;
            interpolation * (1.0f32 - extrapolation_factor) + extrapolation * extrapolation_factor
        })
        .collect())
}

/// The cos and sin tables the device reads, `[positions][dim / 2]` each: the fp32 angle `position * inv_freq`, its fp32
/// cosine and sine times YaRN's attention factor, cast to bf16 as the reference casts them to the model's dtype (and
/// widened back to fp32, exactly, for the kernel).
pub fn rope_tables(rope: &YarnRope, dim: usize, positions: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
    if positions == 0 {
        return Err("YaRN table position count must be positive".into());
    }
    let inv_freq = inverse_frequencies_f32(rope, dim)?;
    let half = inv_freq.len();
    let factor = rope.attention_factor() as f32;
    let mut cos = vec![0.0f32; positions * half];
    let mut sin = vec![0.0f32; positions * half];
    for pos in 0..positions {
        for (i, &w) in inv_freq.iter().enumerate() {
            let angle = pos as f32 * w;
            cos[pos * half + i] = gb_cuda::num::round_bf16(angle.cos() * factor);
            sin[pos * half + i] = gb_cuda::num::round_bf16(angle.sin() * factor);
        }
    }
    Ok((cos, sin))
}

/// The position-dependent Ministral3/Llama-4 query gain: `1 + beta * ln(1 + floor(pos / original_positions))`.
pub fn llama4_query_scale(rope: &YarnRope, position: usize) -> f64 {
    1.0 + rope.llama_4_scaling_beta * (1.0 + (position / rope.original_max_position_embeddings) as f64).ln()
}

/// The gain of every row as the device multiplies Q by it: the reference's fp32 arithmetic
/// (`1 + beta * log(1 + floor(position / original))`), cast to bf16 as the reference casts it to the query's dtype.
/// It is exactly 1 for every position below the original context.
pub fn query_gains(rope: &YarnRope, positions: &[i32]) -> Vec<f32> {
    let beta = rope.llama_4_scaling_beta as f32;
    let original = rope.original_max_position_embeddings as f32;
    positions
        .iter()
        .map(|&p| {
            let bucket = (p.max(0) as f32 / original).floor();
            gb_cuda::num::round_bf16(1.0f32 + beta * (1.0f32 + bucket).ln())
        })
        .collect()
}

/// Ministral3's Llama-4 scaling is applied to Q AFTER rotary and never to K.
pub fn scale_query_reference(q: &mut [f64], scale: f64) {
    for x in q {
        *x *= scale;
    }
}

/// The packed decision positions of a tail are continuous after the shared state: `shared .. shared + tail_len`.
pub fn packed_tail_positions(shared: usize, tail_len: usize) -> Vec<usize> {
    (shared..shared + tail_len).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rope() -> YarnRope {
        YarnRope {
            theta: 5_000_000.0,
            factor: 16.0,
            original_max_position_embeddings: 16384,
            beta_fast: 32.0,
            beta_slow: 1.0,
            llama_4_scaling_beta: 0.1,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        }
    }

    #[test]
    fn correction_range_matches_the_reference_formula() {
        let (low, high) = correction_range(32.0, 1.0, 128, 5_000_000.0, 16384);
        let low_want =
            (128.0f64 * (16384.0 / (32.0 * 2.0 * std::f64::consts::PI)).ln() / (2.0 * 5_000_000.0f64.ln())).floor() as usize;
        let high_want =
            (128.0f64 * (16384.0 / (1.0 * 2.0 * std::f64::consts::PI)).ln() / (2.0 * 5_000_000.0f64.ln())).ceil() as usize;
        assert_eq!((low, high), (low_want, high_want));
        assert!(low < high);
    }

    #[test]
    fn high_frequencies_are_kept_and_low_frequencies_are_divided_by_the_factor() {
        let r = inverse_frequencies(&rope(), 128).unwrap();
        assert_eq!(r.inv_freq.len(), 64);
        assert_eq!(r.attention_factor, 1.0);
        // the correction range of this checkpoint: pairs below 18 keep their frequency, pairs from 33 are interpolated
        let (low, high) = correction_range(32.0, 1.0, 128, 5_000_000.0, 16384);
        assert_eq!((low, high), (18, 33));
        // pair 0 rotates fastest (one radian a token) and is extrapolated: unchanged, NOT divided by the factor
        assert_eq!(r.inv_freq[0], 1.0);
        for i in 0..=low {
            let plain = 5_000_000.0f64.powf(-((2 * i) as f64) / 128.0);
            assert!((r.inv_freq[i] - plain).abs() <= plain * 1e-15, "pair {i} is extrapolated");
        }
        // from `high` on a pair is fully interpolated: its frequency divided by 16, so 16 times the positions fit a turn
        for i in high..64 {
            let plain = 5_000_000.0f64.powf(-((2 * i) as f64) / 128.0);
            assert!((r.inv_freq[i] - plain / 16.0).abs() <= plain * 1e-15, "pair {i} is interpolated");
        }
        // in between the two blend linearly, and the whole vector still falls monotonically
        let mid = (low + high) / 2;
        let plain = 5_000_000.0f64.powf(-((2 * mid) as f64) / 128.0);
        assert!(r.inv_freq[mid] < plain && r.inv_freq[mid] > plain / 16.0);
        assert!(r.inv_freq.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn the_fp32_frequencies_are_the_definition_to_fp32_precision() {
        let exact = inverse_frequencies(&rope(), 128).unwrap().inv_freq;
        let served = inverse_frequencies_f32(&rope(), 128).unwrap();
        assert_eq!(served.len(), 64);
        assert_eq!(served[0], 1.0);
        for (i, (&s, &e)) in served.iter().zip(&exact).enumerate() {
            assert!((s as f64 - e).abs() <= e * 4e-6, "pair {i}: {s} vs {e}");
        }
        assert!(inverse_frequencies_f32(&rope(), 127).is_err());
    }

    #[test]
    fn rotate_half_and_llama4_query_scaling_have_the_reference_order() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let cos = vec![0.5, 0.25];
        let sin = vec![0.75, 0.125];
        let out = rotate_half_reference(&x, &cos, &sin, 1.5).unwrap();
        assert_eq!(
            out,
            vec![
                (1.0 * 0.5 - 3.0 * 0.75) * 1.5,
                (2.0 * 0.25 - 4.0 * 0.125) * 1.5,
                (3.0 * 0.5 + 1.0 * 0.75) * 1.5,
                (4.0 * 0.25 + 2.0 * 0.125) * 1.5,
            ]
        );
        let mut q = out.clone();
        scale_query_reference(&mut q, 1.2);
        assert_eq!(q, out.iter().map(|x| x * 1.2).collect::<Vec<_>>());
    }

    #[test]
    fn packed_tail_positions_continue_after_the_shared_state_for_every_tail() {
        assert_eq!(packed_tail_positions(5, 4), vec![5, 6, 7, 8]);
    }

    #[test]
    fn the_served_tables_are_the_bf16_cast_of_the_fp32_angles() {
        let r = rope();
        let (cos, sin) = rope_tables(&r, 128, 40).unwrap();
        assert_eq!((cos.len(), sin.len()), (40 * 64, 40 * 64));
        // position 0 is the identity rotation
        assert!(cos[..64].iter().all(|&c| c == 1.0) && sin[..64].iter().all(|&s| s == 0.0));
        let f = inverse_frequencies(&r, 128).unwrap();
        for pos in [1usize, 7, 39] {
            for i in [0usize, 17, 25, 40, 63] {
                let a = pos as f64 * f.inv_freq[i];
                // a bf16 value has eight significant bits: half a unit in the last place is 2^-9 of the value's binade
                assert!((cos[pos * 64 + i] as f64 - a.cos()).abs() <= 2.0f64.powi(-8), "cos at {pos}, {i}");
                assert!((sin[pos * 64 + i] as f64 - a.sin()).abs() <= 2.0f64.powi(-8), "sin at {pos}, {i}");
                // and every entry IS a bf16 value: the low 16 bits of its fp32 are zero
                assert_eq!(cos[pos * 64 + i].to_bits() & 0xffff, 0);
                assert_eq!(sin[pos * 64 + i].to_bits() & 0xffff, 0);
            }
        }
        assert!(rope_tables(&r, 128, 0).is_err());
    }

    #[test]
    fn query_gains_are_one_inside_the_original_context_and_step_at_its_multiples() {
        let r = rope();
        let g = query_gains(&r, &[0, 1, 16_383, 16_384, 32_767, 32_768, 131_071]);
        assert_eq!(g[..3], [1.0, 1.0, 1.0]);
        // 1 + 0.1 ln 2 = 1.0693..., 1 + 0.1 ln 3 = 1.1098..., 1 + 0.1 ln 8 = 1.2079..., each cast to bf16
        for (got, want) in [
            (g[3], 1.0 + 0.1 * 2.0f64.ln()),
            (g[4], 1.0 + 0.1 * 2.0f64.ln()),
            (g[5], 1.0 + 0.1 * 3.0f64.ln()),
            (g[6], 1.0 + 0.1 * 8.0f64.ln()),
        ] {
            assert!((got as f64 - want).abs() <= 2.0f64.powi(-8), "{got} vs {want}");
            assert_eq!(got.to_bits() & 0xffff, 0, "a bf16 value");
        }
        assert_eq!(g[3], g[4]);
    }

    #[test]
    fn llama4_query_scaling_uses_original_position_buckets() {
        let r = rope();
        assert_eq!(llama4_query_scale(&r, 0), 1.0);
        assert_eq!(llama4_query_scale(&r, 16_383), 1.0);
        assert_eq!(llama4_query_scale(&r, 16_384), 1.0 + 0.1 * 2.0f64.ln());
        assert_eq!(llama4_query_scale(&r, 32_767), 1.0 + 0.1 * 2.0f64.ln());
        assert_eq!(llama4_query_scale(&r, 32_768), 1.0 + 0.1 * 3.0f64.ln());
    }
}
