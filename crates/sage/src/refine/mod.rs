//! `rexl3-sage refine`: optional encode stages that run around the core encoder (step 8 of the module's order of work).
//!
//! Each stage is off unless asked for, and each one that ran is named in the pack's manifest with its settings. They are
//! built only with the crate's `stages` feature; without it the command says how to build them. With the feature, two
//! stages exist as library code, each a wrapper around a flash layer's [`gb_quant::hy_v4_flash::layer::Encoder`]:
//!
//! - [`down_correction`]: a corrected `down_proj` of a routed expert, kept only when it passes a held-out check.
//! - [`head_refit`]: a refit of a quantized head's stored scale vectors, kept only when it passes a held-out check.
//!
//! `rexl3-sage refine --stage down-correction|head-refit` runs one stage over a flash record: [`record`] reads the saved
//! routed rows and development rows with named refusals, [`pass`] runs the two stages through the library wrappers
//! with the CPU [`grid`] encoder, and [`cli`] is the command. The GB10 core encoder is not wired to the stages yet, and
//! neither stage has a serving-width measurement. Router recalibration has no method.

#[cfg(feature = "stages")]
pub mod cli;
#[cfg(feature = "stages")]
pub mod down_correction;
#[cfg(feature = "stages")]
pub mod grid;
#[cfg(feature = "stages")]
pub mod head_refit;
#[cfg(feature = "stages")]
pub mod pass;
#[cfg(feature = "stages")]
pub mod record;

/// The stages, and what each needs before it can be on for a family.
pub const STAGES: &[(&str, &str)] = &[
    (
        "down-correction",
        "runs on a flash record's routed latent rows, route weights and document ids; the GB10 core encoder is not wired to it yet, and a measurement at the serving widths is needed before it becomes a default",
    ),
    (
        "head-refit",
        "runs on a flash record's development rows (final hidden states and document ids); the GB10 core encoder is not wired to it yet, and an engine that serves a quantized head is needed",
    ),
    ("router-recalibration", "no implementation or measured benefit exists for any family yet"),
];

/// The stages `refine` can run.
pub const RUNNABLE: &[&str] = &["down-correction", "head-refit"];

/// The answer of `refine` when no stage runs: exit code and text. The default build cannot run a stage; in the `stages`
/// build a stage with no implementation says so, and a stage name that is missing or unknown is a usage error.
pub fn answer(stage: Option<&str>) -> (u8, String) {
    let list = STAGES.iter().map(|(n, w)| format!("  {n}: {w}")).collect::<Vec<_>>().join("\n");
    if !cfg!(feature = "stages") {
        return (
            4,
            format!(
                "the optional encode stages are not built: build with `cargo build --release -p gb-sage --features stages`\nstages:\n{list}"
            ),
        );
    }
    match stage.and_then(|s| STAGES.iter().find(|(n, _)| *n == s)) {
        Some((n, _)) if RUNNABLE.contains(n) => (
            2,
            format!(
                "stage `{n}` runs over a flash record: pass --record DIR --source DIR --encoder grid --out DIR (see `rexl3-sage refine --help`)"
            ),
        ),
        Some((n, w)) => (4, format!("stage `{n}` has no implementation: {w}")),
        None => (2, format!("--stage is one of:\n{list}")),
    }
}

/// Decodes an encoded linear to its effective weight, `[k, n]` row-major in float64: the layout of
/// `hy_v4_flash::experts::Linear` and of `gb_exl3::decode_weight`. A stage scores what the pack will hold, so it decodes
/// what it encoded instead of trusting the encoder's own error figure.
#[cfg(feature = "stages")]
pub trait Decode {
    /// `key` is the linear's name in the layer, for decoders that keep per-tensor state.
    fn decode(&self, key: &str, enc: &gb_quant::hy_v4_flash::layer::Encoded, k: usize, n: usize) -> Vec<f64>;
}

/// The production decoder: `gb_exl3::decode_weight` with the codebook the encoder wrote. The GB10 wiring checks the
/// codebook against the encoder's settings; the CPU tests use a stand-in decoder.
#[cfg(feature = "stages")]
#[derive(Clone, Copy, Debug)]
pub struct Exl3Decode {
    pub codebook: gb_exl3::Codebook,
}

#[cfg(feature = "stages")]
impl Decode for Exl3Decode {
    fn decode(&self, _key: &str, enc: &gb_quant::hy_v4_flash::layer::Encoded, k: usize, n: usize) -> Vec<f64> {
        let table = gb_exl3::codebook(self.codebook);
        let suh: Vec<f64> = enc.suh.iter().map(|b| gb_exl3::f16::f16_to_f64(*b)).collect();
        let svh: Vec<f64> = enc.svh.iter().map(|b| gb_exl3::f16::f16_to_f64(*b)).collect();
        gb_exl3::decode_weight(&enc.trellis, k / 16, n / 16, enc.bits, &table, &suh, &svh)
    }
}

/// `[k, n]` row-major to `[n, k]` row-major: the `[out, inp]` layout of `gb_quant::polish`. Calling it again with the
/// dimensions swapped gives the way back.
#[cfg(feature = "stages")]
pub fn transpose(w: &[f64], k: usize, n: usize) -> Vec<f64> {
    let mut t = vec![0f64; k * n];
    for i in 0..k {
        for o in 0..n {
            t[o * k + i] = w[i * n + o];
        }
    }
    t
}

/// Shared test doubles: a deterministic generator and a stand-in quantizer whose decode is linear in the fp16 scales,
/// as the EXL3 decode is.
#[cfg(all(test, feature = "stages"))]
pub(crate) mod testutil {
    use super::Decode;
    use gb_exl3::f16::{f16_to_f64, f64_to_f16};
    use gb_exl3::Bits;
    use gb_quant::hy_v4_flash::experts::Linear;
    use gb_quant::hy_v4_flash::layer::{Encoded, Encoder, InputStat};
    use serde_json::{json, Value};
    use std::collections::BTreeMap;

    /// Deterministic values in [-0.5, 0.5).
    pub struct Lcg(u64);

    impl Lcg {
        pub fn new(seed: u64) -> Lcg {
            Lcg(seed)
        }

        pub fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        }
    }

    /// Codes are `round(w / step)` and the stored per-output scale is `assumed[j]` (default 1), so the decoded weight is
    /// `suh_i * codes * step * svh_j`: an encoder that stored a wrong scale decodes a weight that is wrong by that factor.
    pub struct Stand {
        pub step: f64,
        /// a step of its own for keys ending in the suffix (for example a coarse `gate_proj`)
        pub steps: BTreeMap<String, f64>,
        /// the scale stored per output for keys ending in the suffix
        pub assumed: BTreeMap<String, Vec<f64>>,
        /// the key whose second encode returns all-zero codes (a poisoned candidate)
        pub poison: Option<String>,
        pub calls: usize,
    }

    impl Stand {
        pub fn new(step: f64) -> Stand {
            Stand { step, steps: BTreeMap::new(), assumed: BTreeMap::new(), poison: None, calls: 0 }
        }

        fn step_for(&self, key: &str) -> f64 {
            self.steps.iter().find(|(s, _)| key.ends_with(s.as_str())).map_or(self.step, |(_, v)| *v)
        }

        fn scale_for(&self, key: &str, n: usize) -> Vec<f64> {
            self.assumed.iter().find(|(s, _)| key.ends_with(s.as_str())).map_or(vec![1.0; n], |(_, v)| v.clone())
        }
    }

    impl Encoder for Stand {
        type Prepared = ();

        fn prepare(&mut self, _label: &str, _stat: &InputStat) -> Result<(), String> {
            Ok(())
        }

        fn encode(&mut self, _prep: &(), key: &str, w: &Linear) -> Result<Encoded, String> {
            let step = self.step_for(key);
            let svh_bits: Vec<u16> = self.scale_for(key, w.n).iter().map(|s| f64_to_f16(*s)).collect();
            let mut poisoned = false;
            if self.poison.as_deref() == Some(key) {
                self.calls += 1;
                poisoned = self.calls >= 2;
            }
            let mut codes = vec![0i16; w.k * w.n];
            if !poisoned {
                for (c, v) in codes.iter_mut().zip(&w.w) {
                    *c = (f64::from(*v) / step).round() as i16;
                }
            }
            Ok(Encoded {
                bits: Bits::from_twice(8).expect("4 bits is a valid width"),
                suh: vec![f64_to_f16(1.0); w.k],
                svh: svh_bits,
                trellis: codes,
                proxy_err: None,
            })
        }

        fn describe(&self) -> Value {
            json!({"encoder": "stand-in", "step": self.step})
        }
    }

    impl Decode for Stand {
        fn decode(&self, key: &str, enc: &Encoded, k: usize, n: usize) -> Vec<f64> {
            let step = self.step_for(key);
            let suh: Vec<f64> = enc.suh.iter().map(|b| f16_to_f64(*b)).collect();
            let svh: Vec<f64> = enc.svh.iter().map(|b| f16_to_f64(*b)).collect();
            (0..k * n)
                .map(|x| {
                    let (i, j) = (x / n, x % n);
                    suh[i] * (f64::from(enc.trellis[x]) * step) * svh[j]
                })
                .collect()
        }
    }
}

/// The fixtures the stages' tests share with the command's integration tests (`tests/refine_support`).
#[cfg(all(test, feature = "stages"))]
#[path = "../../tests/refine_support/mod.rs"]
pub(crate) mod support;

#[cfg(test)]
mod tests {
    #[test]
    fn every_stage_names_what_it_needs_or_that_it_has_no_implementation() {
        for &(name, need) in super::STAGES {
            let (code, text) = super::answer(Some(name));
            assert!(text.contains(name), "{name}: {text}");
            if !cfg!(feature = "stages") {
                assert_eq!(code, 4, "{name}: {text}");
            } else if super::RUNNABLE.contains(&name) {
                assert_eq!(code, 2, "{name}: {text}");
                assert!(text.contains("--record DIR"), "{name}: {text}");
            } else {
                assert_eq!(code, 4, "{name}: {text}");
                assert!(text.contains(need), "{name}: {text}");
            }
        }
    }

    #[test]
    fn the_stages_answer_is_unchanged_without_the_feature() {
        if cfg!(feature = "stages") {
            return;
        }
        let (code, text) = super::answer(Some("down-correction"));
        assert_eq!(code, 4);
        assert!(text.starts_with("the optional encode stages are not built"));
        assert!(text.contains("--features stages"));
    }

    #[cfg(feature = "stages")]
    #[test]
    fn transpose_is_its_own_inverse_with_swapped_dimensions() {
        let w: Vec<f64> = (0..12).map(f64::from).collect();
        let t = super::transpose(&w, 3, 4);
        // element (out 1, in 2) of the transpose is element (in 2, out 1) of the original
        assert_eq!(t[3 + 2], w[2 * 4 + 1]);
        assert_eq!(super::transpose(&t, 4, 3), w);
    }
}
