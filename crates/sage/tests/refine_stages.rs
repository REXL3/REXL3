//! The optional encode stages through their public surface: the command's answer in both builds, and, with the
//! `stages` feature, the wrappers' fallback to the plain encode.

use gb_sage::refine::{answer, RUNNABLE, STAGES};
use std::process::Command;

fn refine(stage: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_rexl3-sage")).args(["refine", "--stage", stage]).output().expect("run rexl3-sage refine")
}

#[test]
fn every_stage_is_named_with_its_need_or_its_missing_implementation() {
    for &(name, need) in STAGES {
        let (code, text) = answer(Some(name));
        assert!(text.contains(name), "{name}: {text}");
        if !cfg!(feature = "stages") {
            assert_eq!(code, 4, "{name}: {text}");
        } else if RUNNABLE.contains(&name) {
            assert_eq!(code, 2, "{name}: {text}");
            assert!(text.contains("--record DIR"), "{name}: {text}");
        } else {
            assert_eq!(code, 4, "{name}: {text}");
            assert!(text.contains(need), "{name}: {text}");
        }
    }
}

#[test]
fn a_stage_without_an_implementation_is_named_with_its_exit_in_this_build() {
    let out = refine("router-recalibration");
    assert_eq!(out.status.code(), Some(4));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("router-recalibration"), "{err}");
    if cfg!(feature = "stages") {
        assert!(err.contains("has no implementation"), "{err}");
    } else {
        assert!(err.contains("not built") && err.contains("--features stages"), "{err}");
    }
}

#[test]
fn an_unknown_stage_is_a_usage_error_only_in_the_stages_build() {
    let (code, _) = answer(Some("no-such-stage"));
    assert_eq!(code, if cfg!(feature = "stages") { 2 } else { 4 });
}

#[cfg(feature = "stages")]
mod with_stages {
    use gb_exl3::f16::f64_to_f16;
    use gb_exl3::Bits;
    use gb_quant::hy_v4_flash::experts::Linear;
    use gb_quant::hy_v4_flash::layer::{Encoded, Encoder, InputStat};
    use gb_sage::refine::down_correction::{DownCorrected, RoutedInputs, RoutedRows};
    use gb_sage::refine::head_refit::{keep_refit, DevRows, HeadRefit};
    use gb_sage::refine::{transpose, Decode};
    use serde_json::{json, Value};

    /// A stand-in encoder: codes are the weight over `step`, and both scale vectors are 1. Its decode multiplies the
    /// codes back, so encoder and decoder agree.
    struct Grid {
        step: f64,
    }

    impl Encoder for Grid {
        type Prepared = ();

        fn prepare(&mut self, _label: &str, _stat: &InputStat) -> Result<(), String> {
            Ok(())
        }

        fn encode(&mut self, _prep: &(), _key: &str, w: &Linear) -> Result<Encoded, String> {
            Ok(Encoded {
                bits: Bits::from_twice(8).expect("4 bits is a valid width"),
                suh: vec![f64_to_f16(1.0); w.k],
                svh: vec![f64_to_f16(1.0); w.n],
                trellis: w.w.iter().map(|v| (f64::from(*v) / self.step).round() as i16).collect(),
                proxy_err: None,
            })
        }

        fn describe(&self) -> Value {
            json!({"encoder": "grid", "step": self.step})
        }
    }

    impl Decode for Grid {
        fn decode(&self, _key: &str, enc: &Encoded, k: usize, n: usize) -> Vec<f64> {
            (0..k * n).map(|x| f64::from(enc.trellis[x]) * self.step).collect()
        }
    }

    struct NoRows;

    impl RoutedInputs for NoRows {
        fn expert(&self, _layer: usize, _expert: usize) -> Option<RoutedRows> {
            None
        }
    }

    fn lin(k: usize, n: usize) -> Linear {
        Linear { k, n, w: (0..k * n).map(|i| (i as f32 * 0.37).sin() * 0.8).collect() }
    }

    #[test]
    fn a_down_without_saved_rows_is_the_plain_encode_bit_for_bit() {
        let key = |proj: &str| format!("model.layers.3.mlp.experts.2.{proj}");
        let mut wrap = DownCorrected::new(Grid { step: 0.01 }, Grid { step: 0.01 }, NoRows, Some(7.0));
        wrap.encode(&(), &key("gate_proj"), &lin(8, 4)).unwrap();
        wrap.encode(&(), &key("up_proj"), &lin(8, 4)).unwrap();
        let down = lin(4, 8);
        let out = wrap.encode(&(), &key("down_proj"), &down).unwrap();
        let plain = Grid { step: 0.01 }.encode(&(), &key("down_proj"), &down).unwrap();
        assert_eq!(out.trellis, plain.trellis);
        assert_eq!(out.suh, plain.suh);
        assert_eq!(out.svh, plain.svh);
        assert_eq!(wrap.records.len(), 1);
        assert_eq!(wrap.records[0]["down"], json!("uncorrected"));
    }

    #[test]
    fn other_projections_pass_through_the_down_wrapper_unchanged() {
        let mut wrap = DownCorrected::new(Grid { step: 0.01 }, Grid { step: 0.01 }, NoRows, None);
        let gate = lin(8, 4);
        let key = "model.layers.0.mlp.experts.0.gate_proj";
        let out = wrap.encode(&(), key, &gate).unwrap();
        let plain = Grid { step: 0.01 }.encode(&(), key, &gate).unwrap();
        assert_eq!(out.trellis, plain.trellis);
        assert!(wrap.records.is_empty());
    }

    #[test]
    fn a_head_with_too_few_held_documents_keeps_the_plain_encode() {
        // eight documents: the held split is document 7 alone, one held row, below the gate's two documents
        let dev = DevRows { hidden: vec![0.5; 8 * 16], doc: vec![0, 1, 2, 3, 4, 5, 6, 7] };
        let mut hr = HeadRefit::new(Grid { step: 0.01 }, Grid { step: 0.01 }, "lm_head", dev);
        let head = lin(16, 8);
        let out = hr.encode(&(), "lm_head", &head).unwrap();
        let plain = Grid { step: 0.01 }.encode(&(), "lm_head", &head).unwrap();
        assert_eq!(out.trellis, plain.trellis);
        assert_eq!(out.svh, plain.svh);
        assert_eq!(hr.records[0]["body"]["kept"], json!(false));
        assert_eq!(hr.records[0]["body"]["held_rows"], json!(1));
        assert_eq!(hr.records[0]["body"]["held_documents"], json!(1));
        assert_eq!(hr.records[0]["body"]["reason"], json!("fewer held-out documents than the gate needs"));
    }

    #[test]
    fn other_keys_pass_through_the_head_wrapper_unchanged() {
        let mut hr =
            HeadRefit::new(Grid { step: 0.01 }, Grid { step: 0.01 }, "lm_head", DevRows { hidden: Vec::new(), doc: Vec::new() });
        let w = lin(16, 8);
        let key = "model.layers.0.mlp.experts.0.down_proj";
        let out = hr.encode(&(), key, &w).unwrap();
        let plain = Grid { step: 0.01 }.encode(&(), key, &w).unwrap();
        assert_eq!(out.trellis, plain.trellis);
        assert!(hr.records.is_empty());
    }

    #[test]
    fn the_refit_gate_is_strict_on_kl_and_keeps_top1_at_least_level() {
        assert!(keep_refit(0.5, 0.4, 0.8, 0.8));
        assert!(!keep_refit(0.5, 0.5, 0.8, 0.8), "equal KL is not an improvement");
        assert!(!keep_refit(0.5, 0.4, 0.8, 0.7), "a top-1 loss refuses the refit");
    }

    #[test]
    fn transpose_swaps_the_layout_and_back() {
        let (k, n) = (3usize, 4usize);
        let w: Vec<f64> = (0..k * n).map(|v| v as f64).collect();
        assert_eq!(transpose(&transpose(&w, k, n), n, k), w);
    }
}
