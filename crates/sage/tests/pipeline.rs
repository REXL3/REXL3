//! A whole conversion over stand-ins for every interface: the order of work, what crosses each boundary, and that
//! two runs of the same job are the same.

use gb_exl3::Bits;
use gb_sage::boundary::*;
use gb_sage::capability::Capabilities;
use gb_sage::pipeline::{run, Stages};
use gb_sage::policy::Uniform;
use gb_sage::recipe::{Choice, Recipe};
use gb_sage::units::{LinearSpec, Unit, UnitList};
use std::cell::RefCell;
use std::collections::BTreeMap;

const CAPS: &str = r#"{"schema": "rexl3.capabilities.v1", "servable": true, "capture": {"route": "rust", "teacher": "toy"}, "family": "toy", "block": 128, "roles": {"expert": {"widths": [2.5, 3, 4]}, "head": {"widths": [], "keep_precision": true}}}"#;

fn lin(key: &str, i: usize, o: usize, role: &str) -> LinearSpec {
    LinearSpec { key: key.into(), inputs: i, outputs: o, role: role.into() }
}

fn units() -> UnitList {
    let e = |n: usize| {
        [
            lin(&format!("m.{n}.gate"), 256, 128, "expert"),
            lin(&format!("m.{n}.up"), 256, 128, "expert"),
            lin(&format!("m.{n}.down"), 128, 256, "expert"),
        ]
    };
    UnitList {
        model_type: "toy".into(),
        units: vec![
            Unit::RoutedExperts { name: "m".into(), input: "latent".into(), experts: vec![e(0), e(1)] },
            Unit::LinearGroup { name: "head".into(), input: "final".into(), linears: vec![lin("head", 256, 512, "head")] },
        ],
    }
}

/// Statistics by name; records what was asked for.
struct Capture {
    asked: RefCell<Vec<String>>,
    /// an input whose statistic has the wrong width
    wrong: Option<&'static str>,
}

impl CaptureSource for Capture {
    fn statistic(&self, unit: &Unit, input: &str) -> Result<InputStatistic, StageError> {
        self.asked.borrow_mut().push(format!("{}:{input}", unit.name()));
        let k = if input.contains("activation") { 128 } else { 256 };
        let k = if self.wrong == Some(input) { k + 128 } else { k };
        Ok(InputStatistic { k, rows: 1000, h_sum: vec![0.0; k * k] })
    }
    fn coverage(&self, _unit: &Unit) -> Result<Coverage, StageError> {
        Ok(Coverage { rows: vec![500, 500] })
    }
}

struct Encoder {
    seen: Vec<(String, f64, usize, u64)>,
}

impl EncodeBackend for Encoder {
    fn encode(&mut self, l: &LinearSpec, bits: Bits, s: &InputStatistic, seed: u64) -> Result<EncodedLinear, StageError> {
        self.seen.push((l.key.clone(), bits.as_f64(), s.k, seed));
        Ok(EncodedLinear {
            key: l.key.clone(),
            bits,
            suh: vec![0; l.inputs],
            svh: vec![0; l.outputs],
            trellis: vec![0; (l.inputs / 16) * (l.outputs / 16) * bits.tile_words()],
        })
    }
}

#[derive(Default)]
struct Assembler {
    put: Vec<String>,
    kept: Vec<String>,
}

impl PackAssembler for Assembler {
    fn put(&mut self, e: EncodedLinear) -> Result<(), StageError> {
        self.put.push(e.key);
        Ok(())
    }
    fn keep(&mut self, l: &LinearSpec) -> Result<(), StageError> {
        self.kept.push(l.key.clone());
        Ok(())
    }
    fn finish(&mut self) -> Result<BTreeMap<String, String>, StageError> {
        Ok(BTreeMap::from([("pack-00001.safetensors".to_string(), "00".repeat(32))]))
    }
}

struct RecipeAudit {
    block: bool,
}

impl Audit for RecipeAudit {
    fn audit(&self, recipe: &Recipe, stored: &BTreeMap<String, Choice>, _files: &BTreeMap<String, String>) -> Vec<Finding> {
        let mut out = Vec::new();
        if recipe.choices != *stored {
            out.push(Finding { blocking: true, what: "the pack does not hold what the recipe says".into() });
        }
        if self.block {
            out.push(Finding { blocking: true, what: "a release gate failed".into() });
        }
        out
    }
}

fn job(
    wrong: Option<&'static str>,
    block: bool,
    budget: u64,
) -> (Result<serde_json::Value, StageError>, Vec<String>, Encoder, Assembler) {
    let (caps, units) = (Capabilities::parse(CAPS).unwrap(), units());
    let capture = Capture { asked: RefCell::new(vec![]), wrong };
    let (mut enc, mut asm) = (Encoder { seen: vec![] }, Assembler::default());
    let r = run(
        &units,
        &Target { capabilities: &caps, budget_bytes: budget },
        42,
        Stages { capture: &capture, policy: &Uniform, encoder: &mut enc, assembler: &mut asm, audit: &RecipeAudit { block } },
    );
    (r, capture.asked.into_inner(), enc, asm)
}

/// 6 expert linears of 256 x 128
const EXPERT_PARAMS: u64 = 6 * 256 * 128;

#[test]
fn a_conversion_runs_the_stages_in_the_units_order() {
    let (r, asked, enc, asm) = job(None, false, EXPERT_PARAMS * 3 / 8);
    let r = r.unwrap();
    assert_eq!(r["policy"], "uniform");
    assert_eq!((r["seed"].as_u64(), r["linears"].as_u64(), r["kept_parameters"].as_u64()), (Some(42), Some(7), Some(256 * 512)));
    assert_eq!(r["quantized_bytes"].as_u64(), Some(EXPERT_PARAMS * 3 / 8), "3 bits is the largest width inside the budget");
    // each linear is encoded against its own input: the shared latent for gate and up, the expert's activation for down
    assert_eq!(asked, ["m:latent", "m:latent", "m:m/activation.0", "m:latent", "m:latent", "m:m/activation.1"]);
    let keys: Vec<&str> = enc.seen.iter().map(|s| s.0.as_str()).collect();
    assert_eq!(keys, ["m.0.gate", "m.0.up", "m.0.down", "m.1.gate", "m.1.up", "m.1.down"]);
    assert!(enc.seen.iter().all(|s| s.1 == 3.0 && s.3 == 42), "the width of the recipe and the job's seed reach the encoder");
    assert_eq!(enc.seen.iter().map(|s| s.2).collect::<Vec<_>>(), [256, 256, 128, 256, 256, 128]);
    assert_eq!((asm.put.len(), asm.kept), (6, vec!["head".to_string()]));
}

#[test]
fn the_same_job_gives_the_same_summary() {
    let a = job(None, false, EXPERT_PARAMS / 2).0.unwrap();
    let b = job(None, false, EXPERT_PARAMS / 2).0.unwrap();
    assert_eq!(serde_json::to_string(&a).unwrap(), serde_json::to_string(&b).unwrap());
    assert_eq!(a["recipe_sha256"].as_str().unwrap().len(), 64);
    let c = job(None, false, EXPERT_PARAMS * 3 / 8).0.unwrap();
    assert_ne!(a["recipe_sha256"], c["recipe_sha256"], "another budget is another recipe");
}

#[test]
fn a_stage_that_fails_stops_the_job_and_is_named() {
    // a statistic of the wrong width for the linears that read it
    let (r, _, enc, asm) = job(Some("latent"), false, EXPERT_PARAMS / 2);
    let e = r.unwrap_err();
    assert_eq!((e.stage, e.what.as_str()), ("capture", "m.0.gate"));
    assert!(enc.seen.is_empty() && asm.put.is_empty(), "nothing is encoded from a statistic that does not fit");
    // a budget no width fits
    let e = job(None, false, 10).0.unwrap_err();
    assert_eq!(e.stage, "allocation");
    // a blocking audit finding
    let e = job(None, true, EXPERT_PARAMS / 2).0.unwrap_err();
    assert_eq!((e.stage, e.reason.as_str()), ("audit", "a release gate failed"));
}
