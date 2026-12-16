//! The stages of a conversion in order, over any implementations of the [`crate::boundary`] interfaces: allocate,
//! validate the recipe against the target, encode every linear in the units' order, assemble, audit.
//!
//! The order of work and every recorded value depend only on the inputs, so two runs of the same job give the same
//! summary, recipe hash included.

use crate::boundary::{AllocationPolicy, Audit, CaptureSource, EncodeBackend, PackAssembler, StageError, Target};
use crate::capability::width;
use crate::recipe::Choice;
use crate::units::{Unit, UnitList};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// The implementations a job runs with.
pub struct Stages<'a> {
    pub capture: &'a dyn CaptureSource,
    pub policy: &'a dyn AllocationPolicy,
    pub encoder: &'a mut dyn EncodeBackend,
    pub assembler: &'a mut dyn PackAssembler,
    pub audit: &'a dyn Audit,
}

/// The name of the statistic a linear of `unit` is encoded against: the unit's input, or for a routed expert's down
/// projection that expert's own activation.
pub fn statistic_name(unit: &Unit, index: usize) -> String {
    match unit {
        Unit::LinearGroup { input, .. } => input.clone(),
        Unit::GatedFfn { input, name, .. } => {
            if index == 2 {
                format!("{name}/activation")
            } else {
                input.clone()
            }
        }
        Unit::RoutedExperts { input, name, .. } => {
            if index % 3 == 2 {
                format!("{name}/activation.{}", index / 3)
            } else {
                input.clone()
            }
        }
    }
}

/// Runs a conversion and returns its summary. Stops at the first stage error; a blocking audit finding is an error.
pub fn run(units: &UnitList, target: &Target, seed: u64, stages: Stages) -> Result<Value, StageError> {
    let problems = units.problems();
    if let Some(first) = problems.first() {
        return Err(StageError::new("units", units.model_type.clone(), format!("{} problem(s), first: {first}", problems.len())));
    }
    // a conversion calibrates the family: refused by name when this build has no capture route for it
    target
        .capabilities
        .calibration()
        .map_err(|e| StageError::new("capture", target.capabilities.family.clone(), e.to_string()))?;
    let recipe = stages.policy.allocate(units, stages.capture, target, seed)?;
    recipe
        .validate(units, target.capabilities)
        .map_err(|e| StageError::new("allocation", stages.policy.name(), e.to_string()))?;
    let (bits, kept) = recipe.footprint(units);
    if bits.div_ceil(8) > target.budget_bytes {
        return Err(StageError::new(
            "allocation",
            stages.policy.name(),
            format!("the recipe needs {} bytes, the budget is {}", bits.div_ceil(8), target.budget_bytes),
        ));
    }
    let mut stored = BTreeMap::new();
    for unit in &units.units {
        for (i, linear) in unit.linears().into_iter().enumerate() {
            // validate() proved every linear has a choice
            let Some(choice) = recipe.choices.get(&linear.key).copied() else {
                return Err(StageError::new("allocation", linear.key.clone(), "no choice"));
            };
            match choice {
                Choice::Keep => stages.assembler.keep(linear)?,
                Choice::Bits(b) => {
                    let w = width(b).ok_or_else(|| {
                        StageError::new("encode", linear.key.clone(), format!("{b} bits is not a width the format stores"))
                    })?;
                    let stat = stages.capture.statistic(unit, &statistic_name(unit, i))?;
                    if stat.k != linear.inputs {
                        return Err(StageError::new(
                            "capture",
                            linear.key.clone(),
                            format!("a statistic of width {} for {} inputs", stat.k, linear.inputs),
                        ));
                    }
                    let enc = stages.encoder.encode(linear, w, &stat, seed)?;
                    if enc.key != linear.key || enc.bits != w {
                        return Err(StageError::new(
                            "encode",
                            linear.key.clone(),
                            "the backend returned another linear or width",
                        ));
                    }
                    stages.assembler.put(enc)?;
                }
            }
            stored.insert(linear.key.clone(), choice);
        }
    }
    let files = stages.assembler.finish()?;
    let findings = stages.audit.audit(&recipe, &stored, &files);
    if let Some(f) = findings.iter().find(|f| f.blocking) {
        return Err(StageError::new("audit", units.model_type.clone(), f.what.clone()));
    }
    Ok(json!({
        "model_type": units.model_type, "policy": recipe.policy, "seed": seed, "recipe_sha256": recipe.sha256(),
        "quantized_bytes": bits.div_ceil(8), "kept_parameters": kept, "linears": stored.len(), "files": files,
        "findings": findings.iter().map(|f| f.what.clone()).collect::<Vec<_>>(),
    }))
}
