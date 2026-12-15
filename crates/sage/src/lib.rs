//! REXL3's advanced quantization module (`rexl3-sage`).
//!
//! The core quantizer (`gb-quant`, `rexl3-quant`) turns a model into an EXL3 pack on its own. This crate is the
//! optional layer on top of it for users who want more control: allocation to a hardware byte target, per-expert
//! choices, coverage accounting, quality gates and pack audit. It is a separate program; the core quantizer and the
//! serving engine do not depend on it, and a build that leaves it out is unchanged.
//!
//! Dependencies point one way: this crate uses `gb-quant`'s public API and reads the engine's capability description
//! ([`capability`]); nothing in `gb-quant` or the engine refers to this crate.
//!
//! - [`boundary`]: the five interfaces a conversion is assembled from (capture source, allocation policy, encode
//!   backend, pack assembly, audit), with the data that crosses them.
//! - [`units`]: what a model is made of, as the quantizer sees it.
//! - [`capability`]: what a target engine family can serve.
//! - [`recipe`]: the per-tensor plan an allocation produces, validated against the capability description.
//! - [`pipeline`]: the stages in order, over any implementations of the interfaces.
//! - [`policy`]: allocation policies; today the plain uniform one, the baseline for the others.
//! - [`frontier`]: the measured allocator (a loss/cost frontier from measured forks); [`pricing`]: a recipe's cost at the
//!   serving operating point, memory per rank and companion fit; [`plan_table`]: the plan table over both.
//! - [`hy4_flash`]: the Hy4 flash model adapter (units, stored tensors, capability description).
//! - [`sage_recipe`]: recipe files in the YAML layout; [`presets`]: preset tables regenerated from receipts;
//!   [`refine`]: the optional encode stages (feature `stages`); [`commands`]: the commands of the advanced tier.
//!
//! See `README.md` in this crate for the design and the order in which the module is being filled in.

pub mod boundary;
pub mod capability;
pub mod commands;
pub mod frontier;
pub mod hy4_flash;
pub mod pipeline;
pub mod plan_table;
pub mod policy;
pub mod presets;
pub mod pricing;
pub mod recipe;
pub mod refine;
pub mod sage_recipe;
pub mod units;

/// The suffix of a pack this module produced: the core quantizer's, since the pack format is the same.
pub const PACK_SUFFIX: &str = gb_quant::PACK_SUFFIX;

#[cfg(test)]
pub(crate) mod testutil {
    use crate::units::{LinearSpec, Unit, UnitList};

    pub(crate) const TOY: &str = r#"{"schema": "rexl3.capabilities.v1", "family": "toy", "block": 128, "servable": true,
        "capture": {"route": "rust", "teacher": "toy"},
        "roles": {"expert": {"widths": [4, 2.5, 3]}, "head": {"widths": [6, 8], "keep_precision": true}, "norm": {"widths": [], "keep_precision": true}}}"#;

    pub(crate) fn lin(key: &str, i: usize, o: usize, role: &str) -> LinearSpec {
        LinearSpec { key: key.into(), inputs: i, outputs: o, role: role.into() }
    }

    /// Two experts and a head.
    pub(crate) fn toy_units() -> UnitList {
        let e = |n: usize| {
            [
                lin(&format!("m.{n}.gate"), 256, 256, "expert"),
                lin(&format!("m.{n}.up"), 256, 256, "expert"),
                lin(&format!("m.{n}.down"), 256, 256, "expert"),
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
}
