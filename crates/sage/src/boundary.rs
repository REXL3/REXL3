//! The five interfaces a conversion is assembled from. Each stage talks to the next only through these, so a stage
//! can be replaced (a faster capture, another allocation policy, a different encoder) or tested with a stand-in
//! without touching the others.
//!
//! | Interface | Question it answers |
//! |---|---|
//! | [`CaptureSource`] | what did this unit's inputs look like on the calibration set, and how much of it did each part see |
//! | [`AllocationPolicy`] | what should each linear be stored as, within the target's limits |
//! | [`EncodeBackend`] | turn one linear and its statistics into stored parts |
//! | [`PackAssembler`] | put the parts where the engine reads them |
//! | [`Audit`] | is the finished pack what the recipe said, and may it be released |
//!
//! The core quantizer supplies the plain implementation of each; this crate adds the advanced ones.

use crate::capability::Capabilities;
use crate::recipe::{Choice, Recipe};
use crate::units::{LinearSpec, Unit, UnitList};
use gb_exl3::Bits;
use std::collections::BTreeMap;

/// A stage failed. `stage` is the interface that failed and `what` names the unit, linear or file.
#[derive(Debug, PartialEq, Eq)]
pub struct StageError {
    pub stage: &'static str,
    pub what: String,
    pub reason: String,
}

impl StageError {
    pub fn new(stage: &'static str, what: impl Into<String>, reason: impl Into<String>) -> StageError {
        StageError { stage, what: what.into(), reason: reason.into() }
    }
}

impl std::fmt::Display for StageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}: {}", self.stage, self.what, self.reason)
    }
}

impl std::error::Error for StageError {}

/// The input statistics of one named input of a unit: the sum of `x^T x` over `rows` rows, `[k, k]` row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct InputStatistic {
    pub k: usize,
    pub rows: u64,
    pub h_sum: Vec<f32>,
}

/// How much calibration each part of a unit saw: rows per expert of a routed MLP, in expert order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    pub rows: Vec<u64>,
}

/// Where a unit's calibration statistics come from.
pub trait CaptureSource {
    /// The statistic of the input named `input` of `unit` (a unit can have several: an expert's own activation is
    /// one per expert).
    fn statistic(&self, unit: &Unit, input: &str) -> Result<InputStatistic, StageError>;
    /// Rows per expert for a routed unit; empty for the other kinds.
    fn coverage(&self, unit: &Unit) -> Result<Coverage, StageError>;
}

/// What an allocation may use: the target's capability menu and a byte budget for the quantized linears.
pub struct Target<'a> {
    pub capabilities: &'a Capabilities,
    /// the most bytes the quantized linears may take
    pub budget_bytes: u64,
}

/// Decides what each linear is stored as.
pub trait AllocationPolicy {
    /// The policy's name, recorded in the recipe.
    fn name(&self) -> &str;
    fn allocate(&self, units: &UnitList, capture: &dyn CaptureSource, target: &Target, seed: u64) -> Result<Recipe, StageError>;
}

/// The stored parts of one quantized linear.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedLinear {
    pub key: String,
    pub bits: Bits,
    /// fp16 bits, one per input
    pub suh: Vec<u16>,
    /// fp16 bits, one per output
    pub svh: Vec<u16>,
    /// `[inputs / 16, outputs / 16, 16 * bits]`
    pub trellis: Vec<i16>,
}

/// Turns one linear and its statistic into stored parts.
pub trait EncodeBackend {
    fn encode(
        &mut self,
        linear: &LinearSpec,
        bits: Bits,
        statistic: &InputStatistic,
        seed: u64,
    ) -> Result<EncodedLinear, StageError>;
}

/// Puts encoded and kept linears where the engine reads them.
pub trait PackAssembler {
    fn put(&mut self, encoded: EncodedLinear) -> Result<(), StageError>;
    fn keep(&mut self, linear: &LinearSpec) -> Result<(), StageError>;
    /// Finishes the pack and returns its files with their SHA-256.
    fn finish(&mut self) -> Result<BTreeMap<String, String>, StageError>;
}

/// One finding of an audit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub blocking: bool,
    pub what: String,
}

/// Checks a finished pack against its recipe.
pub trait Audit {
    fn audit(&self, recipe: &Recipe, stored: &BTreeMap<String, Choice>, files: &BTreeMap<String, String>) -> Vec<Finding>;
}
