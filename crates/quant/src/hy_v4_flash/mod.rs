//! Hy4 flash (`hy_v4_flash`, `HYV4FlashForConditionalGeneration`): what the quantizer needs to know about the model.
//!
//! - [`roles`]: the geometry in `config.json`, the checkpoint's tensor inventory generated from it, and each tensor's
//!   role in a conversion.
//! - [`experts`]: one routed expert read from the two stacked tensors of a layer.
//! - [`coverage`]: how many calibration rows each expert saw, and which experts are under a floor.
//! - [`layer`]: the routed experts of one MoE layer, from the source shards and a capture folder to pack files.
//! - [`dfly2_b6`]: the drafter that rides on this target (`HY4DFlyDraftModel`): its geometry, tensor inventory and a
//!   conversion of its routed experts and backbone linears, with an identity input statistic.
//!
//! The teacher forward of this model and its capture are not here. A layer conversion takes its input statistics from
//! a capture folder in the layout `rexl3-quant capture` writes, under the names [`layer::Stat::name`] gives.

pub mod coverage;
pub mod dfly2_b6;
pub mod experts;
pub mod layer;
pub mod roles;
