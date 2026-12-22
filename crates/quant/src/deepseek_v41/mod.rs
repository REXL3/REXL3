//! DeepSeek-V4.1 (`deepseek_v41`, `DeepseekV41ForCausalLM`): what the quantizer needs to know about the model.
//!
//! - [`inventory`]: every tensor of the source checkpoint (FP8 dense projections and FP4 routed experts, both with UE8M0
//!   block scales) placed by name: the linears the engine can hold as EXL3 groups, and everything it reads as stored.
//!
//! The source decode is `fp4` and `fp8` (`source::block_scaled`). The tensor roles, the teacher forward and the expert
//! conversion of this model are not here yet.

pub mod inventory;

/// The `model_type` of the checkpoint's `config.json`.
pub const MODEL_TYPE: &str = "deepseek_v41";
