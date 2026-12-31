//! REXL3's EXL3 quantizer (`rexl3-quant`). Produces `-SAGE-REXL3` packs.
//!
//! Stages, in pipeline order: `source` (read the model), `calib` (calibration sets), `teacher` (reference forward),
//! `capture` (input statistics), `sense` and `predict` (per-tensor loss model), `alloc` (bit allocation), `core` and
//! `encode` (per-tensor quantization), `polish`, `eval`, `pack` (the written pack) and `auto` (the guided pipeline).
//! `fp8` decodes block-scaled FP8 source weights on the device (and UE8M0-scaled ones on the host), `fp4` block-scaled FP4
//! (E2M1) source weights with UE8M0 scales on the host, and `ffi` is the C ABI (`include/rexl3_quant.h`) for
//! callers that keep their tensors on the GPU.
//! `exl3_trellis` is the tile encoder (`csrc/exl3_trellis.cu`) and `gpu` holds the cuBLAS / cuSOLVER bindings this crate
//! uses; nothing here is linked into the serving binary. `hy_v4_flash` holds what the quantizer knows about one model
//! family (its tensor roles and its routed-expert layers), and `deepseek_v41` the DeepSeek-V4.1 checkpoint's inventory
//! rules. `advanced` holds the advanced tier's measurement stages
//! (`check`, `stats`, `floor`, `scan`, `eval`).

#![cfg_attr(gb_quant_no_cuda, allow(dead_code, unused_imports))]

pub mod advanced;
pub mod alloc;
pub mod arch;
pub mod auto;
pub mod bank;
pub mod bench;
pub mod calib;
pub mod capture;
pub mod capture_folder;
pub mod core;
pub mod deepseek_v41;
pub mod encode;
pub mod encode_model;
pub mod eval;
pub mod exl3_trellis;
pub mod ffi;
pub mod fp4;
pub mod fp8;
pub mod gpu;
pub mod hy_v4_flash;
pub mod inventory;
pub mod lowp;
pub mod pack;
pub mod pack_model;
pub mod polish;
pub mod predict;
pub mod sense;
pub mod source;
pub mod splice;
pub mod teacher;
pub mod validate;

/// The version of this build and the commit it was made from, as `rexl3-quant --version` and the first line of `info` print them.
pub const VERSION_LINE: &str = concat!("rexl3-quant ", env!("CARGO_PKG_VERSION"), " commit=", env!("REXL3_COMMIT"));

/// The pack name suffix of this quantizer's output.
pub const PACK_SUFFIX: &str = "-SAGE-REXL3";
