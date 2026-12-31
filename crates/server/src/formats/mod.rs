//! The chat formats the server ships, one module per family. A family is registered by one line in [`BUILTIN`]; see
//! [`crate::chat_format`] for the contract and for how a family is found.

pub mod bailing_moe_v3;
pub mod deepseek_v41;
pub mod glm;
pub mod inkling2;
pub mod lfm3;
pub mod mimo;
pub mod minicpm5;
pub mod minicpm5_calls;
pub mod minicpmv;
pub mod mistral;
pub mod nemotron_omni;
pub mod qwen;
pub mod qwen4;

use crate::chat_format::FormatEntry;

/// Every registered family. Adding one: write its module, add `<module>::ENTRY` here.
pub const BUILTIN: &[FormatEntry] = &[
    qwen::ENTRY,
    glm::ENTRY,
    mimo::ENTRY,
    nemotron_omni::ENTRY,
    minicpmv::ENTRY,
    minicpm5::ENTRY,
    deepseek_v41::ENTRY,
    bailing_moe_v3::ENTRY,
    inkling2::ENTRY,
    qwen4::ENTRY,
    mistral::ENTRY,
    lfm3::ENTRY,
];
