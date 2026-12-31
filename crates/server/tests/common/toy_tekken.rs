//! A small model folder of the `mistral_v15` chat format, for tests that run without a model's files: the 256 bytes, a few merged pieces,
//! the control tokens the format names (in an order of its own) and the declarations of a real tokenizer file.
use base64::Engine as _;
use serde_json::json;
use std::path::PathBuf;

/// The control tokens; a token's id is its index.
pub const SPECIALS: [&str; 24] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[ARGS]",
    "[CALL_ID]",
    "[THINK]",
    "[/THINK]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[PREFIX]",
    "[SUFFIX]",
];

/// The pieces of more than one byte, each a merge of two earlier ones.
const MERGED: [&str; 9] = ["th", "the", "in", "ing", "an", "and", "\"}", "{\"", "é"];

/// The id of a control token.
pub fn id(control: &str) -> u32 {
    SPECIALS.iter().position(|s| *s == control).unwrap_or_else(|| panic!("no control token {control}")) as u32
}

/// `text` as byte tokens (never merged), as a model may write it.
pub fn bytes(text: &str) -> Vec<u32> {
    text.bytes().map(|b| SPECIALS.len() as u32 + b as u32).collect()
}

/// The folder, written once per test process.
pub fn dir() -> PathBuf {
    static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    DIR.get_or_init(write).clone()
}

fn write() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-toy-tekken-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let pieces = (0..=255u8).map(|b| vec![b]).chain(MERGED.iter().map(|m| m.as_bytes().to_vec()));
    let vocab: Vec<_> = pieces
        .enumerate()
        .map(|(rank, p)| {
            json!({"rank": rank, "token_bytes": base64::engine::general_purpose::STANDARD.encode(p), "token_str": null})
        })
        .collect();
    let specials: Vec<_> =
        SPECIALS.iter().enumerate().map(|(rank, s)| json!({"rank": rank, "token_str": s, "is_control": true})).collect();
    let file = json!({
        "config": {
            "pattern": gb_server::tekken::SPLIT_PATTERN,
            "num_vocab_tokens": vocab.len(),
            "default_vocab_size": vocab.len() + specials.len(),
            "default_num_special_tokens": specials.len(),
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": specials,
        "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
        "model_settings_builder": {
            "reasoning_effort": {"type": "enum", "accepts_none": true, "default": "high", "values": ["low", "high", "max"]},
            "json_schema": {"type": "json_schema", "accepts_none": false, "default": null},
        },
    });
    std::fs::write(dir.join("tekken.json"), file.to_string()).unwrap();
    std::fs::write(dir.join("generation_config.json"), json!({"eos_token_id": id("</s>"), "top_k": 0}).to_string()).unwrap();
    std::fs::write(dir.join("config.json"), json!({"model_type": "mistral_v15"}).to_string()).unwrap();
    dir
}
