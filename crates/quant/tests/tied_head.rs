//! `rexl3-quant inventory` and `allocation` on a checkpoint that ties its output head and has a convolution layer.

use gb_quant::pack::{write_safetensors, Part};
use serde_json::Value;
use std::path::Path;
use std::process::Command;

fn bf16(name: &str, shape: &[usize]) -> Part {
    let n: usize = shape.iter().product();
    Part { name: name.into(), dtype: "BF16", shape: shape.to_vec(), bytes: vec![0; 2 * n] }
}

fn run(args: &[&str]) {
    let out = Command::new(env!("CARGO_BIN_EXE_rexl3-quant")).args(args).output().unwrap();
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn a_tied_head_and_convolution_projections_reach_the_allocation() {
    let dir = std::env::temp_dir().join(format!("rexl3-tied-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tensors = [
        bf16("model.embed_tokens.weight", &[200, 128]),
        bf16("model.layers.0.conv.in_proj.weight", &[384, 128]),
        bf16("model.layers.0.conv.out_proj.weight", &[128, 128]),
    ];
    write_safetensors(&dir.join("model.safetensors"), &tensors, None).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type": "toy", "tie_word_embeddings": true}"#).unwrap();
    let (inv, alloc) = (dir.join("inventory.json"), dir.join("allocation.json"));
    let s = |p: &Path| p.to_str().unwrap().to_string();
    run(&["inventory", "--model", &s(&dir), "--out", &s(&inv)]);
    let text = json(&inv).to_string();
    assert!(text.contains("\"lm_head\""), "{text}");
    run(&["allocation", "--inventory", &s(&inv), "--widths", "head=6,attention=4", "--out", &s(&alloc)]);
    let text = json(&alloc).to_string();
    for key in ["lm_head", "model.layers.0.conv.in_proj", "model.layers.0.conv.out_proj"] {
        assert!(text.contains(&format!("\"{key}\"")), "{key}: {text}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
