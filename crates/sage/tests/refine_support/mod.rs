//! Fixtures for the refine stages' tests: a Hy4-shaped config, a source folder and a flash record folder, written as
//! safetensors at the sizes a test asks for. Shared by the library's unit tests (through a `path` attribute) and by the command's
//! integration tests. Values come from a seeded generator, so every fixture is the same on every run.
#![allow(dead_code)]

use gb_quant::pack::{write_safetensors, Part};
use serde_json::{json, Value};
use std::path::Path;

/// The sizes of a fixture model. Layer 0 is dense; every other layer is routed.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub hidden: usize,
    pub latent: usize,
    pub inter: usize,
    pub experts: usize,
    pub layers: usize,
    pub vocab: usize,
}

impl Default for Dims {
    fn default() -> Dims {
        Dims { hidden: 16, latent: 8, inter: 4, experts: 4, layers: 3, vocab: 12 }
    }
}

/// A Hy4-shaped `config.json` at these sizes: every field the geometry reads, and nothing more.
pub fn config(d: Dims) -> Value {
    let mlp: Vec<&str> = (0..d.layers).map(|l| if l == 0 { "dense" } else { "sparse" }).collect();
    json!({
        "model_type": "hy_v4_flash",
        "dfly_num_hidden_layers": 1,
        "text_config": {
            "num_hidden_layers": d.layers,
            "layer_types": vec!["sliding_attention"; d.layers],
            "mlp_layer_types": mlp,
            "use_compressed_indexer": true,
            "hidden_size": d.hidden,
            "routed_expert_hidden_size": d.latent,
            "engram_n_head_per_ngram": 2,
            "engram_max_ngram_size": 3,
            "engram_n_embed_per_ngram": 4,
            "engram_layer_ids": [],
            "engram_layer_head_vocab_sizes": {},
            "vocab_size": d.vocab,
            "swiglu_limit": 10.0,
            "intermediate_size": 8,
            "n_routed_experts": d.experts,
            "n_shared_experts": 1,
            "moe_intermediate_size": d.inter,
            "q_lora_rank": 4,
            "kv_lora_rank": 4,
            "num_attention_heads": 2,
            "qk_nope_head_dim": 2,
            "qk_rope_head_dim": 2,
            "v_head_dim": 2,
            "swa_num_attention_heads": 2,
            "swa_qk_nope_head_dim": 2,
            "swa_qk_rope_head_dim": 2,
            "swa_v_head_dim": 2,
            "compressed_indexer_num_attention_heads": 2,
            "compressed_indexer_head_dim": 4,
            "compressed_indexer_compress_ratio": 4,
            "index_head_dim": 4,
            "hc_mult": 1
        },
        "vision_config": {
            "num_hidden_layers": 1,
            "hidden_size": 8,
            "intermediate_size": 8,
            "patch_size": 2,
            "num_channels": 3,
            "max_vit_seq_len": 4,
            "spatial_merge_size": 2,
            "out_hidden_size": d.hidden
        }
    })
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The top 16 bits of each fp32 value: BF16 as a checkpoint stores it.
pub fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

/// `n` deterministic values in `[-scale, scale)`.
pub fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            ((u - 0.5) * 2.0 * f64::from(scale)) as f32
        })
        .collect()
}

pub fn part(name: &str, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) -> Part {
    Part { name: name.to_string(), dtype, shape: shape.to_vec(), bytes }
}

/// Writes `parts` as one safetensors file at `path`, creating its folder.
pub fn write_file(path: &Path, parts: &[Part]) {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).expect("create a fixture folder");
    }
    write_safetensors(path, parts, None).expect("write a fixture file");
}

/// A source folder: `config.json`, and `model.safetensors` with the stacked BF16 expert tensors of every routed layer and
/// `lm_head.weight` (`vocab` rows of `hidden`).
pub fn write_source(dir: &Path, d: Dims, seed: u64) {
    std::fs::create_dir_all(dir).expect("create the source folder");
    std::fs::write(dir.join("config.json"), config(d).to_string()).expect("write config.json");
    let mut parts = Vec::new();
    for layer in 1..d.layers {
        let gu = values(seed + layer as u64, d.experts * 2 * d.inter * d.latent, 0.3);
        let name = format!("model.layers.{layer}.mlp.experts.gate_up_proj");
        parts.push(part(&name, "BF16", &[d.experts, 2 * d.inter, d.latent], bf16_bytes(&gu)));
        let dn = values(seed + 100 + layer as u64, d.experts * d.latent * d.inter, 0.3);
        let name = format!("model.layers.{layer}.mlp.experts.down_proj");
        parts.push(part(&name, "BF16", &[d.experts, d.latent, d.inter], bf16_bytes(&dn)));
    }
    let head = values(seed + 999, d.vocab * d.hidden, 0.3);
    parts.push(part("lm_head.weight", "BF16", &[d.vocab, d.hidden], bf16_bytes(&head)));
    write_file(&dir.join("model.safetensors"), &parts);
}

/// What a fixture record holds.
#[derive(Clone, Debug)]
pub struct Spec {
    /// each routed layer of the record, with its listed experts
    pub layers: Vec<(usize, Vec<usize>)>,
    /// documents, and rows per document
    pub docs: usize,
    pub per_doc: usize,
    pub seed: u64,
    /// documents whose rows are all zero: a held-out document that is zero makes both decodes agree on it
    pub zero_docs: Vec<i32>,
}

impl Spec {
    /// Layer 1 with experts 0 and 1, and layer 2 with expert 0; 24 documents of 8 rows; no zero documents.
    pub fn small() -> Spec {
        Spec { layers: vec![(1, vec![0, 1]), (2, vec![0])], docs: 24, per_doc: 8, seed: 1, zero_docs: vec![] }
    }
}

/// The held-out documents of `docs` documents: the sorted ids at positions 7, 15, 23 and so on, as `polish` holds them.
pub fn held_docs(docs: usize) -> Vec<i32> {
    (0..docs as i32).skip(7).step_by(8).collect()
}

/// The tensors of one layer file of `s`: for each listed expert, its latent rows, weights and documents.
pub fn layer_parts(d: Dims, s: &Spec, layer: usize, experts: &[usize]) -> Vec<Part> {
    let rows = s.docs * s.per_doc;
    let doc: Vec<i32> = (0..rows).map(|r| (r / s.per_doc) as i32).collect();
    let mut parts = Vec::new();
    for &e in experts {
        let seed = s.seed + 1000 * layer as u64 + e as u64;
        let mut lat = values(seed, rows * d.latent, 1.0);
        zero_rows(&mut lat, d.latent, s, &doc);
        let weight: Vec<f32> = values(seed ^ 0x55, rows, 0.5).into_iter().map(|w| w + 1.0).collect();
        parts.push(part(&format!("e{e:03}.latent"), "F32", &[rows, d.latent], f32_bytes(&lat)));
        parts.push(part(&format!("e{e:03}.weight"), "F32", &[rows], f32_bytes(&weight)));
        parts.push(part(&format!("e{e:03}.doc"), "I32", &[rows], i32_bytes(&doc)));
    }
    parts
}

/// Sets the rows of the spec's zero documents to zero, `width` values a row.
fn zero_rows(v: &mut [f32], width: usize, s: &Spec, doc: &[i32]) {
    for (r, d) in doc.iter().enumerate() {
        if s.zero_docs.contains(d) {
            v[r * width..(r + 1) * width].iter_mut().for_each(|x| *x = 0.0);
        }
    }
}

/// A flash record folder for `s`: `record.json`, `layers/LNN.safetensors` and `dev.safetensors`.
pub fn write_record(dir: &Path, d: Dims, s: &Spec) {
    std::fs::create_dir_all(dir.join("layers")).expect("create the record folder");
    let rows = s.docs * s.per_doc;
    let doc: Vec<i32> = (0..rows).map(|r| (r / s.per_doc) as i32).collect();
    let mut layer_entries = Vec::new();
    for (layer, experts) in &s.layers {
        let file = format!("layers/L{layer:02}.safetensors");
        write_file(&dir.join(&file), &layer_parts(d, s, *layer, experts));
        layer_entries.push(json!({"layer": layer, "file": file, "experts": experts}));
    }
    let mut hidden = values(s.seed + 7, rows * d.hidden, 1.0);
    zero_rows(&mut hidden, d.hidden, s, &doc);
    write_file(
        &dir.join("dev.safetensors"),
        &[part("hidden", "F32", &[rows, d.hidden], f32_bytes(&hidden)), part("doc", "I32", &[rows], i32_bytes(&doc))],
    );
    let manifest = json!({
        "schema": "rexl3.sage.flash-record.v1",
        "family": "hy_v4_flash",
        "dims": {"hidden": d.hidden, "latent": d.latent, "expert_inter": d.inter, "experts": d.experts, "layers": d.layers},
        "layers": layer_entries,
        "dev": {"file": "dev.safetensors", "rows": rows, "documents": s.docs},
    });
    write_manifest(dir, &manifest);
}

/// Writes `manifest` as the folder's `record.json`.
pub fn write_manifest(dir: &Path, manifest: &Value) {
    std::fs::write(dir.join("record.json"), serde_json::to_string_pretty(manifest).expect("json")).expect("write record.json");
}

/// Reads the folder's `record.json`, lets `f` change it, and writes it back.
pub fn edit_manifest(dir: &Path, f: impl FnOnce(&mut Value)) {
    let mut m: Value =
        serde_json::from_slice(&std::fs::read(dir.join("record.json")).expect("read record.json")).expect("parse record.json");
    f(&mut m);
    write_manifest(dir, &m);
}

/// A fresh, empty folder under the system temporary directory for one test.
pub fn scratch(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-refine-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create a scratch folder");
    dir
}
