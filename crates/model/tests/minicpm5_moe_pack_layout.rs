//! The MiniCPM5-MoE pack-layout export (`rexl3.pack-layout.v1`) from both a source checkpoint config and a pack config.

use gb_model::{capabilities, pack_layout};
use serde_json::Value;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};

const CONFIG: &str = include_str!("../../../testdata/minicpm5_moe/config.json");
static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

fn config_without_quantization() -> String {
    let mut v: Value = serde_json::from_str(CONFIG).unwrap();
    v.as_object_mut().unwrap().remove("quantization_config");
    v.to_string()
}

fn dir_with_config(tag: &str, text: &str) -> std::path::PathBuf {
    let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rexl3-minicpm5-pack-layout-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), text).unwrap();
    dir
}

fn export(tag: &str, text: &str) -> (std::path::PathBuf, gb_model::pack_layout::PackLayout) {
    let dir = dir_with_config(tag, text);
    let layout = pack_layout::for_model(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    (dir, layout)
}

#[test]
fn source_and_pack_configs_export_the_same_closed_world_layout() {
    let (src_dir, source) = export("source", &config_without_quantization());
    let (pack_dir, pack) = export("pack", CONFIG);
    assert_eq!(source, pack);
    assert_eq!(source.counts(), (13_157, 112));
    assert_eq!(source.tensors_at(4).len(), 52_740);

    let doc = source.to_json();
    assert_eq!(doc["schema"], "rexl3.pack-layout.v1");
    assert_eq!(doc["family"], "minicpm5_moe");
    assert_eq!(doc["counts"], serde_json::json!({"exl3": 13_157, "stored": 112, "pack_tensors": 52_740}));
    assert_eq!(doc["sha256"], source.sha256());
    assert_eq!(doc["tensors"].as_array().unwrap().len(), 13_269, "one entry per source linear or stored tensor");

    // Every emitted role is a role this family's capability document declares, and every declared role is used.
    let emitted: BTreeSet<&str> = doc["tensors"].as_array().unwrap().iter().map(|e| e["role"].as_str().unwrap()).collect();
    let declared: BTreeSet<&str> = capabilities::family("minicpm5_moe").unwrap().roles.iter().map(|(role, _)| *role).collect();
    assert_eq!(emitted, declared);
    assert_eq!(
        emitted.into_iter().collect::<Vec<_>>(),
        vec!["attention", "embed", "expert", "head", "mlp", "norm", "router", "shared_expert"]
    );

    // The router weight accepts F32 or source BF16 (written F32, widened on load); bias stays strict F32; embeddings and norms stay bf16; the head needs no vocab padding rows.
    let entries = doc["tensors"].as_array().unwrap();
    let router = entries.iter().find(|e| e["name"] == "model.layers.1.mlp.gate.weight").unwrap();
    assert_eq!(router["dtypes"], serde_json::json!(["F32", "BF16"]));
    assert_eq!(router["write"], "F32");
    let bias = entries.iter().find(|e| e["name"] == "model.layers.1.mlp.gate.e_score_correction_bias").unwrap();
    assert_eq!((bias["dtypes"].clone(), bias["shape"].clone()), (serde_json::json!(["F32"]), serde_json::json!([160])));
    let embed = entries.iter().find(|e| e["name"] == "model.embed_tokens.weight").unwrap();
    assert_eq!(
        (embed["dtypes"].clone(), embed["shape"].clone()),
        (serde_json::json!(["BF16"]), serde_json::json!([130_560, 2048]))
    );
    let head = entries.iter().find(|e| e["name"] == "lm_head").unwrap();
    assert_eq!((head["k"].clone(), head["n"].clone()), (serde_json::json!(2048), serde_json::json!(130_560)));
    assert!(head.get("source_rows").is_none(), "130,560 is already a multiple of 128");

    // The document carries the architecture's absence guards, and a pack written to the layout passes its own check.
    let absent: BTreeSet<&str> = doc["absent"].as_array().unwrap().iter().map(|e| e["prefix"].as_str().unwrap()).collect();
    for prefix in [
        "model.layers.0.self_attn.q_norm.",
        "model.layers.0.self_attn.k_norm.",
        "model.layers.0.linear_attn.",
        "model.layers.0.mlp.experts.",
        "model.layers.1.mlp.experts.160.",
        "model.layers.1.mlp.shared_expert_gate.",
        "model.layers.28.",
        "mtp.",
        "model.vision_tower.",
        "model.visual.",
    ] {
        assert!(absent.contains(prefix), "missing absent guard {prefix}");
    }
    let tensors = source.tensors_at(6);
    let (errors, claimed) = source.check(&tensors);
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(claimed.len(), tensors.len());

    std::fs::remove_dir_all(src_dir).unwrap();
    std::fs::remove_dir_all(pack_dir).unwrap();
}

#[test]
fn bad_geometry_is_refused_before_a_layout_is_written() {
    let mut bad: Value = serde_json::from_str(CONFIG).unwrap();
    bad["n_routed_experts"] = serde_json::json!(128);
    let dir = dir_with_config("bad", &bad.to_string());
    let e = pack_layout::for_model(&dir).err().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(e.contains("n_routed_experts 128"), "{e}");
}
