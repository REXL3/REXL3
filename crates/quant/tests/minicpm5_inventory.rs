//! MiniCPM5-MoE's real source tensor population through the generic quantizer inventory, checked against the family layout.

use gb_model::families::mimo::inventory::expand_table;
use gb_model::families::minicpm5_moe::{config::MiniCpm5MoeConfig, inventory as minicpm5_inventory};
use gb_model::pack_layout::Rule;
use gb_quant::inventory::inventory;
use gb_quant::pack_model::{Entry as PackEntry, Layout};
use gb_quant::source::dtype_bytes;
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

const CONFIG: &str = include_str!("../../../testdata/minicpm5_moe/config.json");
static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

fn source_config() -> String {
    let mut v: Value = serde_json::from_str(CONFIG).unwrap();
    v.as_object_mut().unwrap().remove("quantization_config");
    v.to_string()
}

/// The compact committed source inventory expanded into all 13,269 concrete tensors.
fn fixture_tensors() -> Vec<(String, &'static str, Vec<usize>)> {
    expand_table(include_str!("../../../testdata/minicpm5_moe/tensor_inventory.tsv"))
        .unwrap()
        .into_iter()
        .map(|(name, (dtype, shape))| {
            let dtype: &'static str = match dtype.as_str() {
                "BF16" => "BF16",
                "F32" => "F32",
                other => panic!("unexpected fixture dtype {other}"),
            };
            (name, dtype, shape)
        })
        .collect()
}

/// Every tensor of the BF16 source checkpoint, independently generated from the family geometry.
fn source_tensors(c: &MiniCpm5MoeConfig) -> Vec<(String, &'static str, Vec<usize>)> {
    let mut out = Vec::new();
    let mut t = |name: String, dtype: &'static str, shape: Vec<usize>| out.push((name, dtype, shape));
    let (h, q, kv) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
    t("model.embed_tokens.weight".into(), "BF16", vec![c.vocab, h]);
    t("model.norm.weight".into(), "BF16", vec![h]);
    t("lm_head.weight".into(), "BF16", vec![c.vocab, h]);
    for l in 0..c.layers {
        let p = format!("model.layers.{l}");
        for n in ["input_layernorm", "post_attention_layernorm"] {
            t(format!("{p}.{n}.weight"), "BF16", vec![h]);
        }
        t(format!("{p}.self_attn.q_proj.weight"), "BF16", vec![c.q_gate_rows(), h]);
        t(format!("{p}.self_attn.k_proj.weight"), "BF16", vec![kv, h]);
        t(format!("{p}.self_attn.v_proj.weight"), "BF16", vec![kv, h]);
        t(format!("{p}.self_attn.o_proj.weight"), "BF16", vec![h, q]);
        if l < c.first_k_dense {
            for (n, rows, cols) in [
                ("gate_proj", c.dense_intermediate, h),
                ("up_proj", c.dense_intermediate, h),
                ("down_proj", h, c.dense_intermediate),
            ] {
                t(format!("{p}.mlp.{n}.weight"), "BF16", vec![rows, cols]);
            }
        } else {
            t(format!("{p}.mlp.gate.weight"), "BF16", vec![c.experts, h]);
            t(format!("{p}.mlp.gate.e_score_correction_bias"), "F32", vec![c.experts]);
            for e in 0..c.experts {
                for (n, rows, cols) in [
                    ("gate_proj", c.moe_intermediate, h),
                    ("up_proj", c.moe_intermediate, h),
                    ("down_proj", h, c.moe_intermediate),
                ] {
                    t(format!("{p}.mlp.experts.{e}.{n}.weight"), "BF16", vec![rows, cols]);
                }
            }
            let si = c.shared_intermediate();
            for (n, rows, cols) in [("gate_proj", si, h), ("up_proj", si, h), ("down_proj", h, si)] {
                t(format!("{p}.mlp.shared_experts.{n}.weight"), "BF16", vec![rows, cols]);
            }
        }
    }
    out
}

/// Write a sparse single-file safetensors checkpoint: the header and file length are real, the data holes are never written.
fn write_sparse_checkpoint(tag: &str, config: &str, tensors: &[(String, &'static str, Vec<usize>)]) -> std::path::PathBuf {
    let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rexl3-minicpm5-inventory-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config).unwrap();

    let mut header = Map::new();
    let mut off = 0u64;
    for (name, dtype, shape) in tensors {
        let bytes = shape.iter().map(|&d| d as u64).product::<u64>() * dtype_bytes(dtype).unwrap() as u64;
        header.insert(name.clone(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + bytes]}));
        off += bytes;
    }
    let text = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&text).unwrap();
    f.set_len(8 + text.len() as u64 + off).unwrap();
    dir
}

#[test]
fn the_source_checkpoint_inventories_cleanly_and_matches_the_family_layout() {
    let cfg = MiniCpm5MoeConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap();
    cfg.check_geometry().unwrap();
    let tensors = fixture_tensors();
    assert_eq!(tensors.len(), 13_269);
    let generated = source_tensors(&cfg);
    assert_eq!(
        tensors.iter().cloned().collect::<BTreeSet<_>>(),
        generated.iter().cloned().collect::<BTreeSet<_>>(),
        "the compact committed inventory must describe the same tensors as the family geometry"
    );
    let dir = write_sparse_checkpoint("source", &source_config(), &tensors);

    let inv = inventory(&dir).unwrap();
    assert_eq!(inv.tensors, 13_269);
    assert!(inv.unassigned.is_empty(), "unassigned: {:?}", inv.unassigned.iter().take(8).collect::<Vec<_>>());
    assert!(inv.sources.is_empty(), "MiniCPM5 experts are separate source tensors, not stacked slices");
    assert!(inv.padded.is_empty(), "the 130,560-row head is already a multiple of 128");
    assert_eq!(inv.stored.len(), 112);

    let quantized: BTreeSet<String> = inv.units.iter().flat_map(|u| u.linears()).map(|l| l.key.clone()).collect();
    assert_eq!(quantized.len(), 13_157);
    let role_count = |role: &str| inv.units.iter().flat_map(|u| u.linears()).filter(|l| l.role == role).count();
    assert_eq!(role_count("head"), 1);
    assert_eq!(role_count("attention"), 28 * 4);
    assert_eq!(role_count("mlp"), 3);
    assert_eq!(role_count("expert"), 27 * 160 * 3);
    assert_eq!(role_count("shared_expert"), 27 * 3);

    // Every source tensor is accounted for exactly once: either as a stored tensor or as the `.weight` of a quantized linear.
    let mut covered = BTreeSet::new();
    for key in &quantized {
        assert!(covered.insert(format!("{key}.weight")), "{key}: covered twice");
    }
    for kept in &inv.stored {
        assert!(covered.insert(kept.name.clone()), "{}: covered twice", kept.name);
    }
    let source_names: BTreeSet<String> = tensors.iter().map(|(name, _, _)| name.clone()).collect();
    assert_eq!(covered, source_names);

    // The generic inventory's linear keys are exactly the EXL3 linear names the family declares in its closed-world layout.
    let layout = minicpm5_inventory::layout(&cfg);
    let declared: BTreeSet<String> = layout
        .entries
        .iter()
        .filter_map(|e| match &e.rule {
            Rule::Exl3 { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(quantized, declared);
    assert_eq!(layout.counts(), (13_157, 112));

    // The exported JSON is the document the pack writer parses: schema, widths, family identity, entry count and kinds.
    let doc = layout.to_json();
    let parsed = Layout::parse(&doc).unwrap();
    assert_eq!(parsed.family, "minicpm5_moe");
    assert_eq!(parsed.sha256, layout.sha256());
    assert_eq!(parsed.bits, (1..=8).collect::<Vec<_>>());
    assert_eq!(parsed.entries.len(), 13_269);
    let exl3_entries = parsed.entries.iter().filter(|e| matches!(e, PackEntry::Exl3 { .. })).count();
    let stored_entries = parsed.entries.iter().filter(|e| matches!(e, PackEntry::Stored { .. })).count();
    assert_eq!((exl3_entries, stored_entries), (13_157, 112));
    assert!(parsed.entries.iter().all(|e| !matches!(e, PackEntry::Exl3OrStored { .. })));

    std::fs::remove_dir_all(dir).unwrap();
}
