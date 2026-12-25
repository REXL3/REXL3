//! The model crate's family plans and the server's chat-format registry are two lists; this keeps them from drifting apart: every
//! shipped family's plan must name a chat format the server registers, and a new family must come with a fixture here.
use gb_model::family::Registry;
use gb_server::chat_format::FormatRegistry;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata").join(name)
}

/// The Nemotron fixture directory holds a trimmed index; the family's probe proves EXL3 from the per-expert tensors of every MoE layer, so
/// this builds a directory with the fixture's config and an index that names them (no shards are read by a probe).
fn nemotron_probe_dir() -> PathBuf {
    use gb_model::families::nemotron_h_omni::config::OmniConfig;
    let src = fixture("nemotron_omni");
    let text = std::fs::read_to_string(src.join("config.json")).expect("the nemotron fixture config");
    let cfg = OmniConfig::from_json(&serde_json::from_str(&text).expect("config json"))
        .expect("the fixture config is the published one");
    let dir = std::env::temp_dir().join(format!("rexl3-family-formats-nemotron-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), &text).unwrap();
    let mut map = serde_json::Map::new();
    for (layer, kind) in cfg.pattern.chars().enumerate() {
        if kind != 'E' {
            continue;
        }
        for expert in 0..cfg.experts {
            for proj in ["up_proj", "down_proj"] {
                let key = format!("language_model.backbone.layers.{layer}.mixer.experts.{expert}.{proj}.trellis");
                map.insert(key, serde_json::Value::from("model-00001-of-00001.safetensors"));
            }
        }
    }
    let index = serde_json::json!({ "metadata": {}, "weight_map": map });
    std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    dir
}

/// The Inkling-2-Mini probe proves EXL3 from its main shard's header (`quantization_from_tensors`), so this writes the fixture's config and a
/// header-only shard laid out the way the recipe lays a pack out (the embedding first on a 64-byte boundary, the EXL3 groups' four parts
/// together, the routed experts last). No data is written: a probe reads headers only.
fn inkling2_probe_dir() -> PathBuf {
    use gb_model::families::inkling2_loop::{config::Inkling2Config, inventory::main_recipe};
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../model/src/families/inkling2_loop/testdata/config.json");
    let text = std::fs::read_to_string(&src).expect("the Inkling-2-Mini fixture config");
    let cfg =
        Inkling2Config::from_json(&serde_json::from_str(&text).expect("config json")).expect("the fixture config is the pack's");
    let dir = std::env::temp_dir().join(format!("rexl3-family-formats-inkling2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), &text).unwrap();
    let size = |dtype: &str| -> u64 {
        match dtype {
            "BF16" | "F16" | "I16" => 2,
            "F32" | "I32" => 4,
            "U8" | "F8_E4M3" => 1,
            other => panic!("dtype {other} is not in the recipe"),
        }
    };
    let r = main_recipe(&cfg);
    let mut plain: Vec<_> = r.plain.iter().collect();
    plain.sort_by_key(|p| p.name != "model.llm.embed.weight");
    let mut groups: Vec<_> = r.groups.iter().collect();
    groups.sort_by_key(|g| g.name.contains(".mlp.experts."));
    let mut header = serde_json::Map::new();
    let mut off = 0u64;
    let mut put = |name: String, dtype: &str, shape: Vec<usize>, bytes: u64| {
        header.insert(name, serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [off, off + bytes] }));
        off += bytes;
    };
    for p in plain {
        let numel: u64 = p.shape.iter().map(|&d| d as u64).product();
        put(p.name.clone(), p.dtype, p.shape.clone(), numel * size(p.dtype));
    }
    for g in groups {
        let (k, n) = (g.k, g.n);
        put(format!("{}.trellis", g.name), "I16", vec![k / 16, n / 16, 8 * 4], 2 * (k / 16) as u64 * (n / 16) as u64 * 8 * 4);
        put(format!("{}.mul1", g.name), "I32", vec![], 4);
        put(format!("{}.suh", g.name), "F16", vec![k], 2 * k as u64);
        put(format!("{}.svh", g.name), "F16", vec![n], 2 * n as u64);
    }
    let mut json = serde_json::Value::Object(header).to_string().into_bytes();
    while (8 + json.len()) % 64 != 0 {
        json.push(b' ');
    }
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&json);
    std::fs::write(dir.join("model-00001-of-00001.safetensors"), bytes).unwrap();
    dir
}

/// The Hy4 flash fixture is the published checkpoint's config, which is not a pack: this builds a directory with that config and
/// the quantisation block an EXL3 pack of it carries (no shard is read by a probe).
fn hy4_probe_dir() -> PathBuf {
    let text = std::fs::read_to_string(fixture("hy_v4_flash").join("config.json")).expect("the hy_v4_flash fixture config");
    let mut cfg: serde_json::Value = serde_json::from_str(&text).expect("config json");
    cfg["quantization_config"] = serde_json::json!({ "quant_method": "exl3" });
    let dir = std::env::temp_dir().join(format!("rexl3-family-formats-hy4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    dir
}

#[test]
fn every_shipped_family_names_a_registered_chat_format() {
    let registry = Registry::global();
    assert_eq!(registry.families().len(), 11, "a new family needs a config fixture dir listed in this test");
    let formats = FormatRegistry::builtin();
    for dir in [
        "qwen38",
        "glm53",
        "qwen_flash_next",
        "mimo",
        "nemotron_omni",
        "minicpmv4_7",
        "deepseek_v41",
        "ling31-flash-1019",
        "inkling2_loop",
        "qwen4_moe",
        "hy_v4_flash",
    ] {
        let path = match dir {
            "nemotron_omni" => nemotron_probe_dir(),
            "inkling2_loop" => inkling2_probe_dir(),
            "hy_v4_flash" => hy4_probe_dir(),
            _ => fixture(dir),
        };
        let (family, plan) = registry.probe(&path).unwrap_or_else(|e| panic!("{dir}: {e}"));
        assert!(
            formats.by_id(plan.chat_format).is_ok(),
            "family {} names the chat format `{}`, which the server does not register",
            family.id(),
            plan.chat_format
        );
        if dir == "hy_v4_flash" {
            assert_eq!((family.id(), plan.chat_format), ("hy_v4_flash", "hy_v4"));
            assert!(plan.missing_components().is_empty(), "Hy4 flash text components are built: {:?}", plan.missing_components());
            assert!(
                family.prefix_cache(),
                "the Hy4 prefix cache is wired (snapshot and restore of the slot's device state, prefix.rs)"
            );
        }
        if dir == "qwen_flash_next" {
            assert!(plan.missing_components().is_empty(), "Flash-Next text must build");
            assert_eq!(plan.unbuilt_vision(), None, "the Flash-Next tower is built: images are served");
            assert!(family.prefix_cache(), "Flash-Next prefix hooks must be wired");
        }
    }
}
