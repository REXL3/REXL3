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

/// The LFM3 probe binds its main shard's header against the recipe (`families::lfm3::inventory`), so this writes the fixture's
/// config in pack form (untied head, `{"quant_method": "exl3"}`) and a header-only shard laid out the way the pack layout lays
/// a pack out (embedding first on a 64-byte boundary, then the other plain tensors, then the EXL3 groups' four parts).
fn lfm3_probe_dir() -> PathBuf {
    use gb_model::families::lfm3::{config::Lfm3Config, inventory};
    let text = std::fs::read_to_string(fixture("lfm3").join("config.json")).expect("the lfm3 fixture config");
    let mut cfg_json: serde_json::Value = serde_json::from_str(&text).expect("config json");
    cfg_json["tie_word_embeddings"] = serde_json::Value::Bool(false);
    cfg_json["quantization_config"] = serde_json::json!({"quant_method": "exl3"});
    let cfg = Lfm3Config::from_json(&cfg_json).expect("the fixture config is the published one");
    let dir = std::env::temp_dir().join(format!("rexl3-family-formats-lfm3-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();
    let size = |dtype: &str| -> u64 {
        match dtype {
            "BF16" | "F16" | "I16" => 2,
            "F32" | "I32" => 4,
            other => panic!("dtype {other} is not in the lfm3 recipe"),
        }
    };
    let r = inventory::main_recipe(&cfg);
    let mut plain: Vec<_> = r.plain.iter().collect();
    plain.sort_by_key(|p| !p.name.ends_with("embed_tokens.weight"));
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
    for g in &r.groups {
        let (k, n) = (g.k, g.n);
        put(format!("{}.suh", g.name), "F16", vec![k], 2 * k as u64);
        put(format!("{}.svh", g.name), "F16", vec![n], 2 * n as u64);
        put(format!("{}.mul1", g.name), "I32", vec![], 4);
        let words = 16 * 8; // K = 8: the trellis' last dimension is 16 x bits
        put(
            format!("{}.trellis", g.name),
            "I16",
            vec![k / 16, n / 16, words],
            2 * (k / 16) as u64 * (n / 16) as u64 * words as u64,
        );
    }
    let mut json = serde_json::Value::Object(header).to_string().into_bytes();
    while (8 + json.len()) % 64 != 0 {
        json.push(b' ');
    }
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&json);
    let data_start = bytes.len() as u64;
    let path = dir.join("model.safetensors");
    let mut f = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(&path).unwrap();
    use std::io::Write;
    f.write_all(&bytes).unwrap();
    f.set_len(data_start + off).unwrap();
    dir
}

/// The NemoChonk probe proves EXL3 from a shard header naming the witness tensor (`quantization_from_tensors`), so this copies the
/// fixture's `config.json` and `params.json` beside a header-only shard that names it (the probe reads headers, never data).
fn nemochonk_probe_dir() -> PathBuf {
    use gb_model::families::nemochonk::FORMAT_WITNESS;
    let src = fixture("nemochonk");
    let dir = std::env::temp_dir().join(format!("rexl3-family-formats-nemochonk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["config.json", "params.json"] {
        std::fs::copy(src.join(f), dir.join(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
    }
    let json = format!(r#"{{"{FORMAT_WITNESS}":{{"dtype":"I16","shape":[1,1,16],"data_offsets":[0,32]}}}}"#);
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(json.as_bytes());
    bytes.extend_from_slice(&[0u8; 32]);
    std::fs::write(dir.join("model-00001-of-00001.safetensors"), bytes).unwrap();
    dir
}

/// Every folder under `testdata/` that holds a `config.json`, by name.
fn config_folders() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(fixture(""))
        .expect("the testdata folder")
        .map(|e| e.unwrap())
        .filter(|e| e.path().join("config.json").is_file())
        .map(|e| e.file_name().into_string().expect("a plain folder name"))
        .collect();
    names.sort();
    names
}

/// A family added later is found through its own folder under `testdata/`, so it needs no edit here. Only a family whose probe reads more
/// than a small folder can hold needs a `*_probe_dir` above.
#[test]
fn every_shipped_family_names_a_registered_chat_format() {
    let registry = Registry::global();
    let formats = FormatRegistry::builtin();
    // these must probe
    let mut folders: Vec<(String, PathBuf, bool)> = [
        ("qwen38", fixture("qwen38")),
        ("glm53", fixture("glm53")),
        ("qwen_flash_next", fixture("qwen_flash_next")),
        ("mimo", fixture("mimo")),
        ("nemotron_omni", nemotron_probe_dir()),
        ("minicpmv4_7", fixture("minicpmv4_7")),
        ("deepseek_v41", fixture("deepseek_v41")),
        ("ling31-flash-1019", fixture("ling31-flash-1019")),
        ("inkling2_loop", inkling2_probe_dir()),
        ("qwen4_moe", fixture("qwen4_moe")),
        ("lfm3", lfm3_probe_dir()),
        ("nemochonk", nemochonk_probe_dir()),
    ]
    .into_iter()
    .map(|(name, path)| (name.to_string(), path, true))
    .collect();
    // the others are found; some are fixtures of other tests and no whole model, so one that does not probe is only reported
    for name in config_folders() {
        if !folders.iter().any(|(known, ..)| *known == name) {
            folders.push((name.clone(), fixture(&name), false));
        }
    }
    let mut reached = std::collections::BTreeSet::new();
    let mut refused = Vec::new();
    for (dir, path, must_probe) in folders {
        let (family, plan) = match registry.probe(&path) {
            Ok(found) => found,
            Err(e) if must_probe => panic!("{dir}: {e}"),
            Err(e) => {
                refused.push(format!("testdata/{dir}: {e}"));
                continue;
            }
        };
        reached.insert(family.id());
        assert!(
            formats.by_id(plan.chat_format).is_ok(),
            "family {} names the chat format `{}`, which the server does not register",
            family.id(),
            plan.chat_format
        );
        if dir == "qwen_flash_next" {
            assert!(plan.missing_components().is_empty(), "Flash-Next text must build");
            assert_eq!(plan.unbuilt_vision(), None, "the Flash-Next tower is built: images are served");
            assert!(family.prefix_cache(), "Flash-Next prefix hooks must be wired");
        }
    }
    let missing: Vec<_> = registry.families().iter().map(|f| f.id()).filter(|id| !reached.contains(id)).collect();
    assert!(
        missing.is_empty(),
        "no fixture reaches the families {missing:?}: add testdata/<family>/ with a config.json its probe accepts. Folders that do not \
         probe: {refused:#?}"
    );
}
