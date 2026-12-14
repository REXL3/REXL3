//! The Hy4 flash tensor inventory and roles against the released checkpoint's headers.
//!
//! `testdata/hy_v4_flash/source_inventory.tsv` is every tensor name, dtype and shape of the checkpoint, read from the
//! safetensors headers of its shards; `config_excerpt.json` is the subset of its `config.json` the inventory reads.
//! `REXL3_HY4_CONFIG=<path to the real config.json>` checks the real file as well.

use gb_quant::hy_v4_flash::roles::{check_source, in_first_set, source_inventory, Geometry, Role, SourceTensor, TILE};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn testdata(name: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/hy_v4_flash").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn geometry() -> Geometry {
    Geometry::from_config(&serde_json::from_str(&testdata("config_excerpt.json")).unwrap()).unwrap()
}

/// "0-2,5" -> [0, 1, 2, 5]; "-" -> no layer.
fn layers(spec: &str) -> Vec<Option<usize>> {
    if spec == "-" {
        return vec![None];
    }
    let mut out = Vec::new();
    for part in spec.split(',') {
        match part.split_once('-') {
            Some((a, b)) => out.extend((a.parse::<usize>().unwrap()..=b.parse::<usize>().unwrap()).map(Some)),
            None => out.push(Some(part.parse().unwrap())),
        }
    }
    out
}

fn expand(pattern: &str, spec: &str) -> Vec<String> {
    layers(spec).into_iter().map(|l| l.map_or(pattern.to_string(), |l| pattern.replace("{L}", &l.to_string()))).collect()
}

/// name -> (dtype, shape) of the released checkpoint.
fn checkpoint() -> BTreeMap<String, (String, Vec<usize>)> {
    let mut out = BTreeMap::new();
    for line in testdata("source_inventory.tsv").lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 4, "{line}");
        let shape: Vec<usize> = f[2].split(',').map(|d| d.parse().unwrap()).collect();
        for name in expand(f[0], f[3]) {
            assert!(out.insert(name, (f[1].to_string(), shape.clone())).is_none(), "{line}: a name twice");
        }
    }
    out
}

fn inventory() -> BTreeMap<String, SourceTensor> {
    source_inventory(&geometry()).into_iter().map(|t| (t.name.clone(), t)).collect()
}

#[test]
fn the_inventory_from_the_config_is_the_released_checkpoint() {
    let have = checkpoint();
    assert_eq!(have.len(), 1964, "the fixture is the whole checkpoint");
    let inv = source_inventory(&geometry());
    assert_eq!(inv.len(), inventory().len(), "the inventory names a tensor twice");
    let problems = check_source(&geometry(), have.iter().map(|(n, (d, s))| (n.as_str(), d.as_str(), s.as_slice())));
    assert!(problems.is_empty(), "{} difference(s), first: {:?}", problems.len(), &problems[..problems.len().min(10)]);
    assert_eq!(inv.len(), 1964);
}

#[test]
fn a_checkpoint_that_differs_is_reported_by_name() {
    let mut have = checkpoint();
    have.remove("model.layers.7.mlp.experts.down_proj");
    have.insert("model.layers.7.extra".into(), ("BF16".into(), vec![1]));
    have.get_mut("model.layers.3.self_attn.o_proj.weight").unwrap().1 = vec![3072, 8192];
    let problems = check_source(&geometry(), have.iter().map(|(n, (d, s))| (n.as_str(), d.as_str(), s.as_slice())));
    assert_eq!(problems.len(), 3, "{problems:?}");
    assert!(problems.iter().any(|p| p == "model.layers.7.mlp.experts.down_proj: missing"));
    assert!(problems.iter().any(|p| p.starts_with("model.layers.7.extra: not a tensor")));
    assert!(problems.iter().any(|p| p.starts_with("model.layers.3.self_attn.o_proj.weight: is BF16 [3072, 8192]")));
}

#[test]
fn a_config_the_inventory_cannot_read_is_refused_by_field() {
    let base: serde_json::Value = serde_json::from_str(&testdata("config_excerpt.json")).unwrap();
    let mut c = base.clone();
    c["text_config"]["layer_types"][4] = "ring_attention".into();
    assert!(Geometry::from_config(&c).unwrap_err().contains("ring_attention"));
    let mut c = base.clone();
    c["text_config"].as_object_mut().unwrap().remove("routed_expert_hidden_size");
    assert!(Geometry::from_config(&c).unwrap_err().contains("routed_expert_hidden_size"));
    let mut c = base.clone();
    c["text_config"]["n_shared_experts"] = 2.into();
    assert!(Geometry::from_config(&c).unwrap_err().contains("shared experts"));
    let mut c = base.clone();
    c["model_type"] = "hy_v3".into();
    assert!(Geometry::from_config(&c).unwrap_err().contains("hy_v3"));
    let mut c = base;
    c["text_config"]["engram_layer_ids"][0] = 43.into();
    assert!(Geometry::from_config(&c).unwrap_err().contains("engram_layer_ids"));
}

#[test]
fn every_tensor_the_format_would_hold_is_a_multiple_of_the_block() {
    let mut params: BTreeMap<&'static str, u64> = BTreeMap::new();
    for t in inventory().values() {
        let n: u64 = t.shape.iter().map(|d| *d as u64).product();
        let key = match t.role {
            Role::ExpertStack => {
                assert_eq!(t.shape.len(), 3, "{}", t.name);
                assert!(t.shape[1] % TILE == 0 && t.shape[2] % TILE == 0, "{}: {:?}", t.name, t.shape);
                "experts"
            }
            Role::Linear => {
                assert_eq!(t.shape.len(), 2, "{}", t.name);
                assert!(t.shape[0] % TILE == 0 && t.shape[1] % TILE == 0 && t.dtype == "BF16", "{}: {:?}", t.name, t.shape);
                "linear"
            }
            Role::NgramTable => "ngram",
            Role::Vocab => "vocab",
            Role::Vision => "vision",
            Role::Drafter => "drafter",
            Role::Kept => "kept",
        };
        *params.entry(key).or_default() += n;
    }
    // the parameter counts the model card and the intake state
    assert_eq!(params["experts"], 41 * 512 * (3072 * 1536 + 1536 * 1536));
    assert_eq!(params["ngram"], (164_994_380u64 + 164_999_008 + 165_004_086 + 165_008_942) * 96);
    assert_eq!(params["vocab"], 2 * 120_832 * 3072);
    assert_eq!(params.values().sum::<u64>(), 220_251_201_958);
    // the tensors that are not multiples of the block are kept, not candidates
    let inv = inventory();
    for name in [
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.5.self_attn.compressed_indexer.head_weight_projection.weight",
    ] {
        assert_eq!(inv[name].role, Role::Kept, "{name}");
    }
    assert_eq!(inv["model.layers.9.mlp.gate.weight"].role, Role::Kept, "the router is never a candidate");
}

#[test]
fn the_first_quantized_set_is_what_the_authors_own_pack_converts() {
    let inv = inventory();
    // the modules the authors' 8-bit pack leaves unconverted
    let mut kept_modules = BTreeSet::new();
    for line in testdata("authors_kept_modules.tsv").lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let (pattern, spec) = line.split_once('\t').unwrap();
        kept_modules.extend(expand(pattern, spec));
    }
    assert_eq!(kept_modules.len(), 744);
    let authors_keep = |name: &str| {
        let module = name.strip_suffix(".weight").or_else(|| name.strip_suffix(".bias")).unwrap_or(name);
        kept_modules.contains(module) || kept_modules.contains(name)
    };
    // every module they name is a tensor here
    for m in &kept_modules {
        assert!(
            inv.contains_key(m) || inv.contains_key(&format!("{m}.weight")),
            "{m}: named by the authors, not in the inventory"
        );
    }
    let (mut first, mut drafter_converted) = (0, 0);
    for t in inv.values() {
        if in_first_set(t) {
            first += 1;
            assert!(!authors_keep(&t.name), "{}: in the first set, but the authors keep it", t.name);
        } else if (t.shape.len() == 2 || t.shape.len() == 3) && !authors_keep(&t.name) {
            // what they convert and the first set does not: only the drafter's large linears (their list names linear
            // modules, so the vision tower's convolutions, which no pack converts, are not on it)
            assert_eq!(t.role, Role::Drafter, "{}: the authors convert it and the first set does not", t.name);
            drafter_converted += 1;
        }
    }
    assert_eq!(first, 2 * 41 + 3 * 41, "two expert stacks and three attention linears on each of layers 1..=41");
    assert_eq!(drafter_converted, 5 * 6, "per drafter layer: linear_gate, o_proj, q_b_proj and the three MLP linears");
    assert!(!in_first_set(&inv["model.layers.0.self_attn.o_proj.weight"]), "layer 0 stays as stored");
}

#[test]
fn the_real_config_reads_the_same_when_given() {
    let Ok(path) = std::env::var("REXL3_HY4_CONFIG") else {
        eprintln!("not run: REXL3_HY4_CONFIG is not set");
        return;
    };
    let real: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let g = Geometry::from_config(&real).unwrap();
    let a: BTreeSet<String> = source_inventory(&g).into_iter().map(|t| format!("{} {} {:?}", t.name, t.dtype, t.shape)).collect();
    let b: BTreeSet<String> =
        source_inventory(&geometry()).into_iter().map(|t| format!("{} {} {:?}", t.name, t.dtype, t.shape)).collect();
    assert_eq!(a, b);
}
