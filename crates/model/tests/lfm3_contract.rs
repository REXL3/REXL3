//! LFM3-1.7B / LFM3-VL-2B (`docs/models/lfm3/INTERFACES.md`) integration contract: the family through the shipped registry
//! on header-only packs built from the real committed configs, the tied-head refusal, the full-context memory budgets, the
//! DFlash2 geometry against the real drafter metadata, and the capabilities / pack-layout contract. Pure Rust, no device.

use gb_model::capabilities;
use gb_model::draft::{config_mismatches, structural_check, tensor_mismatches, DraftGeom};
use gb_model::families::lfm3::{config::Lfm3Config, inventory, plan_for};
use gb_model::family::Registry;
use gb_model::memory::MemoryOptions;
use gb_model::pack::Pack;
use gb_model::pack_layout;
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};

const CONFIG: &str = include_str!("../../../testdata/lfm3/config.json");
const VL_CONFIG: &str = include_str!("../../../testdata/lfm3/config_vl.json");
const DFLASH2_CONFIG: &str = include_str!("../../../testdata/lfm3/dflash2_config.json");
const DFLASH2_VL_CONFIG: &str = include_str!("../../../testdata/lfm3/dflash2_vl_config.json");
const DFLASH2_HEADER: &str = include_str!("../../../testdata/lfm3/dflash2_header.json");

const GIB: u64 = 1 << 30;

/// The upstream fixture in the pack form the loader takes: `tie_word_embeddings: false` (top level and `text_config` for
/// VL) and `quantization_config: {"quant_method": "exl3"}` (INTERFACES.md §3.6).
fn pack_form(text: &str) -> Value {
    let mut v: Value = serde_json::from_str(text).unwrap();
    v["tie_word_embeddings"] = Value::Bool(false);
    if let Some(t) = v.get_mut("text_config").filter(|t| t.is_object()) {
        t["tie_word_embeddings"] = Value::Bool(false);
    }
    v["quantization_config"] = json!({"quant_method": "exl3"});
    v
}

fn dir_with(tag: &str, config: &Value) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-lfm3-contract-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    dir
}

/// Write a header-only `model.safetensors` for `cfg`'s recipe, laid out the way the pack layout lays a pack out: the
/// embedding first at data offset 0, then the other plain tensors, then each EXL3 group's four parts in `suh | svh | mul1 |
/// trellis` order, with the JSON header padded so the data section starts on a 64-byte boundary. No payload is written: the
/// file is sparse and only its header is ever read by the probe.
fn write_header_pack(dir: &Path, cfg: &Lfm3Config) {
    let r = inventory::main_recipe(cfg);
    let mut plain: Vec<_> = r.plain.iter().collect();
    plain.sort_by_key(|p| !p.name.ends_with("embed_tokens.weight"));
    let mut header = serde_json::Map::new();
    let mut off = 0u64;
    let mut put = |name: String, dtype: &str, shape: Vec<usize>, bytes: u64| {
        header.insert(name, json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + bytes]}));
        off += bytes;
    };
    let dtype_size = |d: &str| -> u64 {
        match d {
            "BF16" | "F16" | "I16" => 2,
            "F32" | "I32" => 4,
            other => panic!("dtype {other} is not in the LFM3 recipe"),
        }
    };
    for p in plain {
        let numel: u64 = p.shape.iter().map(|&d| d as u64).product();
        put(p.name.clone(), p.dtype, p.shape.clone(), numel * dtype_size(p.dtype));
    }
    for g in &r.groups {
        let (k, n) = (g.k, g.n);
        let words = 16 * 8; // the trellis' last dimension at K = 8
        put(format!("{}.suh", g.name), "F16", vec![k], 2 * k as u64);
        put(format!("{}.svh", g.name), "F16", vec![n], 2 * n as u64);
        put(format!("{}.mul1", g.name), "I32", vec![], 4);
        put(
            format!("{}.trellis", g.name),
            "I16",
            vec![k / 16, n / 16, words],
            2 * (k / 16) as u64 * (n / 16) as u64 * words as u64,
        );
    }
    let mut json = Value::Object(header).to_string().into_bytes();
    while (8 + json.len()) % 64 != 0 {
        json.push(b' ');
    }
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&json);
    let data_start = bytes.len() as u64;
    let mut f = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(dir.join("model.safetensors")).unwrap();
    f.write_all(&bytes).unwrap();
    f.set_len(data_start + off).unwrap();
}

fn header_pack(tag: &str, config: &Value, cfg: &Lfm3Config) -> PathBuf {
    let dir = dir_with(tag, config);
    write_header_pack(&dir, cfg);
    dir
}

#[test]
fn the_registry_probes_the_real_lfm3_text_pack() {
    let cfg_json = pack_form(CONFIG);
    let cfg = Lfm3Config::from_json(&cfg_json).unwrap();
    let dir = header_pack("text", &cfg_json, &cfg);
    let (family, plan) = Registry::global().probe(&dir).expect("the header-only text pack probes");
    assert_eq!(family.id(), "lfm3");
    assert_eq!(plan.family, "lfm3");
    assert!(plan.missing_components().is_empty(), "{:?}", plan.missing_components());
    assert_eq!(plan.chat_format, "lfm3");
    assert_eq!(plan.drafters, vec!["dflash2", "copy"]);
    assert!(family.prefix_cache(), "the LFM3 backend snapshots and restores its KV, rings and conv state");
    assert_eq!(plan.vision, None, "the text checkpoint has no vision tower");
    assert_eq!(plan.required_components, vec!["exl3_linear", "lfm3_forward", "lfm3_conv7", "lfm3_gqa_gated", "lfm3_tree_verify"]);
    assert_eq!(plan.unbuilt_vision(), None);

    // the recipe census: 143 EXL3 groups (142 body + lm_head), 144 plain BF16 text tensors, 716 pack tensors
    let r = inventory::main_recipe(&cfg);
    assert_eq!(r.groups.len(), 143);
    assert_eq!(r.plain.len(), 144);
    assert_eq!(r.tensor_count(), 716);
    assert!(r.groups.iter().all(|g| g.k % 128 == 0 && g.n % 128 == 0), "every EXL3 group is 128-aligned on both axes");
    assert_eq!(r.groups.iter().filter(|g| g.name == "lm_head").count(), 1);
    let shards = inventory::read_main(&dir).unwrap();
    assert_eq!(shards.len(), 1);
    assert_eq!(shards[0].file, "model.safetensors");
    assert_eq!(shards[0].tensors.len(), 716);
    assert_eq!(shards[0].tensors.iter().map(|t| t.bytes()).sum::<u64>(), 2_256_111_676);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_registry_probes_the_real_lfm3_vl_pack() {
    let cfg_json = pack_form(VL_CONFIG);
    let cfg = Lfm3Config::from_json(&cfg_json).unwrap();
    let dir = header_pack("vl", &cfg_json, &cfg);
    let (family, plan) = Registry::global().probe(&dir).expect("the header-only VL pack probes");
    assert_eq!(family.id(), "lfm3");
    assert_eq!(plan.family, "lfm3");
    assert!(plan.missing_components().is_empty(), "{:?}", plan.missing_components());
    assert_eq!(plan.chat_format, "lfm3");
    assert_eq!(plan.drafters, vec!["dflash2", "copy"]);
    assert!(family.prefix_cache());
    let v = plan.vision.as_ref().expect("the VL plan carries a vision spec");
    assert_eq!(v.tower, "vision_lfm3");
    assert_eq!((v.patch_size, v.merge_size, v.temporal_patch_size, v.out_hidden), (16, 2, 2, 2048));
    assert_eq!(v.image_token_id, 125_030);
    assert_eq!(v.max_image_tokens, 4096);
    assert!(plan.required_components.contains(&"vision_lfm3"));
    assert_eq!(plan.required_components.len(), 6);
    assert_eq!(plan.unbuilt_vision(), None, "vision_lfm3 is in BUILT_COMPONENTS");

    // 143 EXL3 groups + 144 plain BF16 text tensors + 132 vision tower + 6 projector = 854 pack tensors
    let r = inventory::main_recipe(&cfg);
    assert_eq!(r.groups.len(), 143);
    assert_eq!(r.plain.len(), 282);
    assert_eq!(r.tensor_count(), 854);
    let vision_plain = r.plain.iter().filter(|p| p.name.starts_with("model.vision_tower.")).count();
    let projector_plain = r.plain.iter().filter(|p| p.name.starts_with("model.multi_modal_projector.")).count();
    assert_eq!((vision_plain, projector_plain), (132, 6));
    assert!(r
        .plain
        .iter()
        .filter(|p| p.name.starts_with("model.vision_tower.") || p.name.starts_with("model.multi_modal_projector."))
        .all(|p| p.dtype == "BF16"));
    let shards = inventory::read_main(&dir).unwrap();
    assert_eq!(shards[0].tensors.len(), 854);
    assert_eq!(shards[0].tensors.iter().map(|t| t.bytes()).sum::<u64>(), 2_634_872_380);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_tied_head_config_is_refused_by_the_probe() {
    let untied = pack_form(CONFIG);
    let cfg = Lfm3Config::from_json(&untied).unwrap();
    let mut tied = untied.clone();
    tied["tie_word_embeddings"] = Value::Bool(true);
    let dir = header_pack("tied-text", &tied, &cfg);
    let e = Registry::global().probe(&dir).err().expect("a tied head is refused").to_string();
    assert!(e.contains("tie_word_embeddings true"), "{e}");
    assert!(e.contains("lm_head"), "{e}");
    std::fs::remove_dir_all(dir).unwrap();

    // the VL pack ties in `text_config`: refused there too, and the upstream fixture itself (no pack untie) is refused
    let untied_vl = pack_form(VL_CONFIG);
    let cfg_vl = Lfm3Config::from_json(&untied_vl).unwrap();
    let mut tied_vl = untied_vl.clone();
    tied_vl["text_config"]["tie_word_embeddings"] = Value::Bool(true);
    let dir = header_pack("tied-vl", &tied_vl, &cfg_vl);
    let e = Registry::global().probe(&dir).err().expect("a tied VL text_config is refused").to_string();
    assert!(e.contains("tie_word_embeddings true"), "{e}");
    std::fs::remove_dir_all(dir).unwrap();
    let raw: Value = serde_json::from_str(CONFIG).unwrap();
    let e = Lfm3Config::from_json(&raw).expect_err("the upstream text fixture still ties its head").to_string();
    assert!(e.contains("tie_word_embeddings true"), "{e}");
    let raw_vl: Value = serde_json::from_str(VL_CONFIG).unwrap();
    let e = Lfm3Config::from_json(&raw_vl).expect_err("the upstream VL fixture still ties its head").to_string();
    assert!(e.contains("tie_word_embeddings true"), "{e}");
}

#[test]
fn the_memory_source_full_context_budgets_match_the_interface_contract() {
    let opts = MemoryOptions::serving_defaults();
    assert_eq!(opts.max_context, 262_144);

    let cfg = Lfm3Config::from_json(&pack_form(CONFIG)).unwrap();
    let plan = plan_for(Path::new("."), cfg.clone());
    let p = plan.memory_profile(&opts).unwrap();
    assert_eq!(p.family(), "lfm3");
    assert_eq!(p.shape().page_tokens, 256);
    assert_eq!(p.kv_bytes_per_token(), 12_288);
    assert_eq!(p.kv_bytes_per_token(), 6 * 2 * 4 * 128 * 2, "6 full layers x 2 (K,V) x 4 KV heads x 128 dims x 2 B");
    assert_eq!(p.kv_page_bytes(), 3_145_728);
    assert_eq!(p.kv_page_bytes(), 256 * 12_288);
    assert_eq!(p.state_bytes_per_seq(), 5_562_368);
    assert_eq!(p.state_bytes_per_seq(), 5 * 512 * 2 * 4 * 128 * 2 + 13 * 6 * 2048 * 2, "5 SWA rings + 13 conv states");
    assert_eq!(p.state_bytes_per_slot(), 5_562_368, "no draft ring without the drafter");
    assert_eq!(p.recurrent_layers(), 18);
    assert_eq!(p.activation_floor(), 5 * GIB);
    assert!(p.vision().is_none(), "the text pack prices no tower even with vision options on");
    // INTERFACES.md §7.4(5): per-token growth 12,288 B = 3 GiB at the 262,144-token full context
    assert_eq!(p.kv_bytes_per_token() * 262_144, 3 * GIB);
    assert_eq!(p.kv_bytes_per_token() * cfg.max_position_embeddings as u64, 3 * GIB);
    // the DFlash2 draft context ring is a per-slot add-on when drafting is on: the draft's full 32,768-token trained
    // context plus its 512-position rollback margin (33,280 ring positions), 5 layers x 2 x 4 x 128 x 2 B
    let draft = plan.memory_profile(&MemoryOptions { mtp: true, ..opts }).unwrap();
    assert_eq!(draft.drafter_state_bytes_per_slot(), 340_787_200);
    assert_eq!(draft.drafter_state_bytes_per_slot(), 5 * 2 * 33_280 * 4 * 128 * 2);
    assert_eq!(draft.drafter_state_bytes_per_slot(), 5 * 2 * DraftGeom::LFM3_1_7B.ctx_cap() as u64 * 4 * 128 * 2);
    assert_eq!(draft.state_bytes_per_slot(), p.state_bytes_per_slot() + 340_787_200);
    assert_eq!(draft.kv_bytes_per_token(), p.kv_bytes_per_token());

    let cfg_vl = Lfm3Config::from_json(&pack_form(VL_CONFIG)).unwrap();
    let plan_vl = plan_for(Path::new("."), cfg_vl.clone());
    let p_vl = plan_vl.memory_profile(&opts).unwrap();
    assert_eq!(p_vl.family(), "lfm3");
    assert_eq!(p_vl.kv_bytes_per_token(), 12_288);
    assert_eq!(p_vl.kv_bytes_per_token() * 128_000, 1_572_864_000, "the VL trunk's 128,000-token full context");
    assert_eq!(p_vl.kv_bytes_per_token() * cfg_vl.max_position_embeddings as u64, 1_572_864_000);
    assert_eq!(p_vl.state_bytes_per_seq(), 5_562_368);
    let v = p_vl.vision().expect("the VL pack prices its tower and projector");
    assert_eq!(v.weight_bytes, Some(378_760_704));
    assert_eq!(v.weight_bytes, Some(328_412_672 + 50_348_032));
    assert_eq!(v.feature_bytes_per_image, 4096 * 2048 * 2);
    assert_eq!(v.encoder_scratch_bytes, 4096 * 4 * 29_696, "16,384 patch rows x 29,696 B (vision::Scratch::bytes)");
    assert_eq!(v.encoder_scratch_bytes, 486_539_264);
    let text_only = plan_vl.memory_profile(&MemoryOptions { vision: None, ..opts }).unwrap();
    assert!(text_only.vision().is_none());
}

#[test]
fn the_dflash2_geometry_matches_the_real_lfm3_drafter_metadata() {
    let g = DraftGeom::LFM3_1_7B;
    assert!(DraftGeom::KNOWN.contains(&g), "LFM3_1_7B is one of the structural check's known geometries");
    assert_eq!(g.name, "lfm3-1.7b");
    assert_eq!(g.arch, "DFlash2DraftLfm3");
    assert_eq!((g.hidden, g.intermediate, g.q_heads, g.kv_heads), (2048, 6144, 16, 4));
    assert_eq!((g.vocab, g.tap_layers), (128_000, [2, 6, 10, 18, 22]));
    assert_eq!((g.mask_token, g.block_size, g.drafts()), (124_893, 16, 15));
    assert!((g.eps - 1e-5).abs() < 1e-9 && g.rope_theta == 1e6);
    assert!(!g.rope_neox, "GPT-J interleaved pairing, not NeoX split-half");
    assert_eq!(g.sliding_window, None, "no sliding window: the full trained context");
    assert_eq!((g.ctx_window(), g.ctx_cap()), (DraftGeom::FULL_CONTEXT, DraftGeom::FULL_CONTEXT + 512));
    assert!(!g.config_causal && !g.block_causal, "LFM3 DFlash2 uses bidirectional in-block diffusion attention");
    assert_eq!(g.taps(), &[2, 6, 10, 18, 22]);

    let text_cfg: Value = serde_json::from_str(DFLASH2_CONFIG).unwrap();
    let vl_cfg: Value = serde_json::from_str(DFLASH2_VL_CONFIG).unwrap();
    for (name, cfg) in [("text", &text_cfg), ("vl", &vl_cfg)] {
        let bad = config_mismatches(cfg, &g);
        assert!(bad.is_empty(), "{name} config against LFM3_1_7B: {bad:?}");
        // the LFM3 geometry is not one of the older drafts
        assert!(!config_mismatches(cfg, &DraftGeom::QWEN38).is_empty(), "{name}");
        assert!(!config_mismatches(cfg, &DraftGeom::QWEN4_MOE).is_empty(), "{name}");
    }

    // the published 81-tensor drafter header: every loader tensor present with its shape and dtype
    let header: Value = serde_json::from_str(DFLASH2_HEADER).unwrap();
    let mut ck = gb_exl3::checkpoint::Checkpoint::default();
    ck.config = text_cfg.clone();
    for (tname, meta) in header.as_object().unwrap() {
        let dtype = meta["dtype"].as_str().unwrap().to_string();
        let shape: Vec<usize> = meta["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let off = meta["data_offsets"].as_array().unwrap();
        let offsets = (off[0].as_u64().unwrap(), off[1].as_u64().unwrap());
        ck.plain.insert(tname.clone(), gb_exl3::checkpoint::Entry { file: "model.safetensors".into(), dtype, shape, offsets });
    }
    let pack = Pack { ck };
    let bad = tensor_mismatches(&pack, &g);
    assert!(bad.is_empty(), "LFM3 header tensors against LFM3_1_7B: {bad:?}");
    assert_eq!(pack.ck.plain.len(), 81);

    // the target config selects the LFM3 geometry among KNOWN
    let target: Value = serde_json::from_str(CONFIG).unwrap();
    assert_eq!(structural_check(&pack, &target).unwrap().name, "lfm3-1.7b");
    // and the VL target config selects the same geometry (same trunk geometry)
    let target_vl: Value = serde_json::from_str(VL_CONFIG).unwrap();
    assert_eq!(structural_check(&pack, &target_vl).unwrap().name, "lfm3-1.7b");
}

#[test]
fn the_capabilities_and_pack_layout_declarations_match_the_family() {
    // ---- capabilities
    let c = capabilities::family("lfm3").expect("lfm3 has a capability description");
    assert_eq!(c.family, "lfm3");
    assert!(c.servable);
    assert_eq!(c.reason, None);
    assert_eq!(c.block, capabilities::BLOCK);
    let role = |name: &str| c.roles.iter().find(|(r, _)| *r == name).unwrap_or_else(|| panic!("role {name}")).1.clone();
    for name in ["attention", "mlp", "head"] {
        let m = role(name);
        assert_eq!(m.widths, capabilities::all_widths(), "{name}: every stored width including the half widths");
    }
    // the attention role also carries the plain BF16 attention output gate (`self_attn.gate_proj`) and the plain BF16
    // depthwise short-conv taps (`conv.conv`), which `pack_layout` puts in `attention`: quantized or stored
    assert!(role("attention").keep_precision, "printed BF16 gate_proj and conv.conv stay in `attention`");
    assert!(!role("mlp").keep_precision && !role("head").keep_precision);
    for name in ["embed", "norm", "vision"] {
        let m = role(name);
        assert!(m.widths.is_empty() && m.keep_precision, "{name}: stored as it is");
    }
    assert_eq!(c.capture.route, capabilities::CaptureRoute::None, "no calibration teacher in this build");
    let doc = c.to_json();
    assert_eq!(doc["schema"], capabilities::SCHEMA);
    assert_eq!(doc["sha256"], json!(c.sha256()));

    // ---- pack layout: the upstream fixture (tied head) and the pack form declare the same layout
    let text_src = dir_with("layout-text-source", &serde_json::from_str::<Value>(CONFIG).unwrap());
    let text_pack = dir_with("layout-text-pack", &pack_form(CONFIG));
    let vl_src = dir_with("layout-vl-source", &serde_json::from_str::<Value>(VL_CONFIG).unwrap());
    let vl_pack = dir_with("layout-vl-pack", &pack_form(VL_CONFIG));

    let lt = pack_layout::for_model(&text_src).expect("the text source config declares a layout");
    assert_eq!((lt.family, lt.counts()), ("lfm3", (143, 144)));
    assert_eq!(lt.to_json()["counts"], json!({"exl3": 143, "stored": 144, "pack_tensors": 716}));
    assert_eq!(lt.sha256(), pack_layout::for_model(&text_pack).unwrap().sha256(), "source and pack layouts agree");
    let t = lt.tensors_at(8);
    assert_eq!(t.len(), 716);
    assert_eq!(lt.check(&t).0, Vec::<String>::new());
    assert!(t.contains_key("lm_head.trellis") && t.contains_key("model.embed_tokens.weight"));
    assert_eq!(t["model.embed_tokens.weight"], ("BF16".to_string(), vec![128_000, 2048]));

    let lv = pack_layout::for_model(&vl_src).expect("the VL source config declares a layout");
    assert_eq!((lv.family, lv.counts()), ("lfm3", (143, 282)));
    assert_eq!(lv.to_json()["counts"], json!({"exl3": 143, "stored": 282, "pack_tensors": 854}));
    assert_eq!(lv.sha256(), pack_layout::for_model(&vl_pack).unwrap().sha256(), "source and pack layouts agree");
    let tv = lv.tensors_at(8);
    assert_eq!(tv.len(), 854);
    assert_eq!(lv.check(&tv).0, Vec::<String>::new());
    assert!(tv.contains_key("lm_head.trellis") && tv.contains_key("model.language_model.embed_tokens.weight"));
    assert!(
        tv.contains_key("model.vision_tower.patchifier.weight") && tv.contains_key("model.multi_modal_projector.linear_1.weight")
    );
    assert_eq!(tv["model.vision_tower.patchifier.weight"], ("BF16".to_string(), vec![1024, 1536]));
    assert_eq!(tv["model.vision_tower.layers.0.conv.spatial_conv.weight"], ("BF16".to_string(), vec![1024, 1, 3, 3]));

    // every declared EXL3 linear is 128-aligned, and every role the capabilities declare is a role of the layout of at least one
    // of the two checkpoints (the text pack has no vision tensors; the VL pack does)
    let mut all_roles: std::collections::BTreeSet<String> = Default::default();
    for l in [&lt, &lv] {
        let doc = l.to_json();
        for e in doc["tensors"].as_array().unwrap() {
            if e["kind"] == "exl3" {
                let (k, n) = (e["k"].as_u64().unwrap(), e["n"].as_u64().unwrap());
                assert!(k % 128 == 0 && n % 128 == 0, "{e}");
            }
            if let Some(role) = e["role"].as_str() {
                all_roles.insert(role.to_string());
            }
        }
    }
    for (name, _) in &c.roles {
        assert!(all_roles.contains(*name), "capability role `{name}` appears in the layouts' roles {all_roles:?}");
    }
    for d in [text_src, text_pack, vl_src, vl_pack] {
        std::fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn the_king_path_layout_counts_are_exact() {
    // a focused guard on the on-disk file sizes the layout implies at K=8, matching INTERFACES.md §4
    let cfg = Lfm3Config::from_json(&pack_form(CONFIG)).unwrap();
    assert_eq!(inventory::pack_payload_bytes(&cfg, 8), 2_256_111_676);
    assert_eq!(inventory::vision_pack_bytes(&cfg), 0);
    let cfg_vl = Lfm3Config::from_json(&pack_form(VL_CONFIG)).unwrap();
    assert_eq!(inventory::pack_payload_bytes(&cfg_vl, 8), 2_634_872_380);
    assert_eq!(inventory::vision_pack_bytes(&cfg_vl), 378_760_704);
}
