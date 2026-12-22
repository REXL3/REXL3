//! Muse-Glimmer-1.5-30B contract tests (pure Rust, no device): the config, the 417-group inventory recipe and its header
//! binding, the memory planner at both serving working points, the prefix snapshot pricing and namespace, and the rollback
//! plan. They run cleanly under `REXL3_NO_CUDA=1`.

use gb_model::families::muse_glimmer::alloc::{AllocPlan, Scratch, State, MAX_ROWS, SWA_RING_PAGES};
use gb_model::families::muse_glimmer::backend::{
    draft_ring_snapshot_bytes, kv_snapshot_bytes, namespace_of, prefix_snapshot_bytes, rollback_plan, Rollback,
};
use gb_model::families::muse_glimmer::config::{
    LayerType, MuseGlimmerConfig, ARCHITECTURE, CAUSAL_LM_ARCHITECTURE, MODEL_TYPE, TEXT_MODEL_TYPE,
};
use gb_model::families::muse_glimmer::engine::{
    draft_source, kv_ask_from, kv_mode_from_ask, plan_residency_bytes, prefix_shape, state_scratch_bytes, DraftSource, KvAsk,
    PrefixAsk, PREFIX_MARGIN_BYTES,
};
use gb_model::families::muse_glimmer::memory::{
    kv_bytes_per_token, memory_profile, prefix_snapshot_bytes as memory_prefix_snapshot_bytes, swa_passes,
    swa_ring_bytes_per_slot, KvDtype, DRAFTER_STATE_BYTES_PER_SLOT,
};
use gb_model::families::muse_glimmer::{inventory, MuseGlimmerFamily, CHAT_FORMAT, DRAFTERS, REQUIRED_COMPONENTS};
use gb_model::family::ModelFamily;
use gb_model::memory::MemoryOptions;
use gb_model::serve::ServeOptions;
use serde_json::Value;
use std::path::Path;

const CONFIG: &str = include_str!("../../../testdata/muse_glimmer/config.json");

fn real() -> MuseGlimmerConfig {
    MuseGlimmerConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap()
}

fn with_config(edit: impl FnOnce(&mut Value)) -> Result<MuseGlimmerConfig, String> {
    let mut v: Value = serde_json::from_str(CONFIG).unwrap();
    edit(&mut v);
    MuseGlimmerConfig::from_json(&v)
}

// ---------------------------------------------------------------------------------------------------------------- 1. config

#[test]
fn the_committed_config_parses_to_the_recipe_and_refuses_other_shapes_by_name() {
    let c = real();
    assert_eq!((c.hidden, c.layers, c.intermediate, c.vocab), (6656, 52, 19968, 202048));
    assert_eq!((c.heads, c.kv_heads, c.head_dim), (32, 2, 128));
    assert_eq!((c.lm_head_width(), c.q_dim(), c.kv_dim()), (202112, 4096, 256));
    assert_eq!((c.rms_norm_eps, c.post_norm_eps), (1e-5, 1e-8));
    assert_eq!(c.global_nope_layers().len(), 13);
    assert_eq!(c.sliding_window_layers().len(), 39);
    assert_eq!((c.rope_theta(0), c.rope_theta(3)), (500000.0, 0.0));
    assert_eq!((c.layer_types[0], c.layer_types[3]), (LayerType::SlidingAttention, LayerType::FullAttention));
    assert!((c.attn_scale() - 0.342_062_9).abs() < 1e-6);
    assert_eq!(
        (ARCHITECTURE, CAUSAL_LM_ARCHITECTURE, MODEL_TYPE, TEXT_MODEL_TYPE),
        ("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM", "muse_glimmer", "muse_glimmer_text")
    );

    // shape refusals: each names the key it refused
    let cases: Vec<(&str, Box<dyn FnOnce(&mut Value)>)> = vec![
        ("hidden_size", Box::new(|v| v["text_config"]["hidden_size"] = Value::from(6657))),
        ("num_hidden_layers", Box::new(|v| v["text_config"]["num_hidden_layers"] = Value::from(51))),
        ("intermediate_size", Box::new(|v| v["text_config"]["intermediate_size"] = Value::from(19967))),
        ("num_attention_heads", Box::new(|v| v["text_config"]["num_attention_heads"] = Value::from(16))),
        ("num_key_value_heads", Box::new(|v| v["text_config"]["num_key_value_heads"] = Value::from(4))),
        ("head_dim", Box::new(|v| v["text_config"]["head_dim"] = Value::from(64))),
        ("vocab_size", Box::new(|v| v["text_config"]["vocab_size"] = Value::from(202112))),
        ("rms_norm_eps", Box::new(|v| v["text_config"]["rms_norm_eps"] = Value::from(1e-6))),
        ("post_norm_eps", Box::new(|v| v["text_config"]["post_norm_eps"] = Value::from(1e-5))),
        ("qk_scale_factor", Box::new(|v| v["text_config"]["qk_scale_factor"] = Value::from(2.0))),
        ("final_logit_softcapping", Box::new(|v| v["text_config"]["final_logit_softcapping"] = Value::from(30.0))),
        ("sliding_window", Box::new(|v| v["text_config"]["sliding_window"] = Value::from(512))),
        ("sliding_window", Box::new(|v| v["text_config"]["sliding_window"] = Value::from(1024))),
        ("layer_types", Box::new(|v| v["text_config"]["layer_types"][3] = Value::from("sliding_attention"))),
        ("layer_rope_theta", Box::new(|v| v["text_config"]["layer_rope_theta"][0] = Value::from(0.0))),
        ("eos_token_id", Box::new(|v| v["text_config"]["eos_token_id"] = Value::from(1))),
        ("architectures", Box::new(|v| v["architectures"] = serde_json::json!(["Qwen3_5ForConditionalGeneration"]))),
        ("model_type", Box::new(|v| v["model_type"] = Value::from("qwen3_5"))),
        ("quant_method", Box::new(|v| v["quantization_config"]["quant_method"] = Value::from("modelopt"))),
        ("codebook", Box::new(|v| v["quantization_config"]["codebook"] = Value::from("mcg"))),
    ];
    for (key, edit) in cases {
        let e = with_config(edit).unwrap_err();
        assert!(e.contains(key), "refusal for {key}: {e}");
    }

    // the text-only causal-LM form and a pack with no quantization_config are accepted
    let mut top = serde_json::Map::new();
    for (k, x) in serde_json::from_str::<Value>(CONFIG).unwrap()["text_config"].as_object().unwrap().clone() {
        top.insert(k, x);
    }
    let mut root = Value::Object(top);
    root["architectures"] = serde_json::json!(["MuseGlimmerForCausalLM"]);
    root["model_type"] = Value::from("muse_glimmer_text");
    let c = MuseGlimmerConfig::from_json(&root).unwrap();
    assert_eq!((c.layers, c.hidden, c.vocab), (52, 6656, 202048));
    let c = with_config(|v| {
        v.as_object_mut().unwrap().remove("quantization_config");
    })
    .unwrap();
    assert_eq!(c.quant.quant_method, "exl3");
    assert_eq!(c.quant.head_bits, None);
}

// ---------------------------------------------------------------------------------------------- 2. inventory / header bind

fn dtype_size(dtype: &str) -> u64 {
    match dtype {
        "BF16" | "F16" | "I16" => 2,
        "I32" | "F32" => 4,
        _ => panic!("dtype {dtype}"),
    }
}

/// A synthetic single main shard matching `main_recipe` at `bits_twice` for every EXL3 group.
fn synthetic_main(cfg: &MuseGlimmerConfig, bits_twice: u8) -> inventory::ShardRows {
    let r = inventory::main_recipe(cfg);
    let mut rows: Vec<(String, String, Vec<usize>, u64)> = Vec::new();
    let mut plain: Vec<&inventory::Plain> = r.plain.iter().collect();
    plain.sort_by_key(|p| p.name != inventory::EMBED_WEIGHT);
    for p in plain {
        let numel: u64 = p.shape.iter().map(|&d| d as u64).product();
        rows.push((p.name.clone(), p.dtype.to_string(), p.shape.clone(), numel * dtype_size(p.dtype)));
    }
    for g in &r.groups {
        let trellis = 2 * (g.k / 16) as u64 * (g.n / 16) as u64 * 8 * bits_twice as u64;
        rows.push((format!("{}.trellis", g.name), "I16".into(), vec![g.k / 16, g.n / 16, 8 * bits_twice as usize], trellis));
        rows.push((format!("{}.mul1", g.name), "I32".into(), vec![], 4));
        rows.push((format!("{}.suh", g.name), "F16".into(), vec![g.k], 2 * g.k as u64));
        rows.push((format!("{}.svh", g.name), "F16".into(), vec![g.n], 2 * g.n as u64));
    }
    let mut off = 0u64;
    let tensors = rows
        .into_iter()
        .map(|(name, dtype, shape, bytes)| {
            let t = inventory::TensorRow { name, dtype, shape, begin: off, end: off + bytes };
            off += bytes;
            t
        })
        .collect();
    inventory::ShardRows { file: inventory::SINGLE_SHARD.into(), data_start: 64, tensors }
}

fn header_only_bytes(shard: &inventory::ShardRows) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    for t in &shard.tensors {
        header
            .insert(t.name.clone(), serde_json::json!({ "dtype": t.dtype, "shape": t.shape, "data_offsets": [t.begin, t.end] }));
    }
    let mut json = Value::Object(header).to_string().into_bytes();
    while (8 + json.len()) % 64 != 0 {
        json.push(b' ');
    }
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&json);
    bytes
}

#[test]
fn the_inventory_recipe_is_the_417_group_pack_and_the_headers_bind_to_it() {
    let c = real();
    let r = inventory::main_recipe(&c);
    assert_eq!(r.plain.len(), 210, "embed + final norm + 4 norms x 52 layers");
    assert_eq!(r.groups.len(), 417, "8 x 52 layers + lm_head");
    assert_eq!(inventory::main_tensor_count(&c), 1878, "210 + 4 x 417");
    assert_eq!(r.groups.iter().filter(|g| g.name == inventory::LM_HEAD).count(), 1);
    let head = r.groups.iter().find(|g| g.name == inventory::LM_HEAD).unwrap();
    assert_eq!((head.k, head.n), (6656, 202112), "the padded lm_head");
    let q = r.groups.iter().find(|g| g.name.ends_with("layers.0.self_attn.q_proj")).unwrap();
    assert_eq!((q.k, q.n), (6656, 4096));
    let k = r.groups.iter().find(|g| g.name.ends_with("layers.51.self_attn.k_proj")).unwrap();
    assert_eq!((k.k, k.n), (6656, 256));
    let down = r.groups.iter().find(|g| g.name.ends_with("layers.7.mlp.down_proj")).unwrap();
    assert_eq!((down.k, down.n), (19968, 6656));
    let gate = r.groups.iter().find(|g| g.name.ends_with("layers.3.self_attn.gate_proj")).unwrap();
    assert_eq!((gate.k, gate.n), (6656, 4096), "the attention output gate");

    // every valid width binds
    for twice in gb_exl3::Bits::ALL_TWICE {
        let shard = synthetic_main(&c, twice);
        assert_eq!(shard.tensors.len(), 1878);
        inventory::check_main_shards(&c, &[shard]).unwrap_or_else(|e| panic!("twice {twice}: {e:?}"));
    }

    // a missing tensor is refused by name; a stray one is refused too; a wrong shape/dtype is named
    let mut short = synthetic_main(&c, 8);
    short.tensors.retain(|t| t.name != "model.language_model.layers.6.self_attn.q_proj.svh");
    let errs = inventory::check_main_shards(&c, &[short]).unwrap_err();
    assert!(errs.iter().any(|e| e.contains("layers.6.self_attn.q_proj.svh: missing")), "{errs:?}");

    let mut stray = synthetic_main(&c, 8);
    stray.tensors.push(inventory::TensorRow {
        name: "model.visual.proj_out.weight".into(),
        dtype: "BF16".into(),
        shape: vec![1],
        begin: 0,
        end: 2,
    });
    let errs = inventory::check_main_shards(&c, &[stray]).unwrap_err();
    assert!(errs.iter().any(|e| e.contains("not part of the Muse-Glimmer recipe")), "{errs:?}");

    let mut bad = synthetic_main(&c, 8);
    bad.tensors.iter_mut().find(|t| t.name == inventory::FINAL_NORM).unwrap().dtype = "F16".into();
    let errs = inventory::check_main_shards(&c, &[bad]).unwrap_err();
    assert!(errs.iter().any(|e| e.contains("dtype F16, the recipe needs BF16")), "{errs:?}");

    // the shard header parser reads the header-only bytes back and binds
    let shard = synthetic_main(&c, 8);
    let bytes = header_only_bytes(&shard);
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let header: std::collections::BTreeMap<String, Value> = serde_json::from_slice(&bytes[8..8 + header_len as usize]).unwrap();
    let parsed = inventory::rows_from_header(inventory::SINGLE_SHARD, header_len, &header).unwrap();
    assert_eq!(parsed.data_start % inventory::TENSOR_ALIGN, 0);
    inventory::check_main(&c, &parsed).unwrap();
}

#[test]
fn the_family_probes_a_header_bound_pack_and_its_plan_is_the_muse_glimmer_plan() {
    let dir = std::env::temp_dir().join(format!("rexl3-muse-glimmer-contract-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    let cfg = real();

    // no shard yet: probe refuses by name
    let e = MuseGlimmerFamily.probe(&dir).err().expect("probed a pack with no shard");
    assert!(e.to_string().contains(inventory::SINGLE_SHARD), "{e}");

    // a header-only pack binds and probes
    let shard = synthetic_main(&cfg, 8);
    std::fs::write(dir.join(inventory::SINGLE_SHARD), header_only_bytes(&shard)).unwrap();
    let plan = MuseGlimmerFamily.probe(&dir).expect("the header-bound pack probes");
    assert_eq!(plan.family, "muse_glimmer");
    assert_eq!(plan.chat_format, CHAT_FORMAT);
    assert_eq!(plan.chat_format, "muse_glimmer");
    assert_eq!(plan.drafters, DRAFTERS.to_vec());
    assert_eq!(plan.drafters, vec!["dflash2", "copy"]);
    assert_eq!(plan.required_components, REQUIRED_COMPONENTS.to_vec());
    assert_eq!(
        plan.required_components,
        vec!["exl3_linear", "dense_mlp", "plain_residual", "dflash2", "muse_glimmer_attn", "muse_glimmer_forward"]
    );
    assert!(plan.vision.is_none());
    assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (0, 0));

    // the family's capabilities
    let f = MuseGlimmerFamily;
    assert_eq!(f.id(), "muse_glimmer");
    assert_eq!(f.architectures(), &["MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM"]);
    assert_eq!(f.model_types(), &["muse_glimmer", "muse_glimmer_text"]);
    assert!(f.prefix_cache());
    assert!(f.window_rows_adjustable());
    assert!(f.quantization_from_tensors());

    // a pack missing one tensor is refused by name
    let mut short = shard;
    short.tensors.retain(|t| t.name != inventory::EMBED_WEIGHT);
    std::fs::write(dir.join(inventory::SINGLE_SHARD), header_only_bytes(&short)).unwrap();
    let e = MuseGlimmerFamily.probe(&dir).err().expect("a pack missing the embedding probed");
    assert!(e.to_string().contains(inventory::EMBED_WEIGHT), "{e}");

    // a pack with no main shard at all (the temp dir has only a headerless file name) still reads as no shard
    std::fs::remove_file(dir.join(inventory::SINGLE_SHARD)).unwrap();
    assert!(MuseGlimmerFamily.probe(&dir).is_err());
    let _ = std::fs::remove_dir_all(&dir);
    let _ = ServeOptions::new(dir);
}

// ---------------------------------------------------------------------------------------------- 3. the memory planner

const GIB: u64 = 1 << 30;

#[test]
fn the_memory_planner_holds_the_4090_q4_and_the_gb10_bf16_working_points() {
    let c = real();
    let opts = MemoryOptions::serving_defaults();
    assert_eq!(opts.window_rows, 64);

    // KV bytes per token: BF16 13,312 B; Q4 3,536 B (0.86 GiB at 262,144 tokens)
    assert_eq!(kv_bytes_per_token(&c, KvDtype::Bf16), 13_312);
    assert_eq!(kv_bytes_per_token(&c, KvDtype::Bf16) * 262_144, 3_489_660_928);
    assert_eq!(kv_bytes_per_token(&c, KvDtype::Q4), 3_536);
    assert_eq!(kv_bytes_per_token(&c, KvDtype::Q4) * 262_144, 926_941_184);
    assert_eq!(swa_passes(&c), 39);
    assert_eq!(swa_ring_bytes_per_slot(&c), 122_683_392, "117 MiB a slot, BF16 whatever the paged dtype");

    // ---- 24 GB RTX 4090: Q4 KV, 262,144-token context, DFlash-2 attached
    let p4090 = AllocPlan::new(&c, 1, 262_144, gb_model::families::muse_glimmer::alloc::KvMode::Q4, MAX_ROWS);
    assert_eq!(p4090.max_pages, 1024);
    assert_eq!(p4090.global_kv_bytes, 13 * 2 * 1024 * 34_816);
    assert_eq!(p4090.global_kv_bytes, 926_941_184);
    assert_eq!(p4090.swa_ring_bytes, 39 * 2 * SWA_RING_PAGES as u64 * 131_072);
    assert_eq!(p4090.state_bytes, State::planned_bytes(&c, 1, 262_144, gb_model::families::muse_glimmer::alloc::KvMode::Q4));
    assert_eq!(p4090.scratch_bytes, Scratch::planned_bytes(&c, MAX_ROWS));
    let res_4090 = plan_residency_bytes(&c, 1, 262_144, gb_model::families::muse_glimmer::alloc::KvMode::Q4, MAX_ROWS, true, 0);
    assert_eq!(res_4090, p4090.state_bytes + p4090.scratch_bytes + DRAFTER_STATE_BYTES_PER_SLOT);
    assert!(res_4090 < 20 * GIB, "4090 Q4 262K + DFlash-2 residency is {res_4090} bytes (must be < 20 GiB)");
    let prof_q4 = memory_profile(&c, KvDtype::Q4, &MemoryOptions { mtp: true, ..opts }).unwrap();
    assert_eq!(prof_q4.kv_bytes_per_token(), 3_536);
    assert_eq!(prof_q4.drafter_state_bytes_per_slot(), DRAFTER_STATE_BYTES_PER_SLOT);
    assert_eq!(prof_q4.state_bytes_per_slot(), swa_ring_bytes_per_slot(&c) + DRAFTER_STATE_BYTES_PER_SLOT);
    assert!(state_scratch_bytes(&c, 1, 262_144, gb_model::families::muse_glimmer::alloc::KvMode::Q4, MAX_ROWS) < 2 * GIB);

    // ---- 121 GB GB10: BF16 KV, 262,144-token context, DFlash-2 attached, two window-sized prefix snapshots
    let snap = prefix_snapshot_bytes(&c, gb_model::families::muse_glimmer::alloc::KvMode::Bf16, 262_144, true);
    assert_eq!(snap, 13 * 2 * 1024 * 131_072 + 39 * 2 * SWA_RING_PAGES as u64 * 131_072 + 52_428_800);
    assert_eq!(snap, 3_489_660_928 + 122_683_392 + 52_428_800);
    let res_gb10 =
        plan_residency_bytes(&c, 1, 262_144, gb_model::families::muse_glimmer::alloc::KvMode::Bf16, MAX_ROWS, true, 2 * snap);
    assert!(res_gb10 < 121 * GIB, "GB10 BF16 262K + DFlash-2 + 2 snapshots residency is {res_gb10} bytes");
    assert!(res_gb10 > res_4090, "BF16 pages and two snapshots cost more than the Q4 working set");
    let prof_bf16 = memory_profile(&c, KvDtype::Bf16, &MemoryOptions { mtp: true, ..opts }).unwrap();
    assert_eq!(prof_bf16.kv_bytes_per_token(), 13_312);
    assert_eq!(prof_bf16.recurrent_layers(), 39);
    assert_eq!(prof_bf16.scratch_bytes(), Scratch::planned_bytes(&c, MAX_ROWS));

    // the KV mode choice at the 4090's room: BF16 does not fit the room a 24 GB card leaves, Q4 does
    let (need_bf16, need_q4) = (
        state_scratch_bytes(&c, 1, 262_144, gb_model::families::muse_glimmer::alloc::KvMode::Bf16, MAX_ROWS),
        state_scratch_bytes(&c, 1, 262_144, gb_model::families::muse_glimmer::alloc::KvMode::Q4, MAX_ROWS),
    );
    assert!(need_q4 < need_bf16);
    let room_q4_only = need_q4 + (need_bf16 - need_q4) / 2;
    assert_eq!(
        kv_mode_from_ask(&c, 1, 262_144, MAX_ROWS, KvAsk::Auto, room_q4_only).unwrap().0,
        gb_model::families::muse_glimmer::alloc::KvMode::Q4
    );
    assert_eq!(
        kv_mode_from_ask(&c, 1, 262_144, MAX_ROWS, KvAsk::Auto, need_bf16).unwrap().0,
        gb_model::families::muse_glimmer::alloc::KvMode::Bf16
    );
    assert_eq!(kv_ask_from(None), Ok(KvAsk::Auto));
    assert_eq!(kv_ask_from(Some("q4")), Ok(KvAsk::Q4));
    assert!(kv_ask_from(Some("int8")).is_err());
}

// --------------------------------------------------------------------------------------- 4. prefix snapshot pricing and ns

#[test]
fn prefix_snapshots_are_priced_per_kv_mode_and_draft_and_namespaced_apart() {
    use gb_model::families::muse_glimmer::alloc::KvMode;
    let c = real();
    let cap = 262_144usize;
    let pages = (cap as u64).div_ceil(256);
    assert_eq!(pages, 1024);
    let global_bf16 = 13 * 2 * pages * 131_072;
    let global_q4 = 13 * 2 * pages * 34_816;
    let swa = 39 * 2 * SWA_RING_PAGES as u64 * 131_072;
    let draft = 5 * 2 * 2560 * 8 * 128 * 2;
    assert_eq!(draft_ring_snapshot_bytes(), draft);
    assert_eq!(draft, 52_428_800, "50 MiB: the draft's whole 2560-entry ring for a slot");

    assert_eq!(kv_snapshot_bytes(&c, KvMode::Bf16, cap), global_bf16 + swa);
    assert_eq!(kv_snapshot_bytes(&c, KvMode::Q4, cap), global_q4 + swa);
    assert_eq!(prefix_snapshot_bytes(&c, KvMode::Bf16, cap, false), global_bf16 + swa);
    assert_eq!(prefix_snapshot_bytes(&c, KvMode::Q4, cap, false), global_q4 + swa);
    assert_eq!(prefix_snapshot_bytes(&c, KvMode::Bf16, cap, true), global_bf16 + swa + draft);
    assert_eq!(prefix_snapshot_bytes(&c, KvMode::Q4, cap, true), global_q4 + swa + draft);
    // the draft adds the same 50 MiB either way; Q4 shrinks only the global pages
    assert_eq!(prefix_snapshot_bytes(&c, KvMode::Bf16, cap, true) - prefix_snapshot_bytes(&c, KvMode::Bf16, cap, false), draft);
    assert_eq!(
        prefix_snapshot_bytes(&c, KvMode::Bf16, cap, false) - prefix_snapshot_bytes(&c, KvMode::Q4, cap, false),
        13 * 2 * pages * (131_072 - 34_816)
    );
    // the memory model's snapshot budget prices the 2,048-position window (41,943,040 B) rather than the 2,560-entry
    // ring the copy moves (52,428,800 B): the backend's pricing is the copy's, never smaller than the budget's
    assert_eq!(memory_prefix_snapshot_bytes(&c, KvDtype::Bf16, cap, true), global_bf16 + swa + 41_943_040);
    assert!(prefix_snapshot_bytes(&c, KvMode::Bf16, cap, true) > memory_prefix_snapshot_bytes(&c, KvDtype::Bf16, cap, true));

    // namespace: one cache's snapshots are only interchangeable with their own layout/dtype/cut size/draft setting
    let base = namespace_of(&c, KvMode::Bf16, cap, false);
    assert_eq!(base, namespace_of(&c, KvMode::Bf16, cap, false));
    assert_ne!(base, namespace_of(&c, KvMode::Q4, cap, false));
    assert_ne!(base, namespace_of(&c, KvMode::Bf16, cap, true));
    assert_ne!(base, namespace_of(&c, KvMode::Bf16, cap / 2, false));
    assert_ne!(base, namespace_of(&c, KvMode::Q4, cap, true));
    let mut other = c.clone();
    other.hidden += 1;
    assert_ne!(base, namespace_of(&other, KvMode::Bf16, cap, false));

    // prefix shape: two window snapshots fit a GB10-sized leftover, not a 1 GiB one
    let snap_bf16 = prefix_snapshot_bytes(&c, KvMode::Bf16, cap, true);
    let fit = prefix_shape(
        Some(PrefixAsk::Window),
        &c,
        KvMode::Bf16,
        true,
        cap,
        Some(2 * snap_bf16 + PREFIX_MARGIN_BYTES),
        PREFIX_MARGIN_BYTES,
    )
    .unwrap();
    assert_eq!(fit, Some((2, cap, (2 * snap_bf16) as usize)));
    assert_eq!(
        prefix_shape(Some(PrefixAsk::Window), &c, KvMode::Bf16, true, cap, Some(PREFIX_MARGIN_BYTES), PREFIX_MARGIN_BYTES)
            .unwrap(),
        None
    );
    assert_eq!(prefix_shape(None, &c, KvMode::Bf16, true, cap, None, PREFIX_MARGIN_BYTES).unwrap(), None);
    assert!(prefix_shape(Some(PrefixAsk::Mib(1)), &c, KvMode::Bf16, true, cap, None, PREFIX_MARGIN_BYTES).is_err());
    // the boot marker names the family and counts entries
    let line = gb_model::families::muse_glimmer::engine::prefix_plan_line(2, cap, 2 * snap_bf16 as usize);
    assert!(line.contains("event=muse_glimmer_prefix_plan entries=2 cap_tokens=262144"), "{line}");
    assert!(gb_model::families::muse_glimmer::engine::prefix_plan_off_line("off").contains("entries=0"));
}

// ----------------------------------------------------------------------------------------------- 5. rollback plan

#[test]
fn the_rollback_plan_accepts_keep_in_one_to_rows_and_refuses_zero_or_too_many() {
    for rows in [1usize, 2, 5, 8, 16, 128] {
        for keep in 1..=rows {
            let plan = rollback_plan(rows, keep).unwrap_or_else(|e| panic!("rows {rows} keep {keep}: {e}"));
            if keep == rows {
                assert_eq!(plan, Rollback::Keep, "rows {rows} keep {keep}");
            } else {
                assert_eq!(plan, Rollback::Truncate(keep), "rows {rows} keep {keep}");
            }
        }
        let e = rollback_plan(rows, 0).unwrap_err();
        assert!(e.contains(&format!("keeps 0 of a {rows}-row round")), "{e}");
        let e = rollback_plan(rows, rows + 1).unwrap_err();
        assert!(e.contains(&format!("keeps {} of a {rows}-row round", rows + 1)), "{e}");
    }
    // a round with no rows cannot keep anything
    assert!(rollback_plan(0, 0).is_err());
    assert!(rollback_plan(0, 1).is_err());
}

#[test]
fn the_drafter_choice_follows_the_spec_and_the_loaded_draft() {
    use gb_spec::SpecMode;
    assert_eq!(draft_source(false, SpecMode::Auto, true), DraftSource::Serial);
    assert_eq!(draft_source(true, SpecMode::Auto, true), DraftSource::Dflash2);
    assert_eq!(draft_source(true, SpecMode::Copy, true), DraftSource::Copy);
    assert_eq!(draft_source(true, SpecMode::Auto, false), DraftSource::Copy);
    assert_eq!(draft_source(true, SpecMode::Mtp, false), DraftSource::Serial);
    assert_eq!(draft_source(true, SpecMode::None, false), DraftSource::Serial);
    let _ = Path::new("/nonexistent");
}
