//! MiniCPM5 quantization smartness: encode tuning in the resumable encoder description/fingerprint without breaking
//! manifest resume, upstream `--cold pooled` preservation on routed experts, the SAGE stats adapter's qmap naming and
//! head capture, and DSpark pack-layout recognition. Everything is synthetic and CPU-only; no model weights or GPU are
//! needed.

use gb_model::pack_layout::{for_model, Rule};
use gb_quant::advanced::family::{adapter_for, RecipeNeeds};
use gb_quant::advanced::stats::{inventory as stat_inventory, read_captures};
use gb_quant::alloc::Allocation;
use gb_quant::encode_model::{part_paths, Cold, Encoded, Encoder, Missing, Settings, Stat, StatRef, Weight};
use gb_quant::hy_v4_flash::coverage::ColdPolicy;
use gb_quant::inventory::{Inventory, LinearSpec, Unit, SCHEMA};
use gb_quant::pack::{write_safetensors, Part};
use gb_quant::source::Source;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

fn tmp(tag: &str) -> PathBuf {
    let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("rexl3-minicpm5-smart-quant-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn bf16(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

fn linear(key: &str, inputs: usize, outputs: usize) -> LinearSpec {
    LinearSpec { key: key.into(), inputs, outputs, role: "expert".into() }
}

/// Two routed experts: hidden 128, expert width 256. The weight values are exact one-quarter increments, so BF16 carries
/// them exactly; the statistic, not the rounding, is what this test measures.
fn toy_model() -> (PathBuf, Inventory) {
    let d = tmp("model");
    let model = d.join("model");
    std::fs::create_dir_all(&model).unwrap();
    let val =
        |seed: f32, n: usize| -> Vec<f32> { (0..n).map(|i| ((i as f32 * 0.37 + seed).sin() * 4.0).round() / 4.0).collect() };
    let mut parts = Vec::new();
    for (key, inputs, outputs, seed) in [
        ("model.layers.1.mlp.experts.0.gate_proj", 128, 256, 1.0),
        ("model.layers.1.mlp.experts.0.up_proj", 128, 256, 2.0),
        ("model.layers.1.mlp.experts.0.down_proj", 256, 128, 3.0),
        ("model.layers.1.mlp.experts.1.gate_proj", 128, 256, 4.0),
        ("model.layers.1.mlp.experts.1.up_proj", 128, 256, 5.0),
        ("model.layers.1.mlp.experts.1.down_proj", 256, 128, 6.0),
    ] {
        parts.push(Part {
            name: format!("{key}.weight"),
            dtype: "BF16",
            shape: vec![outputs, inputs],
            bytes: bf16(&val(seed, inputs * outputs)),
        });
    }
    write_safetensors(&model.join("model.safetensors"), &parts, None).unwrap();
    std::fs::write(model.join("config.json"), r#"{"model_type":"minicpm5_moe"}"#).unwrap();

    let inv = Inventory {
        schema: SCHEMA.into(),
        model_type: "minicpm5_moe".into(),
        architecture: None,
        units: vec![Unit::Routed {
            name: "model.layers.1.mlp.experts".into(),
            input: "model.layers.1.mlp.input".into(),
            experts: vec![
                [
                    linear("model.layers.1.mlp.experts.0.gate_proj", 128, 256),
                    linear("model.layers.1.mlp.experts.0.up_proj", 128, 256),
                    linear("model.layers.1.mlp.experts.0.down_proj", 256, 128),
                ],
                [
                    linear("model.layers.1.mlp.experts.1.gate_proj", 128, 256),
                    linear("model.layers.1.mlp.experts.1.up_proj", 128, 256),
                    linear("model.layers.1.mlp.experts.1.down_proj", 256, 128),
                ],
            ],
        }],
        sources: BTreeMap::new(),
        padded: BTreeMap::new(),
        block_scaled: BTreeMap::new(),
        stored: vec![],
        unassigned: vec![],
        tensors: 6,
        source_bytes: 0,
        quantized_params: 6 * 128 * 256,
    };
    (model, inv)
}

fn diag(k: usize, scale: f32) -> Vec<f32> {
    let mut h = vec![0.01f32; k * k];
    for i in 0..k {
        h[i * k + i] = scale;
    }
    h
}

/// The MiniCPM5 capture naming contract: warm expert 0 (300 rows) and cold expert 1 down_proj (20 rows, warm 128-row
/// input). Pooled down rows = 320 >= 256 floor, so upstream `--cold pooled` pools expert 1's down_proj only.
fn toy_capture(root: &Path, expert1_input_rows: u64, expert0_mid_rows: u64) -> PathBuf {
    let cap = root.join("capture");
    let m2 = cap.join("m2");
    std::fs::create_dir_all(&m2).unwrap();
    let parts = vec![
        Part::f32("model.layers.1.mlp.input".into(), vec![128, 128], &diag(128, 10.0)),
        Part::f32("model.layers.1.mlp.experts.0.input".into(), vec![128, 128], &diag(128, 2.0)),
        Part::f32("model.layers.1.mlp.experts.0.mid".into(), vec![256, 256], &diag(256, 3.0)),
        Part::f32("model.layers.1.mlp.experts.1.input".into(), vec![128, 128], &diag(128, 2.0)),
        Part::f32("model.layers.1.mlp.experts.1.mid".into(), vec![256, 256], &diag(256, 4.0)),
    ];
    write_safetensors(&m2.join("hessians.safetensors"), &parts, None).unwrap();
    let doc = json!({
        "module": 2,
        "prefix": "reference",
        "route": "generic",
        "qmaps": {
            "model.layers.1.mlp.input": {"count": 1024, "dropped": 0, "k": 128},
            "model.layers.1.mlp.experts.0.input": {"count": 300, "dropped": 0, "k": 128},
            "model.layers.1.mlp.experts.0.mid": {"count": expert0_mid_rows, "dropped": 0, "k": 256},
            "model.layers.1.mlp.experts.1.input": {"count": expert1_input_rows, "dropped": 0, "k": 128},
            "model.layers.1.mlp.experts.1.mid": {"count": 20, "dropped": 0, "k": 256}
        },
        "routing_counts": [300, 20],
        "readers": {
            "model.layers.1.mlp.input": [],
            "model.layers.1.mlp.experts.0.input": ["model.layers.1.mlp.experts.0.gate_proj", "model.layers.1.mlp.experts.0.up_proj"],
            "model.layers.1.mlp.experts.0.mid": ["model.layers.1.mlp.experts.0.down_proj"],
            "model.layers.1.mlp.experts.1.input": ["model.layers.1.mlp.experts.1.gate_proj", "model.layers.1.mlp.experts.1.up_proj"],
            "model.layers.1.mlp.experts.1.mid": ["model.layers.1.mlp.experts.1.down_proj"]
        }
    });
    std::fs::write(m2.join("capture.json"), doc.to_string()).unwrap();
    cap
}

/// A host encoder that records the exact statistic matrices it is asked to prepare and exposes the encode tuning it
/// was configured with, so the fingerprint/manifest path is observable without a GPU.
struct HostEncoder {
    prepared: BTreeMap<String, (u64, Vec<f32>)>,
    sigma_reg: f64,
    refit_guard: bool,
}

impl Encoder for HostEncoder {
    type Prepared = String;

    fn configure(&mut self, s: &Settings) {
        self.sigma_reg = s.sigma_reg;
        self.refit_guard = s.refit_guard;
    }

    fn prepare(&mut self, label: &str, stat: &Stat, _bits: f64) -> Result<String, String> {
        self.prepared.insert(label.into(), (stat.rows, stat.h_sum.clone().unwrap_or_default()));
        Ok(label.into())
    }

    fn encode_batch(&mut self, _prep: &String, items: &[(&str, &Weight)], bits: f64) -> Result<Vec<Encoded>, String> {
        let b = gb_quant::core::bits_of(bits).unwrap();
        Ok(items
            .iter()
            .map(|(_, w)| Encoded {
                bits: b,
                suh: vec![0x3c00; w.k],
                svh: vec![0x3c00; w.n],
                trellis: vec![0; (w.k / 16) * (w.n / 16) * b.tile_words()],
                proxy_err: Some(0.0),
            })
            .collect())
    }

    fn describe(&self) -> Value {
        json!({"encoder": "host-test", "sigma_reg": self.sigma_reg, "refit_guard": self.refit_guard})
    }
}

fn settings() -> Settings {
    Settings { floor: None, cold: Cold::Pooled, missing: Missing::Refuse, limit: None, sigma_reg: 0.125, refit_guard: true }
}

#[test]
fn cold_pooled_keeps_upstream_rules_and_encoder_tuning_stays_out_of_settings_json() {
    let (model, inv) = toy_model();
    let root = model.parent().unwrap();
    let cap = toy_capture(root, 128, 300);
    let out = root.join("out");
    let src = Source::open(&model).unwrap();
    let alloc = Allocation::uniform(&inv, &gb_quant::alloc::parse_widths("expert=3").unwrap()).unwrap();
    let s = settings();
    let plan = gb_quant::encode_model::plan(&src, &inv, "sha256:test-inventory", &alloc, Some(&cap), &s).unwrap();

    let down = plan.tasks.iter().find(|t| t.key.ends_with("experts.1.down_proj")).unwrap();
    assert_eq!(
        down.stat,
        StatRef::Pooled {
            module: 2,
            qmaps: vec!["model.layers.1.mlp.experts.0.mid".into(), "model.layers.1.mlp.experts.1.mid".into()],
            rows: 320,
        }
    );

    let mut enc = HostEncoder { prepared: BTreeMap::new(), sigma_reg: 0.0, refit_guard: false };
    let summary = gb_quant::encode_model::run(&src, &plan, Some(&cap), &out, &s, &mut enc).unwrap();
    assert_eq!(summary.encoded, 6);

    let mid = enc.prepared.get("pooled:model.layers.1.mlp.experts.0.mid").expect("pooled down statistic");
    assert_eq!(mid.0, 320);
    assert!((mid.1[0] - 7.0).abs() < 1e-6, "pooled diagonal {}", mid.1[0]);

    let rec: Value = serde_json::from_str(&std::fs::read_to_string(part_paths(&out, &down.key).1).unwrap()).unwrap();
    assert_eq!(rec["statistic"]["kind"], "pooled");
    assert_eq!(rec["encoder"]["sigma_reg"], 0.125);
    assert_eq!(rec["encoder"]["refit_guard"], true);

    // Manifest `settings` keeps the three legacy keys so pre-existing encode folders remain resumable.
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(out.join("encode.json")).unwrap()).unwrap();
    assert_eq!(manifest["settings"], json!({"floor": "input width", "cold": "pooled", "missing_statistic": "refuse"}));
    assert_eq!(manifest["encoder"]["sigma_reg"], 0.125);
    assert_eq!(manifest["encoder"]["refit_guard"], true);

    // The encoder settings are inside the part fingerprint: a different sigma or guard is not interchangeable work.
    let fp = gb_quant::encode_model::Plan::fingerprint(down, &enc.describe());
    let mut other = HostEncoder { prepared: BTreeMap::new(), sigma_reg: 0.0, refit_guard: false };
    other.configure(&Settings { sigma_reg: 0.25, ..settings() });
    assert_ne!(fp, gb_quant::encode_model::Plan::fingerprint(down, &other.describe()));
    other.configure(&Settings { refit_guard: false, ..settings() });
    assert_ne!(fp, gb_quant::encode_model::Plan::fingerprint(down, &other.describe()));

    // Upstream `--cold pooled` refuses cold gate/up projections and refuses pooled down rows below the floor.
    let cap_cold_input = toy_capture(root, 20, 300);
    let err = gb_quant::encode_model::plan(&src, &inv, "sha256:test-inventory", &alloc, Some(&cap_cold_input), &s)
        .err()
        .expect("cold gate/up under pooled must be refused");
    assert!(err.contains("experts.1.gate_proj: cold"), "{err}");

    let cap_under_floor = toy_capture(root, 128, 100);
    let err = gb_quant::encode_model::plan(&src, &inv, "sha256:test-inventory", &alloc, Some(&cap_under_floor), &s)
        .err()
        .expect("pooled down below floor must be refused");
    assert!(err.contains("experts.1.down_proj: cold (120 pooled rows, floor 256)"), "{err}");

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_minicpm5_sage_stats_adapter_reads_expert_qmaps_cold_priors_and_the_head_module() {
    let cfg = json!({
        "model_type": "minicpm5_moe",
        "num_hidden_layers": 1,
        "first_k_dense_replace": 0,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "hidden_size": 128,
        "intermediate_size": 128,
        "moe_intermediate_size": 256,
        "n_shared_experts": 1,
        "num_attention_heads": 1,
        "head_dim": 128
    });
    let fam = adapter_for(&cfg).unwrap();
    assert_eq!(fam.family(), "minicpm5_moe");
    assert_eq!(fam.schedule().experts, 2);
    let needs = fam.stat_needs(&RecipeNeeds::default());
    assert_eq!(needs.len(), 4, "two experts x (input + mid)");
    assert!(needs.iter().any(|n| n.statistic == "model.layers.0.mlp.experts.0.input" && n.k == 128));
    assert!(needs.iter().any(|n| n.statistic == "model.layers.0.mlp.experts.1.mid" && n.k == 256));

    let root = tmp("stats");
    let cap = root.join("capture");
    for m in [1, 2] {
        std::fs::create_dir_all(cap.join(format!("m{m}"))).unwrap();
    }
    let m1 = cap.join("m1");
    write_safetensors(
        &m1.join("hessians.safetensors"),
        &[
            Part::f32("model.layers.0.mlp.input".into(), vec![128, 128], &diag(128, 1.0)),
            Part::f32("model.layers.0.mlp.experts.0.input".into(), vec![128, 128], &diag(128, 1.0)),
            Part::f32("model.layers.0.mlp.experts.0.mid".into(), vec![256, 256], &diag(256, 1.0)),
            Part::f32("model.layers.0.mlp.experts.1.input".into(), vec![128, 128], &diag(128, 1.0)),
            Part::f32("model.layers.0.mlp.experts.1.mid".into(), vec![256, 256], &diag(256, 1.0)),
        ],
        None,
    )
    .unwrap();
    std::fs::write(
        m1.join("capture.json"),
        json!({
            "module": 1,
            "qmaps": {
                "model.layers.0.mlp.input": {"count": 1024, "dropped": 0, "k": 128},
                "model.layers.0.mlp.experts.0.input": {"count": 300, "dropped": 0, "k": 128},
                "model.layers.0.mlp.experts.0.mid": {"count": 300, "dropped": 0, "k": 256},
                "model.layers.0.mlp.experts.1.input": {"count": 128, "dropped": 0, "k": 128},
                "model.layers.0.mlp.experts.1.mid": {"count": 20, "dropped": 0, "k": 256}
            },
            "routing_counts": [300, 20],
            "readers": {}
        })
        .to_string(),
    )
    .unwrap();
    // The shared capture format numbers the head module but does not name a decoder `layer`: m2 is layer index 1 here.
    let m2 = cap.join("m2");
    write_safetensors(
        &m2.join("hessians.safetensors"),
        &[Part::f32("head.hidden".into(), vec![128, 128], &diag(128, 1.0))],
        None,
    )
    .unwrap();
    std::fs::write(
        m2.join("capture.json"),
        json!({"module": 2, "qmaps": {"head.hidden": {"count": 1024, "dropped": 0, "k": 128}}, "routing_counts": null, "readers": {}})
            .to_string(),
    )
    .unwrap();

    let caps = read_captures(std::slice::from_ref(&cap)).unwrap();
    assert!(caps.contains_key(&0));
    assert!(caps[&1].stats.contains_key("head.hidden"), "the module-numbered head capture was skipped");

    let inv = stat_inventory(needs.clone(), &caps, 256, ColdPolicy::Pooled, None);
    assert!(inv.missing.is_empty(), "missing: {:?}", inv.missing.iter().map(|m| m.why.clone()).collect::<Vec<_>>());
    assert_eq!(inv.pooled.get(&0).cloned().unwrap_or_default(), vec![1]);
    let refused = stat_inventory(needs, &caps, 256, ColdPolicy::Refuse, None);
    assert_eq!(refused.missing.len(), 1, "expert 1's thin activation statistic is cold under refuse");
    assert!(refused.missing[0].why.contains("--cold pooled"));

    std::fs::remove_dir_all(root).unwrap();
}

const DSPARK_CONFIG: &str = r##"{
  "architectures": ["Qwen3DSparkModel"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "block_size": 7,
  "bos_token_id": 0,
  "draft_vocab_size": 130560,
  "dtype": "bfloat16",
  "eos_token_id": 130073,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2048,
  "initializer_range": 0.02,
  "intermediate_size": 8192,
  "layer_types": ["full_attention", "full_attention", "full_attention", "full_attention", "full_attention"],
  "max_position_embeddings": 524288,
  "max_window_layers": 5,
  "model_type": "qwen3",
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 2,
  "num_target_layers": 28,
  "pad_token_id": null,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"},
  "sliding_window": null,
  "tie_word_embeddings": false,
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 130560,
  "attention_mode": "gqa",
  "confidence_head_alpha": 1.0,
  "confidence_head_with_markov": true,
  "enable_confidence_head": true,
  "markov_head_type": "vanilla",
  "markov_rank": 256,
  "mask_token_id": 5,
  "projector_type": "dspark",
  "target_layer_ids": [1, 7, 13, 19, 25]
}"##;

#[test]
fn a_qwen3_dspark_config_exports_the_minicpm5_draft_layout() {
    let dir = tmp("dspark");
    std::fs::write(dir.join("config.json"), DSPARK_CONFIG).unwrap();
    let layout = for_model(&dir).unwrap();
    assert_eq!(layout.family, "minicpm5_moe");
    assert_eq!(layout.recipe, "DSpark draft");
    let linears: Vec<(&str, usize, usize)> = layout
        .entries
        .iter()
        .filter_map(|e| match &e.rule {
            Rule::Exl3OrStored { name, k, n } => Some((name.as_str(), *k, *n)),
            _ => None,
        })
        .collect();
    // The physical checkpoint has seven projection weights per layer plus fc: 5 * 7 + 1 = 36. (The tasking note's
    // "31" undercounts q/k/v and gate/up as fused projections; the layout must cover the checkpoint's actual tensors.)
    assert_eq!(linears.len(), 36);
    assert!(linears.contains(&("fc", 10240, 2048)));
    assert!(linears.contains(&("layers.0.self_attn.q_proj", 2048, 4096)));
    assert!(linears.contains(&("layers.4.mlp.down_proj", 8192, 2048)));
    let stored = layout.entries.iter().filter(|e| matches!(e.rule, Rule::Stored { .. })).count();
    assert_eq!(stored, 26, "norms, Markov tables, and confidence-head tensors");
    let doc = layout.to_json();
    assert_eq!(doc["schema"], "rexl3.pack-layout.v1");
    std::fs::remove_dir_all(dir).unwrap();
}
