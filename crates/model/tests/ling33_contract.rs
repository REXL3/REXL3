//! Ling-3.3-flash contract tests: the CSA indexer + absorbed `w_kc`/`w_vc` + VLM tower + BF16/EXL3 DSpark draft,
//! exercised through the real committed configs (`testdata/ling33/`) and synthetic header-only packs. Pure Rust, no device.

use gb_model::families::bailing_moe_v3::alloc::{self, AllocParams, AllocPlan, DSparkQuant};
use gb_model::families::bailing_moe_v3::bind::map_dspark;
use gb_model::families::bailing_moe_v3::config::{BailingConfig, CsaIndexerConfig, LingDsparkConfig};
use gb_model::families::bailing_moe_v3::dspark::dspark_matches_target;
use gb_model::families::bailing_moe_v3::inventory::PackInventory;
use gb_model::families::bailing_moe_v3::load::convert;
use gb_model::families::bailing_moe_v3::memory::{engine_options, memory_profile};
use gb_model::families::bailing_moe_v3::weights::PlainDtype;
use gb_model::families::bailing_moe_v3::{BailingWeights, DSparkWeights, Problem, Xform};
use gb_model::family::Mixer;
use gb_model::memory::MemoryOptions;
use serde_json::{json, Value};
use std::collections::BTreeMap;

const CONFIG: &str = include_str!("../../../testdata/ling33/config.json");
const DSPARK_CONFIG: &str = include_str!("../../../testdata/ling33/dspark_config.json");
const LING31_CONFIG: &str = include_str!("../../../testdata/ling31/config.json");
const LING32_CONFIG: &str = include_str!("../../../testdata/ling32_air/config.json");

const GIB: u64 = 1 << 30;
/// The 1x DGX Spark usable memory budget from the Ling-3.3 audit (121.68 GiB raw usable).
const SPARK_1X_BYTES: u64 = 121 * GIB + 697_438_699;

fn base_config() -> BailingConfig {
    BailingConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap()
}

/// A text-only Ling-3.3 config (the VL checkpoint's text side, no tower bindable in the pack).
fn text_config() -> BailingConfig {
    let mut c = base_config();
    c.vision = None;
    c.tokens = None;
    c.mrope_section = None;
    c
}

fn dspark_config() -> BailingConfig {
    BailingConfig::from_json(&serde_json::from_str(DSPARK_CONFIG).unwrap()).unwrap()
}

// ------------------------------------------------------------------------------------------ synthetic pack headers

fn add(h: &mut BTreeMap<String, Value>, name: &str, dtype: &str, shape: &[usize]) {
    h.insert(name.to_string(), json!({ "dtype": dtype, "shape": shape, "data_offsets": [0, 1] }));
}

fn group(h: &mut BTreeMap<String, Value>, prefix: &str, k: usize, n: usize, bits: f64) {
    let b = (bits * 16.0) as usize;
    add(h, &format!("{prefix}.trellis"), "I16", &[k / 16, n / 16, b]);
    add(h, &format!("{prefix}.suh"), "F16", &[k]);
    add(h, &format!("{prefix}.svh"), "F16", &[n]);
    add(h, &format!("{prefix}.mul1"), "I32", &[]);
}

fn vision_headers(h: &mut BTreeMap<String, Value>, cfg: &BailingConfig) {
    let v = cfg.vision.as_ref().expect("a VL config");
    let (d, mlp, text) = (v.hidden, v.intermediate, cfg.hidden);
    let p = "model.visual.";
    add(h, &format!("{p}patch_embed.proj.weight"), "BF16", &[d, 3, 2, 16, 16]);
    add(h, &format!("{p}patch_embed.proj.bias"), "BF16", &[d]);
    add(h, &format!("{p}pos_embed.weight"), "BF16", &[v.num_position_embeddings, d]);
    for i in 0..v.depth {
        let b = format!("{p}blocks.{i}.");
        for n in ["norm1", "norm2"] {
            add(h, &format!("{b}{n}.weight"), "BF16", &[d]);
            add(h, &format!("{b}{n}.bias"), "BF16", &[d]);
        }
        add(h, &format!("{b}attn.qkv.weight"), "BF16", &[3 * d, d]);
        add(h, &format!("{b}attn.qkv.bias"), "BF16", &[3 * d]);
        add(h, &format!("{b}attn.proj.weight"), "BF16", &[d, d]);
        add(h, &format!("{b}attn.proj.bias"), "BF16", &[d]);
        add(h, &format!("{b}mlp.linear_fc1.weight"), "BF16", &[mlp, d]);
        add(h, &format!("{b}mlp.linear_fc1.bias"), "BF16", &[mlp]);
        add(h, &format!("{b}mlp.linear_fc2.weight"), "BF16", &[d, mlp]);
        add(h, &format!("{b}mlp.linear_fc2.bias"), "BF16", &[d]);
    }
    add(h, &format!("{p}merger.norm.weight"), "BF16", &[d]);
    add(h, &format!("{p}merger.norm.bias"), "BF16", &[d]);
    add(h, "linear_proj.0.weight", "BF16", &[text, v.merged_width()]);
    add(h, "linear_proj.0.bias", "BF16", &[text]);
    add(h, "linear_proj.2.weight", "BF16", &[text, text]);
    add(h, "linear_proj.2.bias", "BF16", &[text]);
}

/// A header-only Ling-3.3 main pack at the real tensor names / shapes: KDA (fused `qkv_proj`) + CSA (`w_kc`/`w_vc` +
/// 7-tensor indexer, no `kv_b_proj`), dense + MoE FFN, optional VLM tower.
fn synthetic_headers(cfg: &BailingConfig, with_vision: bool) -> BTreeMap<String, Value> {
    let mut h: BTreeMap<String, Value> = BTreeMap::new();
    add(&mut h, "model.word_embeddings.weight", "BF16", &[cfg.vocab, cfg.hidden]);
    add(&mut h, "model.norm.weight", "BF16", &[cfg.hidden]);
    group(&mut h, "lm_head", cfg.hidden, cfg.vocab, 6.0);
    let hidden = cfg.hidden;
    let (kda, mla, ffn) = (&cfg.kda, &cfg.mla, &cfg.ffn);
    let csa = cfg.csa.as_ref();
    for (i, spec) in cfg.layers.iter().enumerate() {
        let p = format!("model.layers.{i}.");
        add(&mut h, &format!("{p}input_layernorm.weight"), "BF16", &[hidden]);
        add(&mut h, &format!("{p}post_attention_layernorm.weight"), "BF16", &[hidden]);
        match spec.mixer {
            Mixer::Kda => {
                let a = format!("{p}attention.");
                let channels = kda.channels();
                group(&mut h, &format!("{a}qkv_proj"), hidden, 3 * channels, 4.0);
                group(&mut h, &format!("{a}f_proj"), hidden, channels, 4.0);
                group(&mut h, &format!("{a}g_proj"), hidden, channels, 4.0);
                group(&mut h, &format!("{a}o_proj"), channels, hidden, 5.0);
                add(&mut h, &format!("{a}b_proj.weight"), "BF16", &[kda.heads, hidden]);
                add(&mut h, &format!("{a}A_log"), "F32", &[kda.heads]);
                add(&mut h, &format!("{a}dt_bias"), "F32", &[channels]);
                for c in ["q", "k", "v"] {
                    add(&mut h, &format!("{a}{c}_conv1d.weight"), "BF16", &[channels, 1, kda.conv_kernel]);
                }
                add(&mut h, &format!("{a}o_norm.weight"), "BF16", &[kda.head_dim]);
            }
            Mixer::MlaDsa { .. } => {
                let a = format!("{p}attention.");
                let q_rank = mla.q_lora_rank.expect("Ling-3.3 uses the LoRA query");
                group(&mut h, &format!("{a}q_a_proj"), hidden, q_rank, 5.0);
                add(&mut h, &format!("{a}q_a_layernorm.weight"), "BF16", &[q_rank]);
                group(&mut h, &format!("{a}q_b_proj"), q_rank, mla.heads * mla.qk_head_dim(), 4.0);
                group(&mut h, &format!("{a}kv_a_proj_with_mqa"), hidden, mla.kv_a_group_n(), 5.0);
                add(&mut h, &format!("{a}kv_a_layernorm.weight"), "BF16", &[mla.kv_lora_rank]);
                match csa {
                    Some(c) => {
                        add(&mut h, &format!("{a}w_kc"), "BF16", &[mla.heads, mla.qk_nope_head_dim, mla.kv_lora_rank]);
                        add(&mut h, &format!("{a}w_vc"), "BF16", &[mla.heads, mla.kv_lora_rank, mla.v_head_dim]);
                        let idx = format!("{a}indexer.");
                        add(&mut h, &format!("{idx}wq_b.weight"), "BF16", &[hidden, q_rank]);
                        add(&mut h, &format!("{idx}wk.weight"), "BF16", &[c.head_dim, hidden]);
                        add(&mut h, &format!("{idx}wk_gate.weight"), "BF16", &[c.head_dim, hidden]);
                        add(&mut h, &format!("{idx}wk_gate_ape"), "BF16", &[c.compress_ratio, c.head_dim]);
                        add(&mut h, &format!("{idx}weights_proj.weight"), "BF16", &[c.n_heads, hidden]);
                        add(&mut h, &format!("{idx}k_norm.weight"), "BF16", &[c.head_dim]);
                        add(&mut h, &format!("{idx}k_norm.bias"), "BF16", &[c.head_dim]);
                    }
                    None => add(
                        &mut h,
                        &format!("{a}kv_b_proj.weight"),
                        "F16",
                        &[mla.heads * (mla.qk_nope_head_dim + mla.v_head_dim), mla.kv_lora_rank],
                    ),
                }
                add(&mut h, &format!("{a}g_proj.weight"), "BF16", &[mla.heads, hidden]);
                group(&mut h, &format!("{a}dense"), mla.heads * mla.v_head_dim, hidden, 5.0);
            }
            other => panic!("unexpected mixer {other:?}"),
        }
        match spec.ffn {
            gb_model::family::Ffn::Dense => {
                let m = format!("{p}mlp.");
                group(&mut h, &format!("{m}gate_proj"), hidden, ffn.dense_intermediate, 4.0);
                group(&mut h, &format!("{m}up_proj"), hidden, ffn.dense_intermediate, 4.0);
                group(&mut h, &format!("{m}down_proj"), ffn.dense_intermediate, hidden, 4.0);
            }
            gb_model::family::Ffn::Moe => {
                let m = format!("{p}mlp.");
                add(&mut h, &format!("{m}gate.weight"), "BF16", &[ffn.routed_experts, hidden]);
                add(&mut h, &format!("{m}gate.expert_bias"), "F32", &[ffn.routed_experts]);
                let bits = if i < 4 { 2.0 } else { 1.5 };
                for e in 0..ffn.routed_experts {
                    let ep = format!("{m}experts.{e}.");
                    group(&mut h, &format!("{ep}gate_proj"), hidden, ffn.moe_intermediate, bits);
                    group(&mut h, &format!("{ep}up_proj"), hidden, ffn.moe_intermediate, bits);
                    group(&mut h, &format!("{ep}down_proj"), ffn.moe_intermediate, hidden, bits);
                }
                let s = format!("{m}shared_experts.");
                group(&mut h, &format!("{s}gate_proj"), hidden, ffn.moe_intermediate, 4.0);
                group(&mut h, &format!("{s}up_proj"), hidden, ffn.moe_intermediate, 4.0);
                group(&mut h, &format!("{s}down_proj"), ffn.moe_intermediate, hidden, 5.0);
            }
            other => panic!("unexpected ffn {other:?}"),
        }
    }
    if with_vision {
        vision_headers(&mut h, cfg);
    }
    h
}

/// Synthetic DSpark headers: plain BF16 (the released bundle) or EXL3-quantized 2-D layer linears.
fn synthetic_dspark_headers(d: &LingDsparkConfig, quantized: bool) -> BTreeMap<String, Value> {
    let mut h: BTreeMap<String, Value> = BTreeMap::new();
    let h_d = d.hidden;
    let mi = d.moe_intermediate;
    // fixed plain tensors (always BF16/F32)
    add(&mut h, "dspark.target_proj.weight", "BF16", &[h_d, d.target_layer_ids.len() * h_d]);
    add(&mut h, "dspark.target_norm.weight", "BF16", &[h_d]);
    add(&mut h, "dspark.markov_head.markov_w1.weight", "BF16", &[d.vocab, d.markov_rank]);
    add(&mut h, "dspark.markov_head.markov_w2.weight", "BF16", &[d.vocab, d.markov_rank]);
    add(&mut h, "dspark.confidence_head.proj.weight", "BF16", &[1, d.confidence_in()]);
    add(&mut h, "dspark.confidence_head.proj.bias", "BF16", &[1]);
    add(&mut h, "dspark.final_layernorm.weight", "BF16", &[h_d]);

    let proj = |h: &mut BTreeMap<String, Value>, prefix: &str, k: usize, n: usize| {
        if quantized {
            group(h, prefix, k, n, 4.0);
        } else {
            add(h, &format!("{prefix}.weight"), "BF16", &[n, k]);
        }
    };
    for i in 0..d.layers {
        let l = format!("dspark.layers.{i}.");
        add(&mut h, &format!("{l}input_layernorm.weight"), "BF16", &[h_d]);
        add(&mut h, &format!("{l}post_attention_layernorm.weight"), "BF16", &[h_d]);
        let a = format!("{l}attention.");
        proj(&mut h, &format!("{a}q_a_proj"), h_d, d.q_lora_rank);
        add(&mut h, &format!("{a}q_a_layernorm.weight"), "BF16", &[d.q_lora_rank]);
        proj(&mut h, &format!("{a}q_b_proj"), d.q_lora_rank, d.q_out());
        if quantized {
            group(&mut h, &format!("{a}kv_a_proj_with_mqa"), h_d, 640, 4.0);
        } else {
            add(&mut h, &format!("{a}kv_a_proj_with_mqa.weight"), "BF16", &[d.kv_lora_rank + d.qk_rope_head_dim, h_d]);
        }
        add(&mut h, &format!("{a}kv_a_layernorm.weight"), "BF16", &[d.kv_lora_rank]);
        proj(&mut h, &format!("{a}kv_b_proj"), d.kv_lora_rank, d.heads * (d.qk_nope_head_dim + d.v_head_dim));
        proj(&mut h, &format!("{a}dense"), d.heads * d.v_head_dim, h_d);
        add(&mut h, &format!("{a}g_proj.weight"), "BF16", &[d.heads, h_d]);
        let m = format!("{l}mlp.");
        add(&mut h, &format!("{m}gate.weight"), "BF16", &[d.routed_experts, h_d]);
        add(&mut h, &format!("{m}gate.expert_bias"), "F32", &[d.routed_experts]);
        for e in 0..d.routed_experts {
            let p = format!("{m}experts.{e}.");
            proj(&mut h, &format!("{p}gate_proj"), h_d, mi);
            proj(&mut h, &format!("{p}up_proj"), h_d, mi);
            proj(&mut h, &format!("{p}down_proj"), mi, h_d);
        }
        let s = format!("{m}shared_experts.");
        proj(&mut h, &format!("{s}gate_proj"), h_d, mi);
        proj(&mut h, &format!("{s}up_proj"), h_d, mi);
        proj(&mut h, &format!("{s}down_proj"), mi, h_d);
    }
    h
}

// ------------------------------------------------------------------------------------------ config contract

#[test]
fn ling33_config_parses_csa_indexer_vision_and_the_layer_mask() {
    let c = base_config();
    assert_eq!(c.hidden, 4096);
    assert_eq!(c.max_positions, 1_048_576);
    assert_eq!(c.layers.len(), 72);
    assert_eq!(c.kda_layers().len(), 63);
    assert_eq!(c.mla_layers(), vec![7, 15, 23, 31, 39, 47, 55, 63, 71]);
    assert_eq!(c.csa_layers(), vec![7, 15, 23, 31, 39, 47, 55, 63, 71]);
    assert!(c.is_csa());
    assert_eq!(
        c.csa,
        Some(CsaIndexerConfig {
            n_heads: 32,
            head_dim: 128,
            topk: 2048,
            compress_ratio: 4,
            weighted_pooling: true,
            k_norm_eps: 1e-6,
            rope_interleave: true,
        })
    );
    assert_eq!(c.mla.rope_theta, 20_000_000.0);
    assert_eq!(c.mla.q_lora_rank, Some(1536));
    assert!(c.mtp.is_empty(), "num_nextn_predict_layers = 0");
    assert!(!c.has_mtp());
    assert!(c.vision.is_some());
    let v = c.vision.as_ref().unwrap();
    assert_eq!((v.depth, v.hidden, v.intermediate, v.out_hidden_size), (27, 1152, 4304, 4608));
    assert_eq!(c.dspark, None, "the plain Ling-3.3-flash config ships no draft");
    // the pooled indexer plane costs 64 B/token/layer -> 576 B/token for the 9 CSA layers
    assert_eq!(c.csa.unwrap().kv_bytes_per_token_per_layer(), 64);
    assert_eq!(alloc::csa_indexer_kv_bytes_per_token(&c), 576);
}

#[test]
fn ling33_dspark_config_parses_the_exact_draft_contract() {
    let c = dspark_config();
    let d = c.dspark.as_ref().expect("dspark_config parsed");
    assert_eq!(d.layers, 3);
    assert_eq!(d.heads, 64);
    assert_eq!(d.routed_experts, 128);
    assert_eq!(d.experts_per_token, 4);
    assert_eq!(d.hidden, 4096);
    assert_eq!(d.moe_intermediate, 1280);
    assert_eq!(d.q_lora_rank, 1536);
    assert_eq!(d.kv_lora_rank, 512);
    assert_eq!(d.target_layer_ids, vec![55, 63, 71]);
    assert_eq!(d.num_target_layers, 72);
    assert_eq!(d.block_size, 5);
    assert_eq!(d.mask_token_id, 156_894);
    assert_eq!(d.swa_window_size, 2048);
    assert_eq!(d.markov_rank, 256);
    assert!(d.confidence_head_with_markov);
    assert!(d.confidence_head_pre_norm);
    assert_eq!(d.confidence_in(), 4352);
    assert_eq!(d.qk_head_dim(), 192);
    assert_eq!(d.q_out(), 64 * 192);
    assert_eq!(d.swa_kv_bytes_per_slot(), 3 * 2048 * (512 + 64) * 2);
    assert_eq!(d.swa_kv_bytes_per_slot(), 7_077_888);
    // the config also parses as a plain Ling-3.3 target
    assert!(c.is_csa());
    assert!(c.vision.is_some());
}

#[test]
fn ling31_and_ling32_packs_remain_byte_compatible_and_have_no_csa_or_dspark() {
    for text in [LING31_CONFIG, LING32_CONFIG] {
        let c = BailingConfig::from_json(&serde_json::from_str(text).unwrap()).unwrap();
        assert!(!c.is_csa());
        assert!(c.csa.is_none());
        assert!(c.dspark.is_none());
        assert!(c.csa_layers().is_empty());
        assert_eq!(alloc::csa_indexer_kv_bytes_per_token(&c), 0);
        assert_eq!(alloc::csa_indexer_scratch_bytes(&c, 4096), 0);
    }
    // the legacy integer `layer_group_size` still produces the same MLA layer indices
    let ling31 = BailingConfig::from_json(&serde_json::from_str(LING31_CONFIG).unwrap()).unwrap();
    assert_eq!(ling31.mla_layers(), vec![7, 15, 23, 31, 39, 47, 55, 63, 71]);
    let ling32 = BailingConfig::from_json(&serde_json::from_str(LING32_CONFIG).unwrap()).unwrap();
    assert_eq!(ling32.mla_layers(), vec![5, 11, 17, 23, 29, 35, 41]);
}

#[test]
fn a_bad_layer_mask_or_missing_indexer_is_refused() {
    let mut v: Value = serde_json::from_str(CONFIG).unwrap();
    // a mask shorter than the layer count
    v["text_config"]["layer_group_size"] = json!([1, 1, 1]);
    assert!(BailingConfig::from_json(&v).unwrap_err().contains("layer_group_size"));
    // a malformed entry
    let mut v: Value = serde_json::from_str(CONFIG).unwrap();
    v["text_config"]["layer_group_size"][0] = json!(2);
    assert!(BailingConfig::from_json(&v).unwrap_err().contains("layer_group_size"));
    // an indexer on a config with no CSA layer
    let mut v: Value = serde_json::from_str(CONFIG).unwrap();
    v["text_config"].as_object_mut().unwrap().remove("index_n_heads");
    assert!(BailingConfig::from_json(&v).unwrap_err().contains("index_n_heads"));
}

#[test]
fn split_config_dir_reads_mrope_from_text_config_and_dspark_from_subdir() {
    // The published Ling-3.3 pack: `mrope_section` lives under `text_config`, `dspark_config` is NOT in the root
    // `config.json` but in `dspark/config.json`.
    let root: Value = serde_json::from_str(CONFIG).unwrap();
    assert!(root.get("mrope_section").is_none(), "the Ling-3.3 root config has no top-level mrope_section");
    assert!(root.get("dspark_config").is_none(), "the Ling-3.3 root config embeds no dspark_config");
    assert_eq!(root["text_config"]["mrope_section"], json!([8, 12, 12]));

    // `from_json` accepts the root alone and reads mrope_section from text_config
    let alone = BailingConfig::from_json(&root).unwrap();
    assert_eq!(alone.mrope_section, Some([8, 12, 12]));
    assert!(alone.dspark.is_none());

    // `from_dir` finds `dspark/config.json` alongside `config.json`
    let dir = std::env::temp_dir().join(format!("ling33_split_config_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("dspark")).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.join("dspark").join("config.json"), DSPARK_CONFIG).unwrap();
    let cfg = BailingConfig::from_dir(&dir).unwrap_or_else(|e| panic!("from_dir: {e}"));
    assert_eq!(cfg.mrope_section, Some([8, 12, 12]));
    let d = cfg.dspark.expect("dspark/config.json supplies the draft config");
    let want = dspark_config().dspark.unwrap();
    assert_eq!(d, want);
    assert_eq!(d.target_layer_ids, vec![55, 63, 71]);
    assert_eq!(d.swa_kv_bytes_per_slot(), 7_077_888);
    let _ = std::fs::remove_dir_all(&dir);

    // a flat/Ling-3.1 directory without dspark/ still parses with no draft
    let dir2 = std::env::temp_dir().join(format!("ling33_no_dspark_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir2);
    std::fs::create_dir_all(&dir2).unwrap();
    std::fs::write(dir2.join("config.json"), LING31_CONFIG).unwrap();
    let flat = BailingConfig::from_dir(&dir2).unwrap();
    assert!(flat.dspark.is_none());
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn f16_w_kc_and_w_vc_convert_to_bf16_at_load() {
    let cfg = text_config();
    let mut headers = synthetic_headers(&cfg, false);
    // the published pack stores w_kc / w_vc as F16 on disk
    for l in cfg.csa_layers() {
        let wkc = format!("model.layers.{l}.attention.w_kc");
        let wvc = format!("model.layers.{l}.attention.w_vc");
        headers.get_mut(&wkc).unwrap()["dtype"] = json!("F16");
        headers.get_mut(&wvc).unwrap()["dtype"] = json!("F16");
    }
    let inv = PackInventory::from_headers(&headers).unwrap();
    let w = BailingWeights::map(&inv, &cfg).unwrap_or_else(|e| panic!("{e}"));
    let plan = w.load_plan().unwrap();
    plan.validate().unwrap();
    for layer in &w.layers {
        let m = match &layer.mixer {
            gb_model::families::bailing_moe_v3::weights::MixerWeights::Mla(m) => m,
            _ => continue,
        };
        let Some(c) = &m.csa else { continue };
        for (t, name) in [
            (&c.w_kc, format!("model.layers.{}.attention.w_kc", layer.index)),
            (&c.w_vc, format!("model.layers.{}.attention.w_vc", layer.index)),
        ] {
            assert_eq!(t.dtype, PlainDtype::Bf16, "{name} must land as BF16");
            assert_eq!(t.xform, Xform::F16ToBf16, "{name} converts F16 -> BF16 on load");
            assert_eq!(t.dst_bytes, t.bytes, "{name} keeps its byte count");
            let item = plan.items.iter().find(|i| i.name == name).expect("plan item for the tensor");
            assert_eq!(item.xform, Xform::F16ToBf16, "{name} plan item converts");
            assert_eq!(item.dst_bytes, item.bytes);
        }
    }
    // BF16 sources stay unmodified
    let bf16_headers = synthetic_headers(&cfg, false);
    let bf16_inv = PackInventory::from_headers(&bf16_headers).unwrap();
    let bf16_w = BailingWeights::map(&bf16_inv, &cfg).unwrap();
    let layer7 = bf16_w.layers.iter().find(|l| l.index == 7).unwrap();
    let csa = match &layer7.mixer {
        gb_model::families::bailing_moe_v3::weights::MixerWeights::Mla(m) => m.csa.as_ref().unwrap(),
        _ => panic!("layer 7 is CSA"),
    };
    assert_eq!(csa.w_kc.xform, Xform::None);
    assert_eq!(csa.w_kc.dtype, PlainDtype::Bf16);

    // exact IEEE-754 conversion: f16 -> f32 -> bf16 round-to-nearest-even
    let f16_values: [u16; 6] = [0x3C00, 0xBC00, 0x0001, 0x7BFF, 0x8000, 0x7C00]; // 1.0, -1.0, 2^-24, 65504, -0.0, inf
    let src: Vec<u8> = f16_values.iter().flat_map(|h| h.to_le_bytes()).collect();
    let got = convert(Xform::F16ToBf16, &src).unwrap();
    let got_bits: Vec<u16> = got.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(got_bits, vec![0x3F80, 0xBF80, 0x3380, 0x4780, 0x8000, 0x7F80]);
    // an odd byte count is refused
    assert!(convert(Xform::F16ToBf16, &[0u8; 3]).is_err());
}

#[test]
fn csa_work_and_indexer_weights_are_priced_in_the_plan() {
    let cfg = base_config();
    // rows * (64*128 + 64*64 + 32*128 + 128 + 128 + 64*512 + 64*512) * 2 + rows * (32 + 64) * 4
    let rows = 128usize;
    let per_row = (64 * 128 + 64 * 64 + 32 * 128 + 128 + 128 + 64 * 512 + 64 * 512) as u64 * 2 + (32 + 64) as u64 * 4;
    assert_eq!(alloc::csa_work_scratch_bytes(&cfg, rows), rows as u64 * per_row);
    // 9 CSA layers, each ~3 KiB of IndexerWeights (bf16 k_norm weight+bias, f32 ape [4, 128], f32 inv_freq [32])
    let per_layer: u64 = 2 * 128 * 2 + 4 * 128 * 4 + 32 * 4;
    assert_eq!(per_layer, 2688);
    assert_eq!(alloc::csa_indexer_weights_bytes(&cfg), 9 * per_layer);
    assert_eq!(alloc::csa_indexer_weights_bytes(&cfg), 24_192);
    // `CsaWork` holds the prefill slice `alloc::csa_work_rows(chunk)`: the 128-row L2-resident default (~20 MiB) for
    // every chunk size; a wider slice (up to `ling_csa::MAX_ROWS` = 512) is opt-in through
    // `REXL3_LING_CSA_PREFILL_SLICE` (the env override parser is checked below).
    assert_eq!(alloc::csa_work_rows(4096), 128);
    assert_eq!(alloc::csa_work_rows(2048), 128);
    assert_eq!(alloc::csa_work_rows(1024), 128);
    assert_eq!(alloc::csa_work_rows(512), 128);
    assert_eq!(alloc::csa_work_scratch_bytes(&cfg, 4096), 128 * per_row);
    let layout = alloc::prefill_arena_layout(&cfg, 4096).expect("a CSA pack has a shared prefill arena");
    // The P2 prefill KDA qkv buffer is BF16 [chunk, 3 * channels] (FP32 only for the <= 64-row decode window):
    // the chunk-sized FP32 layout was 2x too large.
    let ch = cfg.kda.channels();
    assert_eq!(layout.slot("qkv").1, 4096 * 3 * ch * 2);
    // The EXL3 prefill workspace is carved into the arena's scratch region at `output_bytes`, aliasing `moe_pws`
    // (never live simultaneously with it), instead of a standalone chunk-sized allocation.
    assert_eq!(layout.slot("prefill_ws").0, layout.output_bytes);
    assert_eq!(layout.slot("moe_pws").0, layout.output_bytes);
    // `moe_pws` carries at least the compact FP8 ling_fmoe workspace (read from the kernel planner, so the layout
    // composes with its internal aliasing changes).
    let compact_moe = gb_cuda::ling_fmoe::prefill_fp8_workspace_bytes(
        4096,
        cfg.ffn.experts_per_token,
        cfg.ffn.routed_experts,
        cfg.hidden,
        cfg.ffn.moe_intermediate,
    );
    assert!(
        layout.slot("moe_pws").1 >= compact_moe,
        "moe_pws {} < compact ling_fmoe fp8 workspace {}",
        layout.slot("moe_pws").1,
        compact_moe
    );
    let csa_slot: usize =
        ["csa.q_nope", "csa.q_rot", "csa.idx_q", "csa.wk_x", "csa.wkg_x", "csa.w_buf", "csa.q_lat", "csa.ctx", "csa.gate"]
            .iter()
            .map(|n| layout.slot(n).1)
            .sum();
    assert_eq!(csa_slot as u64, 128 * per_row);
    // Multi-slot chunks keep the 128-row slice: the arena's CSA slots do not grow on `--slots 2/4` boots, and the
    // total scratch stays identical to the pre-512-row-wiring value (still dominated by `moe_pws`).
    let narrow = alloc::prefill_arena_layout(&cfg, 1024).expect("a CSA pack has a shared prefill arena");
    let narrow_csa_slot: usize =
        ["csa.q_nope", "csa.q_rot", "csa.idx_q", "csa.wk_x", "csa.wkg_x", "csa.w_buf", "csa.q_lat", "csa.ctx", "csa.gate"]
            .iter()
            .map(|n| narrow.slot(n).1)
            .sum();
    assert_eq!(narrow_csa_slot as u64, 128 * per_row);
    assert_eq!(
        narrow.slot("csa.scores").1,
        128 * alloc::csa_arena_score_stride(&cfg) * 4,
        "multi-slot indexer scores stay at 128 rows"
    );
    // `REXL3_LING_CSA_PREFILL_SLICE` override parser: clamped to 128..=default, default on unset/garbage.
    assert_eq!(alloc::parse_csa_prefill_slice(None, 512), 512);
    assert_eq!(alloc::parse_csa_prefill_slice(Some("128"), 512), 128);
    assert_eq!(alloc::parse_csa_prefill_slice(Some("1024"), 512), 512);
    assert_eq!(alloc::parse_csa_prefill_slice(Some("8"), 512), 128);
    assert_eq!(alloc::parse_csa_prefill_slice(Some("x"), 128), 128);
    let scratch = AllocPlan::scratch_items(&cfg, 4096);
    assert_eq!(scratch.iter().find(|i| i.name == "csa_work_scratch").unwrap().bytes, 0);
    assert_eq!(scratch.iter().find(|i| i.name == "kda_qkv").unwrap().bytes, (4096 * 3 * ch * 2) as u64);
    let prefill_item = scratch.iter().find(|i| i.name == "exl3_prefill_workspace").unwrap().bytes;
    assert_eq!(
        prefill_item,
        alloc::exl3_prefill_workspace_bytes(&cfg, 4096).saturating_sub(layout.slot("moe_pws").1) as u64,
        "the EXL3 prefill workspace prices only its excess over the aliased moe_pws side"
    );
    let post = AllocPlan::post_alloc_items(&cfg, 1, 129, false, true);
    assert_eq!(post.iter().find(|i| i.name == "csa_indexer_weights").unwrap().bytes, 9 * per_layer);
    // the CSA indexer's slots-independent paged feature planes (`wk` + `wkg`): 9 layers x 2 planes x 129 pages x 256 x 128 bf16
    assert_eq!(post.iter().find(|i| i.name == "csa_indexer_feature_planes").unwrap().bytes, 9 * 2 * 129 * 256 * 128 * 2);
    assert_eq!(alloc::csa_indexer_feature_planes_bytes(&cfg, 129 * 256), 9 * 2 * 129 * 256 * 128 * 2);
    assert_eq!(alloc::csa_indexer_feature_planes_bytes(&cfg, 262_144), 1_207_959_552, "1.125 GiB at 262K");
    // `csa_indexer_planes_bytes` = feature planes + slots x the pooled-key plane
    assert_eq!(
        alloc::csa_indexer_planes_bytes(&cfg, 1, 129 * 256),
        9 * 2 * 129 * 256 * 128 * 2 + alloc::csa_indexer_pool_plane_bytes_per_slot(&cfg, 129 * 256)
    );
    // non-CSA packs price and omit the feature-plane item (their plan stays byte-identical)
    let ling31 = BailingConfig::from_json(&serde_json::from_str(LING31_CONFIG).unwrap()).unwrap();
    let post31 = AllocPlan::post_alloc_items(&ling31, 1, 129, false, true);
    assert_eq!(alloc::csa_indexer_feature_planes_bytes(&ling31, 129 * 256), 0);
    assert!(post31.iter().all(|i| i.name != "csa_indexer_feature_planes"));
    assert!(post.iter().any(|i| i.name == "csa_indexer_feature_planes"));
    // the memory profile's scratch carries the CSA work buffers for the chunk
    let opts = engine_options(&MemoryOptions { prefill_rows: 4096, ..MemoryOptions::serving_defaults() });
    let p = memory_profile(&cfg, &opts).unwrap();
    let scratch_sum: u64 = AllocPlan::scratch_items(&cfg, alloc::prefill_chunk_for(4096)).iter().map(|i| i.bytes).sum();
    assert_eq!(p.scratch_bytes(), scratch_sum);
    // non-CSA packs price nothing for either
    let ling31 = BailingConfig::from_json(&serde_json::from_str(LING31_CONFIG).unwrap()).unwrap();
    assert_eq!(alloc::csa_work_scratch_bytes(&ling31, 128), 0);
    assert_eq!(alloc::csa_indexer_weights_bytes(&ling31), 0);
}

// ------------------------------------------------------------------------------------------ main pack binder contract

#[test]
fn text_only_ling33_pack_maps_csa_w_kc_w_vc_and_the_7_indexer_tensors() {
    let cfg = text_config();
    let headers = synthetic_headers(&cfg, false);
    let inv = PackInventory::from_headers(&headers).unwrap();
    assert!(inv.refused.is_empty(), "refused: {:?}", inv.refused);
    let w = BailingWeights::map(&inv, &cfg).unwrap_or_else(|e| panic!("{e}"));
    let plan = w.load_plan().unwrap();
    plan.validate().unwrap();
    assert!(w.vision.is_none());

    // 9 CSA layers: w_kc / w_vc / indexer bound and no kv_b_proj leaf
    let csa_layers: Vec<_> = w
        .layers
        .iter()
        .filter_map(|l| match &l.mixer {
            gb_model::families::bailing_moe_v3::weights::MixerWeights::Mla(m) => m.csa.as_ref().map(|c| (l.index, c)),
            _ => None,
        })
        .collect();
    assert_eq!(csa_layers.len(), 9);
    assert_eq!(csa_layers.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![7, 15, 23, 31, 39, 47, 55, 63, 71]);
    let (_, c) = csa_layers[0];
    assert_eq!(c.w_kc.shape, vec![64, 128, 512]);
    assert_eq!(c.w_vc.shape, vec![64, 512, 128]);
    assert_eq!(c.indexer.plain_tensors().len(), 7);
    assert_eq!(c.indexer.wq_b.shape, vec![4096, 1536]);
    assert_eq!(c.indexer.wk.shape, vec![128, 4096]);
    assert_eq!(c.indexer.wk_gate_ape.shape, vec![4, 128]);
    assert_eq!(c.indexer.weights_proj.shape, vec![32, 4096]);
    assert_eq!(c.indexer.k_norm_weight.shape, vec![128]);
    // no tensor named kv_b_proj is claimed
    assert!(!inv.plain.contains_key("model.layers.7.attention.kv_b_proj.weight"));

    // every tensor of the pack is claimed exactly once
    assert_eq!(
        inv.groups.len(),
        63 * 4 + 9 * 4 + 4 * 3 + 68 * (512 * 3 + 3) + 1,
        "KDA 4 + CSA 4 + dense 3 + MoE routed/shared + head"
    );
    assert_eq!(inv.plain.len(), 2 * 72 + 7 * 63 + 12 * 9 + 2 * 68 + 2);
    // every group uploads 3 parts; every plain tensor but the sidecar embedding is placed
    assert_eq!(plan.items.len(), inv.groups.len() * 3 + (inv.plain.len() - 1));
}

#[test]
fn vlm_ling33_pack_binds_the_333_vision_tensors_alongside_csa() {
    let cfg = base_config();
    let headers = synthetic_headers(&cfg, true);
    let inv = PackInventory::from_headers(&headers).unwrap();
    assert!(inv.refused.is_empty(), "refused: {:?}", inv.refused);
    let w = BailingWeights::map(&inv, &cfg).unwrap_or_else(|e| panic!("{e}"));
    let plan = w.load_plan().unwrap();
    plan.validate().unwrap();
    let v = w.vision.as_ref().expect("VLM pack binds the tower");
    assert_eq!(v.blocks.len(), 27);
    assert_eq!(v.plain_tensors().len(), 333);
    // text-only pack has no vision region / tensors, VLM pack has the same trunk
    let tcfg = text_config();
    let text_headers = synthetic_headers(&tcfg, false);
    let text_inv = PackInventory::from_headers(&text_headers).unwrap();
    let tw = BailingWeights::map(&text_inv, &tcfg).unwrap();
    assert_eq!(tw.layers.len(), w.layers.len());
    let text_plan = tw.load_plan().unwrap();
    // the tower's 333 tensors are read from the shards by `vision_serve` (`Dst::NONE`), never uploaded into a device region
    assert_eq!(plan.items.len(), text_plan.items.len());
    assert!(v.plain_tensors().iter().all(|t| t.dst == gb_model::families::bailing_moe_v3::weights::Dst::NONE));
}

#[test]
fn csa_pack_fails_closed_on_missing_malformed_and_unexpected_tensors() {
    let cfg = text_config();
    let mut headers = synthetic_headers(&cfg, false);
    headers.remove("model.layers.15.attention.indexer.wk.weight");
    let inv = PackInventory::from_headers(&headers).unwrap();
    let e = BailingWeights::map(&inv, &cfg).unwrap_err();
    assert!(e
        .problems
        .iter()
        .any(|p| matches!(p, Problem::Missing { name, .. } if name == "model.layers.15.attention.indexer.wk.weight")));

    let mut headers = synthetic_headers(&cfg, false);
    headers.insert(
        "model.layers.7.attention.w_kc".to_string(),
        json!({ "dtype": "BF16", "shape": [64, 128, 256], "data_offsets": [0, 1] }),
    );
    let inv = PackInventory::from_headers(&headers).unwrap();
    let e = BailingWeights::map(&inv, &cfg).unwrap_err();
    assert!(e.problems.iter().any(|p| matches!(p, Problem::Shape { name, .. } if name == "model.layers.7.attention.w_kc")));

    let mut headers = synthetic_headers(&cfg, false);
    headers.insert(
        "model.layers.7.attention.indexer.surprise.weight".to_string(),
        json!({ "dtype": "BF16", "shape": [128], "data_offsets": [0, 1] }),
    );
    let inv = PackInventory::from_headers(&headers).unwrap();
    let e = BailingWeights::map(&inv, &cfg).unwrap_err();
    assert!(e
        .problems
        .iter()
        .any(|p| matches!(p, Problem::Unexpected { name, .. } if name == "model.layers.7.attention.indexer.surprise.weight")));

    // a legacy kv_b_proj on a CSA layer is unexpected (the pack must use w_kc/w_vc)
    let mut headers = synthetic_headers(&cfg, false);
    add(&mut headers, "model.layers.7.attention.kv_b_proj.weight", "F16", &[64 * (128 + 128), 512]);
    let inv = PackInventory::from_headers(&headers).unwrap();
    let e = BailingWeights::map(&inv, &cfg).unwrap_err();
    assert!(e
        .problems
        .iter()
        .any(|p| matches!(p, Problem::Unexpected { name, .. } if name == "model.layers.7.attention.kv_b_proj.weight")));
}

#[test]
fn legacy_dense_gated_mla_still_binds_kv_b_proj() {
    // Ling-3.2 has no CSA indexer and still binds kv_b_proj (its legacy path must stay intact)
    let cfg = BailingConfig::from_json(&serde_json::from_str(LING32_CONFIG).unwrap()).unwrap();
    let cfg = BailingConfig { vision: None, tokens: None, mrope_section: None, ..cfg };
    let mut h: BTreeMap<String, Value> = BTreeMap::new();
    add(&mut h, "model.word_embeddings.weight", "BF16", &[cfg.vocab, cfg.hidden]);
    add(&mut h, "model.norm.weight", "BF16", &[cfg.hidden]);
    group(&mut h, "lm_head", cfg.hidden, cfg.vocab, 8.0);
    let hidden = cfg.hidden;
    for (i, spec) in cfg.layers.iter().enumerate() {
        let p = format!("model.layers.{i}.");
        add(&mut h, &format!("{p}input_layernorm.weight"), "BF16", &[hidden]);
        add(&mut h, &format!("{p}post_attention_layernorm.weight"), "BF16", &[hidden]);
        match spec.mixer {
            Mixer::Kda => {
                let a = format!("{p}attention.");
                let ch = cfg.kda.channels();
                group(&mut h, &format!("{a}qkv_proj"), hidden, 3 * ch, 4.0);
                group(&mut h, &format!("{a}f_proj"), hidden, ch, 4.0);
                group(&mut h, &format!("{a}g_proj"), hidden, ch, 4.0);
                group(&mut h, &format!("{a}o_proj"), ch, hidden, 5.0);
                add(&mut h, &format!("{a}b_proj.weight"), "BF16", &[cfg.kda.heads, hidden]);
                add(&mut h, &format!("{a}A_log"), "F32", &[cfg.kda.heads]);
                add(&mut h, &format!("{a}dt_bias"), "F32", &[ch]);
                for c in ["q", "k", "v"] {
                    add(&mut h, &format!("{a}{c}_conv1d.weight"), "BF16", &[ch, 1, cfg.kda.conv_kernel]);
                }
                add(&mut h, &format!("{a}o_norm.weight"), "BF16", &[cfg.kda.head_dim]);
            }
            Mixer::MlaDsa { .. } => {
                let a = format!("{p}attention.");
                let q = cfg.mla.q_lora_rank;
                if let Some(r) = q {
                    group(&mut h, &format!("{a}q_a_proj"), hidden, r, 5.0);
                    add(&mut h, &format!("{a}q_a_layernorm.weight"), "BF16", &[r]);
                } else {
                    group(&mut h, &format!("{a}q_proj"), hidden, cfg.mla.q_out(), 5.0);
                }
                group(&mut h, &format!("{a}kv_a_proj_with_mqa"), hidden, cfg.mla.kv_a_group_n(), 5.0);
                add(&mut h, &format!("{a}kv_a_layernorm.weight"), "BF16", &[cfg.mla.kv_lora_rank]);
                add(
                    &mut h,
                    &format!("{a}kv_b_proj.weight"),
                    "F16",
                    &[cfg.mla.heads * (cfg.mla.qk_nope_head_dim + cfg.mla.v_head_dim), cfg.mla.kv_lora_rank],
                );
                add(&mut h, &format!("{a}g_proj.weight"), "BF16", &[cfg.mla.heads, hidden]);
                group(&mut h, &format!("{a}dense"), cfg.mla.heads * cfg.mla.v_head_dim, hidden, 5.0);
            }
            other => panic!("unexpected {other:?}"),
        }
        match spec.ffn {
            gb_model::family::Ffn::Dense => {
                let m = format!("{p}mlp.");
                group(&mut h, &format!("{m}gate_proj"), hidden, cfg.ffn.dense_intermediate, 4.0);
                group(&mut h, &format!("{m}up_proj"), hidden, cfg.ffn.dense_intermediate, 4.0);
                group(&mut h, &format!("{m}down_proj"), cfg.ffn.dense_intermediate, hidden, 4.0);
            }
            gb_model::family::Ffn::Moe => {
                let m = format!("{p}mlp.");
                add(&mut h, &format!("{m}gate.weight"), "BF16", &[cfg.ffn.routed_experts, hidden]);
                add(&mut h, &format!("{m}gate.expert_bias"), "F32", &[cfg.ffn.routed_experts]);
                for e in 0..cfg.ffn.routed_experts {
                    let ep = format!("{m}experts.{e}.");
                    group(&mut h, &format!("{ep}gate_proj"), hidden, cfg.ffn.moe_intermediate, 1.5);
                    group(&mut h, &format!("{ep}up_proj"), hidden, cfg.ffn.moe_intermediate, 1.5);
                    group(&mut h, &format!("{ep}down_proj"), cfg.ffn.moe_intermediate, hidden, 1.5);
                }
                let s = format!("{m}shared_experts.");
                group(&mut h, &format!("{s}gate_proj"), hidden, cfg.ffn.moe_intermediate, 4.0);
                group(&mut h, &format!("{s}up_proj"), hidden, cfg.ffn.moe_intermediate, 4.0);
                group(&mut h, &format!("{s}down_proj"), cfg.ffn.moe_intermediate, hidden, 5.0);
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    // MTP layer 42 is legacy MLA as well
    let p = format!("model.layers.{}", cfg.mtp_layer_index(0));
    // skip MTP to keep the legacy regression focused on kv_b_proj binding
    let cfg = BailingConfig { mtp: vec![], ..cfg };
    let inv = PackInventory::from_headers(&h).unwrap();
    let w = BailingWeights::map(&inv, &cfg).unwrap_or_else(|e| panic!("{e}"));
    let m = w
        .layers
        .iter()
        .find_map(|l| match &l.mixer {
            gb_model::families::bailing_moe_v3::weights::MixerWeights::Mla(m) => Some(m),
            _ => None,
        })
        .unwrap();
    assert!(m.csa.is_none());
    assert_eq!(m.kv_b_proj.shape, vec![cfg.mla.heads * (cfg.mla.qk_nope_head_dim + cfg.mla.v_head_dim), cfg.mla.kv_lora_rank]);
    let _ = p;
}

// ------------------------------------------------------------------------------------------ DSpark binder contract

#[test]
fn dspark_bf16_and_exl3_packs_bind_and_plan_cleanly() {
    let d = dspark_config().dspark.unwrap();
    for quantized in [false, true] {
        let headers = synthetic_dspark_headers(&d, quantized);
        let inv = PackInventory::from_headers(&headers).unwrap();
        assert!(inv.refused.is_empty(), "refused: {:?}", inv.refused);
        let w: DSparkWeights = map_dspark(&inv, &d).unwrap_or_else(|e| panic!("quantized={quantized}: {e}"));
        let plan = w.load_plan().unwrap();
        plan.validate().unwrap();
        assert_eq!(w.layers.len(), 3);
        assert_eq!(w.markov_w1.shape, vec![d.vocab, d.markov_rank]);
        assert_eq!(w.confidence_proj.shape, vec![1, d.confidence_in()]);
        assert_eq!(w.layers[0].mlp.experts.len(), 128);
        let is_exl3 = matches!(w.layers[0].attention.q_a_proj, gb_model::families::bailing_moe_v3::DSparkProj::Exl3(_));
        assert_eq!(is_exl3, quantized);
        if quantized {
            assert_eq!(inv.groups.len(), 3 * (5 + (128 + 1) * 3), "5 quantized attn linears + 129 experts x 3");
            assert_eq!(inv.plain.len(), 7 + 3 * 7, "fixed 7 + per layer 6 norms/router + plain g_proj");
        } else {
            assert_eq!(inv.groups.len(), 0);
            assert_eq!(inv.plain.len(), 7 + 3 * 399, "fixed 7 + per layer 6 norms/router + 6 linears + 387 experts");
        }
        // every leaf of the draft is placed inside a region
        assert!(w.regions.iter().all(|r| r.bytes % 256 == 0));
        assert_eq!(w.weight_bytes(), w.regions.iter().map(|r| r.bytes).sum::<u64>());
    }
}

#[test]
fn dspark_weights_price_bf16_exactly_and_exl3_smaller() {
    let d = dspark_config().dspark.unwrap();
    let bf16 = alloc::dspark_weight_bytes(&d, DSparkQuant::Bf16);
    assert_eq!(bf16, 12_857_202_690, "the released Ling-3.3-flash-dspark bundle's stored bytes");
    assert_eq!((bf16 as f64 / GIB as f64 * 10_000.0).round() / 10_000.0, 11.9742);
    let k4 = alloc::dspark_weight_bytes(&d, DSparkQuant::Exl3 { bits: 4 });
    let k6 = alloc::dspark_weight_bytes(&d, DSparkQuant::Exl3 { bits: 6 });
    assert!(k4 < k6 && k6 < bf16);
    let k4_gib = k4 as f64 / GIB as f64;
    assert!((3.0..3.3).contains(&k4_gib), "K=4 draft is {k4_gib:.4} GiB (audit: 3.1202)");
    assert_eq!(d.swa_kv_bytes_per_slot(), 7_077_888);
    assert_eq!(alloc::dspark_tap_ring_bytes_per_slot(&d), 3 * 2560 * 4096 * 2);
    assert_eq!(alloc::dspark_tap_ring_bytes_per_slot(&d), 62_914_560);
    assert_eq!(
        alloc::dspark_state_bytes_per_slot(&d),
        7_077_888 + 62_914_560,
        "DSpark keeps only its SWA-2048 window + headroom, not the trunk's 8,192-row ring"
    );
}

#[test]
fn dspark_pack_fails_closed_on_missing_malformed_and_unexpected_tensors() {
    let d = dspark_config().dspark.unwrap();
    for quantized in [false, true] {
        let mut headers = synthetic_dspark_headers(&d, quantized);
        headers.remove("dspark.markov_head.markov_w1.weight");
        let inv = PackInventory::from_headers(&headers).unwrap();
        let e = map_dspark(&inv, &d).unwrap_err();
        assert!(e
            .problems
            .iter()
            .any(|p| matches!(p, Problem::Missing { name, .. } if name == "dspark.markov_head.markov_w1.weight")));

        let mut headers = synthetic_dspark_headers(&d, quantized);
        headers.insert(
            "dspark.confidence_head.proj.bias".to_string(),
            json!({ "dtype": "F32", "shape": [1], "data_offsets": [0, 1] }),
        );
        let inv = PackInventory::from_headers(&headers).unwrap();
        let e = map_dspark(&inv, &d).unwrap_err();
        assert!(e
            .problems
            .iter()
            .any(|p| matches!(p, Problem::Dtype { name, .. } if name == "dspark.confidence_head.proj.bias")));

        let mut headers = synthetic_dspark_headers(&d, quantized);
        headers.insert(
            "dspark.layers.0.attention.surprise.weight".to_string(),
            json!({ "dtype": "BF16", "shape": [16], "data_offsets": [0, 1] }),
        );
        let inv = PackInventory::from_headers(&headers).unwrap();
        let e = map_dspark(&inv, &d).unwrap_err();
        assert!(e
            .problems
            .iter()
            .any(|p| matches!(p, Problem::Unexpected { name, .. } if name == "dspark.layers.0.attention.surprise.weight")));
    }
}

#[test]
fn draft_index_is_found_under_both_release_names_and_reads_headers_only() {
    // a tiny header-only shard and index: from_index_file must read the header, not the payload
    let dir = std::env::temp_dir().join(format!("ling33_draft_index_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let dspark_dir = dir.join("dspark");
    std::fs::create_dir_all(&dspark_dir).unwrap();
    let header = r#"{"tensor.a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"tensor.b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#;
    let mut shard = Vec::new();
    shard.extend_from_slice(&(header.len() as u64).to_le_bytes());
    shard.extend_from_slice(header.as_bytes());
    shard.extend_from_slice(&[0u8; 12]);
    std::fs::write(dspark_dir.join("model.safetensors"), &shard).unwrap();
    let index = json!({ "metadata": { "total_size": 12 }, "weight_map": { "tensor.a": "model.safetensors", "tensor.b": "model.safetensors" } });
    std::fs::write(dspark_dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    assert_eq!(PackInventory::draft_index_path(&dir), Some(dspark_dir.join("model.safetensors.index.json")));
    let inv = PackInventory::from_draft_dir(&dir).unwrap();
    assert_eq!(inv.files, vec!["model.safetensors".to_string()]);
    let a = inv.plain.get("tensor.a").unwrap();
    assert_eq!(a.dtype, "BF16");
    assert_eq!(a.shape, vec![2, 2]);
    assert_eq!(a.bytes, 8);
    assert_eq!(a.offset, 8 + header.len() as u64);
    let b = inv.plain.get("tensor.b").unwrap();
    assert_eq!(b.offset, 8 + header.len() as u64 + 8);

    // a root-level draft_model.safetensors.index.json is also detected
    let dir2 = std::env::temp_dir().join(format!("ling33_draft_index2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir2);
    std::fs::create_dir_all(&dir2).unwrap();
    std::fs::write(dir2.join("draft_model.safetensors.index.json"), "{}").unwrap();
    assert_eq!(PackInventory::draft_index_path(&dir2), Some(dir2.join("draft_model.safetensors.index.json")));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
}

// ------------------------------------------------------------------------------------------ memory planner contract

/// The 4 combos: (text, VLM) x (dspark off, dspark on). Text = no vision serve (`opts.vision = None`); VLM = the tower
/// served. Off = no draft config / not speculating; on = the DSpark config with `opts.mtp = true`.
fn combos() -> Vec<(String, BailingConfig, MemoryOptions)> {
    let text_cfg = base_config();
    let ds_cfg = dspark_config();
    let mut out = Vec::new();
    for (ds_name, cfg, mtp) in [("dspark_off", &text_cfg, false), ("dspark_on", &ds_cfg, true)] {
        for (vis_name, vision) in [("text", None), ("vlm", Some(gb_model::memory::VisionOptions::SERVER_DEFAULT))] {
            let opts =
                MemoryOptions { max_context: 262_144, mtp, vision, prefill_rows: 4096, ..MemoryOptions::serving_defaults() };
            out.push((format!("{vis_name}+{ds_name}"), cfg.clone(), engine_options(&opts)));
        }
    }
    out
}

#[test]
fn memory_profile_is_exact_for_262k_512k_1m_across_text_vlm_and_dspark() {
    let csa_indexer_pt = 576u64;
    let kv_pt = 9 * (512 + 64) * 2; // 10,368
    let d = dspark_config().dspark.unwrap();
    let drafter_state = alloc::dspark_state_bytes_per_slot(&d);
    let dspark_scratch = alloc::dspark_scratch_bytes(&d);
    let mut rows = Vec::new();
    for (name, cfg, base_opts) in combos() {
        for ctx in [262_144usize, 524_288, 1_048_576] {
            let opts = MemoryOptions { max_context: ctx, ..base_opts };
            let p = memory_profile(&cfg, &opts).unwrap_or_else(|e| panic!("{name} ctx {ctx}: {e}"));
            // pooled CSA indexer plane: 9 layers x 128 x 2 / 4 = 576 B/token, added to the MLA latent+rope
            assert_eq!(p.kv_bytes_per_token(), kv_pt + csa_indexer_pt, "{name} ctx {ctx}");
            assert_eq!(p.kv_bytes_per_token() * ctx as u64, (kv_pt + csa_indexer_pt) * ctx as u64);
            // the 63 KDA layers' state is unchanged
            assert_eq!(p.state_bytes_per_seq(), 537_772_284);
            assert_eq!(p.recurrent_layers(), 63);
            let dspark_on = name.ends_with("dspark_on");
            assert_eq!(p.drafter_state_bytes_per_slot(), if dspark_on { drafter_state } else { 0 });
            let scratch_base: u64 = AllocPlan::scratch_items(&cfg, alloc::prefill_chunk_for(4096)).iter().map(|i| i.bytes).sum();
            let want_scratch = scratch_base + if dspark_on { dspark_scratch } else { 0 };
            assert_eq!(p.scratch_bytes(), want_scratch, "{name}: DSpark adds its block scratch verbatim");
            // vision is priced iff the config has a tower AND the run serves images
            let want_vision = name.starts_with("vlm");
            assert_eq!(p.vision().is_some(), want_vision);
            if let Some(v) = p.vision() {
                assert_eq!(v.weight_bytes, Some(903_107_040), "Ling-3.3 VLM: 329 tower + 4 projector bf16 tensors");
                assert!(
                    v.encoder_scratch_bytes
                        >= gb_model::families::bailing_moe_v3::vision::device_weight_bytes(
                            cfg.vision.as_ref().unwrap(),
                            cfg.hidden,
                        )
                );
            }
            let total = p.kv_bytes_per_token() * ctx as u64 + p.state_bytes_per_slot() + p.engine_reserve_bytes();
            rows.push((
                name.clone(),
                ctx,
                p.kv_bytes_per_token(),
                p.state_bytes_per_slot(),
                p.scratch_bytes(),
                p.engine_reserve_bytes(),
                total,
            ));
        }
    }
    for (name, ctx, kvpt, state, scratch, reserve, total) in &rows {
        eprintln!(
            "{name:18} ctx {ctx:>8}: kv/tok {kvpt} B, state/slot {:.3} GiB, scratch {:.3} GiB, engine_reserve {:.3} GiB, profile_total {:.4} GiB",
            *state as f64 / GIB as f64,
            *scratch as f64 / GIB as f64,
            *reserve as f64 / GIB as f64,
            *total as f64 / GIB as f64,
        );
    }
    assert_eq!(rows.len(), 4 * 3, "4 combos x 3 contexts");
    // text and vlm profiles have the same non-vision numbers; dspark adds exactly its state + scratch
    let find = |n: &str, ctx: usize| rows.iter().find(|r| r.0 == n && r.1 == ctx).unwrap();
    let t_off = find("text+dspark_off", 262_144);
    let v_off = find("vlm+dspark_off", 262_144);
    assert_eq!(t_off.6, v_off.6, "the profile total is the same; the vision tower is a separate reserve");
    let t_on = find("text+dspark_on", 262_144);
    assert_eq!(t_on.3 - t_off.3, drafter_state);
    assert_eq!(t_on.4 - t_off.4, dspark_scratch);
}

#[test]
fn exact_1x_dgx_spark_fit_headroom_with_vlm_and_exl3_dspark() {
    // The audit's serialized pack size for the Ling-3.3 VLM pack + EXL3 K=4 DSpark at 1.50 expert bpw is 109.65 GiB.
    // Add the full 262,144-token memory profile (VLM + DSpark on, 1 slot, 4096-row chunk) and prove it fits 1x Spark.
    let audit_vlm_ds4_1_5 = (109.65 * GIB as f64) as u64;
    let cfg = dspark_config();
    let opts = engine_options(&MemoryOptions {
        max_context: 262_144,
        mtp: true,
        prefill_rows: 4096,
        vision: Some(gb_model::memory::VisionOptions::SERVER_DEFAULT),
        ..MemoryOptions::serving_defaults()
    });
    let p = memory_profile(&cfg, &opts).unwrap();
    let images = opts.vision.unwrap().concurrent_images(1);
    let vision_reserve = p.vision_reserve_bytes(gb_model::memory::ENCODERS_IN_FLIGHT, images).unwrap();
    let profile = p.kv_bytes_per_token() * 262_144 + p.state_bytes_per_slot() + p.engine_reserve_bytes() + vision_reserve;
    let total = audit_vlm_ds4_1_5 + profile;
    let headroom = SPARK_1X_BYTES as i64 - total as i64;
    eprintln!(
        "1x DGX Spark fit: weights {:.2} GiB + profile {:.2} GiB (kv {:.2}, state {:.2}, reserve {:.2}, vision {:.2}) = {:.2} GiB, budget {:.2} GiB, headroom {:.2} GiB",
        audit_vlm_ds4_1_5 as f64 / GIB as f64,
        profile as f64 / GIB as f64,
        (p.kv_bytes_per_token() * 262_144) as f64 / GIB as f64,
        p.state_bytes_per_slot() as f64 / GIB as f64,
        p.engine_reserve_bytes() as f64 / GIB as f64,
        vision_reserve as f64 / GIB as f64,
        total as f64 / GIB as f64,
        SPARK_1X_BYTES as f64 / GIB as f64,
        headroom as f64 / GIB as f64,
    );
    assert!(headroom > 0, "VLM + EXL3 K=4 DSpark must fit 1x DGX Spark with headroom ({headroom} B)");
    // the plain BF16 DSpark draft is larger than the K=4 EXL3 one by the exact draft difference
    let d = cfg.dspark.clone().unwrap();
    let bf16 = alloc::dspark_weight_bytes(&d, DSparkQuant::Bf16);
    let k4 = alloc::dspark_weight_bytes(&d, DSparkQuant::Exl3 { bits: 4 });
    assert!(bf16 > k4);
    // and the AllocPlan carries the DSpark state + scratch items only when speculating
    let params = AllocParams { slots: 1, kv_blocks: 262_144 / 256, prefill_rows: 4096, mtp: true, embed_in_place: true };
    let plan = AllocPlan::new(&cfg, &params);
    let has = |n: &str| plan.post_alloc.iter().chain(plan.scratch.iter()).any(|i| i.name == n);
    assert!(has("dspark_state") && has("dspark_scratch"));
    assert!(has("csa_indexer_workspace"));
    let mut names: Vec<_> = plan.totals(&params).iter().map(|(n, _)| *n).collect();
    names.sort_unstable();
    let n = names.len();
    names.dedup();
    assert_eq!(names.len(), n, "alloc totals have unique names: {names:?}");
}

#[test]
fn dspark_kernel_contract_refuses_malformed_geometry() {
    let base = dspark_config();
    assert!(dspark_matches_target(&base).is_ok(), "the committed dspark_config satisfies the ling_dspark_swa contract");
    let cases: Vec<(&str, fn(&mut LingDsparkConfig))> = vec![
        ("num_attention_heads", |d| d.heads = 32),
        ("qk_nope_head_dim", |d| d.qk_nope_head_dim = 64),
        ("qk_rope_head_dim", |d| d.qk_rope_head_dim = 32),
        ("v_head_dim", |d| d.v_head_dim = 64),
        ("draft layers", |d| d.layers = 4),
        ("swa_window_size", |d| d.swa_window_size = 4096),
    ];
    for (want, mutate) in cases {
        let mut c = base.clone();
        mutate(c.dspark.as_mut().unwrap());
        let e = dspark_matches_target(&c).expect_err(want);
        assert!(e.contains(want), "{want}: {e}");
    }
}

#[test]
fn prefill_fp8_defaults_on_only_for_csa_packs_with_env_override() {
    use gb_model::families::bailing_moe_v3::model::parse_prefill_fp8_toggle;
    assert!(parse_prefill_fp8_toggle(None, true), "Ling-3.3 (CSA) defaults the E4M3 dense prefill arm ON");
    assert!(!parse_prefill_fp8_toggle(None, false), "Ling-3.1/3.2 (non-CSA) keep their pre-PR BF16 prefill");
    assert!(parse_prefill_fp8_toggle(Some("1"), false), "REXL3_LING_PREFILL_FP8=1 opts a non-CSA sibling in");
    assert!(!parse_prefill_fp8_toggle(Some("0"), true), "REXL3_LING_PREFILL_FP8=0 rolls the CSA pack back");
    assert!(parse_prefill_fp8_toggle(Some("1"), true));
    assert!(!parse_prefill_fp8_toggle(Some("0"), false));
    assert!(base_config().is_csa() && dspark_config().is_csa());
    for text in [LING31_CONFIG, LING32_CONFIG] {
        let c = BailingConfig::from_json(&serde_json::from_str(text).unwrap()).unwrap();
        assert!(!c.is_csa());
        assert!(!parse_prefill_fp8_toggle(None, c.is_csa()));
    }
}

#[test]
fn slots4_no_vision_keeps_the_262k_window_with_positive_real_headroom_on_one_spark() {
    use gb_model::families::bailing_moe_v3::engine;
    // The live 1x DGX Spark receipt: `plan_avail_gib=118.67`, `weights_planned_gib=105.63`, `weights_drop_gib=107.60`,
    // `unpriced_model_drop=1.07 GiB` (the 1.125 GiB CSA feature planes are planned). `--slots 4 --no-vision` at 262K
    // chunk 512 must fit under the 3.0 GiB unified multi-slot floor + 2.0 GiB boot overhead with positive real free.
    let cfg = dspark_config();
    let base = engine_options(&MemoryOptions {
        max_context: 262_144,
        prefill_rows: 4096,
        mtp: true,
        vision: None,
        ..MemoryOptions::serving_defaults()
    });
    let profile_at = |rows: usize| {
        let mem = engine_options(&MemoryOptions { prefill_rows: rows, ..base });
        let p = memory_profile(&cfg, &mem).map_err(|e| gb_model::error::ModelError::Config(e.to_string()))?;
        Ok((mem, p))
    };
    let gib = GIB;
    let plan_avail = (11_867 * gib) / 100;
    let weights_planned = (10_563 * gib) / 100;
    let weights_drop = (10_760 * gib) / 100;
    let unpriced_model_drop = (107 * gib) / 100;
    let inputs = engine::PlanInputs {
        cfg: &cfg,
        base,
        profile_at: &profile_at,
        free_after_weights: plan_avail.saturating_sub(weights_planned).saturating_sub(engine::boot_overhead_bytes(true, 4)),
        floor_bytes: engine::family_floor_bytes_slots(8 << 30, 4, true),
        slots: 4,
        kv_tokens_cap: 262_144,
        cache: gb_model::plan::CacheRequest::Off,
        snapshot_bytes: gb_model::families::bailing_moe_v3::backend::snapshot_fixed_bytes(&cfg, false),
        window_tokens: 262_144,
        in_place: true,
        with_mtp: true,
        spill: None,
    };
    assert_eq!(inputs.floor_bytes, engine::UNIFIED_MULTISLOT_FLOOR_BYTES);
    let plan = engine::plan_boot(&inputs).expect("--slots 4 --no-vision fits the full 262K window");
    assert_eq!(plan.chosen.chunk, 2048, "--slots 4 --no-vision keeps chunk 2048 at the full window");
    assert_eq!(plan.chosen.plan.kv_tokens, 262_144);
    let headroom = inputs.free_after_weights - (plan.chosen.plan.planned_bytes(4) + plan.chosen.reserve);
    let real = plan_avail
        .saturating_sub(weights_drop)
        .saturating_sub(plan.chosen.plan.planned_bytes(4) + plan.chosen.reserve)
        .saturating_sub(unpriced_model_drop);
    assert!(headroom >= engine::UNIFIED_MULTISLOT_FLOOR_BYTES);
    assert!(real >= (18 * gib) / 10, "slots 4 --no-vision real free {:.3} GiB < 1.80", real as f64 / gib as f64);
}
