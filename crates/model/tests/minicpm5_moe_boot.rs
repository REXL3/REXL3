//! MiniCPM5-15B-A2.5B synthetic pack writing and fail-closed boot tests.
//!
//! The synthetic pack has the production geometry and valid EXL3 containers filled with deterministic noise. It is not
//! the model and makes no quality or oracle claim; it exercises the closed-world scan/bind, loader, kernel gates,
//! memory admission, KV allocation and forward scratch at the real tensor count and shapes.
//!
//! ```text
//! REXL3_MINICPM5_SYNTH_OUT=<empty dir> [REXL3_MINICPM5_SYNTH_BITS=1] \
//!   cargo test --release -p gb-model --test minicpm5_moe_boot write_a_synthetic_pack -- --ignored --nocapture
//! REXL3_MINICPM5_SYNTH_PACK=<pack> cargo test --release -p gb-model --test minicpm5_moe_boot -- --nocapture --test-threads=1
//! ```

use gb_model::families::minicpm5_moe::boot::{boot, ShapePlan};
use gb_model::families::minicpm5_moe::config::MiniCpm5MoeConfig;
use gb_model::families::minicpm5_moe::inventory::layout;
use gb_model::serve::{PrefixCacheOption, ServeOptions};
use serde_json::{json, Map, Value};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const MARKER_MUL1: u32 = 0x83DC_D12D;

fn config_json() -> Value {
    json!({
        "architectures": ["MiniCPM5MoEForCausalLM"],
        "model_type": "minicpm5_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 28,
        "vocab_size": 130560,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "intermediate_size": 8192,
        "moe_intermediate_size": 512,
        "n_routed_experts": 160,
        "n_shared_experts": 1,
        "num_experts_per_tok": 16,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 3.66,
        "use_gated_attention": true,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 5000000.0,
        "max_position_embeddings": 524288,
        "tie_word_embeddings": false,
        "bos_token_id": 0,
        "eos_token_id": [1, 130073],
        "pad_token_id": 1,
        "quantization_config": {"quant_method": "exl3"}
    })
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self, mag: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * mag
    }
    fn positive_scale(&mut self, mag: f32) -> f32 {
        mag * (0.5 + (self.next() >> 40) as f32 / (1u64 << 24) as f32)
    }
}

fn f16(v: f32) -> u16 {
    gb_exl3::f16::f64_to_f16(v as f64)
}

fn bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn dtype_bytes(d: &str) -> usize {
    match d {
        "I16" | "F16" | "BF16" => 2,
        "I32" | "F32" => 4,
        other => panic!("dtype {other}"),
    }
}

fn svh_magnitude(name: &str) -> f32 {
    if name == "lm_head.svh" {
        0.006
    } else if name.ends_with("self_attn.q_proj.svh")
        || name.ends_with("self_attn.k_proj.svh")
        || name.ends_with("self_attn.v_proj.svh")
    {
        0.006
    } else if name.ends_with("self_attn.o_proj.svh") {
        0.0015
    } else if name.contains("down_proj.svh") {
        0.0015
    } else {
        0.004
    }
}

/// Deterministic finite noise at magnitudes chosen so a 28-layer forward stays finite. The trellis bitstream itself is
/// noise; only the container format and scales are meaningful.
fn fill(name: &str, dtype: &str, shape: &[usize], seed: u64, out: &mut Vec<u8>) {
    let n: usize = shape.iter().product();
    let mut r = Rng(seed | 1);
    out.clear();
    match dtype {
        "I32" if shape.is_empty() => out.extend_from_slice(&MARKER_MUL1.to_le_bytes()),
        "I32" => panic!("{name}: non-scalar I32"),
        "I16" => {
            for _ in 0..n {
                out.extend_from_slice(&(r.next() as u16).to_le_bytes());
            }
        }
        "F16" if name.ends_with(".suh") => {
            for _ in 0..n {
                out.extend_from_slice(&f16(r.positive_scale(1.0)).to_le_bytes());
            }
        }
        "F16" if name.ends_with(".svh") => {
            let mag = svh_magnitude(name);
            for _ in 0..n {
                out.extend_from_slice(&f16(r.positive_scale(mag)).to_le_bytes());
            }
        }
        "BF16" if name.contains("layernorm") || name == "model.norm.weight" => {
            for _ in 0..n {
                out.extend_from_slice(&bf16(1.0 + r.uniform(0.01)).to_le_bytes());
            }
        }
        "BF16" => {
            for _ in 0..n {
                out.extend_from_slice(&bf16(r.uniform(0.02)).to_le_bytes());
            }
        }
        "F32" if name.ends_with("e_score_correction_bias") => {
            out.resize(n * 4, 0);
        }
        "F32" => {
            for _ in 0..n {
                out.extend_from_slice(&r.uniform(0.015).to_le_bytes());
            }
        }
        other => panic!("{name}: dtype {other}"),
    }
    assert_eq!(out.len(), n * dtype_bytes(dtype), "{name}");
}

fn write_file(path: &Path, tensors: &[(&String, &(String, Vec<usize>))], metadata: Value) -> u64 {
    let mut head = Map::new();
    let mut at = 0u64;
    for (name, (dtype, shape)) in tensors {
        let bytes = (shape.iter().product::<usize>() * dtype_bytes(dtype)) as u64;
        head.insert((*name).clone(), json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes]}));
        at += bytes;
    }
    head.insert("__metadata__".into(), metadata);
    let mut text = serde_json::to_vec(&Value::Object(head)).unwrap();
    while text.len() % 8 != 0 {
        text.push(b' ');
    }
    let mut f = BufWriter::with_capacity(1 << 24, std::fs::File::create(path).unwrap());
    f.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&text).unwrap();
    let mut buf = Vec::new();
    for (i, (name, (dtype, shape))) in tensors.iter().enumerate() {
        fill(name, dtype, shape, 0x5EED_5000 + i as u64 * 7919, &mut buf);
        f.write_all(&buf).unwrap();
    }
    f.flush().unwrap();
    at
}

#[test]
#[ignore]
fn write_a_synthetic_pack() {
    let out = PathBuf::from(std::env::var("REXL3_MINICPM5_SYNTH_OUT").expect("REXL3_MINICPM5_SYNTH_OUT"));
    let bits: usize = std::env::var("REXL3_MINICPM5_SYNTH_BITS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    assert!((1..=8).contains(&bits), "bits {bits}");
    std::fs::create_dir_all(&out).unwrap();
    assert!(std::fs::read_dir(&out).unwrap().next().is_none(), "{} is not empty", out.display());
    let root = config_json();
    let cfg = MiniCpm5MoeConfig::from_json(&root).unwrap();
    cfg.check_shapes().unwrap();
    let all = layout(&cfg).tensors_at(bits);
    let tensors: Vec<_> = all.iter().collect();
    let body_bytes = write_file(&out.join("model.safetensors"), &tensors, json!({"format": "pt"}));
    std::fs::write(out.join("config.json"), serde_json::to_vec_pretty(&root).unwrap()).unwrap();
    let weight_map: Map<String, Value> = all.keys().map(|k| (k.clone(), json!("model.safetensors"))).collect();
    std::fs::write(
        out.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"metadata": {}, "weight_map": weight_map})).unwrap(),
    )
    .unwrap();
    eprintln!(
        "ran: {} at {bits} bits: {} tensors, {:.2} GiB payload",
        out.display(),
        all.len(),
        body_bytes as f64 / (1u64 << 30) as f64
    );
}

pub fn synthetic_pack() -> Option<PathBuf> {
    let dir = std::env::var("REXL3_MINICPM5_SYNTH_PACK")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/wikiwayne/.hermes/cache/scratch/minicpm5/synth-pack-1bit"));
    (dir.join("config.json").exists() && dir.join("model.safetensors").exists()).then_some(dir)
}

pub fn small_serve_options(dir: &Path) -> ServeOptions {
    let mut o = ServeOptions::new(dir.to_path_buf());
    o.slots = 1;
    o.slots_auto = false;
    o.max_model_len = 4096;
    o.prefill_chunk = 512;
    o.kv_tokens = None;
    o.kv_headroom_tokens = 0;
    o.floor_bytes = 1 << 30;
    o.allow_unvalidated_pack = true;
    o.prefix_cache = PrefixCacheOption::Off;
    o.vision = None;
    o.drafting = false;
    o
}

fn write_config_only_pack(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config_json()).unwrap()).unwrap();
    // A well-formed empty safetensors file and index: the scan succeeds, and the closed-world bind must be what fails.
    let empty = json!({"__metadata__": {"format": "pt"}});
    let mut text = serde_json::to_vec(&empty).unwrap();
    while text.len() % 8 != 0 {
        text.push(b' ');
    }
    let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&text).unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"metadata": {}, "weight_map": {}})).unwrap(),
    )
    .unwrap();
}

#[test]
fn an_empty_pack_is_refused_by_the_closed_world_before_cuda_or_weight_reads() {
    let dir = std::env::temp_dir().join(format!("rexl3-minicpm5-empty-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    write_config_only_pack(&dir);
    let mut o = small_serve_options(&dir);
    o.allow_unvalidated_pack = true;
    let e = match boot(&o) {
        Ok(_) => panic!("an empty pack booted"),
        Err(e) => e.to_string(),
    };
    assert!(e.contains("MiniCPM5-MoE pack"), "{e}");
    assert!(e.contains("missing"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_synthetic_pack_boots_and_plan_equals_device_allocations() {
    let Some(dir) = synthetic_pack() else {
        eprintln!("not run: no synthetic pack (write one with write_a_synthetic_pack --ignored)");
        return;
    };
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return;
    }
    let o = small_serve_options(&dir);
    let booted = boot(&o).unwrap_or_else(|e| panic!("boot {}: {e}", dir.display()));
    let r = &booted.report;
    assert_eq!((r.tensors, r.groups), (52_740, 13_157));
    assert_eq!(r.weights_arena_used, r.weights_planned);
    assert!(r.weights_auxiliary > 60 * (1 << 20), "{} bytes of expert runtime tables/scales", r.weights_auxiliary);
    assert_eq!(r.state_kv, booted.plan.kv_bytes);
    assert_eq!(r.model_bytes, booted.plan.model_bytes);
    assert!(r.model_bytes.total() <= r.engine_reserve, "{} > {}", r.model_bytes.total(), r.engine_reserve);
    assert!(r.cuda_free_after < r.cuda_free_before);
    assert_eq!(r.shapes.len(), 7, "unique (K,N,bits) shapes: {:?}", r.shapes);
    let head: &ShapePlan = r.shapes.iter().find(|s| s.n == 130_560).expect("lm_head shape");
    assert_eq!(head.k, 2048);
    assert!(head.bits.iter().all(|&b| (1..=8).contains(&b)));
    eprintln!("ran: synthetic boot, plan == alloc, {} shapes gated", r.shapes.len());
}
