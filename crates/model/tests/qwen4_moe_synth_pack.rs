//! A synthetic Qwen4-35B-A3B pack: every text tensor of the family's layout (`families::qwen4_moe::inventory::layout`) at the real
//! shapes, filled with deterministic pseudo-random values, and a small n-gram table. It is NOT the model: its weights are noise.
//! It exists so the engine can run at this model's geometry before a real pack does (every kernel launch at the real sizes, the
//! loader, the state pools, prefill, windows, the draft's taps and rings), where the only meaningful claims are self-consistency
//! ones (a grid-invariant prefill, window == serial, drafted == serial) and "it ran with finite outputs".
//!
//! ```text
//! REXL3_QWEN4_SYNTH_OUT=<empty dir> [REXL3_QWEN4_SYNTH_BITS=2] cargo test --release -p gb-model --test qwen4_moe_synth_pack -- --ignored
//! ```
//!
//! writes `config.json` (the committed config with a table of about 16,000 rows instead of 160 million, and nothing else changed),
//! `model.safetensors` (about 10 GB at 2 bits) with its `model.safetensors.index.json`, and the table's sidecar
//! `ngram_embedding.safetensors` (outside the index, as in a real pack: an unindexed folder would have the table's shards scanned as
//! EXL3 groups and refused). The tower is left out (no
//! tower is loaded by the engine).
use gb_model::families::qwen4_moe::config::Qwen4MoeConfig;
use gb_model::families::qwen4_moe::inventory::{layout, NGRAM_PREFIX, VISION_PREFIX};
use serde_json::{json, Map, Value};
use std::io::{BufWriter, Write};
use std::path::Path;

const CONFIG: &str = include_str!("../../../testdata/qwen4_moe/config.json");
/// The EXL3 `mul1` codebook marker (`gb_exl3::MARKER_MUL1`).
const MARKER_MUL1: u32 = 0x83DC_D12D;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in `[-mag, mag)`.
    fn uniform(&mut self, mag: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * mag
    }
    /// A sign times `mag` times a factor in `[0.5, 1.5)`.
    fn scale(&mut self, mag: f32) -> f32 {
        let sign = if self.next() & 1 == 1 { -1.0 } else { 1.0 };
        sign * mag * (0.5 + (self.next() >> 40) as f32 / (1u64 << 24) as f32)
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
        "I32" => 4,
        "I64" => 8,
        other => panic!("dtype {other}"),
    }
}

/// The bytes of one tensor, by its name and dtype (see the file comment: noise at plausible magnitudes).
fn fill(name: &str, dtype: &str, shape: &[usize], cfg: &Qwen4MoeConfig, seed: u64, out: &mut Vec<u8>) {
    let n: usize = shape.iter().product();
    let mut r = Rng(seed | 1);
    out.clear();
    let mut put16 = |out: &mut Vec<u8>, v: u16| out.extend_from_slice(&v.to_le_bytes());
    match dtype {
        "I32" => out.extend_from_slice(&MARKER_MUL1.to_le_bytes()),
        "I64" => {
            let sizes = cfg.ngram_head_rows();
            let vals: Vec<i64> = if name.ends_with("head_vocab_sizes") {
                sizes.iter().map(|&s| s as i64).collect()
            } else if name.ends_with("head_offsets") {
                sizes.iter().scan(0i64, |at, &s| Some(std::mem::replace(at, *at + s as i64))).collect()
            } else {
                (0..n).map(|i| [0x9E37_79B1i64, 0x85EB_CA6B, 0xC2B2_AE35][i % 3]).collect()
            };
            assert_eq!(vals.len(), n, "{name}");
            vals.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
        }
        "I16" if name.contains(NGRAM_PREFIX) => {
            // packed table rows: an fp16 scale word, then the code bits
            let words = shape[1];
            for i in 0..n {
                let v = if i % words == 0 { f16(0.02) } else { r.next() as u16 };
                put16(out, v);
            }
        }
        "I16" => (0..n).for_each(|_| put16(out, r.next() as u16)),
        "F16" if name.ends_with(".suh") => (0..n).for_each(|_| put16(out, f16(r.scale(1.0)))),
        "F16" if name.ends_with(".svh") => (0..n).for_each(|_| put16(out, f16(r.scale(0.02)))),
        "F16" => (0..n).for_each(|_| put16(out, f16(r.uniform(0.05)))),
        "BF16" => (0..n).for_each(|_| put16(out, bf16(r.uniform(0.05)))),
        other => panic!("{name}: dtype {other}"),
    }
    assert_eq!(out.len(), n * dtype_bytes(dtype), "{name}");
}

/// Write `tensors` (name -> dtype, shape; in name order) to a safetensors file at `path` with `metadata`.
fn write_file(path: &Path, tensors: &[(&String, &(String, Vec<usize>))], metadata: Value, cfg: &Qwen4MoeConfig) -> u64 {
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
        fill(name, dtype, shape, cfg, 0x5EED_0000 + i as u64 * 7919, &mut buf);
        f.write_all(&buf).unwrap();
    }
    f.flush().unwrap();
    at
}

#[test]
#[ignore]
fn write_a_synthetic_pack() {
    let out = std::path::PathBuf::from(std::env::var("REXL3_QWEN4_SYNTH_OUT").expect("REXL3_QWEN4_SYNTH_OUT"));
    let bits: usize = std::env::var("REXL3_QWEN4_SYNTH_BITS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    std::fs::create_dir_all(&out).unwrap();
    assert!(std::fs::read_dir(&out).unwrap().next().is_none(), "{} is not empty", out.display());
    let mut root: Value = serde_json::from_str(CONFIG).unwrap();
    root["text_config"]["ngram_vocab_size_base"] = json!(1000);
    let cfg = Qwen4MoeConfig::from_json(&root).unwrap();
    cfg.check_shapes().unwrap();
    let lay = layout(&cfg).unwrap();
    let all = lay.tensors_at(bits);
    let text: Vec<_> = all.iter().filter(|(k, _)| !k.starts_with(VISION_PREFIX)).collect();
    let (table, body): (Vec<_>, Vec<_>) = text.into_iter().partition(|(k, _)| k.contains(NGRAM_PREFIX));
    // the table's sidecar: the shards first and contiguous (name order puts `shard_10` before `shard_2`, the reader wants file order)
    let shard =
        |k: &str| k.rsplit_once("shard_").and_then(|(_, s)| s.strip_suffix(".trellis")).and_then(|s| s.parse::<usize>().ok());
    let mut shards: Vec<_> = table.iter().filter(|(k, _)| shard(k).is_some()).cloned().collect();
    shards.sort_by_key(|(k, _)| shard(k).unwrap());
    let shard_rows = shards[0].1 .1[0];
    let rows = shard_rows * shards.len();
    assert_eq!(rows, cfg.ngram_rows());
    let mut side = shards;
    side.extend(table.iter().filter(|(k, _)| shard(k).is_none()).cloned());
    let meta = json!({"format": "exl3_ngram_trellis", "codebook": "mul1", "K": bits.to_string(), "rows": rows.to_string(),
                      "shard_rows": shard_rows.to_string(), "row_dim": cfg.ngram_row_dim().to_string()});
    let side_bytes = write_file(&out.join("ngram_embedding.safetensors"), &side, meta, &cfg);
    let body_bytes = write_file(&out.join("model.safetensors"), &body, json!({"format": "pt"}), &cfg);
    std::fs::write(out.join("config.json"), serde_json::to_vec_pretty(&root).unwrap()).unwrap();
    // the index names the body's shard alone: the scan then leaves the sidecar's shards (not EXL3 groups) to the table's reader
    let weight_map: Map<String, Value> = body.iter().map(|(k, _)| ((*k).clone(), json!("model.safetensors"))).collect();
    std::fs::write(
        out.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"metadata": {}, "weight_map": weight_map})).unwrap(),
    )
    .unwrap();
    eprintln!(
        "ran: {} at {bits} bits: {} body tensors ({:.2} GiB), a table of {rows} rows in {} shards ({:.1} MiB)",
        out.display(),
        body.len(),
        body_bytes as f64 / (1u64 << 30) as f64,
        side.len() - 4,
        side_bytes as f64 / (1u64 << 20) as f64
    );
}

/// The synthetic config differs from the committed one in the table's size alone and passes the family's shape check.
#[test]
fn the_synthetic_config_is_the_real_geometry_with_a_small_table() {
    let mut root: Value = serde_json::from_str(CONFIG).unwrap();
    root["text_config"]["ngram_vocab_size_base"] = json!(1000);
    let cfg = Qwen4MoeConfig::from_json(&root).unwrap();
    cfg.check_shapes().unwrap();
    let real = Qwen4MoeConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap();
    assert_eq!(cfg.text, real.text);
    assert_eq!((cfg.ngram_shards, cfg.ngram_row_dim()), (128, 128));
    assert!(cfg.ngram_rows() < 20_000 && cfg.ngram_rows() % 128 == 0, "{}", cfg.ngram_rows());
}
