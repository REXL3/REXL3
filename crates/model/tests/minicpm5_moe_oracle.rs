//! MiniCPM5-MoE forward against an exact effective-weight oracle.
//!
//! No real EXL3 quantization of MiniCPM5 exists yet (that is M6), and the random synthetic pack cannot be compared with
//! the BF16 M3 oracle. This test closes most of that gap without claiming model quality: it writes a full-geometry EXL3
//! pack whose trellises are deterministic noise, decodes every effective dense weight with the CPU EXL3 reference, and
//! runs the MiniCPM5 layer math over those exact effective weights on the host. Layers 2..27 have zero output scales, so
//! they are exact residual identities; layers 0 and 1 exercise dense attention, the dense MLP, routing, 160 experts and
//! the shared expert at production widths. The comparison is a numerical oracle, never a quality or pack-validity claim.
//!
//! ```text
//! REXL3_MINICPM5_ORACLE_OUT=<empty dir> \
//!   cargo test --release -p gb-model --test minicpm5_moe_oracle write_an_effective_weight_oracle_pack -- --ignored --nocapture
//! REXL3_MINICPM5_ORACLE_PACK=<pack> \
//!   cargo test --release -p gb-model --test minicpm5_moe_oracle -- --nocapture --test-threads=1
//! ```

use gb_exl3::checkpoint::{Checkpoint, Entry};
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_model::families::minicpm5_moe::boot::boot;
use gb_model::families::minicpm5_moe::config::MiniCpm5MoeConfig;
use gb_model::families::minicpm5_moe::inventory::layout;
use gb_model::forward::HeadMode;
use gb_model::serve::{PrefixCacheOption, ServeOptions};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gb_cuda::minicpm5_attn::{cpu as attn_cpu, KV_ROW_ELEMS};
use gb_cuda::minicpm5_glue::{qgate_split_rope_mirror, rmsnorm_t5_mirror_row, rope_values};
use gb_cuda::minicpm5_moe::combine_host;
use gb_cuda::minicpm5_router::route_host;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};

const HIDDEN: usize = 2048;
const HEADS: usize = 32;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const QDIM: usize = HEADS * HEAD_DIM;
const QGDIM: usize = 2 * QDIM;
const KVDIM: usize = KV_HEADS * HEAD_DIM;
const DENSE_I: usize = 8192;
const MOE_I: usize = 512;
const EXPERTS: usize = 160;
const TOP_K: usize = 16;
const VOCAB: usize = 130_560;
const ORACLE_VOCAB: usize = 2048;
const LAYERS: usize = 28;
const MARKER_MUL1: u32 = 0x83DC_D12D;

// ---------------------------------------------------------------------------------------------------------------------
// Deterministic full-geometry oracle-pack writer (the same container contract as the noise pack; layers 2..27 exact zero)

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

fn layer_of(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("model.layers.")?;
    let end = rest.find('.')?;
    rest[..end].parse().ok()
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

/// Deterministic finite noise at the same magnitudes as the self-consistency pack, except that every output scale of
/// layers 2..27 is exactly zero. Zero `svh` makes every projection of those layers the exact zero map independent of its
/// trellis, so the residual stream passes through them bit-for-bit.
fn fill(name: &str, dtype: &str, shape: &[usize], seed: u64, out: &mut Vec<u8>) {
    let n: usize = shape.iter().product();
    let mut r = Rng(seed | 1);
    out.clear();
    let zeroed_late_output_scale = name.ends_with(".svh") && layer_of(name).is_some_and(|l| l >= 2);
    match dtype {
        "I32" if shape.is_empty() => out.extend_from_slice(&MARKER_MUL1.to_le_bytes()),
        "I32" => panic!("{name}: non-scalar I32"),
        "I16" => {
            for _ in 0..n {
                out.extend_from_slice(&(r.next() as u16).to_le_bytes());
            }
        }
        "F16" if zeroed_late_output_scale => out.resize(n * 2, 0),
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
        "F32" if name.ends_with("e_score_correction_bias") => out.resize(n * 4, 0),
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
fn write_an_effective_weight_oracle_pack() {
    let out = PathBuf::from(std::env::var("REXL3_MINICPM5_ORACLE_OUT").expect("REXL3_MINICPM5_ORACLE_OUT"));
    std::fs::create_dir_all(&out).unwrap();
    assert!(std::fs::read_dir(&out).unwrap().next().is_none(), "{} is not empty", out.display());
    let root = config_json();
    let cfg = MiniCpm5MoeConfig::from_json(&root).unwrap();
    cfg.check_shapes().unwrap();
    let all = layout(&cfg).tensors_at(1);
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
        "ran: {} at 1 bit: {} tensors, {:.2} GiB payload; layers 2..27 have exact zero output scales",
        out.display(),
        all.len(),
        body_bytes as f64 / (1u64 << 30) as f64
    );
}

// ---------------------------------------------------------------------------------------------------------------------
// Host exact-effective-weight reference

struct OraclePack {
    ck: Checkpoint,
    codebook: Vec<u16>,
    dense_cache: Mutex<BTreeMap<String, Arc<Vec<f64>>>>,
}

impl OraclePack {
    fn open(dir: &Path) -> Self {
        let ck = gb_exl3::checkpoint::scan(dir, true).unwrap();
        Self { ck, codebook: gb_exl3::codebook(gb_exl3::Codebook::Mul1), dense_cache: Mutex::new(BTreeMap::new()) }
    }

    fn shape_of(prefix: &str) -> (usize, usize) {
        if prefix == "lm_head.first2048" {
            (HIDDEN, ORACLE_VOCAB)
        } else if prefix.ends_with("self_attn.q_proj") {
            (HIDDEN, QGDIM)
        } else if prefix.ends_with("self_attn.k_proj") || prefix.ends_with("self_attn.v_proj") {
            (HIDDEN, KVDIM)
        } else if prefix.ends_with("self_attn.o_proj") {
            (QDIM, HIDDEN)
        } else if prefix.contains("mlp.gate_proj") || prefix.contains("mlp.up_proj") {
            (HIDDEN, DENSE_I)
        } else if prefix.contains("mlp.down_proj") {
            (DENSE_I, HIDDEN)
        } else if prefix.contains("experts") || prefix.contains("shared_experts") {
            if prefix.ends_with("down_proj") {
                (MOE_I, HIDDEN)
            } else {
                (HIDDEN, MOE_I)
            }
        } else {
            panic!("no shape rule for {prefix}");
        }
    }

    fn decode_uncached(&self, prefix: &str) -> Arc<Vec<f64>> {
        if prefix == "lm_head.first2048" {
            let g = self.ck.load_group("lm_head").unwrap();
            let (k, n) = (HIDDEN, ORACLE_VOCAB);
            let mut out = vec![0.0; k * n];
            for strip in 0..ORACLE_VOCAB / 128 {
                let s = gb_exl3::decode_strip(&g.trellis, g.kt, g.nt, g.group.bits, &self.codebook, &g.suh, &g.svh, strip);
                for i in 0..k {
                    out[i * n + strip * 128..i * n + (strip + 1) * 128].copy_from_slice(&s[i * 128..(i + 1) * 128]);
                }
            }
            return Arc::new(out);
        }
        let g = self.ck.load_group(prefix).unwrap();
        Arc::new(gb_exl3::decode_weight(&g.trellis, g.kt, g.nt, g.group.bits, &self.codebook, &g.suh, &g.svh))
    }

    /// The mathematically exact effective dense `[K, N]` weight of a quantized linear (Hadamard transforms and both
    /// scale vectors folded in), cached across prompts and experts. This is the reference quantization arithmetic aims at;
    /// it is not an emulation of the kernel's internal fp16/tensor-core rounding.
    fn dense(&self, prefix: &str) -> Arc<Vec<f64>> {
        if let Some(w) = self.dense_cache.lock().unwrap().get(prefix).cloned() {
            return w;
        }
        let decoded = self.decode_uncached(prefix);
        let mut cache = self.dense_cache.lock().unwrap();
        cache.entry(prefix.to_string()).or_insert(decoded).clone()
    }

    fn plain_entry(&self, name: &str) -> &Entry {
        self.ck.plain.get(name).unwrap_or_else(|| panic!("missing plain tensor {name}"))
    }

    fn bf16_tensor(&self, name: &str) -> Vec<u16> {
        self.ck.read_u16(self.plain_entry(name)).unwrap()
    }

    fn f32_tensor(&self, name: &str) -> Vec<f32> {
        self.ck.read_floats(self.plain_entry(name)).unwrap().into_iter().map(|v| v as f32).collect()
    }

    /// Rows `0..ORACLE_VOCAB` of the embedding, without reading the unused 126k rows of the full table.
    fn oracle_embedding(&self) -> Vec<u16> {
        use std::os::unix::fs::FileExt;
        let e = self.plain_entry("model.embed_tokens.weight");
        let (path, off) = self.ck.tensor_location(e).unwrap();
        let count = ORACLE_VOCAB * HIDDEN;
        let mut bytes = vec![0u8; count * 2];
        std::fs::File::open(path).unwrap().read_exact_at(&mut bytes, off).unwrap();
        bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }
}

fn matvec(w: &[f64], x: &[f64], k: usize, n: usize) -> Vec<f64> {
    assert_eq!(w.len(), k * n);
    assert_eq!(x.len(), k);
    let mut y = vec![0.0f64; n];
    for (i, row) in w.chunks_exact(n).enumerate() {
        let xi = x[i];
        for (yy, &ww) in y.iter_mut().zip(row) {
            *yy = xi.mul_add(ww, *yy);
        }
    }
    y
}

fn project(pack: &OraclePack, prefix: &str, x: &[f64]) -> Vec<f64> {
    let (k, n) = OraclePack::shape_of(prefix);
    matvec(&pack.dense(prefix), x, k, n)
}

fn linear_rows(pack: &OraclePack, prefix: &str, x_bits: &[u16], rows: usize) -> (Vec<Vec<f64>>, usize, usize) {
    let (k, n) = OraclePack::shape_of(prefix);
    assert_eq!(x_bits.len(), rows * k);
    let out = (0..rows)
        .map(|r| {
            let x: Vec<f64> = x_bits[r * k..(r + 1) * k].iter().map(|&v| bf16_to_f32(v) as f64).collect();
            project(pack, prefix, &x)
        })
        .collect();
    (out, k, n)
}

fn linear_bf16(pack: &OraclePack, prefix: &str, x_bits: &[u16], rows: usize) -> Vec<u16> {
    let (out, _k, _n) = linear_rows(pack, prefix, x_bits, rows);
    out.into_iter().flatten().map(|v| f32_to_bf16(v as f32)).collect()
}

fn rmsnorm_rows(x: &[u16], w: &[u16], rows: usize) -> Vec<u16> {
    assert_eq!(x.len(), rows * HIDDEN);
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(HIDDEN) {
        out.extend_from_slice(&rmsnorm_t5_mirror_row(row, w, 1e-6));
    }
    out
}

fn add_bf16(a: &[u16], b: &[u16]) -> Vec<u16> {
    a.iter().zip(b).map(|(&x, &y)| f32_to_bf16(bf16_to_f32(x) + bf16_to_f32(y))).collect()
}

fn sigmoid64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn gate_mul_bf16(o: &[u16], gate: &[u16]) -> Vec<u16> {
    o.iter()
        .zip(gate)
        .map(|(&x, &g)| {
            let o = bf16_to_f32(x) as f64;
            let z = bf16_to_f32(g) as f64;
            f32_to_bf16((o * sigmoid64(z)) as f32)
        })
        .collect()
}

fn swiglu_bf16(g: &[u16], u: &[u16]) -> Vec<u16> {
    g.iter()
        .zip(u)
        .map(|(&g, &u)| {
            let x = bf16_to_f32(g) as f64;
            let y = bf16_to_f32(u) as f64;
            f32_to_bf16(((x / (1.0 + (-x).exp())) * y) as f32)
        })
        .collect()
}

fn fp16_rounded_silu_product(g: &[f64], u: &[f64]) -> Vec<f64> {
    g.iter()
        .zip(u)
        .map(|(&g, &u)| {
            let a = (g / (1.0 + (-g).exp())) * u;
            f16_to_f64(f64_to_f16(a))
        })
        .collect()
}

fn expert_mlp(pack: &OraclePack, prefix: &str, x: &[f64]) -> Vec<f64> {
    let gate = project(pack, &format!("{prefix}.gate_proj"), x);
    let up = project(pack, &format!("{prefix}.up_proj"), x);
    let act = fp16_rounded_silu_product(&gate, &up);
    project(pack, &format!("{prefix}.down_proj"), &act)
}

fn shared_mlp(pack: &OraclePack, layer: usize, x: &[f64]) -> Vec<f64> {
    expert_mlp(pack, &format!("model.layers.{layer}.mlp.shared_experts"), x)
}

fn routed_outputs(pack: &OraclePack, x: &[u16], rows: usize, pick: &[i32]) -> Vec<f32> {
    // Decode every expert once in the shared cache, then evaluate all rows routed to it. Independent experts run on scoped
    // worker threads; every scalar output itself is still one fixed-order deterministic computation.
    let mut jobs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); EXPERTS];
    for row in 0..rows {
        for slot in 0..TOP_K {
            let e = pick[row * TOP_K + slot];
            assert!((0..EXPERTS as i32).contains(&e));
            jobs[e as usize].push((row, slot));
        }
    }
    let nonempty = jobs.iter().filter(|j| !j.is_empty()).count();
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8).min(nonempty.max(1));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let e = next.fetch_add(1, Ordering::Relaxed);
                if e >= EXPERTS {
                    break;
                }
                if jobs[e].is_empty() {
                    continue;
                }
                let mut local = Vec::with_capacity(jobs[e].len());
                for &(row, slot) in &jobs[e] {
                    let xrow: Vec<f64> = x[row * HIDDEN..(row + 1) * HIDDEN].iter().map(|&v| bf16_to_f32(v) as f64).collect();
                    let y = expert_mlp(pack, &format!("model.layers.1.mlp.experts.{e}"), &xrow);
                    local.push((row * TOP_K + slot, y));
                }
                results.lock().unwrap().extend(local);
            });
        }
    });
    let mut y = vec![0.0f32; rows * TOP_K * HIDDEN];
    for (pair, v) in results.into_inner().unwrap() {
        for (j, val) in v.into_iter().enumerate() {
            y[pair * HIDDEN + j] = val as f32;
        }
    }
    y
}

struct ReferenceOut {
    layers: Vec<Vec<u16>>,
    logits_2048: Vec<u16>,
    layer1_pick: Vec<i32>,
}

fn host_forward(pack: &OraclePack, ids: &[u32]) -> ReferenceOut {
    let rows = ids.len();
    assert!(rows > 0 && rows <= 4096);
    assert!(ids.iter().all(|&t| (t as usize) < ORACLE_VOCAB));
    let embed = pack.oracle_embedding();
    let mut x = vec![0u16; rows * HIDDEN];
    for (r, &id) in ids.iter().enumerate() {
        let src = id as usize * HIDDEN;
        x[r * HIDDEN..(r + 1) * HIDDEN].copy_from_slice(&embed[src..src + HIDDEN]);
    }

    let max_blocks = rows.div_ceil(256).max(1);
    let table: Vec<i32> = (0..max_blocks as i32).collect();
    let cache_elems = max_blocks * 256 * KV_ROW_ELEMS;
    let slots = vec![0i32; rows];
    let positions: Vec<i32> = (0..rows as i32).collect();
    let (cos, sin) = rope_values(rows, HEAD_DIM, 5_000_000.0);
    let mut layers = Vec::with_capacity(LAYERS);

    for layer in 0..LAYERS {
        if layer >= 2 {
            // Every output scale here is zero in the oracle pack. The zero map cannot alter the residual stream.
            layers.push(x.clone());
            continue;
        }
        let input_norm = pack.bf16_tensor(&format!("model.layers.{layer}.input_layernorm.weight"));
        let post_norm = pack.bf16_tensor(&format!("model.layers.{layer}.post_attention_layernorm.weight"));
        let h = rmsnorm_rows(&x, &input_norm, rows);

        let p = format!("model.layers.{layer}.self_attn");
        let qg = linear_bf16(pack, &format!("{p}.q_proj"), &h, rows);
        let kproj = linear_bf16(pack, &format!("{p}.k_proj"), &h, rows);
        let vproj = linear_bf16(pack, &format!("{p}.v_proj"), &h, rows);
        let (q, gate, krot) = qgate_split_rope_mirror(&qg, &kproj, &cos, &sin, &positions, rows, HEADS, KV_HEADS, HEAD_DIM);
        let mut kcache = vec![0u16; cache_elems];
        let mut vcache = vec![0u16; cache_elems];
        attn_cpu::kv_write_host(&krot, &vproj, &mut kcache, &mut vcache, &table, max_blocks, &slots, &positions);
        let attn = attn_cpu::causal_gqa_ref(&q, &kcache, &vcache, &table, max_blocks, &slots, &positions);
        let gated = gate_mul_bf16(&attn, &gate);
        let proj = linear_bf16(pack, &format!("{p}.o_proj"), &gated, rows);
        x = add_bf16(&x, &proj);

        let h = rmsnorm_rows(&x, &post_norm, rows);
        let ffn = if layer == 0 {
            let p = format!("model.layers.{layer}.mlp");
            let g = linear_bf16(pack, &format!("{p}.gate_proj"), &h, rows);
            let u = linear_bf16(pack, &format!("{p}.up_proj"), &h, rows);
            let a = swiglu_bf16(&g, &u);
            linear_bf16(pack, &format!("{p}.down_proj"), &a, rows)
        } else {
            let gate_w = pack.f32_tensor("model.layers.1.mlp.gate.weight");
            let bias = pack.f32_tensor("model.layers.1.mlp.gate.e_score_correction_bias");
            let (_logits, pick, wts) = route_host(&h, &gate_w, &bias, rows, HIDDEN, EXPERTS, TOP_K, 3.66);
            let routed_pairs = routed_outputs(pack, &h, rows, &pick);
            let mut shared = vec![0.0f32; rows * HIDDEN];
            for row in 0..rows {
                let xrow: Vec<f64> = h[row * HIDDEN..(row + 1) * HIDDEN].iter().map(|&v| bf16_to_f32(v) as f64).collect();
                let sh = shared_mlp(pack, 1, &xrow);
                for j in 0..HIDDEN {
                    shared[row * HIDDEN + j] = sh[j] as f32;
                }
            }
            let out32 = combine_host(&routed_pairs, &pick, &wts, Some(&shared), rows, TOP_K, HIDDEN, EXPERTS);
            out32.into_iter().map(f32_to_bf16).collect()
        };
        x = add_bf16(&x, &ffn);
        layers.push(x.clone());
    }

    let final_norm = pack.bf16_tensor("model.norm.weight");
    let hn = rmsnorm_rows(&x, &final_norm, rows);
    let last = &hn[(rows - 1) * HIDDEN..rows * HIDDEN];
    let xlast: Vec<f64> = last.iter().map(|&v| bf16_to_f32(v) as f64).collect();
    let logits = project(pack, "lm_head.first2048", &xlast);
    let logits_2048 = logits.into_iter().map(|v| f32_to_bf16(v as f32)).collect();
    // The router selection of layer 1 is recomputed here solely as a diagnostic fingerprint for the report.
    let input_norm = pack.bf16_tensor("model.layers.1.post_attention_layernorm.weight");
    let h1 = rmsnorm_rows(&layers[0], &input_norm, rows);
    let gate_w = pack.f32_tensor("model.layers.1.mlp.gate.weight");
    let bias = pack.f32_tensor("model.layers.1.mlp.gate.e_score_correction_bias");
    let (_l, layer1_pick, _w) = route_host(&h1, &gate_w, &bias, rows, HIDDEN, EXPERTS, TOP_K, 3.66);
    ReferenceOut { layers, logits_2048, layer1_pick }
}

// ---------------------------------------------------------------------------------------------------------------------
// Device comparison

fn pack_dir() -> Option<PathBuf> {
    let dir = std::env::var("REXL3_MINICPM5_ORACLE_PACK")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/wikiwayne/.hermes/cache/scratch/minicpm5/oracle-pack-1bit"));
    (dir.join("config.json").exists() && dir.join("model.safetensors").exists()).then_some(dir)
}

fn serve_options(dir: PathBuf) -> ServeOptions {
    let mut o = ServeOptions::new(dir);
    o.slots = 1;
    o.slots_auto = false;
    o.max_model_len = 4096;
    o.prefill_chunk = 512;
    o.floor_bytes = 1 << 30;
    o.allow_unvalidated_pack = true;
    o.prefix_cache = PrefixCacheOption::Off;
    o.vision = None;
    o.drafting = false;
    o
}

fn prompt(n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i as u64 * 2_654_435_761 + 17) % (ORACLE_VOCAB as u64 - 32) + 16) as u32).collect()
}

#[derive(Default, Debug)]
struct Diff {
    exact: usize,
    total: usize,
    max_abs: f64,
    mean_abs: f64,
    cosine: f64,
    got_top1: usize,
    want_top1: usize,
}

fn diff_bf16(got: &[u16], want: &[u16]) -> Diff {
    assert_eq!(got.len(), want.len());
    let mut d = Diff { total: got.len(), ..Default::default() };
    let (mut dot, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    let (mut gbest, mut wbest) = (0usize, 0usize);
    let (mut gbestv, mut wbestv) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let g = bf16_to_f32(g) as f64;
        let w = bf16_to_f32(w) as f64;
        if g.to_bits() == w.to_bits() {
            d.exact += 1;
        }
        let e = (g - w).abs();
        d.max_abs = d.max_abs.max(e);
        d.mean_abs += e;
        dot += g * w;
        aa += g * g;
        bb += w * w;
        if g > gbestv {
            gbestv = g;
            gbest = i;
        }
        if w > wbestv {
            wbestv = w;
            wbest = i;
        }
    }
    d.mean_abs /= d.total.max(1) as f64;
    d.cosine = dot / (aa.sqrt() * bb.sqrt()).max(1e-300);
    d.got_top1 = gbest;
    d.want_top1 = wbest;
    d
}

fn report_diff(name: &str, d: &Diff) {
    eprintln!(
        "{name}: exact {:>6}/{:<6} max abs {:.6e} mean abs {:.6e} cosine {:.9} top1 {}/{}",
        d.exact, d.total, d.max_abs, d.mean_abs, d.cosine, d.got_top1, d.want_top1
    );
}

/// One boot, then 5-row, 17-row and 129-row exact-effective-weight comparisons. The 17-row case is the shape of the M3
/// Tier A per-op oracle rows; 129 rows crosses the engine-wide GEMV/GEMM boundary. The host weights here are the exact
/// dense weights this EXL3 pack decodes to, not the M3 BF16 weights.
#[test]
fn serial_forward_matches_the_exact_effective_weight_oracle() {
    let Some(dir) = pack_dir() else {
        eprintln!("not run: no oracle pack (write one with write_an_effective_weight_oracle_pack --ignored)");
        return;
    };
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return;
    }
    let pack = OraclePack::open(&dir);
    let mut loaded = boot(&serve_options(dir)).unwrap();
    let m = &mut loaded.model;

    for len in [5usize, 17, 129] {
        let ids = prompt(len);
        let reference = host_forward(&pack, &ids);

        m.release(0);
        m.set_capture(true);
        m.prefill_chunk(0, 0, &ids, len, HeadMode::FullLastRow).unwrap();
        m.flush().unwrap();
        let mut logits = vec![0u16; VOCAB];
        m.logits_row(0, &mut logits).unwrap();
        let captured = m.take_captured();
        assert_eq!(captured.len(), LAYERS);

        // First the exact structural fact the host reference relies on: zero-scaled layers 2..27 are bit-exact identities.
        for layer in 2..LAYERS {
            assert_eq!(captured[layer], captured[1], "len {len}: layer {layer} is not a bit-exact residual identity");
        }

        for layer in [0usize, 1] {
            let d = diff_bf16(&captured[layer], &reference.layers[layer]);
            report_diff(&format!("len {len} layer {layer} residual"), &d);
            assert!(d.cosine > 0.999, "len {len} layer {layer}: cosine {:.9}", d.cosine);
            // One projection is pinned below 1e-3 against this dense reference in the kernel tests; a whole layer may
            // accumulate several such projection errors but must not exceed that scale.
            assert!(d.max_abs < 1e-3, "len {len} layer {layer}: max abs {:.6e}", d.max_abs);
        }

        let d = diff_bf16(&logits[..ORACLE_VOCAB], &reference.logits_2048);
        report_diff(&format!("len {len} restricted-vocab logits"), &d);
        assert_eq!(d.got_top1, d.want_top1, "len {len}: top-1 id differs");
        assert!(d.cosine > 0.999, "len {len}: logit cosine {:.9}", d.cosine);
        assert!(d.max_abs < 0.02, "len {len}: logit max abs {:.6e}", d.max_abs);
        eprintln!(
            "ran: len {len}, exact-effective oracle over {} routed picks; layer1 pick fnv {:016x}",
            len * TOP_K,
            reference.layer1_pick.iter().fold(0xcbf29ce484222325u64, |h, &v| (h ^ v as u64).wrapping_mul(0x100000001b3))
        );
    }
}
