//! The Hy4-flash-DFly2-B6 drafter (`HY4DFlyDraftModel`, `model_type` `hy4_angelspec_draft`): its geometry, its tensor
//! inventory and a conversion of its routed experts and backbone linears to EXL3.
//!
//! The drafter rides on the Hy4 flash target but ships as its own checkpoint: three MLA layers whose MLP is a 128-expert
//! MoE with a latent routed path, an attentive hidden-state correction and an MTP fusion head. [`Geometry::from_config`]
//! accepts this model's released geometry and refuses anything else by the field that differs.
//!
//! **Classes.** [`inventory`] lists all 88 tensors of the checkpoint, each with a [`Class`]:
//! - [`Class::Expert`]: the six stacked routed-expert tensors, split per expert into 1,152 EXL3 groups;
//! - [`Class::Backbone`]: the 30 backbone linears (attention, latent projections, shared experts), encoded at the
//!   recipe's backbone width;
//! - [`Class::Correction`]: the eight linears on the acceptance path (`hidden_correction.*`, `mtp_fusion.eh_proj`),
//!   kept as stored;
//! - [`Class::Kept`]: everything else (norms, sinks, the router, vectors, and the linears whose dimensions are not
//!   multiples of [`TILE`]), kept as stored in its own dtype.
//!
//! **Input statistics.** The drafter has no capture folder: its inputs come from its own forward, which this crate does
//! not run. Every encode therefore uses the identity statistic ([`identity_stat`]), so the rounding is unweighted by
//! activations. The summary says so; a calibrated run needs a capture of the drafter's own forward first.
//!
//! **Output.** One EXL3 group per encoded linear under its checkpoint name without `.weight` (the expert names are
//! [`expert_prefix`]'s), the kept tensors verbatim, `config.json` with a `quantization_config` block, and
//! `quant_summary.json`, `README.md` and `SHA256SUMS`. Every group is decoded back with the format's host reference
//! while it is written, and its fidelity (SNR, relative error, cosine) is recorded.

use super::experts::{down_name, gate_up_name, Linear};
use super::layer::{expert_prefix, file_name, parts_of, sha256_file, Encoded, Encoder, InputStat, LayerError};
use super::roles::TILE;
use crate::pack::{write_safetensors, Part};
use crate::source::Source;
use gb_exl3::{checkpoint, Codebook};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::Path;
use std::time::Instant;

/// `model_type` of the released drafter.
pub const MODEL_TYPE: &str = "hy4_angelspec_draft";
/// `architectures[0]` of the released drafter.
pub const ARCHITECTURE: &str = "HY4DFlyDraftModel";
/// The attentive correction's slots per head (`block_gate_bias`, `block_rel_bias` are `[heads, 16]`). Not in
/// `config.json`: the checkpoint pins it.
pub const BLOCK_SLOTS: usize = 16;
/// The routed experts' width when the caller does not choose one.
pub const DEFAULT_EXPERTS_BITS: f64 = 4.0;
/// The backbone linears' width when the caller does not choose one.
pub const DEFAULT_BACKBONE_BITS: f64 = 5.0;
/// The SNR a group reports when its decode is exact (no error to measure).
pub const SNR_CAP_DB: f64 = 200.0;
/// The name of the shard holding the backbone groups and the kept tensors.
pub const DENSE_FILE: &str = "dfly2-b6-dense.safetensors";

/// The drafter's dimensions. [`Geometry::from_config`] pins the released values; [`inventory`] works for any geometry,
/// so the tests build smaller ones directly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub q_rank: usize,
    pub kv_rank: usize,
    pub nope: usize,
    pub rope: usize,
    pub v_dim: usize,
    pub experts: usize,
    /// the routed experts' intermediate width (their gate and up outputs)
    pub expert_inter: usize,
    /// the width the routed experts read and write (the latent)
    pub latent: usize,
    /// the hidden-correction MLP's intermediate width
    pub correction_inter: usize,
}

/// The released drafter's dimensions.
fn released() -> Geometry {
    Geometry {
        hidden: 3072,
        layers: 3,
        heads: 32,
        q_rank: 1024,
        kv_rank: 512,
        nope: 192,
        rope: 64,
        v_dim: 256,
        experts: 128,
        expert_inter: 1536,
        latent: 1536,
        correction_inter: 3072,
    }
}

impl Geometry {
    /// Reads the released drafter's geometry from its `config.json`. Fails closed: a config of another model, a missing,
    /// non-integer or zero field, or any value other than the released one is an error that names the field.
    pub fn from_config(config: &Value) -> Result<Geometry, String> {
        let mt = config.get("model_type").and_then(Value::as_str).unwrap_or("");
        if mt != MODEL_TYPE {
            return Err(format!("config.json: model_type `{mt}` is not {MODEL_TYPE}"));
        }
        let arch = config.get("architectures").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str);
        if arch != Some(ARCHITECTURE) {
            return Err(format!("config.json: architectures does not name {ARCHITECTURE}"));
        }
        let num = |k: &str| -> Result<usize, String> {
            config
                .get(k)
                .and_then(Value::as_u64)
                .filter(|v| *v > 0)
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: `{k}` is missing, not an integer, or zero"))
        };
        let g = Geometry {
            hidden: num("hidden_size")?,
            layers: num("num_hidden_layers")?,
            heads: num("num_attention_heads")?,
            q_rank: num("q_lora_rank")?,
            kv_rank: num("kv_lora_rank")?,
            nope: num("qk_nope_head_dim")?,
            rope: num("qk_rope_head_dim")?,
            v_dim: num("v_head_dim")?,
            experts: num("num_experts")?,
            expert_inter: num("moe_intermediate_size")?,
            latent: num("routed_expert_hidden_size")?,
            correction_inter: num("hidden_correction_intermediate_size")?,
        };
        let want = released();
        let pairs = [
            ("hidden_size", g.hidden, want.hidden),
            ("num_hidden_layers", g.layers, want.layers),
            ("num_attention_heads", g.heads, want.heads),
            ("q_lora_rank", g.q_rank, want.q_rank),
            ("kv_lora_rank", g.kv_rank, want.kv_rank),
            ("qk_nope_head_dim", g.nope, want.nope),
            ("qk_rope_head_dim", g.rope, want.rope),
            ("v_head_dim", g.v_dim, want.v_dim),
            ("num_experts", g.experts, want.experts),
            ("moe_intermediate_size", g.expert_inter, want.expert_inter),
            ("routed_expert_hidden_size", g.latent, want.latent),
            ("hidden_correction_intermediate_size", g.correction_inter, want.correction_inter),
        ];
        for (k, have, released) in pairs {
            if have != released {
                return Err(format!("config.json: `{k}` is {have}; this converter handles only the released {released}"));
            }
        }
        let ints: [(&str, u64); 3] = [("block_size", 6), ("num_shared_experts", 1), ("num_experts_per_tok", 3)];
        for (k, want) in ints {
            let have = config.get(k).and_then(Value::as_u64);
            if have != Some(want) {
                return Err(format!("config.json: `{k}` must be {want}, found {have:?}"));
            }
        }
        let flags = [
            ("enable_hidden_correction", json!(true)),
            ("attentive_correction", json!(true)),
            ("gated_mla", json!(true)),
            ("learnable_sink", json!(true)),
            ("mtp_fusion", json!("slot0")),
            ("draft_mlp_type", json!("moe")),
        ];
        for (k, want) in flags {
            if config.get(k) != Some(&want) {
                return Err(format!("config.json: `{k}` must be {want}"));
            }
        }
        Ok(g)
    }
}

/// What a tensor is for, and so what the recipe does with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// one of the six stacked routed-expert tensors: split per expert, each an EXL3 linear
    Expert,
    /// a backbone linear (attention, latent projections, shared experts): encoded at the backbone width
    Backbone,
    /// a linear on the acceptance path (`hidden_correction.*`, `mtp_fusion.eh_proj`): kept as stored
    Correction,
    /// kept as stored: norms, sinks, the router, vectors, and linears whose dimensions are not multiples of [`TILE`]
    Kept,
}

/// One tensor of the checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub class: Class,
}

impl Tensor {
    pub fn params(&self) -> u64 {
        self.shape.iter().map(|d| *d as u64).product()
    }

    pub fn bytes(&self) -> u64 {
        self.params() * if self.dtype == "F32" { 4 } else { 2 }
    }
}

struct Inv(Vec<Tensor>);

impl Inv {
    fn add(&mut self, name: String, dtype: &'static str, shape: &[usize], class: Class) {
        self.0.push(Tensor { name, dtype, shape: shape.to_vec(), class });
    }

    /// A `[out, in]` BF16 linear: `class` when the format can hold it (both dimensions multiples of [`TILE`]), else kept.
    fn linear(&mut self, name: String, out: usize, inp: usize, class: Class) {
        let class = if out % TILE == 0 && inp % TILE == 0 { class } else { Class::Kept };
        self.add(name, "BF16", &[out, inp], class);
    }

    fn kept(&mut self, name: String, shape: &[usize]) {
        self.add(name, "BF16", shape, Class::Kept);
    }

    fn kept32(&mut self, name: String, shape: &[usize]) {
        self.add(name, "F32", shape, Class::Kept);
    }
}

/// Every tensor of the checkpoint of `g`, in no particular order: 88 for the released geometry.
pub fn inventory(g: &Geometry) -> Vec<Tensor> {
    let mut inv = Inv(Vec::new());
    let (d, h, kv, q) = (g.hidden, g.heads, g.kv_rank, g.q_rank);
    let kv_b = h * (g.nope + g.v_dim);
    let q_b = h * (g.nope + g.rope);
    let o = h * g.v_dim;
    for l in 0..g.layers {
        let p = format!("model.layers.{l}.");
        inv.kept(format!("{p}input_layernorm.weight"), &[d]);
        inv.kept(format!("{p}post_attention_layernorm.weight"), &[d]);
        let a = format!("{p}self_attn.");
        inv.kept(format!("{a}kv_a_layernorm.weight"), &[kv]);
        inv.linear(format!("{a}kv_a_proj_with_mqa.weight"), kv + g.rope, d, Class::Backbone);
        inv.linear(format!("{a}kv_b_proj.weight"), kv_b, kv, Class::Backbone);
        inv.kept32(format!("{a}learnable_sink_param"), &[h]);
        inv.linear(format!("{a}linear_gate.weight"), o, d, Class::Backbone);
        inv.linear(format!("{a}o_proj.weight"), d, o, Class::Backbone);
        inv.kept(format!("{a}post_proj_norm.weight"), &[d]);
        inv.kept(format!("{a}q_a_layernorm.weight"), &[q]);
        inv.linear(format!("{a}q_a_proj.weight"), q, d, Class::Backbone);
        inv.linear(format!("{a}q_b_proj.weight"), q_b, q, Class::Backbone);
        let m = format!("{p}mlp.");
        inv.kept(format!("{m}combine_output_norm.weight"), &[d]);
        inv.kept32(format!("{m}expert_bias"), &[g.experts]);
        inv.add(format!("{m}experts.down_proj"), "BF16", &[g.experts, g.latent, g.expert_inter], Class::Expert);
        inv.add(format!("{m}experts.gate_up_proj"), "BF16", &[g.experts, 2 * g.expert_inter, g.latent], Class::Expert);
        inv.kept32(format!("{m}gate.weight"), &[g.experts, d]);
        inv.linear(format!("{m}routed_expert_down_proj.weight"), g.latent, d, Class::Backbone);
        inv.linear(format!("{m}routed_expert_up_proj.weight"), d, g.latent, Class::Backbone);
        inv.linear(format!("{m}shared_experts.down_proj.weight"), d, g.expert_inter, Class::Backbone);
        inv.linear(format!("{m}shared_experts.gate_proj.weight"), g.expert_inter, d, Class::Backbone);
        inv.linear(format!("{m}shared_experts.up_proj.weight"), g.expert_inter, d, Class::Backbone);
    }
    let c = "model.hidden_correction.attention.";
    inv.linear(format!("{c}block_gate.weight"), h, 2 * d, Class::Correction);
    inv.kept32(format!("{c}block_gate_bias"), &[h, BLOCK_SLOTS]);
    inv.kept32(format!("{c}block_rel_bias"), &[h, BLOCK_SLOTS]);
    inv.kept32(format!("{c}block_sink"), &[h]);
    inv.kept(format!("{c}kv_a_layernorm.weight"), &[kv]);
    inv.linear(format!("{c}kv_b_proj.weight"), kv_b, kv, Class::Correction);
    inv.linear(format!("{c}kv_in.weight"), kv + g.rope, 2 * d, Class::Correction);
    inv.kept32(format!("{c}learnable_sink_param"), &[h]);
    inv.linear(format!("{c}o_proj.weight"), d, o, Class::Correction);
    inv.kept(format!("{c}q_a_layernorm.weight"), &[q]);
    inv.linear(format!("{c}q_b_proj.weight"), q_b, q, Class::Correction);
    inv.linear(format!("{c}q_in.weight"), q, 2 * d, Class::Correction);
    let hc = "model.hidden_correction.";
    inv.linear(format!("{hc}down_proj.weight"), d, g.correction_inter, Class::Correction);
    inv.kept(format!("{hc}embed_norm.weight"), &[d]);
    inv.linear(format!("{hc}gate_proj.weight"), g.correction_inter, 2 * d, Class::Correction);
    inv.kept(format!("{hc}hidden_norm.weight"), &[d]);
    inv.linear(format!("{hc}up_proj.weight"), g.correction_inter, 2 * d, Class::Correction);
    let mt = "model.mtp_fusion.";
    inv.linear(format!("{mt}eh_proj.weight"), d, 2 * d, Class::Correction);
    inv.kept(format!("{mt}enorm.weight"), &[d]);
    inv.kept(format!("{mt}gate"), &[d]);
    inv.kept(format!("{mt}hnorm.weight"), &[d]);
    inv.kept("model.norm.weight".to_string(), &[d]);
    inv.0
}

/// The two encode widths of a conversion. Correction and kept tensors have no width: they are stored as they are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recipe {
    pub experts_bits: f64,
    pub backbone_bits: f64,
}

impl Default for Recipe {
    fn default() -> Recipe {
        Recipe { experts_bits: DEFAULT_EXPERTS_BITS, backbone_bits: DEFAULT_BACKBONE_BITS }
    }
}

impl Recipe {
    /// Both widths must be widths the format stores (see [`crate::core::bits_of`]).
    pub fn validate(&self) -> Result<(), String> {
        for (what, k) in [("experts", self.experts_bits), ("backbone", self.backbone_bits)] {
            if crate::core::bits_of(k).is_none() {
                return Err(format!("{what} width {k} is not a width the format stores (1-8, 1.5, 2.5, 3.5)"));
            }
        }
        Ok(())
    }
}

/// Checks a checkpoint's headers (`name -> (dtype, shape)`) against the inventory of `g`: every tensor present with its
/// dtype and shape, and nothing unexpected. Returns every difference, not the first.
pub fn check_source<'a>(g: &Geometry, have: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>) -> Vec<String> {
    let want: BTreeMap<String, Tensor> = inventory(g).into_iter().map(|t| (t.name.clone(), t)).collect();
    let mut seen = std::collections::BTreeSet::new();
    let mut problems = Vec::new();
    for (name, dtype, shape) in have {
        match want.get(name) {
            None => problems.push(format!("{name}: not a tensor of this model")),
            Some(t) => {
                if t.dtype != dtype || t.shape != shape {
                    problems.push(format!("{name}: is {dtype} {shape:?}, the config implies {} {:?}", t.dtype, t.shape));
                }
                seen.insert(name.to_string());
            }
        }
    }
    problems.extend(want.keys().filter(|k| !seen.contains(*k)).map(|k| format!("{k}: missing")));
    problems
}

/// The identity statistic of a `k`-wide input: one row, so H = I. The drafter has no captured activations.
pub fn identity_stat(k: usize) -> InputStat {
    let mut h_sum = vec![0f32; k * k];
    for i in 0..k {
        h_sum[i * k + i] = 1.0;
    }
    InputStat { k, rows: 1, h_sum }
}

/// How closely a decoded group matches its source weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fidelity {
    pub snr_db: f64,
    /// `||decoded - source|| / ||source||`
    pub rel_err: f64,
    pub cos: f64,
}

/// Fidelity of `decoded` (quantizer orientation, `[k, n]`) against `w`. Fails on a zero source (no SNR to report).
pub fn fidelity(decoded: &[f64], w: &Linear) -> Result<Fidelity, String> {
    if decoded.len() != w.w.len() {
        return Err(format!("decoded {} values for a {} x {} weight", decoded.len(), w.k, w.n));
    }
    if decoded.iter().any(|v| !v.is_finite()) {
        return Err("the decoded weight is not finite".into());
    }
    let (mut num, mut den, mut dot, mut dd) = (0f64, 0f64, 0f64, 0f64);
    for (a, x) in decoded.iter().zip(&w.w) {
        let x = *x as f64;
        num += (a - x) * (a - x);
        den += x * x;
        dot += a * x;
        dd += a * a;
    }
    if den <= 0.0 {
        return Err("the source weight is all zeros, so it has no SNR".into());
    }
    let rel_err = (num / den).sqrt();
    let snr_db = if num > 0.0 { -20.0 * rel_err.log10() } else { SNR_CAP_DB };
    let cos = if dd > 0.0 { dot / (dd.sqrt() * den.sqrt()) } else { 0.0 };
    Ok(Fidelity { snr_db, rel_err, cos })
}

/// Decodes the stored parts of one encoded linear with the format's host reference and measures it against `w`.
fn stored_fidelity(enc: &Encoded, w: &Linear, table: &[u16]) -> Result<Fidelity, String> {
    let suh: Vec<f64> = enc.suh.iter().map(|b| gb_exl3::f16::f16_to_f64(*b)).collect();
    let svh: Vec<f64> = enc.svh.iter().map(|b| gb_exl3::f16::f16_to_f64(*b)).collect();
    if suh.iter().chain(&svh).any(|v| !v.is_finite()) {
        return Err("a stored scale is not finite".into());
    }
    let d = gb_exl3::decode_weight(&enc.trellis, w.k / 16, w.n / 16, enc.bits, table, &suh, &svh);
    fidelity(&d, w)
}

/// One encoded group, as the summary records it.
#[derive(Clone, Debug)]
pub struct GroupRecord {
    pub key: String,
    pub class: Class,
    pub k: usize,
    pub n: usize,
    pub bits: f64,
    pub fidelity: Fidelity,
    pub proxy_err: Option<f64>,
}

/// The prepared input statistic for a `k`-wide input, computed once per width.
fn prep_for<'c, E: Encoder>(
    preps: &'c mut HashMap<usize, E::Prepared>,
    enc: &mut E,
    k: usize,
) -> Result<&'c E::Prepared, LayerError> {
    if let std::collections::hash_map::Entry::Vacant(slot) = preps.entry(k) {
        let p = enc
            .prepare(&format!("{ARCHITECTURE}/identity/k{k}"), &identity_stat(k))
            .map_err(|reason| LayerError::Encode { key: format!("identity k{k}"), reason })?;
        slot.insert(p);
    }
    preps.get(&k).ok_or_else(|| LayerError::Stat(format!("no prepared statistic for k{k}")))
}

/// Encodes one linear and verifies the stored parts, returning the parts and the group's record.
fn encode_one<E: Encoder>(
    enc: &mut E,
    preps: &mut HashMap<usize, E::Prepared>,
    table: &[u16],
    key: &str,
    class: Class,
    w: &Linear,
    bits: f64,
) -> Result<([Part; 4], GroupRecord), LayerError> {
    let prep = prep_for(preps, enc, w.k)?;
    let encoded = enc.encode(prep, key, w).map_err(|reason| LayerError::Encode { key: key.to_string(), reason })?;
    let fidelity = stored_fidelity(&encoded, w, table).map_err(|reason| LayerError::Encode { key: key.to_string(), reason })?;
    let parts = parts_of(key, w, &encoded)?;
    let rec = GroupRecord { key: key.to_string(), class, k: w.k, n: w.n, bits, fidelity, proxy_err: encoded.proxy_err };
    Ok((parts, rec))
}

/// Expert `e` of `layer`: gate and up (stored `[inter, latent]`) and down (stored `[latent, inter]`), in the quantizer's
/// orientation.
fn read_expert(src: &Source, layer: usize, e: usize, g: &Geometry) -> io::Result<(Linear, Linear, Linear)> {
    let (inter, latent) = (g.expert_inter, g.latent);
    let gu = src.raw_rows(&gate_up_name(layer), e, 1)?.to_f32()?;
    let dn = src.raw_rows(&down_name(layer), e, 1)?.to_f32()?;
    if gu.len() != 2 * inter * latent || dn.len() != latent * inter {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("layer {layer} expert {e}: the stacked tensors do not hold the config's shapes"),
        ));
    }
    Ok((
        Linear::from_out_in(&gu[..inter * latent], inter, latent),
        Linear::from_out_in(&gu[inter * latent..], inter, latent),
        Linear::from_out_in(&dn, latent, inter),
    ))
}

/// The fidelity figures of one class's groups, collected for the summary.
#[derive(Default)]
struct Figures {
    snr: Vec<f64>,
    rel: Vec<f64>,
    cos: Vec<f64>,
}

/// The inputs of one conversion.
pub struct Job<'a> {
    pub source: &'a Source,
    /// the source's `config.json` as read; the output's copy gains a `quantization_config` block
    pub config: &'a Value,
    pub geometry: &'a Geometry,
    pub recipe: Recipe,
    pub out_dir: &'a Path,
    /// experts per expert shard (at least 1)
    pub experts_per_file: usize,
    /// recorded in every file's metadata and in the summary (the source checkpoint's revision)
    pub source_revision: &'a str,
}

fn stats(values: &mut [f64]) -> Value {
    values.sort_by(|a, b| a.total_cmp(b));
    match (values.first(), values.last()) {
        (Some(lo), Some(hi)) => json!({"count": values.len(), "min": lo, "median": values[values.len() / 2], "max": hi}),
        _ => json!({"count": 0}),
    }
}

/// Converts the drafter's routed experts and backbone linears to EXL3 and writes the pack to `job.out_dir`. Refuses a
/// source that does not match the config, a width the format does not store, and an output directory that already holds
/// a pack.
pub fn convert<E: Encoder>(job: &Job, enc: &mut E) -> Result<Value, LayerError> {
    let started = Instant::now();
    let (g, src) = (job.geometry, job.source);
    job.recipe.validate().map_err(LayerError::Shape)?;
    if job.experts_per_file == 0 {
        return Err(LayerError::Shape("experts_per_file must be at least 1".into()));
    }
    for (what, d) in [("latent", g.latent), ("expert intermediate", g.expert_inter)] {
        if d % TILE != 0 {
            return Err(LayerError::Shape(format!(
                "the {what} width {d} is not a multiple of {TILE}: the format cannot hold these experts"
            )));
        }
    }
    let have: Vec<(String, String, Vec<usize>)> =
        src.names().filter_map(|n| Some((n.clone(), src.dtype(n)?.to_string(), src.shape(n)?.to_vec()))).collect();
    let problems = check_source(g, have.iter().map(|(n, d, s)| (n.as_str(), d.as_str(), s.as_slice())));
    if !problems.is_empty() {
        return Err(LayerError::Shape(format!(
            "{} difference(s) between the checkpoint and its config, first: {:?}",
            problems.len(),
            &problems[..problems.len().min(10)]
        )));
    }
    if job.out_dir.join("quant_summary.json").exists()
        || std::fs::read_dir(job.out_dir)
            .is_ok_and(|d| d.filter_map(|e| e.ok()).any(|e| e.path().extension().is_some_and(|x| x == "safetensors")))
    {
        return Err(LayerError::Shape(format!(
            "{} already holds a pack; choose an empty output directory",
            job.out_dir.display()
        )));
    }
    std::fs::create_dir_all(job.out_dir)?;

    let table = gb_exl3::codebook(Codebook::Mul1);
    let inv = inventory(g);
    let mut preps: HashMap<usize, E::Prepared> = HashMap::new();
    let mut records: Vec<GroupRecord> = Vec::new();
    let mut files: Vec<Value> = Vec::new();
    let mut encode_secs = 0f64;
    let meta = |extra: &[(&str, Value)]| -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("format".into(), json!("rexl3-quant hy4-dfly2-b6"));
        m.insert("model_type".into(), json!(MODEL_TYPE));
        m.insert("source_revision".into(), json!(job.source_revision));
        for (k, v) in extra {
            m.insert((*k).into(), v.clone());
        }
        m
    };

    // Backbone linears and kept tensors: one shard.
    enc.set_bits(job.recipe.backbone_bits).map_err(LayerError::Shape)?;
    let mut dense: Vec<Part> = Vec::new();
    let mut kept_count = 0usize;
    for t in inv.iter().filter(|t| t.class == Class::Backbone) {
        let key = t.name.strip_suffix(".weight").unwrap_or(&t.name).to_string();
        let (out, inp) = (t.shape[0], t.shape[1]);
        let w = Linear::from_out_in(&src.f32(&t.name)?, out, inp);
        let t0 = Instant::now();
        let bits = job.recipe.backbone_bits;
        let (parts, rec) = encode_one(enc, &mut preps, &table, &key, Class::Backbone, &w, bits)?;
        encode_secs += t0.elapsed().as_secs_f64();
        dense.extend(parts);
        records.push(rec);
    }
    for t in inv.iter().filter(|t| matches!(t.class, Class::Correction | Class::Kept)) {
        let raw = src.raw(&t.name)?;
        dense.push(Part { name: t.name.clone(), dtype: t.dtype, shape: t.shape.clone(), bytes: raw.bytes });
        kept_count += 1;
    }
    let dense_path = job.out_dir.join(DENSE_FILE);
    write_safetensors(&dense_path, &dense, Some(meta(&[("shard", json!("backbone and kept tensors"))])))?;
    files.push(json!({"file": DENSE_FILE, "bytes": std::fs::metadata(&dense_path)?.len(), "sha256": sha256_file(&dense_path)?}));
    drop(dense);

    // Routed experts: one run of experts per shard, layer by layer.
    enc.set_bits(job.recipe.experts_bits).map_err(LayerError::Shape)?;
    for layer in 0..g.layers {
        let mut e0 = 0usize;
        while e0 < g.experts {
            let e1 = (e0 + job.experts_per_file).min(g.experts);
            let mut parts: Vec<Part> = Vec::with_capacity((e1 - e0) * 12);
            for e in e0..e1 {
                let (gate, up, down) = read_expert(src, layer, e, g)?;
                let p = expert_prefix(layer, e);
                let bits = job.recipe.experts_bits;
                for (proj, w) in [("gate_proj", &gate), ("up_proj", &up), ("down_proj", &down)] {
                    let key = format!("{p}{proj}");
                    let t0 = Instant::now();
                    let (group_parts, rec) = encode_one(enc, &mut preps, &table, &key, Class::Expert, w, bits)?;
                    encode_secs += t0.elapsed().as_secs_f64();
                    parts.extend(group_parts);
                    records.push(rec);
                }
            }
            let name = file_name(layer, e0, e1);
            let path = job.out_dir.join(&name);
            let shard_meta = meta(&[("layer", json!(layer)), ("experts", json!(format!("{e0}-{}", e1 - 1)))]);
            write_safetensors(&path, &parts, Some(shard_meta))?;
            files.push(json!({"file": name, "bytes": std::fs::metadata(&path)?.len(), "sha256": sha256_file(&path)?}));
            e0 = e1;
        }
    }

    // Accounting. Input bytes are the checkpoint's tensors; output bytes are the files written.
    let input_bytes: u64 = inv.iter().map(Tensor::bytes).sum();
    let mut output_by_class: BTreeMap<&str, u64> = BTreeMap::new();
    for rec in &records {
        let bytes = (rec.k as u64) * (rec.n as u64) * (rec.bits * 2.0) as u64 / 16;
        *output_by_class.entry(class_name(rec.class)).or_insert(0) += bytes;
    }
    for t in inv.iter().filter(|t| matches!(t.class, Class::Correction | Class::Kept)) {
        *output_by_class.entry(class_name(t.class)).or_insert(0) += t.bytes();
    }
    let output_bytes: u64 = files.iter().map(|f| f["bytes"].as_u64().unwrap_or(0)).sum();

    let mut by_class: BTreeMap<&str, Figures> = BTreeMap::new();
    let mut nonfinite = 0usize;
    for rec in &records {
        let e = by_class.entry(class_name(rec.class)).or_default();
        e.snr.push(rec.fidelity.snr_db);
        e.rel.push(rec.fidelity.rel_err);
        e.cos.push(rec.fidelity.cos);
        if !rec.fidelity.snr_db.is_finite() || !rec.fidelity.rel_err.is_finite() || !rec.fidelity.cos.is_finite() {
            nonfinite += 1;
        }
    }
    if nonfinite > 0 {
        return Err(LayerError::Encode {
            key: "summary".into(),
            reason: format!("{nonfinite} group(s) with a non-finite fidelity figure"),
        });
    }
    let mut error = Map::new();
    for (class, mut f) in by_class {
        let worst_rel = f.rel.iter().cloned().fold(0f64, f64::max);
        let worst_cos = f.cos.iter().cloned().fold(f64::INFINITY, f64::min);
        error.insert(
            class.to_string(),
            json!({"snr_db": stats(&mut f.snr), "rel_err": stats(&mut f.rel), "rel_err_worst": worst_rel, "cos_worst": worst_cos}),
        );
    }
    let groups: Vec<Value> = records
        .iter()
        .map(|r| {
            json!({
                "key": r.key, "class": class_name(r.class), "k": r.k, "n": r.n, "bits": r.bits,
                "snr_db": r.fidelity.snr_db, "rel_err": r.fidelity.rel_err, "cos": r.fidelity.cos, "proxy_err": r.proxy_err,
            })
        })
        .collect();
    let encoded_experts = records.iter().filter(|r| r.class == Class::Expert).count();
    let encoded_backbone = records.iter().filter(|r| r.class == Class::Backbone).count();
    let tensor_counts = json!({
        "total": inv.len(), "expert": inv.iter().filter(|t| t.class == Class::Expert).count(),
        "backbone": inv.iter().filter(|t| t.class == Class::Backbone).count(),
        "correction": inv.iter().filter(|t| t.class == Class::Correction).count(),
        "kept": inv.iter().filter(|t| t.class == Class::Kept).count(),
        "encoded_groups": encoded_experts + encoded_backbone, "encoded_expert_groups": encoded_experts,
        "encoded_backbone_groups": encoded_backbone, "kept_written": kept_count,
    });

    // config.json: the source's, with a quantization block in the form the engine's pack scanner reads.
    let mut cfg = job.config.clone();
    let quant = json!({
        "quant_method": "exl3",
        "bits": {"routed_experts": job.recipe.experts_bits, "backbone": job.recipe.backbone_bits, "correction": "kept", "kept": "as stored"},
        "codebook": "mul1",
        "out_scales": "auto",
        "calibration": {"statistic": "identity", "rows": 0},
        "format": "rexl3-quant hy4-dfly2-b6",
    });
    cfg.as_object_mut()
        .ok_or_else(|| LayerError::Shape("config.json is not an object".into()))?
        .insert("quantization_config".into(), quant);
    let cfg_text = serde_json::to_string_pretty(&cfg).map_err(|e| LayerError::Io(io::Error::other(e)))?;
    std::fs::write(job.out_dir.join("config.json"), cfg_text + "\n")?;

    let secs = started.elapsed().as_secs_f64();
    let summary = json!({
        "format": "rexl3-quant hy4-dfly2-b6 (EXL3 routed experts and backbone linears; kept tensors verbatim)",
        "model_type": MODEL_TYPE,
        "architecture": ARCHITECTURE,
        "source_revision": job.source_revision,
        "recipe": {
            "experts_bits": job.recipe.experts_bits,
            "backbone_bits": job.recipe.backbone_bits,
            "correction": "kept as stored (BF16)",
            "statistic": "identity (no captured activations)",
        },
        "encoder": enc.describe(),
        "tensors": tensor_counts,
        "bytes": {
            "input": input_bytes,
            "output_files": output_bytes,
            "output_by_class_estimate": output_by_class,
        },
        "error": Value::Object(error),
        "nonfinite": nonfinite,
        "seconds": {"encode": encode_secs, "total": secs},
        "files": files,
        "groups": groups,
    });
    let text = serde_json::to_string_pretty(&summary).map_err(|e| LayerError::Io(io::Error::other(e)))?;
    std::fs::write(job.out_dir.join("quant_summary.json"), text + "\n")?;
    std::fs::write(job.out_dir.join("README.md"), readme(&summary))?;
    // checksums of every file the pack holds: the shards, the config, the summary and the README
    let mut names: Vec<String> = files.iter().filter_map(|f| f["file"].as_str().map(str::to_string)).collect();
    names.extend(["config.json", "quant_summary.json", "README.md"].map(str::to_string));
    let mut sums = String::new();
    for n in &names {
        sums.push_str(&format!("{}  {n}\n", sha256_file(&job.out_dir.join(n))?));
    }
    std::fs::write(job.out_dir.join("SHA256SUMS"), sums)?;
    Ok(summary)
}

/// The pack's README: what it holds, how it was made, and what its fidelity figures are.
fn readme(s: &Value) -> String {
    let e = |class: &str, field: &str| s["error"][class][field].clone();
    let t = &s["tensors"];
    format!(
        "# Hy4-flash-DFly2-B6 EXL3 draft pack\n\n\
         Written by `rexl3-quant hy4-dfly2-b6` from the checkpoint at source revision `{rev}`.\n\n\
         - routed experts: {ex} EXL3 groups at {eb} bits (3 layers x 128 experts x gate, up, down)\n\
         - backbone linears: {bb} EXL3 groups at {bbb} bits\n\
         - kept as stored: {co} hidden-correction and MTP linears, and {kp} norms, sinks, the router and the linears whose\n\
           dimensions are not multiples of 128 (BF16 or F32, byte for byte from the source)\n\
         - input statistic: identity (no captured activations). The rounding is not weighted by activations, and this pack\n\
           has not been measured for draft acceptance.\n\
         - fidelity of each group, decoded with the format's host reference against its source weight: routed experts median\n\
           SNR {es} dB (worst {emin} dB, worst relative error {erel}); backbone median SNR {bs} dB\n\n\
         Files: `{shards}` shards, `config.json` (source config plus a `quantization_config` block), `quant_summary.json`\n\
         (every group's figures), `SHA256SUMS`. The engine has no loader for this drafter yet; the pack is a conversion\n\
         output, not a served model.\n",
        rev = s["source_revision"].as_str().unwrap_or("unrecorded"),
        ex = t["encoded_expert_groups"],
        eb = s["recipe"]["experts_bits"],
        bb = t["encoded_backbone_groups"],
        bbb = s["recipe"]["backbone_bits"],
        co = t["correction"],
        kp = t["kept"],
        es = e("expert", "snr_db")["median"],
        emin = e("expert", "snr_db")["min"],
        erel = e("expert", "rel_err_worst"),
        bs = e("backbone", "snr_db")["median"],
        shards = s["files"].as_array().map_or(0, |f| f.len()),
    )
}

fn class_name(c: Class) -> &'static str {
    match c {
        Class::Expert => "expert",
        Class::Backbone => "backbone",
        Class::Correction => "correction",
        Class::Kept => "kept",
    }
}

/// Reads a pack written by [`convert`] back. Every EXL3 group the inventory expects must be present, with its shape and a
/// width, and decode to finite values; every kept tensor must be present with its dtype and shape and hold finite values.
/// `ok` is true only when nothing is missing, extra, mismatched or non-finite.
pub fn verify_pack(dir: &Path) -> Result<Value, LayerError> {
    let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)
        .map_err(|e| LayerError::Stat(format!("{}: config.json: {e}", dir.display())))?;
    let g = Geometry::from_config(&config).map_err(LayerError::Shape)?;
    verify_pack_geometry(dir, &g)
}

/// [`verify_pack`] for a pack of geometry `g` (the released one, or a smaller one a test built).
pub fn verify_pack_geometry(dir: &Path, g: &Geometry) -> Result<Value, LayerError> {
    let ck = checkpoint::scan(dir, false)?;
    let inv = inventory(g);

    // expected EXL3 groups: key -> (k, n), k the input width and n the output width
    let mut want_groups: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut want_plain: BTreeMap<String, (&'static str, Vec<usize>)> = BTreeMap::new();
    for layer in 0..g.layers {
        for e in 0..g.experts {
            let p = expert_prefix(layer, e);
            want_groups.insert(format!("{p}gate_proj"), (g.latent, g.expert_inter));
            want_groups.insert(format!("{p}up_proj"), (g.latent, g.expert_inter));
            want_groups.insert(format!("{p}down_proj"), (g.expert_inter, g.latent));
        }
    }
    for t in &inv {
        match t.class {
            Class::Backbone => {
                want_groups.insert(t.name.strip_suffix(".weight").unwrap_or(&t.name).to_string(), (t.shape[1], t.shape[0]));
            }
            Class::Correction | Class::Kept => {
                want_plain.insert(t.name.clone(), (t.dtype, t.shape.clone()));
            }
            Class::Expert => {}
        }
    }
    let missing: Vec<&String> = want_groups.keys().filter(|k| !ck.groups.contains_key(*k)).collect();
    let extra: Vec<&String> = ck.groups.keys().filter(|k| !want_groups.contains_key(*k)).collect();
    let mut mismatch: Vec<String> = Vec::new();
    let mut bits_seen: BTreeMap<String, usize> = BTreeMap::new();
    for (key, (k, n)) in &want_groups {
        if let Some(grp) = ck.groups.get(key) {
            if (grp.k, grp.n) != (*k, *n) {
                mismatch.push(format!("{key}: is {} x {}, expected {k} x {n}", grp.k, grp.n));
            }
            *bits_seen.entry(format!("{}", grp.bits.as_f64())).or_insert(0) += 1;
        }
    }
    let plain_missing: Vec<&String> = want_plain.keys().filter(|k| !ck.plain.contains_key(*k)).collect();
    for (name, (dtype, shape)) in &want_plain {
        if let Some(e) = ck.plain.get(name) {
            if e.dtype != *dtype || &e.shape != shape {
                mismatch.push(format!("{name}: is {} {:?}, expected {dtype} {shape:?}", e.dtype, e.shape));
            }
        }
    }
    // decode every group; read every kept tensor
    let table_codebook = gb_exl3::codebook(Codebook::Mul1);
    let mut nonfinite = 0usize;
    let mut decoded = 0usize;
    for key in want_groups.keys() {
        if !ck.groups.contains_key(key) {
            continue;
        }
        let lg = ck.load_group(key)?;
        let d = gb_exl3::decode_weight(&lg.trellis, lg.kt, lg.nt, lg.group.bits, &table_codebook, &lg.suh, &lg.svh);
        decoded += 1;
        if d.iter().any(|v| !v.is_finite()) || lg.suh.iter().chain(&lg.svh).any(|v| !v.is_finite()) {
            nonfinite += 1;
        }
    }
    for name in want_plain.keys() {
        if let Some(e) = ck.plain.get(name) {
            let vals = ck.read_floats(e)?;
            if vals.iter().any(|v| !v.is_finite()) {
                nonfinite += 1;
            }
        }
    }
    let ok = missing.is_empty()
        && extra.is_empty()
        && mismatch.is_empty()
        && plain_missing.is_empty()
        && ck.bad.is_empty()
        && nonfinite == 0;
    Ok(json!({
        "ok": ok,
        "groups_expected": want_groups.len(),
        "groups_found": ck.groups.len(),
        "groups_decoded": decoded,
        "groups_missing": missing.iter().take(20).collect::<Vec<_>>(),
        "groups_extra": extra.iter().take(20).collect::<Vec<_>>(),
        "plain_expected": want_plain.len(),
        "plain_found": ck.plain.len(),
        "plain_missing": plain_missing.iter().take(20).collect::<Vec<_>>(),
        "mismatch": mismatch.iter().take(20).collect::<Vec<_>>(),
        "bad": ck.bad.len(),
        "widths": bits_seen,
        "nonfinite": nonfinite,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fidelity_of_an_exact_decode_is_capped_and_a_zero_source_is_refused() {
        let w = Linear { k: 2, n: 2, w: vec![1.0, 0.0, 0.0, 2.0] };
        let f = fidelity(&[1.0, 0.0, 0.0, 2.0], &w).unwrap();
        assert_eq!((f.snr_db, f.rel_err), (SNR_CAP_DB, 0.0));
        assert!((f.cos - 1.0).abs() < 1e-12);
        let off = fidelity(&[1.1, 0.0, 0.0, 2.0], &w).unwrap();
        assert!((off.rel_err - 0.1 / 5f64.sqrt()).abs() < 1e-12, "{off:?}");
        assert!(fidelity(&[0.0; 4], &Linear { k: 2, n: 2, w: vec![0.0; 4] }).is_err());
        assert!(fidelity(&[f64::NAN, 0.0, 0.0, 0.0], &w).is_err());
    }

    #[test]
    fn the_identity_statistic_is_one_row_of_the_identity() {
        let s = identity_stat(3);
        assert_eq!((s.k, s.rows), (3, 1));
        assert_eq!(s.h_sum, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    }
}
