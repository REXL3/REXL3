//! The model's geometry from `config.json`, the source checkpoint's tensor inventory generated from that geometry, and
//! the role each tensor has in a conversion.
//!
//! The inventory is generated, not listed: `tests/hy4_roles.rs` checks it against the names, dtypes and shapes of all
//! 1,964 tensors of the released checkpoint, so a config this code misreads fails a test instead of a conversion.

use serde_json::Value;

/// `model.layers.{L}.engram_layer.lookup_table`'s length. Not in `config.json`; the checkpoint pins it.
pub const NGRAM_LOOKUP_LEN: usize = 120_818;
/// The drafter MLP's width. Not in `config.json`; the checkpoint pins it.
pub const DRAFTER_MLP: usize = 9216;
/// The format's block: a linear is storable when both of its dimensions are multiples of this.
pub const TILE: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    /// sparse attention with the compressed indexer
    Sparse,
    /// sliding-window attention
    Sliding,
}

/// What `config.json` says about the shapes of the checkpoint.
#[derive(Clone, Debug)]
pub struct Geometry {
    pub hidden: usize,
    pub vocab: usize,
    /// per layer
    pub attention: Vec<Attention>,
    /// per layer: true = MoE, false = the dense MLP
    pub moe: Vec<bool>,
    pub dense_mlp: usize,
    pub experts: usize,
    pub shared_experts: usize,
    /// the width the routed experts run at
    pub latent: usize,
    pub expert_inter: usize,
    pub q_rank: usize,
    pub kv_rank: usize,
    /// (heads, key width without rope, rope width, value width)
    pub sparse_heads: (usize, usize, usize, usize),
    pub sliding_heads: (usize, usize, usize, usize),
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_ratio: usize,
    pub streams: usize,
    /// zero-based layers that carry an n-gram table, with the table's rows
    pub ngram: Vec<(usize, usize)>,
    pub ngram_heads: usize,
    pub ngram_row: usize,
    pub vit_layers: usize,
    pub vit_hidden: usize,
    pub vit_mlp: usize,
    pub vit_patch: usize,
    pub vit_channels: usize,
    pub vit_positions: usize,
    pub vit_merge: usize,
    pub drafter_layers: usize,
}

fn num(v: &Value, section: &str, key: &str) -> Result<usize, String> {
    v.get(key)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| format!("config.json: `{section}.{key}` is missing or not a number"))
}

impl Geometry {
    /// Reads the fields the inventory depends on. Anything unexpected is an error that names the field.
    pub fn from_config(config: &Value) -> Result<Geometry, String> {
        let mt = config.get("model_type").and_then(Value::as_str).unwrap_or("");
        if mt != "hy_v4_flash" {
            return Err(format!("config.json: model_type `{mt}` is not hy_v4_flash"));
        }
        let t = config.get("text_config").ok_or("config.json: no text_config")?;
        let v = config.get("vision_config").ok_or("config.json: no vision_config")?;
        let n = |k: &str| num(t, "text_config", k);
        let layers = n("num_hidden_layers")?;
        let strings = |k: &str| -> Result<Vec<String>, String> {
            let a = t.get(k).and_then(Value::as_array).ok_or_else(|| format!("config.json: `text_config.{k}` is missing"))?;
            if a.len() != layers {
                return Err(format!("config.json: `text_config.{k}` has {} entries for {layers} layers", a.len()));
            }
            Ok(a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect())
        };
        let attention = strings("layer_types")?
            .iter()
            .map(|s| match s.as_str() {
                "deepseek_sparse_attention" => Ok(Attention::Sparse),
                "sliding_attention" => Ok(Attention::Sliding),
                o => Err(format!("config.json: layer type `{o}` is not known")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let moe = strings("mlp_layer_types")?
            .iter()
            .map(|s| match s.as_str() {
                "sparse" => Ok(true),
                "dense" => Ok(false),
                o => Err(format!("config.json: MLP layer type `{o}` is not known")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if t.get("use_compressed_indexer").and_then(Value::as_bool) != Some(true) {
            return Err("config.json: `text_config.use_compressed_indexer` must be true".into());
        }
        let hidden = n("hidden_size")?;
        let latent = n("routed_expert_hidden_size")?;
        let ngram_heads = n("engram_n_head_per_ngram")?;
        let orders = n("engram_max_ngram_size")?
            .checked_sub(1)
            .filter(|o| *o >= 1)
            .ok_or("config.json: `text_config.engram_max_ngram_size` must be at least 2")?;
        let per_ngram = n("engram_n_embed_per_ngram")?;
        if per_ngram % ngram_heads != 0 {
            return Err(format!("config.json: {per_ngram} n-gram values do not divide into {ngram_heads} heads"));
        }
        let ids = t.get("engram_layer_ids").and_then(Value::as_array).ok_or("config.json: no `text_config.engram_layer_ids`")?;
        let primes = t
            .get("engram_layer_head_vocab_sizes")
            .and_then(Value::as_object)
            .ok_or("config.json: no `text_config.engram_layer_head_vocab_sizes`")?;
        let mut ngram = Vec::new();
        for id in ids {
            // the ids count layers from one
            let id = id
                .as_u64()
                .filter(|i| *i >= 1 && (*i as usize) <= layers)
                .ok_or("config.json: an `engram_layer_ids` entry is out of range")? as usize;
            let p = primes
                .get(&id.to_string())
                .and_then(Value::as_array)
                .ok_or_else(|| format!("config.json: no head sizes for n-gram layer {id}"))?;
            if p.len() != orders {
                return Err(format!("config.json: n-gram layer {id} has {} orders, expected {orders}", p.len()));
            }
            let mut rows = 0usize;
            for order in p {
                let heads = order
                    .as_array()
                    .filter(|h| h.len() == ngram_heads)
                    .ok_or_else(|| format!("config.json: n-gram layer {id} needs {ngram_heads} heads per order"))?;
                for h in heads {
                    rows += h.as_u64().ok_or("config.json: an n-gram head size is not a number")? as usize;
                }
            }
            ngram.push((id - 1, rows));
        }
        let vn = |k: &str| num(v, "vision_config", k);
        let g = Geometry {
            hidden,
            vocab: n("vocab_size")?,
            attention,
            moe,
            dense_mlp: n("intermediate_size")?,
            experts: n("n_routed_experts")?,
            shared_experts: n("n_shared_experts")?,
            latent,
            expert_inter: n("moe_intermediate_size")?,
            q_rank: n("q_lora_rank")?,
            kv_rank: n("kv_lora_rank")?,
            sparse_heads: (n("num_attention_heads")?, n("qk_nope_head_dim")?, n("qk_rope_head_dim")?, n("v_head_dim")?),
            sliding_heads: (
                n("swa_num_attention_heads")?,
                n("swa_qk_nope_head_dim")?,
                n("swa_qk_rope_head_dim")?,
                n("swa_v_head_dim")?,
            ),
            indexer_heads: n("compressed_indexer_num_attention_heads")?,
            indexer_dim: n("compressed_indexer_head_dim")?,
            indexer_ratio: n("compressed_indexer_compress_ratio")?,
            streams: n("hc_mult")?,
            ngram,
            ngram_heads: ngram_heads * orders,
            ngram_row: per_ngram / ngram_heads,
            vit_layers: vn("num_hidden_layers")?,
            vit_hidden: vn("hidden_size")?,
            vit_mlp: vn("intermediate_size")?,
            vit_patch: vn("patch_size")?,
            vit_channels: vn("num_channels")?,
            vit_positions: vn("max_vit_seq_len")? + 1,
            vit_merge: vn("spatial_merge_size")?,
            drafter_layers: num(config, "config", "dfly_num_hidden_layers")?,
        };
        if g.shared_experts != 1 {
            return Err(format!("config.json: {} shared experts; this converter handles one", g.shared_experts));
        }
        if vn("out_hidden_size")? != hidden {
            return Err("config.json: the vision projector's output width is not the text hidden size".into());
        }
        if n("index_head_dim")? != g.indexer_dim {
            return Err("config.json: `index_head_dim` and `compressed_indexer_head_dim` differ".into());
        }
        Ok(g)
    }

    pub fn layers(&self) -> usize {
        self.attention.len()
    }
}

/// What a conversion does with a source tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// a stacked `[experts, out, in]` tensor: split per expert, each an EXL3 linear
    ExpertStack,
    /// a linear the format can hold (both dimensions multiples of 128); whether it is quantized is the recipe's choice
    Linear,
    /// kept as stored: norms, biases, small or oddly sized tensors, anything in fp32
    Kept,
    /// an n-gram table: its own on-disk format
    NgramTable,
    /// the embedding and the output head
    Vocab,
    /// the vision tower and its projector: kept as stored at first
    Vision,
    /// the drafter: kept as stored at first
    Drafter,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceTensor {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub role: Role,
}

struct Inv(Vec<SourceTensor>);

impl Inv {
    fn add(&mut self, name: String, dtype: &'static str, shape: &[usize], role: Role) {
        self.0.push(SourceTensor { name, dtype, shape: shape.to_vec(), role });
    }
    /// a `[out, in]` weight: [`Role::Linear`] when the format can hold it, else kept
    fn linear(&mut self, name: String, out: usize, inp: usize) {
        let role = if out % TILE == 0 && inp % TILE == 0 { Role::Linear } else { Role::Kept };
        self.add(name, "BF16", &[out, inp], role);
    }
    fn kept(&mut self, name: String, shape: &[usize]) {
        self.add(name, "BF16", shape, Role::Kept);
    }
    fn kept32(&mut self, name: String, shape: &[usize]) {
        self.add(name, "F32", shape, Role::Kept);
    }
}

fn attention(inv: &mut Inv, p: &str, g: &Geometry, heads: (usize, usize, usize, usize), sink_fp32: bool) {
    let (h, nope, rope, v) = heads;
    let d = g.hidden;
    inv.kept(format!("{p}kv_a_layernorm.weight"), &[g.kv_rank]);
    inv.linear(format!("{p}kv_a_proj_with_mqa.weight"), g.kv_rank + rope, d);
    inv.linear(format!("{p}kv_b_proj.weight"), h * (nope + v), g.kv_rank);
    inv.add(format!("{p}learnable_sink_param"), if sink_fp32 { "F32" } else { "BF16" }, &[h], Role::Kept);
    inv.linear(format!("{p}linear_gate.weight"), h * v, d);
    inv.linear(format!("{p}o_proj.weight"), d, h * v);
    inv.kept(format!("{p}post_proj_norm.weight"), &[d]);
    inv.kept(format!("{p}q_a_layernorm.weight"), &[g.q_rank]);
    inv.linear(format!("{p}q_a_proj.weight"), g.q_rank, d);
    inv.linear(format!("{p}q_b_proj.weight"), h * (nope + rope), g.q_rank);
}

/// Every tensor the checkpoint of this geometry holds, in no particular order.
pub fn source_inventory(g: &Geometry) -> Vec<SourceTensor> {
    let mut inv = Inv(Vec::new());
    let d = g.hidden;
    inv.add("lm_head.weight".into(), "BF16", &[g.vocab, d], Role::Vocab);
    inv.add("model.embed_tokens.weight".into(), "BF16", &[g.vocab, d], Role::Vocab);
    inv.kept("model.norm.weight".into(), &[d]);
    inv.kept32("model.hc_head.hc_head_base".into(), &[g.streams]);
    inv.kept32("model.hc_head.hc_head_fn".into(), &[g.streams, g.streams * d]);
    inv.kept32("model.hc_head.hc_head_scale".into(), &[1]);
    for l in 0..g.layers() {
        let p = format!("model.layers.{l}.");
        for hc in ["hc_attn_layer", "hc_mlp_layer"] {
            inv.kept32(format!("{p}{hc}.hc_pre.hc_base"), &[2 * g.streams]);
            inv.kept32(format!("{p}{hc}.hc_pre.hc_fn"), &[2 * g.streams, g.streams * d]);
            inv.kept32(format!("{p}{hc}.hc_pre.hc_scale"), &[2]);
        }
        inv.kept(format!("{p}input_layernorm.weight"), &[d]);
        inv.kept(format!("{p}post_attention_layernorm.weight"), &[d]);
        let a = format!("{p}self_attn.");
        match g.attention[l] {
            Attention::Sparse => {
                attention(&mut inv, &a, g, g.sparse_heads, true);
                let c = format!("{a}compressed_indexer.");
                inv.linear(format!("{c}head_weight_projection.weight"), g.indexer_heads, d);
                inv.kept32(format!("{c}intra_group_ape"), &[g.indexer_ratio, g.indexer_dim]);
                inv.kept32(format!("{c}key_gate_projection.weight"), &[g.indexer_dim, g.indexer_dim]);
                inv.kept32(format!("{c}key_norm.weight"), &[g.indexer_dim]);
                inv.kept32(format!("{c}key_value_projection.weight"), &[g.indexer_dim, g.indexer_dim]);
                inv.linear(format!("{c}query_projection.weight"), g.indexer_heads * g.indexer_dim, g.q_rank);
                inv.kept(format!("{c}token_key_norm.weight"), &[g.indexer_dim]);
                inv.linear(format!("{c}token_key_projection.weight"), g.indexer_dim, d);
            }
            Attention::Sliding => attention(&mut inv, &a, g, g.sliding_heads, true),
        }
        let m = format!("{p}mlp.");
        if g.moe[l] {
            inv.kept(format!("{m}combine_output_norm.weight"), &[d]);
            inv.add(format!("{m}experts.down_proj"), "BF16", &[g.experts, g.latent, g.expert_inter], Role::ExpertStack);
            inv.add(format!("{m}experts.gate_up_proj"), "BF16", &[g.experts, 2 * g.expert_inter, g.latent], Role::ExpertStack);
            inv.kept32(format!("{m}gate.e_score_correction_bias"), &[g.experts]);
            // the router: its rows are experts, and it decides routing, so it is never a quantization candidate
            inv.kept(format!("{m}gate.weight"), &[g.experts, d]);
            inv.linear(format!("{m}routed_expert_down_proj.weight"), g.latent, d);
            inv.linear(format!("{m}routed_expert_up_proj.weight"), d, g.latent);
            inv.linear(format!("{m}shared_experts.down_proj.weight"), d, g.expert_inter);
            inv.linear(format!("{m}shared_experts.gate_proj.weight"), g.expert_inter, d);
            inv.linear(format!("{m}shared_experts.up_proj.weight"), g.expert_inter, d);
        } else {
            inv.linear(format!("{m}down_proj.weight"), d, g.dense_mlp);
            inv.linear(format!("{m}gate_proj.weight"), g.dense_mlp, d);
            inv.linear(format!("{m}up_proj.weight"), g.dense_mlp, d);
            inv.kept(format!("{m}post_fc2_norm.weight"), &[d]);
        }
    }
    for &(l, rows) in &g.ngram {
        let e = format!("model.layers.{l}.engram_layer.");
        let wide = g.ngram_heads * g.ngram_row;
        for s in 0..g.streams {
            inv.kept(format!("{e}key_projs.{s}.bias"), &[d]);
            inv.linear(format!("{e}key_projs.{s}.weight"), d, wide);
            inv.kept(format!("{e}norm_key.{s}.weight"), &[d]);
            inv.kept(format!("{e}norm_query.{s}.weight"), &[d]);
            inv.kept(format!("{e}unified_per_hc_scales.{s}"), &[d]);
        }
        for h in 0..g.ngram_heads {
            inv.kept(format!("{e}lookup_per_head_norms.{h}.weight"), &[g.ngram_row]);
        }
        inv.add(format!("{e}lookup_table"), "I32", &[NGRAM_LOOKUP_LEN], Role::Kept);
        inv.add(format!("{e}multi_head_embedding.embedding.weight"), "BF16", &[rows, g.ngram_row], Role::NgramTable);
        inv.kept(format!("{e}unified_pre_gamma"), &[d]);
        inv.kept(format!("{e}value_proj.bias"), &[d]);
        inv.linear(format!("{e}value_proj.weight"), d, wide);
    }
    // the drafter: sparse-style attention without an indexer, a dense MLP, and its heads
    let mut dr = Inv(Vec::new());
    for l in 0..g.drafter_layers {
        let p = format!("model.dfly_layers.{l}.");
        dr.kept(format!("{p}input_layernorm.weight"), &[d]);
        dr.kept(format!("{p}post_attention_layernorm.weight"), &[d]);
        attention(&mut dr, &format!("{p}self_attn."), g, g.sparse_heads, false);
        dr.linear(format!("{p}mlp.down_proj.weight"), d, DRAFTER_MLP);
        dr.linear(format!("{p}mlp.gate_proj.weight"), DRAFTER_MLP, d);
        dr.linear(format!("{p}mlp.up_proj.weight"), DRAFTER_MLP, d);
    }
    let f = "model.dfly_layers.";
    dr.kept(format!("{f}confidence_head.proj.bias"), &[1]);
    dr.kept(format!("{f}confidence_head.proj.weight"), &[1, d]);
    dr.kept(format!("{f}final_norm.weight"), &[d]);
    dr.linear(format!("{f}hidden_correction.down_proj.weight"), d, d);
    dr.kept(format!("{f}hidden_correction.embed_norm.weight"), &[d]);
    dr.linear(format!("{f}hidden_correction.gate_proj.weight"), d, 2 * d);
    dr.kept(format!("{f}hidden_correction.hidden_norm.weight"), &[d]);
    dr.linear(format!("{f}hidden_correction.up_proj.weight"), d, 2 * d);
    dr.linear(format!("{f}mtp_fusion.eh_proj.weight"), d, 2 * d);
    dr.kept(format!("{f}mtp_fusion.enorm.weight"), &[d]);
    dr.kept(format!("{f}mtp_fusion.gate"), &[d]);
    dr.kept(format!("{f}mtp_fusion.hnorm.weight"), &[d]);
    inv.0.extend(dr.0.into_iter().map(|t| SourceTensor { role: Role::Drafter, ..t }));
    // the vision tower and projector
    let mut vi = Inv(Vec::new());
    let (vh, vm) = (g.vit_hidden, g.vit_mlp);
    vi.kept("vit.embeddings.patch_embedding.bias".into(), &[vh]);
    vi.kept("vit.embeddings.patch_embedding.weight".into(), &[vh, g.vit_channels, g.vit_patch, g.vit_patch]);
    vi.kept("vit.embeddings.position_embedding.weight".into(), &[g.vit_positions, vh]);
    for l in 0..g.vit_layers {
        let p = format!("vit.layers.{l}.");
        for n in ["input_layernorm", "post_attention_layernorm"] {
            vi.kept(format!("{p}{n}.bias"), &[vh]);
            vi.kept(format!("{p}{n}.weight"), &[vh]);
        }
        vi.kept(format!("{p}mlp.dense_4h_to_h.bias"), &[vh]);
        vi.kept(format!("{p}mlp.dense_4h_to_h.weight"), &[vh, vm]);
        vi.kept(format!("{p}mlp.dense_h_to_4h.bias"), &[vm]);
        vi.kept(format!("{p}mlp.dense_h_to_4h.weight"), &[vm, vh]);
        for n in ["k_proj", "o_proj", "q_proj", "v_proj"] {
            vi.kept(format!("{p}self_attn.{n}.bias"), &[vh]);
            vi.kept(format!("{p}self_attn.{n}.weight"), &[vh, vh]);
        }
    }
    let merged = vh * g.vit_merge * g.vit_merge;
    vi.kept("vit.perceive.image_newline".into(), &[d]);
    vi.kept("vit.perceive.norm.weight".into(), &[vh]);
    vi.kept("vit.perceive.proj.0.bias".into(), &[merged]);
    vi.kept("vit.perceive.proj.0.weight".into(), &[merged, vh, g.vit_merge, g.vit_merge]);
    vi.kept("vit.perceive.proj.2.bias".into(), &[d]);
    vi.kept("vit.perceive.proj.2.weight".into(), &[d, merged, 1, 1]);
    inv.0.extend(vi.0.into_iter().map(|t| SourceTensor { role: Role::Vision, ..t }));
    inv.0
}

/// The layer index of a `model.layers.{L}.` tensor.
pub fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("model.layers.")?.split('.').next()?.parse().ok()
}

/// Whether `t` is quantized in the first pass: the routed experts everywhere, and from layer 1 on the three large
/// attention linears. Everything else is kept as stored. This is the set the authors' own 8-bit pack converts (minus
/// the drafter, which stays as stored here).
pub fn in_first_set(t: &SourceTensor) -> bool {
    match t.role {
        Role::ExpertStack => true,
        Role::Linear => {
            layer_of(&t.name).is_some_and(|l| l >= 1)
                && ["self_attn.linear_gate.weight", "self_attn.o_proj.weight", "self_attn.q_b_proj.weight"]
                    .iter()
                    .any(|s| t.name.ends_with(s))
        }
        _ => false,
    }
}

/// Checks a checkpoint's headers (`name -> (dtype, shape)`) against the inventory of its config: every expected tensor
/// present with its dtype and shape, and nothing unexpected. Returns every difference, not the first.
pub fn check_source<'a>(g: &Geometry, have: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>) -> Vec<String> {
    let want: std::collections::BTreeMap<String, SourceTensor> =
        source_inventory(g).into_iter().map(|t| (t.name.clone(), t)).collect();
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
