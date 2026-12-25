//! Hy4 flash configuration (`HYV4FlashForConditionalGeneration`, model type `hy_v4_flash`): parsing, and the checks that refuse
//! a pack whose config says something this family has not implemented, before any weight is read.
//!
//! The model, as far as the engine is concerned: 42 decoder layers of gated multi-head latent attention, 12 of them sparse
//! (every earlier token up to 2,048 keys, then the keys of the 512 four-token groups a compressed indexer selects) and 30
//! sliding (the last 512 tokens); a dense MLP on layer 0 and a 512-expert top-16 mixture of experts that runs in a 1,536-wide
//! latent space on the other 41; four hyper-connection streams with no stream-to-stream mixing; hashed bigram and trigram
//! embedding tables ("Engram") added before four layers; a 27-layer vision tower; and a 5-layer drafter that reuses the
//! target's cache.
//!
//! Three rules, so that a config cannot quietly mean something else:
//!
//! * every key that sets a shape or a branch of the forward is read, and a missing one is an error naming it;
//! * a key whose only supported value is the published one is *pinned* ([`PINNED`]): any other value is refused by name;
//! * a key the forward does not depend on is *ignored* with its reason ([`IGNORED`]); a key that is none of these is unknown
//!   and refused by name, since a new key may change the function.

use crate::family::{Ffn, IndexerMode, LayerSpec, Mixer, Residual};
use serde_json::Value;
use std::path::Path;

/// The architecture name of the model with its vision tower.
pub const ARCH: &str = "HYV4FlashForConditionalGeneration";
/// The architecture name of the text model alone.
pub const ARCH_TEXT: &str = "HYV4FlashForCausalLM";
/// The model type of the full config.
pub const MODEL_TYPE: &str = "hy_v4_flash";
/// The model type of the text config.
pub const MODEL_TYPE_TEXT: &str = "hy_v4_flash_text";

/// The name the checkpoint's config gives a sparse layer.
pub const SPARSE_LAYER: &str = "deepseek_sparse_attention";
/// The reference implementation's name for a sparse layer.
pub const SPARSE_LAYER_REFERENCE: &str = "indexed_attention";
/// The name of a sliding layer, in the config and in the reference alike.
pub const SLIDING_LAYER: &str = "sliding_attention";

/// How a decoder layer attends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    /// Every earlier token while the context is at most `candidate_topk` keys, then the groups the compressed indexer selects.
    Sparse,
    /// The current token and the `sliding_window - 1` before it.
    Sliding,
}

/// The feed-forward block of a decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlpKind {
    Dense,
    /// Routed experts in the latent space plus the full-width shared expert.
    LatentMoe,
}

/// The attention geometry of one layer kind. Keys are `nope + rope` wide and values `v` wide per head; the two widths differ in
/// the published model (192 against 256), so a `kv_b_proj` row block per head splits `nope | v`, never in half.
#[derive(Clone, Debug, PartialEq)]
pub struct AttnGeom {
    pub heads: usize,
    pub nope: usize,
    pub rope: usize,
    pub v: usize,
    pub rope_theta: f64,
    /// Rotary frequencies given to the time, height and width planes; they sum to `rope / 2`.
    pub mrope_section: [usize; 3],
}

impl AttnGeom {
    /// Width of a key: the part without position and the rotary part.
    pub fn qk(&self) -> usize {
        self.nope + self.rope
    }
}

/// One Engram layer: the zero-based decoder layer it is added before, and its hash moduli by n-gram order (bigram first) and
/// head. The moduli are the row counts of the heads' slices of the layer's one table.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramLayer {
    /// Zero-based decoder layer (the config's `engram_layer_ids` are one-based).
    pub layer: usize,
    /// The config's id, which also seeds the layer's hash multipliers.
    pub id: usize,
    pub moduli: Vec<Vec<u64>>,
}

impl EngramLayer {
    /// Rows of the layer's table: the sum of every head's modulus.
    pub fn rows(&self) -> u64 {
        self.moduli.iter().flatten().sum()
    }

    /// First row of each head's slice, in the order the hash ids are produced (order-major).
    pub fn offsets(&self) -> Vec<u64> {
        let mut at = 0;
        self.moduli
            .iter()
            .flatten()
            .map(|m| {
                let o = at;
                at += m;
                o
            })
            .collect()
    }
}

/// The vision tower's sizes, as far as the tensor recipe and the plan need them.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub patch_size: usize,
    pub channels: usize,
    pub merge_size: usize,
    pub out_hidden: usize,
    pub max_image_size: usize,
    pub min_image_size: usize,
    pub max_image_tokens: usize,
    pub rms_norm_eps: f64,
}

impl VisionConfig {
    /// Rows of the learned position table: an unused first row and a `max_image_size / patch_size` square grid.
    pub fn position_rows(&self) -> usize {
        let edge = self.max_image_size / self.patch_size;
        edge * edge + 1
    }

    /// Channels between the merger's two convolutions.
    pub fn merged_channels(&self) -> usize {
        self.hidden * self.merge_size * self.merge_size
    }
}

/// The drafter ("DFly2") as far as the config and the tensor list state it. The reference implementation does not load it, so
/// nothing here is checked against a forward yet.
#[derive(Clone, Debug, PartialEq)]
pub struct DrafterConfig {
    pub layers: usize,
    pub mask_token_id: u32,
    /// Target layers whose cache and whose indexer selection the draft layers reuse, one per draft layer.
    pub target_kv_layers: Vec<usize>,
    pub target_index_layers: Vec<usize>,
    pub speculative_tokens: usize,
    pub hidden_correction: bool,
    /// `"slot0"` (DFly2.0) or `"fuse012"` (DFly2.1).
    pub mtp_fusion: String,
    pub enable_logit_correction: bool,
    pub logit_correction_rank: usize,
    pub logit_correction_intermediate_size: usize,
    pub logit_correction_num_slots: usize,
    pub sample_from_anchor: bool,
    pub confidence_head_with_lc: bool,
    pub has_own_lm_head: bool,
    pub enable_confidence_head: bool,
    pub block_size: usize,
}

/// A Hy4 flash config: every value the forward, the tensor recipe and the memory model depend on.
#[derive(Clone, Debug, PartialEq)]
pub struct Hy4Config {
    /// Width of a residual stream.
    pub hidden: usize,
    /// Decoder layers.
    pub layers: usize,
    /// Tokens of the vocabulary (rows of the embedding and of the head).
    pub vocab: usize,
    /// Epsilon of the model's own norms.
    pub rms_norm_eps: f64,
    /// Longest sequence the model has positions for.
    pub max_position_embeddings: usize,
    /// How each layer attends, in layer order.
    pub attn_kinds: Vec<AttnKind>,
    /// Each layer's feed-forward block, in layer order.
    pub mlp_kinds: Vec<MlpKind>,
    /// Width of the dense MLP of layer 0.
    pub intermediate: usize,
    /// Geometry of the sparse layers.
    pub sparse: AttnGeom,
    /// Geometry of the sliding layers.
    pub sliding: AttnGeom,
    /// Width of the query latent.
    pub q_lora_rank: usize,
    /// Width of the key and value latent, the part of a cached row that is not the rotary key.
    pub kv_lora_rank: usize,
    /// Keys a sliding layer sees, the current token included.
    pub sliding_window: usize,
    /// Each head has a sink logit.
    pub learnable_sink: bool,
    /// Heads of the compressed indexer's query.
    pub ix_heads: usize,
    /// Width of an indexer key and of one head of its query.
    pub ix_head_dim: usize,
    /// Tokens of a group.
    pub ix_ratio: usize,
    /// Groups a row attends to, its own included.
    pub ix_group_topk: usize,
    /// Keys a row attends to at most; up to this many it sees every earlier token.
    pub ix_candidate_topk: usize,
    /// Routed experts of a layer.
    pub experts: usize,
    /// Routed experts a token uses.
    pub experts_per_tok: usize,
    /// Shared experts of a layer.
    pub shared_experts: usize,
    /// Width inside a routed expert, and inside the shared expert per shared expert.
    pub moe_intermediate: usize,
    /// Width of the latent space the routed experts run in.
    pub routed_hidden: usize,
    /// Factor on the normalised routing weights.
    pub routed_scaling_factor: f64,
    /// Magnitude of the clamp inside a routed expert.
    pub swiglu_limit: f64,
    /// Residual streams.
    pub hc_streams: usize,
    /// Added to every hyper-connection weight.
    pub hc_eps: f64,
    /// Largest gain a stream takes a sublayer's output with.
    pub hc_magnitude: f64,
    /// The Engram layers, in layer order.
    pub engram: Vec<EngramLayer>,
    /// Longest n-gram hashed (the orders are 2 up to this).
    pub engram_max_ngram: usize,
    /// Hash heads of one n-gram order.
    pub engram_heads_per_ngram: usize,
    /// Values one n-gram order contributes: its heads' rows concatenated.
    pub engram_embed_per_ngram: usize,
    /// The token that fills an n-gram before the start of a document, and that owns no n-gram itself.
    pub engram_pad_id: u32,
    /// Seed of the hash multipliers.
    pub engram_seed: u64,
    /// Table rows are read through an fp8 round trip with a per-row scale.
    pub engram_fp8: bool,
    /// The head is evaluated in fp32.
    pub lm_head_fp32: bool,
    /// What the config says of the head and the embedding (the checkpoint stores both).
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    /// The image placeholder token, when the pack has a vision tower.
    pub image_token_id: Option<u32>,
    /// The video placeholder token.
    pub video_token_id: Option<u32>,
    /// The token that ends a row of image tokens.
    pub image_newline_token_id: Option<u32>,
    pub vision: Option<VisionConfig>,
    pub drafter: Option<DrafterConfig>,
    /// `quantization_config.quant_method`, or `none` for the bf16 checkpoint.
    pub quant_method: String,
}

/// `text_config` keys with one supported value: (key, the value as JSON, what the value selects). A pack with another value is
/// refused naming the key, because the forward this family implements is the one these values select.
pub const PINNED: &[(&str, &str, &str)] = &[
    ("hidden_act", "\"silu\"", "the MLP and expert activation"),
    ("attention_bias", "false", "no bias on the attention projections"),
    ("use_mla", "true", "multi-head latent attention"),
    ("gated_mla", "true", "the output gate of the attention"),
    ("gating_type", "\"elementwise\"", "one gate value per head channel"),
    ("gate_groups", "1", "an ungrouped gate projection"),
    ("gate_lora_op", "\"none\"", "a full-rank gate projection"),
    ("gate_lora_rank", "null", "a full-rank gate projection"),
    ("o_groups", "1", "an ungrouped output projection"),
    ("o_lora_op", "\"none\"", "a full-rank output projection"),
    ("o_lora_rank", "null", "a full-rank output projection"),
    ("full_nope", "false", "keys with a rotary part"),
    ("sandwich_norm", "true", "a norm after the attention and after the MLP"),
    ("use_dsa", "true", "sparse attention layers"),
    ("use_compressed_indexer", "true", "group selection by the compressed indexer"),
    ("compressed_indexer_key_pooling", "\"gated\"", "gated softmax pooling of a group's token keys"),
    ("compressed_indexer_reuse_fine_indexer", "false", "the indexer's own projections"),
    ("moe_router_use_sigmoid", "true", "sigmoid router scores"),
    ("moe_router_enable_expert_bias", "true", "the router's choice bias"),
    ("norm_topk_prob", "true", "routing weights normalised over the chosen experts"),
    ("n_group", "1", "one expert group"),
    ("topk_group", "1", "one expert group"),
    ("enable_ihc", "true", "hyper-connections without a mixing matrix"),
    ("num_nextn_predict_layers", "0", "no NextN layers (the drafter is separate)"),
    ("engram_isolate_fffd_namespace", "false", "one hash namespace"),
    ("engram_tokenizer_name_or_path", "null", "the token map stored with the checkpoint"),
    ("engram_vocab_map_path", "null", "the token map stored with the checkpoint"),
    // read by nothing in the reference implementation (transformers pull request 50903 at c2ec8505); pinned so that a
    // checkpoint that flips one is looked at before it is served
    ("qk_norm", "true", "not read by the reference: it normalises the query latent and the key latent only"),
    ("dsa_skip_attn_post_norm", "false", "not read by the reference: the post-projection norm always runs"),
];

/// `text_config` keys the forward does not depend on, with the reason.
pub const IGNORED: &[(&str, &str)] = &[
    ("architectures", "names the class; the family is chosen from the top-level name"),
    ("model_type", "names the class"),
    ("attention_dropout", "training only"),
    ("initializer_range", "training only"),
    ("learnable_sink_init", "initial value of a stored tensor"),
    ("moe_aux_loss_coeff", "training only"),
    ("output_router_logits", "an output option of the reference"),
    ("use_cache", "an output option of the reference"),
    ("use_grouped_mm", "an implementation choice of the reference"),
    ("bitwise_backward_align", "training only"),
    ("fast_op_fp32_linear_gemm", "an implementation choice of the authors' engine; not read by the reference"),
    ("return_bos_score", "an output option; not read by the reference"),
    ("return_max_logit", "an output option; not read by the reference"),
    ("ihc_kernel_backend", "an implementation choice; not read by the reference"),
    ("compressed_indexer_skip_fine_select", "not read by the reference; there is no fine indexer in the checkpoint"),
    ("compressed_indexer_stage2_query_block_size", "a blocking size of the authors' engine; not read by the reference"),
    ("compressed_indexer_teacher_pooling_type", "training only"),
    ("compressed_indexer_triton_pooling_min_groups", "an implementation choice of the authors' engine"),
    ("compressed_indexer_use_triton_pooling", "an implementation choice of the authors' engine"),
    ("engram_embed_random_seed", "initialisation of a stored tensor"),
    ("engram_vocab_size", "superseded by engram_layer_head_vocab_sizes; not read by the reference"),
    ("index_head_dim", "the per-token indexer, which this checkpoint does not have"),
    ("index_n_heads", "the per-token indexer, which this checkpoint does not have"),
    ("index_topk", "the per-token indexer, which this checkpoint does not have"),
    ("indexer_types", "the per-token indexer, which this checkpoint does not have"),
    ("head_dim", "derived: the reference overwrites it with qk_rope_head_dim"),
    ("num_key_value_heads", "derived: the reference overwrites it with num_attention_heads"),
    ("qk_head_dim", "derived: checked against qk_nope_head_dim + qk_rope_head_dim"),
    ("swa_qk_head_dim", "derived: checked against swa_qk_nope_head_dim + swa_qk_rope_head_dim"),
    ("quantization_config", "the pack's quantisation block, read from the top level or here by the pack scanner"),
    ("quantization", "the pack's quantisation block"),
];

/// `text_config` keys parsed into [`Hy4Config`].
const PARSED: &[&str] = &[
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
    "rms_norm_eps",
    "max_position_embeddings",
    "layer_types",
    "mlp_layer_types",
    "first_k_dense_replace",
    "intermediate_size",
    "num_attention_heads",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "swa_num_attention_heads",
    "swa_qk_nope_head_dim",
    "swa_qk_rope_head_dim",
    "swa_v_head_dim",
    "swa_pattern",
    "rope_parameters",
    "q_lora_rank",
    "kv_lora_rank",
    "sliding_window",
    "window_size",
    "learnable_sink",
    "compressed_indexer_num_attention_heads",
    "compressed_indexer_head_dim",
    "compressed_indexer_compress_ratio",
    "compressed_indexer_group_topk",
    "compressed_indexer_candidate_topk",
    "n_routed_experts",
    "num_experts_per_tok",
    "n_shared_experts",
    "moe_intermediate_size",
    "routed_expert_hidden_size",
    "routed_scaling_factor",
    "swiglu_limit",
    "hc_mult",
    "hc_eps",
    "hc_magnitude",
    "engram_layer_ids",
    "engram_layer_head_vocab_sizes",
    "engram_max_ngram_size",
    "engram_n_head_per_ngram",
    "engram_n_embed_per_ngram",
    "engram_pad_id",
    "engram_seed",
    "engram_fp8_embedding",
    "enable_lm_head_fp32",
    "tie_word_embeddings",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
];

/// Top-level keys this family knows. Anything else at the top level is refused by name.
const TOP_LEVEL: &[&str] = &[
    "architectures",
    "dtype",
    "model_type",
    "processor_class",
    "transformers_version",
    "text_config",
    "vision_config",
    "speculative_config",
    "spatial_merge_size",
    "image_token_id",
    "image_start_token_id",
    "image_end_token_id",
    "image_newline_token_id",
    "vision_start_token_id",
    "video_token_id",
    "video_start_token_id",
    "video_end_token_id",
    "dfly_mtp_fusion",
    "dfly_target_index_topk",
    "dfly_context_local_window",
    "dfly_enable_hidden_correction",
    "dfly_enable_logit_correction",
    "dfly_logit_correction_rank",
    "dfly_logit_correction_intermediate_size",
    "dfly_logit_correction_num_slots",
    "dfly_confidence_head_with_lc",
    "dfly_sample_from_anchor",
    "dfly_use_mtp_fuse012",
    "dfly_block_size",
    "dfly_num_hidden_layers",
    "dfly_mask_token_id",
    "dfly_target_index_layer",
    "dfly_target_kv_layers",
    "dfly_attn_post_proj_norm",
    "dfly_attn_causal",
    "dfly_enable_confidence_head",
    "dfly_enable_ihc",
    "dfly_enable_lm_head_fp32",
    "dfly_has_own_lm_head",
    "dfly_hidden_correction_intermediate_size",
    "dfly_intermediate_size",
    "dfly_mlp_type",
    "dfly_rms_norm_eps",
    "tie_word_embeddings",
    "quantization_config",
    "quantization",
];

fn usize_list(v: &Value, what: &str) -> Result<Vec<usize>, String> {
    v.as_array()
        .ok_or_else(|| format!("config.json: {what} is missing or not a list"))?
        .iter()
        .map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| format!("config.json: {what} holds a non-integer")))
        .collect()
}

impl Hy4Config {
    /// Parse `config.json` of the pack at `dir` ([`Hy4Config::from_json`]).
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        Self::from_json(&root)
    }

    /// Parse the config. Every key that sets a shape is read from the pack, a missing one is an error naming it, a pinned
    /// key with another value and an unknown key are refused by name. The relations between the fields are checked
    /// ([`Hy4Config::check_structure`]); whether the shapes are ones the kernels implement is a separate question
    /// ([`Hy4Config::check_shapes`]).
    pub fn from_json(root: &Value) -> Result<Self, String> {
        let t = root.get("text_config").ok_or("config.json: text_config is missing")?;
        let tmap = t.as_object().ok_or("config.json: text_config is not an object")?;
        let known = |k: &str| PARSED.contains(&k) || PINNED.iter().any(|p| p.0 == k) || IGNORED.iter().any(|p| p.0 == k);
        let mut unknown: Vec<&str> = tmap.keys().map(String::as_str).filter(|k| !known(k)).collect();
        if let Some(rmap) = root.as_object() {
            unknown.extend(rmap.keys().map(String::as_str).filter(|k| !TOP_LEVEL.contains(k)));
        }
        if !unknown.is_empty() {
            return Err(format!(
                "config.json: keys this family does not know: {} (a new key may change the model's function)",
                unknown.join(", ")
            ));
        }
        let mut wrong = Vec::new();
        for (key, lit, what) in PINNED {
            // Cannot fail: every literal of `PINNED` is valid JSON, which the test
            // `every_pinned_literal_is_json` checks.
            let want: Value = serde_json::from_str(lit).expect("PINNED holds JSON literals");
            match tmap.get(*key) {
                None => wrong.push(format!("text_config.{key} is missing (needs {lit}: {what})")),
                Some(got) if *got != want => {
                    wrong.push(format!("text_config.{key} {got} (this family implements {lit}: {what})"))
                }
                Some(_) => {}
            }
        }
        if !wrong.is_empty() {
            return Err(format!("config.json: Hy4 flash pack not supported: {}", wrong.join("; ")));
        }

        let u = |k: &str| -> Result<usize, String> {
            t.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: text_config.{k} is missing or not an integer"))
        };
        let f = |k: &str| -> Result<f64, String> {
            t.get(k).and_then(|v| v.as_f64()).ok_or_else(|| format!("config.json: text_config.{k} is missing or not a number"))
        };
        let b = |k: &str| -> Result<bool, String> {
            t.get(k).and_then(|v| v.as_bool()).ok_or_else(|| format!("config.json: text_config.{k} is missing or not a boolean"))
        };
        let strings = |k: &str| -> Result<Vec<String>, String> {
            t.get(k)
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("config.json: text_config.{k} is missing or not a list"))?
                .iter()
                .map(|x| x.as_str().map(String::from).ok_or_else(|| format!("config.json: text_config.{k} holds a non-string")))
                .collect()
        };

        let attn_kinds = strings("layer_types")?
            .iter()
            .map(|s| match s.as_str() {
                SPARSE_LAYER | SPARSE_LAYER_REFERENCE => Ok(AttnKind::Sparse),
                SLIDING_LAYER => Ok(AttnKind::Sliding),
                other => Err(format!(
                    "config.json: layer type `{other}` (this family implements `{SPARSE_LAYER}` and `{SLIDING_LAYER}`)"
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mlp_kinds = strings("mlp_layer_types")?
            .iter()
            .map(|s| match s.as_str() {
                "dense" => Ok(MlpKind::Dense),
                "sparse" => Ok(MlpKind::LatentMoe),
                other => Err(format!("config.json: mlp layer type `{other}` (this family implements `dense` and `sparse`)")),
            })
            .collect::<Result<Vec<_>, _>>()?;

        let rope = t.get("rope_parameters").ok_or("config.json: text_config.rope_parameters is missing")?;
        let geom = |names: &[&str], heads: usize, nope: usize, rdim: usize, v: usize| -> Result<AttnGeom, String> {
            let (name, p) = names
                .iter()
                .find_map(|n| rope.get(*n).map(|p| (*n, p)))
                .ok_or_else(|| format!("config.json: rope_parameters.{} is missing", names[0]))?;
            let at = |k: &str| format!("config.json: rope_parameters.{name}.{k}");
            if p.get("rope_type").and_then(|x| x.as_str()) != Some("default") {
                return Err(format!("{} is not \"default\"", at("rope_type")));
            }
            if p.get("mrope_interleaved").and_then(|x| x.as_bool()) != Some(true) {
                return Err(format!("{} is not true (this family implements interleaved planes)", at("mrope_interleaved")));
            }
            let theta = p.get("rope_theta").and_then(|x| x.as_f64()).ok_or_else(|| format!("{} is missing", at("rope_theta")))?;
            let section =
                usize_list(p.get("mrope_section").unwrap_or(&Value::Null), &format!("rope_parameters.{name}.mrope_section"))?;
            let section: [usize; 3] =
                section.try_into().map_err(|s: Vec<usize>| format!("{} has {} entries, not 3", at("mrope_section"), s.len()))?;
            Ok(AttnGeom { heads, nope, rope: rdim, v, rope_theta: theta, mrope_section: section })
        };
        let sparse = geom(
            &[SPARSE_LAYER, SPARSE_LAYER_REFERENCE],
            u("num_attention_heads")?,
            u("qk_nope_head_dim")?,
            u("qk_rope_head_dim")?,
            u("v_head_dim")?,
        )?;
        let sliding = geom(
            &[SLIDING_LAYER],
            u("swa_num_attention_heads")?,
            u("swa_qk_nope_head_dim")?,
            u("swa_qk_rope_head_dim")?,
            u("swa_v_head_dim")?,
        )?;

        // the engram layers, in layer order
        let ids = usize_list(t.get("engram_layer_ids").unwrap_or(&Value::Null), "text_config.engram_layer_ids")?;
        let sizes = t
            .get("engram_layer_head_vocab_sizes")
            .and_then(|v| v.as_object())
            .ok_or("config.json: text_config.engram_layer_head_vocab_sizes is missing or not an object")?;
        let mut engram = Vec::new();
        for &id in &ids {
            let orders = sizes
                .get(&id.to_string())
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("config.json: engram_layer_head_vocab_sizes has no entry for layer id {id}"))?;
            let moduli = orders
                .iter()
                .map(|o| {
                    o.as_array()
                        .ok_or_else(|| format!("config.json: engram_layer_head_vocab_sizes.{id} holds a non-list"))?
                        .iter()
                        .map(|x| {
                            x.as_u64()
                                .ok_or_else(|| format!("config.json: engram_layer_head_vocab_sizes.{id} holds a non-integer"))
                        })
                        .collect::<Result<Vec<u64>, String>>()
                })
                .collect::<Result<Vec<_>, String>>()?;
            if id == 0 {
                return Err("config.json: engram_layer_ids holds 0 (the ids are one-based)".into());
            }
            engram.push(EngramLayer { layer: id - 1, id, moduli });
        }
        if let Some(extra) = sizes.keys().find(|k| !ids.iter().any(|id| id.to_string() == **k)) {
            return Err(format!(
                "config.json: engram_layer_head_vocab_sizes has an entry `{extra}` that engram_layer_ids does not list"
            ));
        }
        engram.sort_by_key(|e| e.layer);

        let top_u32 = |k: &str| root.get(k).and_then(|v| v.as_u64()).map(|v| v as u32);
        let vision = match root.get("vision_config") {
            None | Some(Value::Null) => None,
            Some(v) => Some(Self::vision_from_json(v)?),
        };
        let mut drafter = match root.get("dfly_num_hidden_layers").and_then(|v| v.as_u64()) {
            None | Some(0) => None,
            Some(n) => {
                let top_bool = |k: &str, default: bool| -> Result<bool, String> {
                    match root.get(k) {
                        None | Some(Value::Null) => Ok(default),
                        Some(v) => v.as_bool().ok_or_else(|| format!("config.json: {k} must be a boolean")),
                    }
                };
                let top_usize = |k: &str, default: usize| -> Result<usize, String> {
                    match root.get(k) {
                        None | Some(Value::Null) => Ok(default),
                        Some(v) => v
                            .as_u64()
                            .map(|v| v as usize)
                            .ok_or_else(|| format!("config.json: {k} must be a non-negative integer")),
                    }
                };
                let block_size = top_usize("dfly_block_size", 0)?;
                let speculative_tokens =
                    match root.get("speculative_config").and_then(|s| s.get("num_speculative_tokens")).and_then(|v| v.as_u64()) {
                        Some(v) => {
                            if block_size != 0 && block_size != v as usize + 1 {
                                return Err(format!("config.json: dfly_block_size {block_size} must be predictions + 1"));
                            }
                            v as usize
                        }
                        None => {
                            if block_size < 2 {
                                return Err("config.json: speculative_config.num_speculative_tokens is missing".into());
                            }
                            block_size - 1
                        }
                    };
                let hidden_correction = top_bool("dfly_enable_hidden_correction", false)?;
                let enable_logit_correction = top_bool("dfly_enable_logit_correction", false)?;
                if hidden_correction && enable_logit_correction {
                    return Err(
                        "config.json: dfly_enable_hidden_correction and dfly_enable_logit_correction cannot both be set".into()
                    );
                }
                let confidence_head_with_lc = top_bool("dfly_confidence_head_with_lc", false)?;
                if confidence_head_with_lc && !enable_logit_correction {
                    return Err("config.json: dfly_confidence_head_with_lc requires dfly_enable_logit_correction".into());
                }
                let mtp_fusion = match root.get("dfly_mtp_fusion") {
                    None | Some(Value::Null) => "slot0".to_string(),
                    Some(v) => v.as_str().ok_or("config.json: dfly_mtp_fusion must be a string")?.to_string(),
                };
                if !matches!(mtp_fusion.as_str(), "slot0" | "fuse012") {
                    return Err(format!("config.json: dfly_mtp_fusion `{mtp_fusion}` must be `slot0` or `fuse012`"));
                }
                Some(DrafterConfig {
                    layers: n as usize,
                    mask_token_id: top_u32("dfly_mask_token_id").ok_or("config.json: dfly_mask_token_id is missing")?,
                    target_kv_layers: usize_list(
                        root.get("dfly_target_kv_layers").unwrap_or(&Value::Null),
                        "dfly_target_kv_layers",
                    )?,
                    target_index_layers: usize_list(
                        root.get("dfly_target_index_layer").unwrap_or(&Value::Null),
                        "dfly_target_index_layer",
                    )?,
                    speculative_tokens,
                    hidden_correction,
                    mtp_fusion,
                    enable_logit_correction,
                    logit_correction_rank: top_usize("dfly_logit_correction_rank", 0)?,
                    logit_correction_intermediate_size: top_usize(
                        "dfly_logit_correction_intermediate_size",
                        if enable_logit_correction { n as usize } else { 0 },
                    )?,
                    logit_correction_num_slots: top_usize(
                        "dfly_logit_correction_num_slots",
                        if enable_logit_correction { speculative_tokens } else { 0 },
                    )?,
                    sample_from_anchor: top_bool("dfly_sample_from_anchor", false)?,
                    confidence_head_with_lc,
                    has_own_lm_head: top_bool("dfly_has_own_lm_head", false)?,
                    enable_confidence_head: top_bool("dfly_enable_confidence_head", false)?,
                    block_size: if block_size == 0 { speculative_tokens + 1 } else { block_size },
                })
            }
        };
        if let Some(d) = &mut drafter {
            if d.enable_logit_correction && d.logit_correction_rank == 0 {
                return Err("config.json: dfly_logit_correction_rank must be positive with logit correction".into());
            }
        }
        let quant_method = [Some(root), root.get("text_config")]
            .into_iter()
            .flatten()
            .flat_map(|s| ["quantization_config", "quantization"].into_iter().filter_map(|k| s.get(k)))
            .find_map(|q| q.get("quant_method").and_then(|v| v.as_str()))
            .unwrap_or("none")
            .to_string();

        let cfg = Self {
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            vocab: u("vocab_size")?,
            rms_norm_eps: f("rms_norm_eps")?,
            max_position_embeddings: u("max_position_embeddings")?,
            attn_kinds,
            mlp_kinds,
            intermediate: u("intermediate_size")?,
            sparse,
            sliding,
            q_lora_rank: u("q_lora_rank")?,
            kv_lora_rank: u("kv_lora_rank")?,
            sliding_window: u("sliding_window")?,
            learnable_sink: b("learnable_sink")?,
            ix_heads: u("compressed_indexer_num_attention_heads")?,
            ix_head_dim: u("compressed_indexer_head_dim")?,
            ix_ratio: u("compressed_indexer_compress_ratio")?,
            ix_group_topk: u("compressed_indexer_group_topk")?,
            ix_candidate_topk: u("compressed_indexer_candidate_topk")?,
            experts: u("n_routed_experts")?,
            experts_per_tok: u("num_experts_per_tok")?,
            shared_experts: u("n_shared_experts")?,
            moe_intermediate: u("moe_intermediate_size")?,
            routed_hidden: u("routed_expert_hidden_size")?,
            routed_scaling_factor: f("routed_scaling_factor")?,
            swiglu_limit: f("swiglu_limit")?,
            hc_streams: u("hc_mult")?,
            hc_eps: f("hc_eps")?,
            hc_magnitude: f("hc_magnitude")?,
            engram,
            engram_max_ngram: u("engram_max_ngram_size")?,
            engram_heads_per_ngram: u("engram_n_head_per_ngram")?,
            engram_embed_per_ngram: u("engram_n_embed_per_ngram")?,
            engram_pad_id: u("engram_pad_id")? as u32,
            engram_seed: u("engram_seed")? as u64,
            engram_fp8: b("engram_fp8_embedding")?,
            lm_head_fp32: b("enable_lm_head_fp32")?,
            tie_word_embeddings: b("tie_word_embeddings")?,
            bos_token_id: u("bos_token_id")? as u32,
            eos_token_id: u("eos_token_id")? as u32,
            pad_token_id: u("pad_token_id")? as u32,
            image_token_id: top_u32("image_token_id"),
            video_token_id: top_u32("video_token_id"),
            image_newline_token_id: top_u32("image_newline_token_id"),
            vision,
            drafter,
            quant_method,
        };
        cfg.check_relations(t)?;
        cfg.check_structure()?;
        Ok(cfg)
    }

    fn vision_from_json(v: &Value) -> Result<VisionConfig, String> {
        let u = |k: &str| -> Result<usize, String> {
            v.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| format!("config.json: vision_config.{k} is missing or not an integer"))
        };
        let pinned: &[(&str, Value)] = &[
            ("hidden_act", Value::from("gelu")),
            ("projector_type", Value::from("rmsnorm_mlp_adapter")),
            ("interpolate_mode", Value::from("bilinear")),
            ("add_patchemb_bias", Value::from(true)),
            ("perceive_pre_norm", Value::from(true)),
            ("perceive_post_norm", Value::from(false)),
            ("cat_extra_token", Value::from(0)),
            ("learnable_mlp_pooling_size", Value::from(0)),
            ("temporal_patch_size", Value::from(1)),
            ("spatial_patch_size", Value::from(1)),
        ];
        let wrong: Vec<String> = pinned
            .iter()
            .filter(|(k, want)| v.get(*k) != Some(want))
            .map(|(k, want)| format!("vision_config.{k} {} (this family implements {want})", v.get(*k).unwrap_or(&Value::Null)))
            .collect();
        if !wrong.is_empty() {
            return Err(format!("config.json: Hy4 flash vision tower not supported: {}", wrong.join("; ")));
        }
        let c = VisionConfig {
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            heads: u("num_attention_heads")?,
            intermediate: u("intermediate_size")?,
            patch_size: u("patch_size")?,
            channels: u("num_channels")?,
            merge_size: u("spatial_merge_size")?,
            out_hidden: u("out_hidden_size")?,
            max_image_size: u("max_image_size")?,
            min_image_size: u("min_image_size")?,
            max_image_tokens: u("img_max_token_num")?,
            rms_norm_eps: v
                .get("rms_norm_eps")
                .and_then(|x| x.as_f64())
                .ok_or("config.json: vision_config.rms_norm_eps is missing or not a number")?,
        };
        if c.patch_size == 0 || c.heads == 0 || c.hidden % c.heads != 0 || c.max_image_size % c.patch_size != 0 {
            return Err(format!(
                "config.json: vision_config: hidden {} over {} heads, image side {} over patches of {}",
                c.hidden, c.heads, c.max_image_size, c.patch_size
            ));
        }
        Ok(c)
    }

    /// Keys that restate another key: they must agree with it, or the config is contradictory.
    fn check_relations(&self, t: &Value) -> Result<(), String> {
        let u = |k: &str| t.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let mut bad = Vec::new();
        if let Some(q) = u("qk_head_dim").filter(|&q| q != self.sparse.qk()) {
            bad.push(format!("qk_head_dim {q} is not qk_nope_head_dim + qk_rope_head_dim ({})", self.sparse.qk()));
        }
        if let Some(q) = u("swa_qk_head_dim").filter(|&q| q != self.sliding.qk()) {
            bad.push(format!("swa_qk_head_dim {q} is not swa_qk_nope_head_dim + swa_qk_rope_head_dim ({})", self.sliding.qk()));
        }
        if let Some(k) = u("num_key_value_heads").filter(|&k| k != self.sparse.heads) {
            bad.push(format!(
                "num_key_value_heads {k} is not num_attention_heads ({}): latent attention has no key groups",
                self.sparse.heads
            ));
        }
        let dense = self.mlp_kinds.iter().take_while(|k| **k == MlpKind::Dense).count();
        if u("first_k_dense_replace") != Some(dense) || self.mlp_kinds[dense..].contains(&MlpKind::Dense) {
            bad.push(format!(
                "first_k_dense_replace {:?} does not describe mlp_layer_types ({dense} leading dense layers)",
                u("first_k_dense_replace")
            ));
        }
        match t.get("swa_pattern").map(|v| usize_list(v, "text_config.swa_pattern")) {
            Some(Ok(p)) => {
                let want: Vec<usize> = self.attn_kinds.iter().map(|k| (*k == AttnKind::Sliding) as usize).collect();
                if p != want {
                    bad.push("swa_pattern does not match layer_types".to_string());
                }
            }
            Some(Err(e)) => bad.push(e),
            None => bad.push("swa_pattern is missing".to_string()),
        }
        match t.get("window_size").map(|v| usize_list(v, "text_config.window_size")) {
            Some(Ok(w)) if w == [self.sliding_window.saturating_sub(1), 0] => {}
            Some(Ok(w)) => bad.push(format!("window_size {w:?} is not [sliding_window - 1, 0] ({})", self.sliding_window)),
            Some(Err(e)) => bad.push(e),
            None => bad.push("window_size is missing".to_string()),
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!("config.json: contradictory Hy4 flash config: {}", bad.join("; ")))
        }
    }

    /// The relations a config of any size must satisfy for the recipe to make sense. A synthetic small config passes this;
    /// whether the kernels implement the sizes is [`Hy4Config::check_shapes`].
    pub fn check_structure(&self) -> Result<(), String> {
        let mut bad = Vec::new();
        if self.layers == 0 || self.attn_kinds.len() != self.layers || self.mlp_kinds.len() != self.layers {
            bad.push(format!(
                "layer_types has {} entries and mlp_layer_types {} for {} layers",
                self.attn_kinds.len(),
                self.mlp_kinds.len(),
                self.layers
            ));
        }
        for (name, g) in [("sparse", &self.sparse), ("sliding", &self.sliding)] {
            if g.heads == 0 || g.nope == 0 || g.v == 0 || g.rope == 0 || g.rope % 2 != 0 {
                bad.push(format!("{name} attention: {} heads of {} + {} key and {} value dims", g.heads, g.nope, g.rope, g.v));
            }
            if g.mrope_section.iter().sum::<usize>() * 2 != g.rope {
                bad.push(format!(
                    "{name} attention: mrope_section {:?} does not sum to half the rotary width {}",
                    g.mrope_section, g.rope
                ));
            }
        }
        if self.sparse.rope != self.sliding.rope {
            bad.push(format!(
                "the two attention kinds differ in rotary width ({} and {}); the cached row holds one rotated key",
                self.sparse.rope, self.sliding.rope
            ));
        }
        if self.ix_ratio == 0 || self.ix_group_topk == 0 || self.ix_candidate_topk != self.ix_group_topk * self.ix_ratio {
            bad.push(format!(
                "compressed_indexer_candidate_topk {} is not group_topk {} x compress_ratio {}",
                self.ix_candidate_topk, self.ix_group_topk, self.ix_ratio
            ));
        }
        if self.ix_head_dim < self.sparse.rope || self.ix_heads == 0 {
            bad.push(format!(
                "compressed indexer: {} heads of {} dims cannot carry the {}-wide rotary part",
                self.ix_heads, self.ix_head_dim, self.sparse.rope
            ));
        }
        if self.sliding_window == 0 {
            bad.push("sliding_window 0".to_string());
        }
        if self.experts == 0 || self.experts_per_tok == 0 || self.experts_per_tok > self.experts {
            bad.push(format!("num_experts_per_tok {} of n_routed_experts {}", self.experts_per_tok, self.experts));
        }
        if self.shared_experts != 1 {
            bad.push(format!("n_shared_experts {} (this family implements 1)", self.shared_experts));
        }
        if self.engram_max_ngram < 2
            || self.engram_heads_per_ngram == 0
            || self.engram_embed_per_ngram % self.engram_heads_per_ngram.max(1) != 0
        {
            bad.push(format!(
                "engram: n-grams up to {}, {} heads sharing {} dims",
                self.engram_max_ngram, self.engram_heads_per_ngram, self.engram_embed_per_ngram
            ));
        }
        for e in &self.engram {
            if e.layer >= self.layers {
                bad.push(format!("engram layer id {} is past the last layer", e.id));
            }
            let orders = self.engram_max_ngram.saturating_sub(1);
            if e.moduli.len() != orders || e.moduli.iter().any(|o| o.len() != self.engram_heads_per_ngram || o.contains(&0)) {
                bad.push(format!(
                    "engram_layer_head_vocab_sizes.{}: needs {orders} lists (orders 2 to {}) of {} non-zero sizes",
                    e.id, self.engram_max_ngram, self.engram_heads_per_ngram
                ));
            }
        }
        if self.engram.windows(2).any(|w| w[0].layer == w[1].layer) {
            bad.push("engram_layer_ids lists a layer twice".to_string());
        }
        if let Some(d) = &self.drafter {
            if d.target_kv_layers.len() != d.layers || d.target_index_layers.len() != d.layers {
                bad.push(format!(
                    "drafter: {} layers but {} cache layers and {} index layers",
                    d.layers,
                    d.target_kv_layers.len(),
                    d.target_index_layers.len()
                ));
            }
            for &l in d.target_kv_layers.iter().chain(&d.target_index_layers) {
                if self.attn_kinds.get(l) != Some(&AttnKind::Sparse) {
                    bad.push(format!("drafter: target layer {l} is not a sparse layer"));
                }
            }
        }
        if let Some(v) = &self.vision {
            if v.out_hidden != self.hidden {
                bad.push(format!("vision_config.out_hidden_size {} is not hidden_size {}", v.out_hidden, self.hidden));
            }
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!("config.json: Hy4 flash config not usable: {}", bad.join("; ")))
        }
    }

    /// The published geometry, which is the only one anything has been checked against. A pack of another size is refused by
    /// name before a weight is read: it would load and then run kernels sized for this one.
    pub fn check_shapes(&self) -> Result<(), String> {
        let mut bad = Vec::new();
        let mut want = |name: &str, got: usize, exp: usize| {
            if got != exp {
                bad.push(format!("{name} {got} (this family implements {exp})"));
            }
        };
        want("hidden_size", self.hidden, 3072);
        want("hc_mult", self.hc_streams, 4);
        want("q_lora_rank", self.q_lora_rank, 1024);
        want("kv_lora_rank", self.kv_lora_rank, 512);
        want("num_attention_heads", self.sparse.heads, 32);
        want("swa_num_attention_heads", self.sliding.heads, 64);
        for (p, g) in [("", &self.sparse), ("swa_", &self.sliding)] {
            want(&format!("{p}qk_nope_head_dim"), g.nope, 192);
            want(&format!("{p}qk_rope_head_dim"), g.rope, 64);
            want(&format!("{p}v_head_dim"), g.v, 256);
        }
        want("sliding_window", self.sliding_window, 512);
        want("compressed_indexer_num_attention_heads", self.ix_heads, 16);
        want("compressed_indexer_head_dim", self.ix_head_dim, 128);
        want("compressed_indexer_compress_ratio", self.ix_ratio, 4);
        want("compressed_indexer_group_topk", self.ix_group_topk, 512);
        want("n_routed_experts", self.experts, 512);
        want("num_experts_per_tok", self.experts_per_tok, 16);
        want("moe_intermediate_size", self.moe_intermediate, 1536);
        want("routed_expert_hidden_size", self.routed_hidden, 1536);
        want("engram_max_ngram_size", self.engram_max_ngram, 3);
        want("engram_n_head_per_ngram", self.engram_heads_per_ngram, 8);
        want("engram_n_embed_per_ngram", self.engram_embed_per_ngram, 768);
        if !self.learnable_sink {
            bad.push("learnable_sink false (this family implements the sink logit)".to_string());
        }
        if !self.engram_fp8 && self.drafter.as_ref().is_none_or(|d| d.mtp_fusion != "fuse012") {
            bad.push("engram_fp8_embedding false (this family reads table rows through the fp8 round trip)".to_string());
        }
        if !self.lm_head_fp32 {
            bad.push("enable_lm_head_fp32 false (this family evaluates the head in fp32)".to_string());
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!("Hy4 flash pack not supported: {}", bad.join("; ")))
        }
    }

    /// Layers that attend sparsely.
    pub fn sparse_layers(&self) -> usize {
        self.attn_kinds.iter().filter(|k| **k == AttnKind::Sparse).count()
    }

    /// Layers that attend over the sliding window.
    pub fn sliding_layers(&self) -> usize {
        self.attn_kinds.iter().filter(|k| **k == AttnKind::Sliding).count()
    }

    /// The geometry of one attention kind.
    pub fn geom(&self, kind: AttnKind) -> &AttnGeom {
        match kind {
            AttnKind::Sparse => &self.sparse,
            AttnKind::Sliding => &self.sliding,
        }
    }

    /// Values cached per token and attention layer: the normalised latent and the one rotated key shared by every head.
    pub fn kv_row(&self) -> usize {
        self.kv_lora_rank + self.sparse.rope
    }

    /// The Engram layer added before decoder layer `layer`, if any.
    pub fn engram_at(&self, layer: usize) -> Option<&EngramLayer> {
        self.engram.iter().find(|e| e.layer == layer)
    }

    /// Width of one Engram table row.
    pub fn engram_row(&self) -> usize {
        self.engram_embed_per_ngram / self.engram_heads_per_ngram
    }

    /// Width of the concatenated, per-head-normalised Engram rows of one token (every order, every head).
    pub fn engram_width(&self) -> usize {
        (self.engram_max_ngram - 1) * self.engram_embed_per_ngram
    }

    /// The trunk's layers, in order. A sparse layer scores its own selection; a sliding layer has no indexer and is reported
    /// with the nearest mixer the shared recipe names (see the family module for what the recipe cannot say yet).
    pub fn layer_specs(&self) -> Vec<LayerSpec> {
        self.attn_kinds
            .iter()
            .zip(&self.mlp_kinds)
            .map(|(a, m)| LayerSpec {
                mixer: match a {
                    AttnKind::Sparse => Mixer::MlaGatedSparse { indexer: IndexerMode::Full },
                    AttnKind::Sliding => Mixer::MlaGatedSliding { window: self.sliding_window },
                },
                ffn: match m {
                    MlpKind::Dense => Ffn::Dense,
                    MlpKind::LatentMoe => Ffn::LatentMoeSilu,
                },
                residual: Residual::Ihc { streams: self.hc_streams },
            })
            .collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub const TEST_CONFIG: &str = include_str!("../../../../../testdata/hy_v4_flash/config.json");
    pub const TEST_CONFIG_HY41: &str = include_str!("testdata/config_hy41.json");

    pub fn real_json() -> Value {
        serde_json::from_str(TEST_CONFIG).unwrap()
    }

    pub fn real() -> Hy4Config {
        Hy4Config::from_json(&real_json()).unwrap()
    }

    #[test]
    fn the_hy41_flash_config_parses_with_dfly21_drafter_settings() {
        let c = Hy4Config::from_json(&serde_json::from_str(TEST_CONFIG_HY41).unwrap()).unwrap();
        c.check_shapes().unwrap();
        assert_eq!(c.hidden, 3072);
        assert_eq!(c.layers, 42);
        assert!(!c.engram_fp8, "the Hy4.1 checkpoint stores BF16 Engram tables");
        let d = c.drafter.as_ref().unwrap();
        assert_eq!(d.layers, 5);
        assert_eq!(d.speculative_tokens, 7);
        assert_eq!(d.block_size, 8);
        assert_eq!(d.mtp_fusion, "fuse012");
        assert!(!d.hidden_correction);
        assert!(d.enable_logit_correction);
        assert_eq!((d.logit_correction_rank, d.logit_correction_intermediate_size, d.logit_correction_num_slots), (128, 3072, 7));
        assert!(d.sample_from_anchor);
        assert!(d.confidence_head_with_lc);
        assert!(d.enable_confidence_head);
        assert!(!d.has_own_lm_head);
        assert_eq!(d.target_kv_layers, vec![25, 29, 33, 37, 41]);
    }

    #[test]
    fn the_published_config_parses_to_the_published_shapes() {
        let c = real();
        assert_eq!((c.hidden, c.layers, c.vocab, c.max_position_embeddings), (3072, 42, 120_832, 1_048_576));
        assert_eq!((c.sparse_layers(), c.sliding_layers()), (12, 30));
        let sparse: Vec<usize> = (0..42).filter(|&l| c.attn_kinds[l] == AttnKind::Sparse).collect();
        assert_eq!(sparse, [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]);
        assert_eq!(c.mlp_kinds[0], MlpKind::Dense);
        assert!(c.mlp_kinds[1..].iter().all(|k| *k == MlpKind::LatentMoe));
        assert_eq!((c.sparse.heads, c.sparse.nope, c.sparse.rope, c.sparse.v), (32, 192, 64, 256));
        assert_eq!((c.sliding.heads, c.sliding.nope, c.sliding.rope, c.sliding.v), (64, 192, 64, 256));
        assert_eq!((c.sparse.rope_theta, c.sliding.rope_theta), (1e7, 1e4));
        assert_eq!((c.sparse.mrope_section, c.sliding.mrope_section), ([12, 10, 10], [12, 10, 10]));
        assert_eq!((c.q_lora_rank, c.kv_lora_rank, c.kv_row(), c.sliding_window), (1024, 512, 576, 512));
        assert_eq!((c.ix_heads, c.ix_head_dim, c.ix_ratio, c.ix_group_topk, c.ix_candidate_topk), (16, 128, 4, 512, 2048));
        assert_eq!(
            (c.experts, c.experts_per_tok, c.moe_intermediate, c.routed_hidden, c.intermediate),
            (512, 16, 1536, 1536, 13_824)
        );
        assert_eq!((c.routed_scaling_factor, c.swiglu_limit), (3.998, 10.0));
        assert_eq!((c.hc_streams, c.hc_eps, c.hc_magnitude, c.rms_norm_eps), (4, 1e-6, 2.0, 1e-5));
        assert!(c.learnable_sink && c.engram_fp8 && c.lm_head_fp32 && !c.tie_word_embeddings);
        assert_eq!((c.bos_token_id, c.eos_token_id, c.pad_token_id, c.engram_pad_id), (120_000, 120_025, 120_002, 120_002));
        assert_eq!((c.image_token_id, c.video_token_id, c.image_newline_token_id), (Some(120_120), Some(120_124), Some(120_121)));
        assert_eq!(c.quant_method, "none");
        c.check_shapes().unwrap();
    }

    #[test]
    fn the_engram_layers_are_zero_based_and_their_tables_have_the_checkpoint_row_counts() {
        let c = real();
        // the config's ids 2, 12, 22, 32 are one-based: the tensors sit on layers 1, 11, 21, 31
        assert_eq!(c.engram.iter().map(|e| (e.layer, e.id)).collect::<Vec<_>>(), [(1, 2), (11, 12), (21, 22), (31, 32)]);
        // the row counts of the four tables in the checkpoint
        assert_eq!(
            c.engram.iter().map(EngramLayer::rows).collect::<Vec<_>>(),
            [164_994_380, 164_999_008, 165_004_086, 165_008_942]
        );
        let e = &c.engram[0];
        assert_eq!((e.moduli.len(), e.moduli[0].len()), (2, 8));
        assert_eq!((e.moduli[0][0], e.moduli[1][0]), (10_312_007, 10_312_177));
        let o = e.offsets();
        assert_eq!((o.len(), o[0], o[1], o[8]), (16, 0, 10_312_007, e.moduli[0].iter().sum::<u64>()));
        assert_eq!((c.engram_row(), c.engram_width()), (96, 1536));
        assert!(c.engram_at(1).is_some() && c.engram_at(2).is_none());
    }

    #[test]
    fn the_vision_tower_and_the_drafter_are_read() {
        let c = real();
        let v = c.vision.as_ref().unwrap();
        assert_eq!((v.hidden, v.layers, v.heads, v.intermediate), (1152, 27, 16, 4304));
        assert_eq!((v.patch_size, v.channels, v.merge_size, v.out_hidden), (16, 3, 2, 3072));
        assert_eq!((v.position_rows(), v.merged_channels(), v.max_image_tokens), (16_385, 4608, 4096));
        let d = c.drafter.as_ref().unwrap();
        assert_eq!((d.layers, d.mask_token_id, d.speculative_tokens, d.hidden_correction), (5, 120_009, 5, true));
        assert_eq!(d.mtp_fusion, "slot0");
        assert!(!d.enable_logit_correction && !d.sample_from_anchor && !d.confidence_head_with_lc);
        assert_eq!(d.block_size, 6);
        assert_eq!(
            (d.target_kv_layers.clone(), d.target_index_layers.clone()),
            (vec![25, 29, 33, 37, 41], vec![25, 29, 33, 37, 41])
        );
    }

    #[test]
    fn every_key_of_the_published_text_config_is_parsed_pinned_or_ignored_exactly_once() {
        let v = real_json();
        let keys: Vec<&String> = v["text_config"].as_object().unwrap().keys().collect();
        for k in &keys {
            let n = PARSED.contains(&k.as_str()) as usize
                + PINNED.iter().filter(|p| p.0 == k.as_str()).count()
                + IGNORED.iter().filter(|p| p.0 == k.as_str()).count();
            assert_eq!(n, 1, "text_config.{k} is listed {n} times");
        }
        // and nothing is listed as parsed or pinned that the published config lacks
        for k in PARSED.iter().copied().chain(PINNED.iter().map(|p| p.0)) {
            assert!(keys.iter().any(|x| x.as_str() == k), "{k} is not in the published config");
        }
    }

    #[test]
    fn every_pinned_literal_is_json() {
        for (key, lit, _) in PINNED {
            assert!(serde_json::from_str::<Value>(lit).is_ok(), "{key}: {lit}");
        }
    }

    #[test]
    fn an_unknown_key_is_refused_by_name() {
        let mut v = real_json();
        v["text_config"]["new_attention_trick"] = serde_json::json!(true);
        let e = Hy4Config::from_json(&v).unwrap_err();
        assert!(e.contains("new_attention_trick"), "{e}");
        let mut v = real_json();
        v["new_top_level_switch"] = serde_json::json!(1);
        let e = Hy4Config::from_json(&v).unwrap_err();
        assert!(e.contains("new_top_level_switch"), "{e}");
        // the pack's quantisation block is known
        let mut v = real_json();
        v["quantization_config"] = serde_json::json!({ "quant_method": "exl3" });
        assert_eq!(Hy4Config::from_json(&v).unwrap().quant_method, "exl3");
    }

    #[test]
    fn a_pinned_key_with_another_value_is_refused_by_name() {
        for (key, val, word) in [
            ("gating_type", serde_json::json!("headwise"), "gating_type \"headwise\""),
            ("moe_router_use_sigmoid", serde_json::json!(false), "moe_router_use_sigmoid false"),
            ("n_group", serde_json::json!(8), "n_group 8"),
            ("qk_norm", serde_json::json!(false), "qk_norm false"),
            ("num_nextn_predict_layers", serde_json::json!(1), "num_nextn_predict_layers 1"),
        ] {
            let mut v = real_json();
            v["text_config"][key] = val;
            let e = Hy4Config::from_json(&v).unwrap_err();
            assert!(e.contains(word), "{key}: {e}");
        }
        let mut v = real_json();
        v["text_config"].as_object_mut().unwrap().remove("gated_mla");
        let e = Hy4Config::from_json(&v).unwrap_err();
        assert!(e.contains("text_config.gated_mla is missing"), "{e}");
    }

    #[test]
    fn a_missing_shape_key_is_an_error_naming_it() {
        for key in [
            "kv_lora_rank",
            "routed_expert_hidden_size",
            "compressed_indexer_group_topk",
            "engram_layer_head_vocab_sizes",
            "hc_mult",
        ] {
            let mut v = real_json();
            v["text_config"].as_object_mut().unwrap().remove(key);
            let e = Hy4Config::from_json(&v).unwrap_err();
            assert!(e.contains(key), "{key}: {e}");
        }
    }

    #[test]
    fn a_contradictory_config_is_refused() {
        for (key, val, word) in [
            ("qk_head_dim", serde_json::json!(512), "qk_head_dim 512"),
            ("num_key_value_heads", serde_json::json!(4), "num_key_value_heads 4"),
            ("first_k_dense_replace", serde_json::json!(2), "first_k_dense_replace"),
            ("window_size", serde_json::json!([255, 0]), "window_size"),
            ("compressed_indexer_candidate_topk", serde_json::json!(4096), "compressed_indexer_candidate_topk 4096"),
            ("engram_layer_ids", serde_json::json!([2, 12, 22]), "engram_layer_head_vocab_sizes has an entry `32`"),
        ] {
            let mut v = real_json();
            v["text_config"][key] = val;
            let e = Hy4Config::from_json(&v).unwrap_err();
            assert!(e.contains(word), "{key}: {e}");
        }
        // a layer list of the wrong length, and a swa_pattern that disagrees with it
        let mut v = real_json();
        v["text_config"]["swa_pattern"][0] = serde_json::json!(1);
        assert!(Hy4Config::from_json(&v).unwrap_err().contains("swa_pattern"));
        let mut v = real_json();
        v["text_config"]["layer_types"].as_array_mut().unwrap().pop();
        v["text_config"]["swa_pattern"].as_array_mut().unwrap().pop();
        assert!(Hy4Config::from_json(&v).unwrap_err().contains("layer_types has 41 entries"));
        let mut v = real_json();
        v["text_config"]["layer_types"][3] = serde_json::json!("full_attention");
        assert!(Hy4Config::from_json(&v).unwrap_err().contains("layer type `full_attention`"));
    }

    #[test]
    fn a_shape_other_than_the_published_one_is_refused_by_name() {
        for (key, val, word) in [
            ("q_lora_rank", serde_json::json!(512), "q_lora_rank 512"),
            ("n_routed_experts", serde_json::json!(256), "n_routed_experts 256"),
            ("num_experts_per_tok", serde_json::json!(8), "num_experts_per_tok 8"),
            ("swa_num_attention_heads", serde_json::json!(32), "swa_num_attention_heads 32"),
            ("kv_lora_rank", serde_json::json!(256), "kv_lora_rank 256"),
            ("learnable_sink", serde_json::json!(false), "learnable_sink false"),
            ("engram_fp8_embedding", serde_json::json!(false), "engram_fp8_embedding false"),
        ] {
            let mut v = real_json();
            v["text_config"][key] = val;
            let c = Hy4Config::from_json(&v).unwrap_or_else(|e| panic!("{key}: parse: {e}"));
            let e = c.check_shapes().unwrap_err();
            assert!(e.contains(word), "{key}: {e}");
        }
    }

    #[test]
    fn the_reference_names_for_a_sparse_layer_are_accepted() {
        let mut v = real_json();
        for l in v["text_config"]["layer_types"].as_array_mut().unwrap() {
            if l == SPARSE_LAYER {
                *l = serde_json::json!(SPARSE_LAYER_REFERENCE);
            }
        }
        let p = v["text_config"]["rope_parameters"].as_object_mut().unwrap();
        let sparse = p.remove(SPARSE_LAYER).unwrap();
        p.insert(SPARSE_LAYER_REFERENCE.into(), sparse);
        assert_eq!(Hy4Config::from_json(&v).unwrap(), real());
    }

    #[test]
    fn the_layer_recipe_names_the_two_attention_kinds_the_two_mlps_and_the_streams() {
        let c = real();
        let specs = c.layer_specs();
        assert_eq!(specs.len(), 42);
        assert_eq!(specs[0].mixer, Mixer::MlaGatedSparse { indexer: IndexerMode::Full });
        assert_eq!(specs[2].mixer, Mixer::MlaGatedSliding { window: 512 });
        assert_eq!((specs[0].ffn, specs[1].ffn), (Ffn::Dense, Ffn::LatentMoeSilu));
        assert!(specs.iter().all(|s| s.residual == Residual::Ihc { streams: 4 }));
    }
}
