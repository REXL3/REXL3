//! Strict parser for `tencent/Hy4-flash`'s multimodal configuration.

use crate::family::{Ffn, IndexerMode, LayerSpec, Mixer, Residual};
use serde_json::Value;
use std::path::Path;

pub use super::role_config::{AttnGeom, AttnKind, DrafterConfig, EngramLayer, Hy4Config, MlpKind};

pub const ARCH: &str = "HYV4FlashForConditionalGeneration";
pub const ARCH_TEXT: &str = "HYV4FlashForCausalLM";
pub const MODEL_TYPE: &str = "hy_v4_flash";
pub const ENGRAM_TABLE_ROWS: [usize; 4] = [164_994_380, 164_999_008, 165_004_086, 165_008_942];

#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    pub intermediate: usize,
    pub latent: usize,
    pub experts: usize,
    pub shared: usize,
    pub top_k: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub scaling: f64,
    pub swiglu_limit: f64,
    pub norm_topk_prob: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IhcConfig {
    pub streams: usize,
    pub magnitude: f64,
    pub eps: f64,
    pub rms_eps: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramConfig {
    /// One-based IDs exactly as the checkpoint states them.
    pub layer_ids: Vec<usize>,
    pub table_rows: [usize; 4],
    /// The 16 prime bucket sizes per table, in 2/3-gram x head order.
    pub head_vocab_sizes: Vec<[usize; 16]>,
    pub max_ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub pad_id: u32,
}

impl EngramConfig {
    pub fn zero_based_layers(&self) -> Vec<usize> {
        self.layer_ids.iter().map(|l| l - 1).collect()
    }

    pub fn rows_per_token(&self) -> usize {
        (self.max_ngram_size - 1) * self.heads_per_ngram
    }

    pub fn table_slot(&self, zero_based_layer: usize) -> Option<usize> {
        self.zero_based_layers().iter().position(|&l| l == zero_based_layer)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DflyConfig {
    pub layers: usize,
    pub predictions: usize,
    pub mask_token_id: u32,
    pub target_kv_layers: Vec<usize>,
    pub target_index_layers: Vec<usize>,
    pub target_index_topk: usize,
    pub hidden_correction: bool,
    /// DFly2.1: low-rank logit correction (mutually exclusive with `hidden_correction`).
    pub enable_logit_correction: bool,
    /// `"slot0"` (DFly2.0 / Hy4.0) or `"fuse012"` (DFly2.1 / Hy4.1-flash).
    pub mtp_fusion: String,
    pub use_mtp_fuse012: bool,
    pub logit_correction_rank: usize,
    pub logit_correction_intermediate_size: usize,
    pub logit_correction_num_slots: usize,
    pub confidence_head_with_lc: bool,
    /// DFly2.1 samples every draft slot from the trunk instead of offsetting by the anchor slot.
    pub sample_from_anchor: bool,
    pub block_size: usize,
}

impl DflyConfig {
    /// Query rows of the DFly trunk: an anchor plus the predictions for DFly2.0, or one per prediction when
    /// sampling from the anchor (DFly2.1).
    pub fn query_slots(&self) -> usize {
        if self.sample_from_anchor {
            self.predictions
        } else {
            self.predictions + 1
        }
    }

    /// Most drafts a propose can return.
    pub fn max_draft_tokens(&self) -> usize {
        self.predictions
    }

    pub fn has_fuse012(&self) -> bool {
        self.mtp_fusion == "fuse012"
    }

    pub fn padded_index_entries(&self) -> usize {
        (self.target_index_topk + self.query_slots()).div_ceil(128) * 128
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub out_hidden: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub channels: usize,
    pub merge_size: usize,
    pub max_image_tokens: usize,
    pub max_vit_seq_len: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HyV4FlashConfig {
    pub model_type: String,
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub swa_heads: usize,
    pub q_rank: usize,
    pub kv_rank: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,
    pub dense_intermediate: usize,
    pub ix_heads: usize,
    pub ix_head_dim: usize,
    pub max_positions: usize,
    pub sliding_window: usize,
    pub rms_eps: f64,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub image_token_id: u32,
    pub layer_types: Vec<String>,
    pub mlp_layer_types: Vec<String>,
    pub moe: MoeConfig,
    pub ihc: IhcConfig,
    pub engram: EngramConfig,
    pub dfly: DflyConfig,
    pub vision: VisionConfig,
}

fn field<'a>(v: &'a Value, path: &str, key: &str) -> Result<&'a Value, String> {
    v.get(key).ok_or_else(|| format!("config.json: missing `{path}{key}`"))
}

fn usize_at(v: &Value, path: &str, key: &str) -> Result<usize, String> {
    field(v, path, key)?
        .as_u64()
        .map(|x| x as usize)
        .ok_or_else(|| format!("config.json: `{path}{key}` must be a non-negative integer"))
}

fn positive(v: &Value, path: &str, key: &str) -> Result<usize, String> {
    match usize_at(v, path, key)? {
        0 => Err(format!("config.json: `{path}{key}` must be positive")),
        n => Ok(n),
    }
}

fn f64_at(v: &Value, path: &str, key: &str) -> Result<f64, String> {
    field(v, path, key)?.as_f64().ok_or_else(|| format!("config.json: `{path}{key}` must be a number"))
}

fn bool_at(v: &Value, path: &str, key: &str) -> Result<bool, String> {
    field(v, path, key)?.as_bool().ok_or_else(|| format!("config.json: `{path}{key}` must be a boolean"))
}

/// An optional boolean: missing or null takes `default`, any other non-boolean is an error.
fn opt_bool(v: &Value, path: &str, key: &str, default: bool) -> Result<bool, String> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(x) => x.as_bool().ok_or_else(|| format!("config.json: `{path}{key}` must be a boolean")),
    }
}

/// An optional non-negative integer: missing or null takes `default`, any other non-integer is an error.
fn opt_usize(v: &Value, path: &str, key: &str, default: usize) -> Result<usize, String> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(x) => {
            x.as_u64().map(|x| x as usize).ok_or_else(|| format!("config.json: `{path}{key}` must be a non-negative integer"))
        }
    }
}

fn strings(v: &Value, path: &str, key: &str) -> Result<Vec<String>, String> {
    field(v, path, key)?
        .as_array()
        .ok_or_else(|| format!("config.json: `{path}{key}` must be a list"))?
        .iter()
        .map(|x| x.as_str().map(str::to_string).ok_or_else(|| format!("config.json: `{path}{key}` must contain strings")))
        .collect()
}

fn indices(v: &Value, path: &str, key: &str) -> Result<Vec<usize>, String> {
    field(v, path, key)?
        .as_array()
        .ok_or_else(|| format!("config.json: `{path}{key}` must be a list"))?
        .iter()
        .map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| format!("config.json: `{path}{key}` must contain indices")))
        .collect()
}

fn engram_primes(t: &Value, layer_ids: &[usize]) -> Result<Vec<[usize; 16]>, String> {
    let root = field(t, "text_config.", "engram_layer_head_vocab_sizes")?
        .as_object()
        .ok_or("config.json: engram_layer_head_vocab_sizes must be an object")?;
    layer_ids
        .iter()
        .map(|layer| {
            let orders = root
                .get(&layer.to_string())
                .and_then(Value::as_array)
                .ok_or_else(|| format!("config.json: no Engram prime table for layer {layer}"))?;
            if orders.len() != 2 {
                return Err(format!("config.json: layer {layer} needs two Engram orders"));
            }
            let mut out = [0usize; 16];
            for (order, values) in orders.iter().enumerate() {
                let values = values.as_array().ok_or("config.json: Engram primes must be arrays")?;
                if values.len() != 8 {
                    return Err(format!("config.json: layer {layer} order {order} needs eight primes"));
                }
                for (head, value) in values.iter().enumerate() {
                    out[order * 8 + head] = value
                        .as_u64()
                        .map(|v| v as usize)
                        .filter(|&v| v > 0)
                        .ok_or("config.json: Engram primes must be positive integers")?;
                }
            }
            Ok(out)
        })
        .collect()
}

impl HyV4FlashConfig {
    pub fn from_json(root: &Value) -> Result<Self, String> {
        let t = root.get("text_config").ok_or("config.json: missing `text_config`")?;
        let p = "text_config.";
        let layers = positive(t, p, "num_hidden_layers")?;
        let vocab = positive(t, p, "vocab_size")?;
        let hidden = positive(t, p, "hidden_size")?;
        let layer_types = strings(t, p, "layer_types")?;
        let mlp_layer_types = strings(t, p, "mlp_layer_types")?;
        if layer_types.len() != layers || mlp_layer_types.len() != layers {
            return Err(format!("config.json: layer type lists must each contain {layers} entries"));
        }
        if mlp_layer_types.first().map(String::as_str) != Some("dense") || mlp_layer_types[1..].iter().any(|x| x != "sparse") {
            return Err("config.json: Hy4 Flash requires dense L00 and sparse latent-MoE L01..L41".into());
        }
        let engram_ids = indices(t, p, "engram_layer_ids")?;
        if engram_ids != [2, 12, 22, 32] || engram_ids.iter().any(|&l| l == 0 || l > layers) {
            return Err(format!("config.json: unsupported one-based engram_layer_ids {engram_ids:?}"));
        }
        let max_ngram_size = positive(t, p, "engram_max_ngram_size")?;
        let heads_per_ngram = positive(t, p, "engram_n_head_per_ngram")?;
        let head_dim = positive(t, p, "engram_n_embed_per_ngram")? / heads_per_ngram;
        if max_ngram_size != 3 || heads_per_ngram != 8 || head_dim != 96 {
            return Err("config.json: this engine requires 2/3-gram x 8 heads x 96-byte Engram rows".into());
        }
        let (predictions, inferred_block) = match root.get("speculative_config") {
            Some(speculative) => {
                if speculative.get("method").and_then(Value::as_str) != Some("dfly") {
                    return Err("config.json: speculative_config.method must be `dfly`".into());
                }
                (positive(speculative, "speculative_config.", "num_speculative_tokens")?, None)
            }
            None => {
                // DFly2.1 configs carry no `speculative_config`: the block holds the anchor and its predictions.
                let block = positive(root, "", "dfly_block_size")?;
                if block < 2 {
                    return Err("config.json: dfly_block_size must be at least 2".into());
                }
                (block - 1, Some(block))
            }
        };
        let block_size = opt_usize(root, "", "dfly_block_size", predictions + 1)?;
        if block_size != predictions + 1 || inferred_block.is_some_and(|b| b != block_size) {
            return Err(format!("config.json: dfly_block_size {block_size} must be predictions + 1 ({})", predictions + 1));
        }
        let dfly_layers = positive(root, "", "dfly_num_hidden_layers")?;
        let target_kv_layers = indices(root, "", "dfly_target_kv_layers")?;
        let target_index_layers = indices(root, "", "dfly_target_index_layer")?;
        if dfly_layers != 5
            || !matches!(predictions, 5 | 7)
            || target_kv_layers.len() != dfly_layers
            || target_index_layers != target_kv_layers
            || target_kv_layers.iter().any(|&l| l >= layers)
            || target_kv_layers.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("config.json: DFly requires five draft layers, five or seven predictions and five ordered, identical KV/index target layers".into());
        }
        let mtp_fusion = match root.get("dfly_mtp_fusion") {
            None | Some(Value::Null) => "slot0".to_string(),
            Some(v) => v.as_str().ok_or("config.json: dfly_mtp_fusion must be a string")?.to_string(),
        };
        if !matches!(mtp_fusion.as_str(), "slot0" | "fuse012") {
            return Err(format!("config.json: dfly_mtp_fusion `{mtp_fusion}` must be `slot0` or `fuse012`"));
        }
        let use_mtp_fuse012 = opt_bool(root, "", "dfly_use_mtp_fuse012", false)?;
        if (mtp_fusion == "fuse012") != use_mtp_fuse012 {
            return Err("config.json: dfly_mtp_fusion `fuse012` and dfly_use_mtp_fuse012 must agree".into());
        }
        let hidden_correction = opt_bool(root, "", "dfly_enable_hidden_correction", false)?;
        let enable_logit_correction = opt_bool(root, "", "dfly_enable_logit_correction", false)?;
        if hidden_correction && enable_logit_correction {
            return Err("config.json: dfly_enable_hidden_correction and dfly_enable_logit_correction cannot both be set".into());
        }
        let confidence_head_with_lc = opt_bool(root, "", "dfly_confidence_head_with_lc", false)?;
        if confidence_head_with_lc && !enable_logit_correction {
            return Err("config.json: dfly_confidence_head_with_lc requires dfly_enable_logit_correction".into());
        }
        let sample_from_anchor = opt_bool(root, "", "dfly_sample_from_anchor", false)?;
        let logit_correction_rank = opt_usize(root, "", "dfly_logit_correction_rank", 0)?;
        let logit_correction_intermediate_size =
            opt_usize(root, "", "dfly_logit_correction_intermediate_size", if enable_logit_correction { hidden } else { 0 })?;
        let logit_correction_num_slots =
            opt_usize(root, "", "dfly_logit_correction_num_slots", if enable_logit_correction { predictions } else { 0 })?;
        if enable_logit_correction
            && (logit_correction_rank == 0 || logit_correction_intermediate_size == 0 || logit_correction_num_slots == 0)
        {
            return Err("config.json: logit correction needs positive rank, intermediate size and slot count".into());
        }
        let v = root.get("vision_config").ok_or("config.json: missing `vision_config`")?;
        let vp = "vision_config.";
        let out_hidden = positive(v, vp, "out_hidden_size")?;
        if out_hidden != hidden {
            return Err(format!("config.json: vision out_hidden_size {out_hidden} != text hidden_size {hidden}"));
        }
        let qk_nope = positive(t, p, "qk_nope_head_dim")?;
        let qk_rope = positive(t, p, "qk_rope_head_dim")?;
        if qk_nope + qk_rope != positive(t, p, "qk_head_dim")? {
            return Err("config.json: qk_nope_head_dim + qk_rope_head_dim != qk_head_dim".into());
        }
        let experts = positive(t, p, "n_routed_experts")?;
        let top_k = positive(t, p, "num_experts_per_tok")?;
        let n_group = positive(t, p, "n_group")?;
        let topk_group = positive(t, p, "topk_group")?;
        if top_k > experts {
            return Err("config.json: num_experts_per_tok exceeds n_routed_experts".into());
        }
        Ok(Self {
            model_type: field(t, p, "model_type")?.as_str().ok_or("config.json: text model_type must be a string")?.into(),
            vocab,
            hidden,
            layers,
            heads: positive(t, p, "num_attention_heads")?,
            swa_heads: positive(t, p, "swa_num_attention_heads")?,
            q_rank: positive(t, p, "q_lora_rank")?,
            kv_rank: positive(t, p, "kv_lora_rank")?,
            qk_nope,
            qk_rope,
            v_head: positive(t, p, "v_head_dim")?,
            dense_intermediate: positive(t, p, "intermediate_size")?,
            ix_heads: positive(t, p, "compressed_indexer_num_attention_heads")?,
            ix_head_dim: positive(t, p, "compressed_indexer_head_dim")?,
            max_positions: positive(t, p, "max_position_embeddings")?,
            sliding_window: positive(t, p, "sliding_window")?,
            rms_eps: f64_at(t, p, "rms_norm_eps")?,
            bos_token_id: usize_at(t, p, "bos_token_id")? as u32,
            eos_token_id: usize_at(t, p, "eos_token_id")? as u32,
            pad_token_id: usize_at(t, p, "pad_token_id")? as u32,
            image_token_id: usize_at(root, "", "image_token_id")? as u32,
            layer_types,
            mlp_layer_types,
            moe: MoeConfig {
                intermediate: positive(t, p, "moe_intermediate_size")?,
                latent: positive(t, p, "routed_expert_hidden_size")?,
                experts,
                shared: positive(t, p, "n_shared_experts")?,
                top_k,
                n_group,
                topk_group,
                scaling: f64_at(t, p, "routed_scaling_factor")?,
                swiglu_limit: f64_at(t, p, "swiglu_limit")?,
                norm_topk_prob: bool_at(t, p, "norm_topk_prob")?,
            },
            ihc: IhcConfig {
                streams: positive(t, p, "hc_mult")?,
                magnitude: f64_at(t, p, "hc_magnitude")?,
                eps: f64_at(t, p, "hc_eps")?,
                rms_eps: f64_at(t, p, "rms_norm_eps")?,
            },
            engram: EngramConfig {
                layer_ids: engram_ids.clone(),
                table_rows: ENGRAM_TABLE_ROWS,
                head_vocab_sizes: engram_primes(t, &engram_ids)?,
                max_ngram_size,
                heads_per_ngram,
                head_dim,
                pad_id: usize_at(t, p, "engram_pad_id")? as u32,
            },
            dfly: DflyConfig {
                layers: dfly_layers,
                predictions,
                mask_token_id: usize_at(root, "", "dfly_mask_token_id")? as u32,
                target_kv_layers,
                target_index_layers,
                target_index_topk: positive(root, "", "dfly_target_index_topk")?,
                hidden_correction,
                enable_logit_correction,
                mtp_fusion,
                use_mtp_fuse012,
                logit_correction_rank,
                logit_correction_intermediate_size,
                logit_correction_num_slots,
                confidence_head_with_lc,
                sample_from_anchor,
                block_size,
            },
            vision: VisionConfig {
                layers: positive(v, vp, "num_hidden_layers")?,
                hidden: positive(v, vp, "hidden_size")?,
                heads: positive(v, vp, "num_attention_heads")?,
                intermediate: positive(v, vp, "intermediate_size")?,
                out_hidden,
                patch_size: positive(v, vp, "patch_size")?,
                temporal_patch_size: positive(v, vp, "temporal_patch_size")?,
                channels: positive(v, vp, "num_channels")?,
                merge_size: positive(v, vp, "spatial_merge_size")?,
                max_image_tokens: positive(v, vp, "img_max_token_num")?,
                max_vit_seq_len: positive(v, vp, "max_vit_seq_len")?,
            },
        })
    }

    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let json = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&json)
    }

    pub fn sparse_layers(&self) -> Vec<usize> {
        self.layer_types.iter().enumerate().filter_map(|(l, t)| (t == "deepseek_sparse_attention").then_some(l)).collect()
    }

    pub fn swa_layers(&self) -> Vec<usize> {
        self.layer_types.iter().enumerate().filter_map(|(l, t)| (t == "sliding_attention").then_some(l)).collect()
    }

    pub fn layer_specs(&self) -> Vec<LayerSpec> {
        (0..self.layers)
            .map(|l| LayerSpec {
                mixer: Mixer::MlaDsa {
                    indexer: if self.layer_types[l] == "deepseek_sparse_attention" {
                        IndexerMode::Full
                    } else {
                        IndexerMode::Shared
                    },
                },
                ffn: if l == 0 { Ffn::Dense } else { Ffn::Moe },
                residual: Residual::Mhc { streams: self.ihc.streams },
            })
            .collect()
    }

    pub fn dfly_specs(&self) -> Vec<LayerSpec> {
        vec![
            LayerSpec { mixer: Mixer::MlaDsa { indexer: IndexerMode::Shared }, ffn: Ffn::Dense, residual: Residual::Plain };
            self.dfly.layers
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = include_str!("testdata/config.json");
    const CONFIG_HY41: &str = include_str!("testdata/config_hy41.json");

    #[test]
    fn parses_the_pinned_hy4_flash_geometry() {
        let root: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
        let c = HyV4FlashConfig::from_json(&root).unwrap();
        assert_eq!(c.model_type, "hy_v4_flash");
        assert_eq!((c.vocab, c.hidden, c.layers), (120_832, 3_072, 42));
        assert_eq!((c.q_rank, c.kv_rank), (1_024, 512));
        assert_eq!(c.sparse_layers(), vec![0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]);
        assert_eq!(c.swa_layers().len(), 30);
        assert_eq!(c.engram.zero_based_layers(), vec![1, 11, 21, 31]);
        assert_eq!(c.engram.rows_per_token(), 16);
        assert_eq!(c.dfly.layers, 5);
        assert_eq!(c.dfly.target_kv_layers, [25, 29, 33, 37, 41]);
        assert_eq!(c.vision.layers, 27);
        assert_eq!(c.moe.experts, 512);
        assert_eq!(c.moe.top_k, 16);
        assert_eq!(c.moe.n_group, 1);
        assert_eq!(c.moe.topk_group, 1);
        assert_eq!(c.ihc.streams, 4);
        // Hy4.0 / DFly2.0: anchor plus five predictions, hidden correction only.
        assert_eq!(c.dfly.predictions, 5);
        assert_eq!(c.dfly.query_slots(), 6);
        assert_eq!(c.dfly.max_draft_tokens(), 5);
        assert_eq!(c.dfly.mtp_fusion, "slot0");
        assert!(!c.dfly.has_fuse012());
        assert!(c.dfly.hidden_correction);
        assert!(!c.dfly.enable_logit_correction);
        assert!(!c.dfly.confidence_head_with_lc);
        assert!(!c.dfly.sample_from_anchor);
        assert_eq!(c.dfly.block_size, 6);
    }

    #[test]
    fn parses_the_hy41_flash_dfly21_geometry() {
        let root: serde_json::Value = serde_json::from_str(CONFIG_HY41).unwrap();
        let c = HyV4FlashConfig::from_json(&root).unwrap();
        assert_eq!((c.vocab, c.hidden, c.layers), (120_832, 3_072, 42));
        assert_eq!(c.sparse_layers(), vec![0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]);
        assert_eq!(c.swa_layers().len(), 30);
        assert_eq!(c.engram.zero_based_layers(), vec![1, 11, 21, 31]);
        assert_eq!(c.dfly.layers, 5);
        assert_eq!(c.dfly.target_kv_layers, [25, 29, 33, 37, 41]);
        assert_eq!(c.vision.layers, 27);
        assert_eq!(c.moe.experts, 512);
        // Hy4.1-flash / DFly2.1: seven predictions sampled from anchor, fuse012 and logit correction.
        assert_eq!(c.dfly.predictions, 7);
        assert_eq!(c.dfly.query_slots(), 7);
        assert_eq!(c.dfly.max_draft_tokens(), 7);
        assert_eq!(c.dfly.block_size, 8);
        assert_eq!(c.dfly.mtp_fusion, "fuse012");
        assert!(c.dfly.has_fuse012());
        assert!(c.dfly.use_mtp_fuse012);
        assert!(!c.dfly.hidden_correction);
        assert!(c.dfly.enable_logit_correction);
        assert_eq!(c.dfly.logit_correction_rank, 128);
        assert_eq!(c.dfly.logit_correction_intermediate_size, 3072);
        assert_eq!(c.dfly.logit_correction_num_slots, 7);
        assert!(c.dfly.confidence_head_with_lc);
        assert!(c.dfly.sample_from_anchor);
        assert_eq!(c.dfly.padded_index_entries(), 2176);
    }

    #[test]
    fn dfly_correction_switches_are_mutually_exclusive() {
        let mut root: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
        root["dfly_enable_logit_correction"] = serde_json::json!(true);
        root["dfly_logit_correction_rank"] = serde_json::json!(128);
        root["dfly_logit_correction_num_slots"] = serde_json::json!(5);
        let e = HyV4FlashConfig::from_json(&root).unwrap_err();
        assert!(e.contains("cannot both be set"), "{e}");

        let mut root: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
        root["dfly_enable_hidden_correction"] = serde_json::json!(false);
        root["dfly_confidence_head_with_lc"] = serde_json::json!(true);
        let e = HyV4FlashConfig::from_json(&root).unwrap_err();
        assert!(e.contains("confidence_head_with_lc requires"), "{e}");

        let mut root: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
        root["dfly_mtp_fusion"] = serde_json::json!("fuse123");
        let e = HyV4FlashConfig::from_json(&root).unwrap_err();
        assert!(e.contains("fuse123"), "{e}");
    }
}
