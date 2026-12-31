//! The Bailing MoE V3 configuration: parse `config.json` into a layer recipe and the numeric parameters the family's weights,
//! memory model and forward need. Two checkpoint shapes share this parser:
//!
//! - `BailingMoeV3ForCausalLM` (`bailing_hybrid` / `bailing_moe_v3`, Ling-3.1-flash): the text fields sit at the top level.
//!   [`Variant::Flat`]. The SwiGLU clamp is the pre-SiLU form (`post_silu_swiglu_clamp == false`), exactly as Ling-3.1 runs it.
//! - `BailingMoeV3VLForConditionalGeneration` (`bailing_moe_v3_vl`, Ling-3.2-air): the text fields sit under `text_config`; the
//!   vision tower (`vision_config`, `qwen3_moe_vit`), `mrope_section` and the image/video token ids sit at the top level.
//!   [`Variant::Vl`]. The SwiGLU clamp is the post-SiLU, limit-only form (`post_silu_swiglu_clamp == true`).
//!
//! The layer recipe (from `config.json`):
//! - 72 trunk layers (Ling-3.1) or 42 (Ling-3.2). `lid` below `first_k_dense_replace` is a dense SwiGLU layer; the rest are
//!   MoE layers. The mixer is KDA, except every `layer_group_size`-th layer (`(lid + 1) % group == 0`), which is Gated MLA.
//! - MTP `NextN` layer (when `num_nextn_predict_layers == 1`): Gated MLA + MoE on a plain residual (spec §3).
//! - `expert_swiglu_limit_list` / `share_expert_swiglu_limit_list`: per-layer SwiGLU clamp limits (0 means none).
//! - The MLA query is either a LoRA pair (`q_lora_rank = Some(r)`: `q_a_proj`, `q_a_layernorm`, `q_b_proj`) or a direct
//!   projection (`q_lora_rank = None`: `q_proj` of shape `[hidden -> heads x qk_head_dim]`, the Ling-3.2 shape).
//! - The RoPE of the Gated MLA is over `qk_rope_head_dim`: `rope_theta` from the config, optional YaRN (`rope_scaling`), and for
//!   the VL variant a three-axis M-RoPE split by `mrope_section` (`rope.rs`).

use crate::family::{Ffn, LayerSpec, Mixer, Residual};
use serde_json::Value;

const DEFAULT_FFN_DENSE: usize = 4;
/// `mrope_section` when the VL config omits it (the HF reference's own fallback, `BailingMoeV3VLRotaryEmbedding`).
pub const DEFAULT_MROPE_SECTION: [usize; 3] = [12, 10, 10];
/// `num_shared_experts` when the config omits it (the HF `BailingMoeV3Config` default).
const DEFAULT_SHARED_EXPERTS: usize = 1;
/// `lm_head` bits assumed before the pack is mapped. The mapped pack's trellis shape overrides it (`BailingPack`).
pub const DEFAULT_LM_HEAD_BITS: usize = 6;

/// Which checkpoint shape a `config.json` describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// `BailingMoeV3ForCausalLM`: text only, pre-SiLU clamp (Ling-3.1-flash).
    Flat,
    /// `BailingMoeV3VLForConditionalGeneration`: text under `text_config`, a vision tower, post-SiLU clamp (Ling-3.2-air).
    Vl,
}

impl Variant {
    /// Detect the variant from `model_type` / `architectures`, or from the presence of `text_config`.
    pub fn of(root: &Value) -> Variant {
        let model_type = root.get("model_type").and_then(Value::as_str);
        let vl_named = model_type == Some("bailing_moe_v3_vl")
            || root
                .get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|a| a.iter().any(|x| x.as_str() == Some("BailingMoeV3VLForConditionalGeneration")));
        let nested = root.get("text_config").is_some_and(Value::is_object);
        if vl_named || nested {
            Variant::Vl
        } else {
            Variant::Flat
        }
    }
}

/// `rope_scaling` of the MLA RoPE: the default RoPE, or YaRN (`rope.rs`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RopeScaling {
    Default,
    Yarn(Yarn),
}

/// The YaRN parameters of `rope_scaling` (`rope_type: "yarn"`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub mscale: Option<f64>,
    pub mscale_all_dim: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MlaConfig {
    pub heads: usize,
    /// `None`: the query is a direct projection (`q_proj`); `Some(r)`: a LoRA pair through rank `r` (`q_a_proj` / `q_b_proj`).
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta: f64,
    pub rope_interleave: bool,
    pub rope_scaling: RopeScaling,
}

impl MlaConfig {
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }
    /// The width of the MLA query output: `heads * qk_head_dim` (the direct `q_proj` `N`, and the LoRA `q_b_proj` `N`).
    pub fn q_out(&self) -> usize {
        self.heads * self.qk_head_dim()
    }
    /// The width of the EXL3 group `kv_a_proj_with_mqa` in the pack: `kv_lora_rank + qk_rope_head_dim` rounded up to a
    /// multiple of 128 (EXL3 Hadamard blocks; 576 -> 640). The first `kv_lora_rank` columns are the latent, the next
    /// `qk_rope_head_dim` the rope, the trailing padding is ignored (spec §5.2).
    pub fn kv_a_group_n(&self) -> usize {
        (self.kv_lora_rank + self.qk_rope_head_dim).div_ceil(128) * 128
    }
}

/// The CSA indexer of a Ling-3.3 attention layer (`index_n_heads` and friends). Present only on the Ling-3.3-flash family;
/// `None` on the legacy Ling-3.1 / Ling-3.2 packs (which use the dense Gated MLA `kv_b_proj`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CsaIndexerConfig {
    /// `index_n_heads` (32).
    pub n_heads: usize,
    /// `index_head_dim` (128): the width of one indexer key/query head.
    pub head_dim: usize,
    /// `index_topk` (2048): the tokens each CSA layer keeps.
    pub topk: usize,
    /// `index_compress_ratio` (4): tokens pooled into one indexer entry.
    pub compress_ratio: usize,
    /// `index_weighted_pooling` (true): pool the 4-token blocks with learned per-head weights.
    pub weighted_pooling: bool,
    /// `index_k_norm_eps` (1e-6): the indexer key LayerNorm epsilon.
    pub k_norm_eps: f32,
    /// `indexer_rope_interleave` (true): adjacent-pair rotation on the indexer query/key.
    pub rope_interleave: bool,
}

impl CsaIndexerConfig {
    /// Indexer KV bytes per token per CSA layer: one `head_dim` f16 key per `compress_ratio` tokens
    /// (`128 * 2 / 4 = 64 B/token/layer`).
    pub fn kv_bytes_per_token_per_layer(&self) -> u64 {
        (self.head_dim as u64 * 2) / (self.compress_ratio as u64)
    }
}

/// The external DSpark draft (`LingV3ForCausalLMDSparkMLA`, `dspark_config`). Three Gated-MLA + SWA-2048 + MoE layers over the
/// target's hidden stream, tapping target layers `[55, 63, 71]` (the last three CSA layers), with a Markov head and a optional
/// confidence head. Present only when the checkpoint ships `dspark_config` (the `Ling-3.3-flash-dspark` bundle).
#[derive(Clone, Debug, PartialEq)]
pub struct LingDsparkConfig {
    pub layers: usize,
    pub heads: usize,
    pub num_target_layers: usize,
    pub target_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub swa_window_size: usize,
    pub markov_rank: usize,
    pub confidence_head_with_markov: bool,
    pub confidence_head_pre_norm: bool,
    pub routed_experts: usize,
    pub experts_per_token: usize,
    pub kv_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    /// Target text hidden width (`4096`; the draft's own `hidden_size` is the target's).
    pub hidden: usize,
    /// Target MoE intermediate width (`1280`).
    pub moe_intermediate: usize,
    /// Target vocabulary (`157184`): the Markov head's `[vocab, markov_rank]` shape.
    pub vocab: usize,
}

impl LingDsparkConfig {
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }
    pub fn q_out(&self) -> usize {
        self.heads * self.qk_head_dim()
    }
    /// Per-layer latent+rope KV bytes per token (fp16), `(kv_lora_rank + qk_rope_head_dim) * 2`.
    pub fn kv_bytes_per_token_per_layer(&self) -> u64 {
        ((self.kv_lora_rank + self.qk_rope_head_dim) * 2) as u64
    }
    /// The 3-layer SWA-2048 K/V cache of one sequence slot (`3 * 2048 * 1152 = 7,077,888 B`, ~6.75 MiB).
    pub fn swa_kv_bytes_per_slot(&self) -> u64 {
        self.layers as u64 * self.swa_window_size as u64 * self.kv_bytes_per_token_per_layer()
    }
    /// The confidence head's input width (`hidden + markov_rank = 4352`).
    pub fn confidence_in(&self) -> usize {
        self.hidden + self.markov_rank
    }
    pub fn is_valid(&self) -> Result<(), String> {
        if self.layers == 0 {
            return Err("dspark_config: num_hidden_layers must be positive".into());
        }
        if self.target_layer_ids.len() != self.layers {
            return Err(format!(
                "dspark_config: target_layer_ids has {} entries but there are {} layers",
                self.target_layer_ids.len(),
                self.layers
            ));
        }
        if !self.target_layer_ids.windows(2).all(|w| w[0] < w[1]) {
            return Err("dspark_config: target_layer_ids must be strictly ascending".into());
        }
        if let Some(&m) = self.target_layer_ids.iter().max() {
            if m >= self.num_target_layers {
                return Err(format!(
                    "dspark_config: target_layer_ids names layer {m}, the target has {}",
                    self.num_target_layers
                ));
            }
        }
        if self.block_size < 2 || self.swa_window_size == 0 || self.markov_rank == 0 {
            return Err("dspark_config: block_size / swa_window_size / markov_rank must be positive".into());
        }
        if self.routed_experts == 0 || self.experts_per_token == 0 || self.experts_per_token > self.routed_experts {
            return Err("dspark_config: experts / experts_per_token are inconsistent".into());
        }
        if self.kv_lora_rank == 0 || self.qk_rope_head_dim == 0 || self.heads == 0 {
            return Err("dspark_config: attention widths must be positive".into());
        }
        if (self.mask_token_id as usize) >= self.vocab {
            return Err(format!(
                "dspark_config: mask_token_id {} is outside the {}-id vocabulary",
                self.mask_token_id, self.vocab
            ));
        }
        Ok(())
    }

    pub fn from_json_root(root: &Value) -> Result<Self, String> {
        let (top, pre) = match root.get("dspark_config") {
            Some(v) if v.is_object() => (v, "config.json dspark_config"),
            _ => (root, "dspark config.json"),
        };
        let t = root.get("text_config").filter(|x| x.is_object()).unwrap_or(root);
        let uo = |o: &Value, k: &str| -> Result<Option<usize>, String> {
            match o.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(_) => o
                    .get(k)
                    .and_then(Value::as_u64)
                    .map(|x| x as usize)
                    .map(Some)
                    .ok_or_else(|| format!("{pre}: `{k}` must be a non-negative integer")),
            }
        };
        let u = |o: &Value, k: &str| -> Result<usize, String> { uo(o, k)?.ok_or_else(|| format!("{pre}: missing `{k}`")) };
        let hidden = uo(t, "hidden_size")?
            .or(uo(root, "hidden_size")?)
            .or(uo(top, "hidden_size")?)
            .ok_or_else(|| format!("{pre}: target `hidden_size` is required"))?;
        let moe_intermediate = uo(t, "moe_intermediate_size")?
            .or(uo(root, "moe_intermediate_size")?)
            .or(uo(top, "moe_intermediate_size")?)
            .unwrap_or(1280);
        let vocab = uo(t, "vocab_size")?
            .or(uo(root, "vocab_size")?)
            .or(uo(top, "vocab_size")?)
            .ok_or_else(|| format!("{pre}: target `vocab_size` is required"))?;
        let num_target_layers = uo(top, "num_target_layers")?
            .or_else(|| uo(t, "num_hidden_layers").ok().flatten())
            .ok_or_else(|| format!("{pre}: missing `num_target_layers`"))?;
        let target_layer_ids = top
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{pre}: `target_layer_ids` must be a list"))?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| format!("{pre}: target_layer_ids must be integers")))
            .collect::<Result<Vec<_>, _>>()?;
        let confidence_head_with_markov = top
            .get("confidence_head_with_markov")
            .and_then(Value::as_bool)
            .ok_or_else(|| format!("{pre}: `confidence_head_with_markov` must be true or false"))?;
        let confidence_head_pre_norm = top
            .get("confidence_head_pre_norm")
            .and_then(Value::as_bool)
            .ok_or_else(|| format!("{pre}: `confidence_head_pre_norm` must be true or false"))?;
        if let Some(qc) = top.get("quantization_config").filter(|v| !v.is_null()) {
            return Err(format!("{pre}: the draft `quantization_config` must be null (the pack is BF16 or EXL3), found {qc}"));
        }
        if let Some(a) = top.get("attention_type") {
            if a.as_str() != Some("mla") {
                return Err(format!("{pre}: attention_type {a} is not `mla`"));
            }
        }
        let cfg = Self {
            layers: u(top, "num_hidden_layers")?,
            heads: u(top, "num_attention_heads")?,
            num_target_layers,
            target_layer_ids,
            block_size: u(top, "block_size")?,
            mask_token_id: top
                .get("mask_token_id")
                .and_then(Value::as_u64)
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| format!("{pre}: `mask_token_id` must be a 32-bit unsigned integer"))?,
            swa_window_size: u(top, "swa_window_size")?,
            markov_rank: u(top, "markov_rank")?,
            confidence_head_with_markov,
            confidence_head_pre_norm,
            routed_experts: u(top, "num_experts")?,
            experts_per_token: u(top, "num_experts_per_tok")?,
            kv_heads: u(top, "num_key_value_heads")?,
            q_lora_rank: u(top, "q_lora_rank")?,
            kv_lora_rank: u(top, "kv_lora_rank")?,
            qk_nope_head_dim: u(top, "qk_nope_head_dim")?,
            qk_rope_head_dim: u(top, "qk_rope_head_dim")?,
            v_head_dim: u(top, "v_head_dim")?,
            hidden,
            moe_intermediate,
            vocab,
        };
        cfg.is_valid()?;
        Ok(cfg)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KdaConfig {
    pub heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub linear_silu: bool,
    pub safe_gate: bool,
    pub lower_bound: f64,
}

impl KdaConfig {
    pub fn channels(&self) -> usize {
        self.heads * self.head_dim
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FfnConfig {
    pub dense_intermediate: usize,
    /// The routed experts' intermediate width. The shared expert has the same width (checked at parse time).
    pub moe_intermediate: usize,
    pub routed_experts: usize,
    pub experts_per_token: usize,
    pub shared_experts: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f64,
}

/// The token ids the VL prompt uses (`image_token_id` and friends). Absent for the flat variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageTokens {
    pub image: u32,
    pub video: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    /// `<|video_start|>`: the top-level `video_start_token_id` if present, else `text_config.video_start_token`.
    pub video_start: Option<u32>,
}

/// The `vision_config` of the VL checkpoint: a `qwen3_moe_vit` tower with `disable_merger_proj = true` (the merger is a
/// LayerNorm and a 2 x 2 patch merge; the projection is the separate `linear_proj` MLP).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub num_position_embeddings: usize,
    /// `out_hidden_size` as written. Unused: the projector's output is the text hidden size.
    pub out_hidden_size: usize,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
    /// The side of the learned position grid (`num_position_embeddings` is a square, 48 x 48 for 2304).
    pub fn position_grid(&self) -> usize {
        (self.num_position_embeddings as f64).sqrt().round() as usize
    }
    /// Input values per patch: `in_channels x temporal_patch_size x patch_size^2` (1536).
    pub fn patch_in(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
    /// Features per merged token before the projector: `hidden x spatial_merge_size^2` (4608).
    pub fn merged_width(&self) -> usize {
        self.hidden * self.spatial_merge_size * self.spatial_merge_size
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BailingConfig {
    pub variant: Variant,
    pub hidden: usize,
    pub vocab: usize,
    pub rms_eps: f64,
    pub max_positions: usize,
    /// The trunk layers.
    pub layers: Vec<LayerSpec>,
    /// The MTP layer (after the trunk) when the pack has one.
    pub mtp: Vec<LayerSpec>,
    pub mla: MlaConfig,
    pub kda: KdaConfig,
    pub ffn: FfnConfig,
    /// `expert_swiglu_limit_list`, one per trunk layer.
    pub expert_swiglu_limit_list: Vec<f32>,
    /// `share_expert_swiglu_limit_list`, one per trunk layer.
    pub share_expert_swiglu_limit_list: Vec<f32>,
    /// The SwiGLU clamp form: `false` is the pre-SiLU clamp of Ling-3.1; `true` is the post-SiLU limit-only clamp of Ling-3.2
    /// (`min(silu(gate), L) * clamp(up, -L, L)`, `modeling_bailing_moe_v3_vl.py:422-428`).
    pub post_silu_swiglu_clamp: bool,
    pub eos: Vec<u32>,
    pub pad_token_id: Option<u32>,
    /// Three-axis M-RoPE split `[T, H, W]` in frequency pairs (`sum == qk_rope_head_dim / 2`). `None` for the flat variant.
    pub mrope_section: Option<[usize; 3]>,
    /// The image/video token ids. `None` for the flat variant.
    pub tokens: Option<ImageTokens>,
    /// The vision tower's config. `None` for the flat variant.
    pub vision: Option<VisionConfig>,
    /// The CSA indexer of the Ling-3.3 attention layers (`index_*`). `None` on Ling-3.1 / Ling-3.2 packs.
    pub csa: Option<CsaIndexerConfig>,
    /// The external DSpark draft config (`dspark_config`). `None` when the checkpoint ships no draft.
    pub dspark: Option<LingDsparkConfig>,
    /// `lm_head` EXL3 bits: [`DEFAULT_LM_HEAD_BITS`] until the pack is mapped; `BailingPack` sets the pack's own width.
    pub lm_head_bits: usize,
}

impl BailingConfig {
    pub fn has_mtp(&self) -> bool {
        !self.mtp.is_empty()
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Whether the attention layers are Ling-3.3 CSA (pooled indexer) rather than dense Gated MLA.
    pub fn is_csa(&self) -> bool {
        self.csa.is_some()
    }

    /// The CSA (Gated MLA + indexer) trunk layer indices.
    pub fn csa_layers(&self) -> Vec<usize> {
        if self.is_csa() {
            self.mla_layers()
        } else {
            vec![]
        }
    }

    /// The MLA query is a direct projection (no LoRA pair).
    pub fn direct_q(&self) -> bool {
        self.mla.q_lora_rank.is_none()
    }

    /// The pack's `lm_head` width as a function of the mapped trellis (replaces the [`DEFAULT_LM_HEAD_BITS`] default).
    pub fn with_lm_head_bits(mut self, bits: usize) -> Self {
        self.lm_head_bits = bits;
        self
    }

    pub fn mtp_layer_index(&self, i: usize) -> usize {
        self.layers.len() + i
    }

    pub fn kda_layers(&self) -> Vec<usize> {
        (0..self.layers.len()).filter(|&i| self.layers[i].mixer == Mixer::Kda).collect()
    }

    pub fn mla_layers(&self) -> Vec<usize> {
        (0..self.layers.len()).filter(|&i| self.layers[i].mixer != Mixer::Kda).collect()
    }

    /// The MTP layer's ordinal among the MLA caches. The MTP cache follows every trunk MLA cache, so the ordinal is the pack's
    /// trunk MLA count: 9 for Ling-3.1 (9 trunk MLA layers, then L72), 7 for Ling-3.2-Air (layers 5, 11, ..., 41, then the MTP).
    /// Read from the layout, never a constant.
    pub fn mtp_mla_ord(&self) -> usize {
        self.mla_layers().len()
    }

    pub fn moe_layers(&self) -> Vec<usize> {
        (0..self.layers.len()).filter(|&i| self.layers[i].ffn == Ffn::Moe).collect()
    }

    /// `swiglu_limit` for a layer's routed experts (0 when the layer has none).
    pub fn routed_swiglu_limit(&self, layer: usize) -> f32 {
        self.expert_swiglu_limit_list.get(layer).copied().unwrap_or(0.0)
    }

    /// `swiglu_limit` for a layer's shared expert (0 when the layer has none).
    pub fn shared_swiglu_limit(&self, layer: usize) -> f32 {
        self.share_expert_swiglu_limit_list.get(layer).copied().unwrap_or(0.0)
    }

    /// KDA state bytes per layer, one buffer: `2 * heads * head_dim * head_dim * 4`.
    pub fn kda_state_bytes_one_buffer(&self) -> u64 {
        let k = &self.kda;
        (2 * k.heads * k.head_dim * k.head_dim * 4) as u64
    }

    /// KDA conv history bytes per layer: `channels * conv_kernel * 2` (u16 history).
    pub fn kda_conv_history_bytes_per_layer(&self) -> u64 {
        (self.kda.channels() * self.kda.conv_kernel * 2) as u64
    }

    /// KDA record (delta-state) bytes per row per layer: the raw bf16 q|k|v rows
    /// `3 * channels * 2` + the fp32 decay `channels * 4` + the fp32 beta `heads * 4`.
    pub fn kda_record_bytes_per_row_per_layer(&self) -> u64 {
        let channels = self.kda.channels();
        (3 * channels * 2 + channels * 4 + self.kda.heads * 4) as u64
    }

    /// MLA KV bytes per token per layer: latent (fp16 `kv_lora_rank`) + rope (fp16 `qk_rope_head_dim`).
    pub fn mla_kv_bytes_per_token_per_layer(&self) -> u64 {
        ((self.mla.kv_lora_rank + self.mla.qk_rope_head_dim) * 2) as u64
    }

    pub fn from_json(root: &Value) -> Result<Self, String> {
        let variant = Variant::of(root);
        let (t, pre): (&Value, &str) = match variant {
            Variant::Flat => (root, "config.json"),
            Variant::Vl => (
                root.get("text_config")
                    .filter(|x| x.is_object())
                    .ok_or("config.json: a `BailingMoeV3VLForConditionalGeneration` checkpoint needs a `text_config` object")?,
                "config.json text_config",
            ),
        };
        let at = |k: &str| -> Result<&Value, String> { t.get(k).ok_or_else(|| format!("{pre}: missing `{k}`")) };
        let u = |k: &str| -> Result<usize, String> {
            at(k)?.as_u64().map(|x| x as usize).ok_or_else(|| format!("{pre}: `{k}` must be a non-negative integer"))
        };
        let opt_u = |k: &str| -> Result<Option<usize>, String> {
            match t.get(k) {
                None => Ok(None),
                Some(_) => u(k).map(Some),
            }
        };
        let f = |k: &str| -> Result<f64, String> { at(k)?.as_f64().ok_or_else(|| format!("{pre}: `{k}` must be a number")) };
        let b =
            |k: &str| -> Result<bool, String> { at(k)?.as_bool().ok_or_else(|| format!("{pre}: `{k}` must be true or false")) };
        let s = |k: &str| -> Result<&str, String> { at(k)?.as_str().ok_or_else(|| format!("{pre}: `{k}` must be a string")) };
        let f32_list = |k: &str| -> Result<Vec<f32>, String> {
            at(k)?
                .as_array()
                .ok_or_else(|| format!("{pre}: `{k}` must be a list"))?
                .iter()
                .map(|x| x.as_f64().map(|v| v as f32).ok_or_else(|| format!("{pre}: `{k}` must be a list of numbers")))
                .collect()
        };
        // A key that changes the tensors the binder expects must be absent or at its default; anything else is refused.
        let refuse_if_true = |k: &str, why: &str| -> Result<(), String> {
            match t.get(k) {
                None | Some(Value::Bool(false)) => Ok(()),
                Some(Value::Bool(true)) => Err(format!("{pre}: `{k}` is true; {why}")),
                Some(_) => Err(format!("{pre}: `{k}` must be true or false")),
            }
        };

        // The flat (`BailingMoeV3ForCausalLM`) form is the shipped Ling-3.1 one: every key it has always carried is REQUIRED, because a
        // flat config that omits one is a different checkpoint and silently taking a default would serve it with the wrong arithmetic.
        // The VL form's text section is the newer reference, whose own defaults (`num_shared_experts`, `rope_interleave`, the router
        // names, a null/absent `q_lora_rank` for the direct query) are the reference's.
        let flat = variant == Variant::Flat;
        let need = |k: &str| -> Result<(), String> {
            if flat && t.get(k).is_none() {
                Err(format!("{pre}: missing `{k}` (required for a text `BailingMoeV3ForCausalLM` checkpoint)"))
            } else {
                Ok(())
            }
        };
        let hidden = u("hidden_size")?;
        let vocab = u("vocab_size")?;
        // the MLA/attention kernels read `hidden` in 64-column strides of 4-wide vectors (`ling_mla_attn.cu::expand_gate`, the
        // routed/shared gate loop): a width that is not a multiple of 64 would read past the row
        if hidden % 64 != 0 {
            return Err(format!(
                "{pre}: `hidden_size` ({hidden}) must be a multiple of 64 (the MLA gate loop strides 64 columns)"
            ));
        }
        let n = u("num_hidden_layers")?;
        let first_dense = opt_u("first_k_dense_replace")?.unwrap_or(DEFAULT_FFN_DENSE);
        // `layer_group_size` is either the legacy integer (Ling-3.1 / 3.2: every g-th layer is Gated MLA) or the Ling-3.3
        // per-layer mask (72 entries: 1 = KDA, 0 = CSA/Gated MLA).
        let flat_mask: Option<Vec<bool>> = match t.get("layer_group_size") {
            Some(Value::Number(_)) => {
                let g = u("layer_group_size")?;
                if g == 0 {
                    return Err(format!("{pre}: `layer_group_size` must be positive"));
                }
                None
            }
            Some(Value::Array(a)) => {
                let mut mask = Vec::with_capacity(a.len());
                for x in a {
                    let v = x.as_u64().ok_or_else(|| format!("{pre}: `layer_group_size` must be a list of 0/1 integers"))?;
                    match v {
                        0 => mask.push(false),
                        1 => mask.push(true),
                        other => {
                            return Err(format!("{pre}: `layer_group_size` entry {other} is not 0 (CSA) or 1 (KDA)"));
                        }
                    }
                }
                if mask.len() != n {
                    return Err(format!("{pre}: `layer_group_size` has {} entries; expected one per layer ({n})", mask.len()));
                }
                Some(mask)
            }
            _ => return Err(format!("{pre}: `layer_group_size` must be an integer or a list of 0/1 integers")),
        };
        let layer_group = match &flat_mask {
            None => u("layer_group_size")?,
            Some(_) => 1,
        };

        // ---- layer recipe
        let mut layers = Vec::with_capacity(n);
        for i in 0..n {
            let is_kda = match &flat_mask {
                Some(m) => m[i],
                None => !((i + 1) % layer_group == 0),
            };
            let mixer = if is_kda { Mixer::Kda } else { Mixer::MlaDsa { indexer: crate::family::IndexerMode::Full } };
            let ffn = if i < first_dense { Ffn::Dense } else { Ffn::Moe };
            layers.push(LayerSpec { mixer, ffn, residual: Residual::Plain });
        }
        // every layer past first_k_dense_replace must be MoE; before it, dense
        for (i, l) in layers.iter().enumerate() {
            let want_dense = i < first_dense;
            if (l.ffn == Ffn::Dense) != want_dense {
                return Err(format!(
                    "{pre}: layer {i} is {} but `first_k_dense_replace` is {first_dense}",
                    if l.ffn == Ffn::Dense { "dense" } else { "MoE" }
                ));
            }
        }

        // ---- KDA
        let kda = KdaConfig {
            heads: u("num_attention_heads")?,
            head_dim: u("head_dim")?,
            conv_kernel: u("short_conv_kernel_size")?,
            linear_silu: b("linear_silu")?,
            safe_gate: b("kda_safe_gate")?,
            lower_bound: f("kda_lower_bound")?,
        };
        if kda.conv_kernel < 2 {
            return Err(format!("{pre}: `short_conv_kernel_size` must be at least 2"));
        }
        refuse_if_true("use_kda_lora", "the KDA low-rank f/g gates are not implemented (the pack has no f_a/f_b)")?;

        // ---- Gated MLA
        // the flat form: an integer rank, required (`origin/main`'s parse). The VL form: null/absent is the direct `q_proj`.
        let q_lora_rank = if flat {
            match u("q_lora_rank")? {
                0 => return Err(format!("{pre}: `q_lora_rank` must be positive")),
                r => Some(r),
            }
        } else {
            match t.get("q_lora_rank") {
                None | Some(Value::Null) => None,
                Some(_) => match u("q_lora_rank")? {
                    0 => return Err(format!("{pre}: `q_lora_rank` must be positive, or null for a direct `q_proj`")),
                    r => Some(r),
                },
            }
        };
        let rope_theta = f("rope_theta")?;
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(format!("{pre}: `rope_theta` must be a positive number"));
        }
        // `origin/main` ignores `rope_scaling` on a flat config (Ling-3.1's RoPE is the plain table): keep that exactly, so the
        // shipped family's bits cannot move with a key main never read. The VL form reads it (YaRN).
        let rope_scaling = if flat { RopeScaling::Default } else { parse_rope_scaling(t.get("rope_scaling"), &pre)? };
        let rope_interleave = if flat {
            b("rope_interleave")?
        } else {
            match t.get("rope_interleave") {
                None => true,
                Some(_) => b("rope_interleave")?,
            }
        };
        let mla = MlaConfig {
            heads: u("num_attention_heads")?,
            q_lora_rank,
            kv_lora_rank: u("kv_lora_rank")?,
            qk_nope_head_dim: u("qk_nope_head_dim")?,
            qk_rope_head_dim: u("qk_rope_head_dim")?,
            v_head_dim: u("v_head_dim")?,
            rope_theta,
            rope_interleave,
            rope_scaling,
        };
        if flat {
            if u("qk_head_dim")? != mla.qk_head_dim() {
                return Err(format!("{pre}: `qk_head_dim` is not qk_nope_head_dim + qk_rope_head_dim"));
            }
            if u("num_key_value_heads")? != mla.heads {
                return Err(format!("{pre}: `num_key_value_heads` must equal `num_attention_heads` (MLA caches one latent)"));
            }
        } else {
            if let Some(qk) = opt_u("qk_head_dim")? {
                if qk != mla.qk_head_dim() {
                    return Err(format!("{pre}: `qk_head_dim` is not qk_nope_head_dim + qk_rope_head_dim"));
                }
            }
            if let Some(kv) = opt_u("num_key_value_heads")? {
                if kv != mla.heads {
                    return Err(format!("{pre}: `num_key_value_heads` must equal `num_attention_heads` (MLA caches one latent)"));
                }
            }
        }
        if !mla.rope_interleave {
            return Err(format!("{pre}: `rope_interleave` must be true (adjacent-pair rotation)"));
        }
        if mla.qk_rope_head_dim == 0 || mla.kv_lora_rank == 0 {
            return Err(format!("{pre}: `qk_rope_head_dim` and `kv_lora_rank` must be positive"));
        }
        // `rope::ROPE_STRIDE` is the constant 32 (the angle pairs a row rotates) and every RoPE table and per-call row table is
        // built from `qk_rope_head_dim / 2` angles: a config with any other width would index the tables out of bounds.
        if mla.qk_rope_head_dim != 64 {
            return Err(format!(
                "{pre}: `qk_rope_head_dim` ({}) must be 64 (the rope rows rotate 32 angle pairs, the kernels' `ROPE_STRIDE`)",
                mla.qk_rope_head_dim
            ));
        }
        // the MLA attention kernels tile 32 heads a CTA (`ling_mla_attn.cu`: MT * HT): a head count that is not a multiple of 32
        // would silently skip its trailing heads in the grid, so it is refused here (64 and 32 are the built shapes)
        if mla.heads == 0 || mla.heads % 32 != 0 {
            return Err(format!(
                "{pre}: `num_attention_heads` ({}) must be a positive multiple of 32 (the MLA attention kernels run 32 heads a CTA)",
                mla.heads
            ));
        }
        refuse_if_true("use_mla_nope", "the no-RoPE MLA variant is not implemented")?;

        // ---- CSA indexer (Ling-3.3): present when `index_n_heads` is
        let csa = match t.get("index_n_heads") {
            None | Some(Value::Null) => None,
            Some(_) => {
                if let Some(kt) = t.get("index_k_norm_type") {
                    if kt.as_str() != Some("LayerNorm") {
                        return Err(format!("{pre}: `index_k_norm_type` {kt} is not `LayerNorm`"));
                    }
                }
                let opt_bool = |k: &str, default: bool| -> Result<bool, String> {
                    match t.get(k) {
                        None | Some(Value::Null) => Ok(default),
                        Some(_) => b(k),
                    }
                };
                let c = CsaIndexerConfig {
                    n_heads: u("index_n_heads")?,
                    head_dim: u("index_head_dim")?,
                    topk: u("index_topk")?,
                    compress_ratio: u("index_compress_ratio")?,
                    weighted_pooling: opt_bool("index_weighted_pooling", false)?,
                    k_norm_eps: match t.get("index_k_norm_eps") {
                        None | Some(Value::Null) => 1e-6,
                        Some(_) => f("index_k_norm_eps")? as f32,
                    },
                    rope_interleave: opt_bool("indexer_rope_interleave", true)?,
                };
                if c.n_heads == 0 || c.head_dim == 0 || c.topk == 0 || c.compress_ratio == 0 {
                    return Err(format!("{pre}: `index_*` widths must be positive"));
                }
                if (c.head_dim as u64 * 2) % c.compress_ratio as u64 != 0 {
                    return Err(format!(
                        "{pre}: `index_head_dim` ({} x 2 B) must divide evenly by `index_compress_ratio` ({})",
                        c.head_dim, c.compress_ratio
                    ));
                }
                if !c.k_norm_eps.is_finite() || c.k_norm_eps <= 0.0 {
                    return Err(format!("{pre}: `index_k_norm_eps` must be positive"));
                }
                Some(c)
            }
        };
        if csa.is_some() {
            // every indexer config is only meaningful on a pack that actually has CSA layers (the mask's 0 entries)
            let has_csa_layer = layers.iter().any(|l| matches!(l.mixer, Mixer::MlaDsa { .. }));
            if !has_csa_layer {
                return Err(format!("{pre}: the config has an indexer but no CSA attention layer"));
            }
        } else if flat_mask.is_some() {
            // the per-layer mask form marks CSA layers (`0`); without `index_*` their tensors cannot be bound
            if layers.iter().any(|l| matches!(l.mixer, Mixer::MlaDsa { .. })) {
                return Err(format!("{pre}: `layer_group_size` marks a CSA layer but the config has no `index_n_heads`"));
            }
        }

        // ---- FFN / routing
        let moe_intermediate = u("moe_intermediate_size")?;
        if let Some(shared) = opt_u("moe_shared_expert_intermediate_size")? {
            if shared != moe_intermediate {
                return Err(format!(
                    "{pre}: `moe_shared_expert_intermediate_size` ({shared}) must equal `moe_intermediate_size` ({moe_intermediate})"
                ));
            }
        }
        let ffn = FfnConfig {
            dense_intermediate: u("intermediate_size")?,
            moe_intermediate,
            routed_experts: u("num_experts")?,
            experts_per_token: u("num_experts_per_tok")?,
            shared_experts: if flat {
                need("num_shared_experts")?;
                u("num_shared_experts")?
            } else {
                opt_u("num_shared_experts")?.unwrap_or(DEFAULT_SHARED_EXPERTS)
            },
            n_group: u("n_group")?,
            topk_group: u("topk_group")?,
            routed_scaling_factor: f("routed_scaling_factor")?,
        };
        // the routed kernels size their expert/group tables at load (`ling_fmoe.cu`: NE <= 512, top_k <= 16, 64 experts a group)
        if ffn.routed_experts > 512 {
            return Err(format!("{pre}: `num_experts` ({}) exceeds the 512 the routed kernels take", ffn.routed_experts));
        }
        if ffn.experts_per_token > 16 {
            return Err(format!(
                "{pre}: `num_experts_per_tok` ({}) exceeds the 16 the routed kernels take",
                ffn.experts_per_token
            ));
        }
        if ffn.experts_per_token > ffn.routed_experts {
            return Err(format!("{pre}: `num_experts_per_tok` exceeds `num_experts`"));
        }
        if ffn.n_group == 0 || ffn.topk_group == 0 || ffn.n_group > ffn.routed_experts {
            return Err(format!("{pre}: `n_group` / `topk_group` must be positive and nested in the expert count"));
        }
        if ffn.routed_experts % ffn.n_group != 0 {
            return Err(format!("{pre}: `num_experts` must be divisible by `n_group`"));
        }
        if ffn.shared_experts > 1 {
            return Err(format!("{pre}: {} shared experts; this engine implements one", ffn.shared_experts));
        }
        for k in ["score_function", "scoring_func"] {
            if flat {
                need(k)?;
                if s(k)? != "sigmoid" {
                    return Err(format!("{pre}: this engine implements the sigmoid router only (`{k}`)"));
                }
            } else if let Some(v) = t.get(k) {
                if v.as_str() != Some("sigmoid") {
                    return Err(format!("{pre}: this engine implements the sigmoid router only (`{k}`)"));
                }
            }
        }
        if flat {
            need("topk_method")?;
            if s("topk_method")? != "noaux_tc" {
                return Err(format!("{pre}: this engine implements `noaux_tc` top-k only"));
            }
        } else if let Some(v) = t.get("topk_method") {
            if v.as_str() != Some("noaux_tc") {
                return Err(format!("{pre}: this engine implements `noaux_tc` top-k only"));
            }
        }
        if !b("norm_topk_prob")? {
            return Err(format!("{pre}: `norm_topk_prob` must be true"));
        }
        for (k, why) in [
            ("use_nGPT", "the nGPT normalisation is not implemented"),
            ("value_norm", "the value norm is not implemented"),
            ("up_proj_norm", "the up-projection norm is not implemented"),
            ("scale_router_input", "the router input scale is not implemented"),
        ] {
            refuse_if_true(k, why)?;
        }
        if let Some(v) = t.get("gated_attention_proj_granularity_type") {
            if v.as_str() != Some("head_wise") {
                return Err(format!("{pre}: the MLA gate must be `head_wise` (found {v})"));
            }
        }

        let rms_eps = f("rms_norm_eps")?;
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(format!("{pre}: `rms_norm_eps` must be positive"));
        }

        let expert_swiglu_limit_list = f32_list("expert_swiglu_limit_list")?;
        let share_expert_swiglu_limit_list = f32_list("share_expert_swiglu_limit_list")?;
        if expert_swiglu_limit_list.len() != n || share_expert_swiglu_limit_list.len() != n {
            return Err(format!(
                "{pre}: `expert_swiglu_limit_list` / `share_expert_swiglu_limit_list` must have {n} entries (found {} / {})",
                expert_swiglu_limit_list.len(),
                share_expert_swiglu_limit_list.len()
            ));
        }

        // ---- MTP
        let mtp = match u("num_nextn_predict_layers")? {
            0 => vec![],
            1 => vec![LayerSpec {
                mixer: Mixer::MlaDsa { indexer: crate::family::IndexerMode::Full },
                ffn: Ffn::Moe,
                residual: Residual::Plain,
            }],
            k => return Err(format!("{pre}: `num_nextn_predict_layers` is {k}; one MTP layer is implemented")),
        };
        if mtp.len() == 1 && b("mtp_use_kda")? {
            return Err(format!("{pre}: `mtp_use_kda` is true; this engine implements the Gated MLA MTP layer"));
        }

        let eos = match t.get("eos_token_id") {
            None | Some(Value::Null) => vec![],
            Some(Value::Number(x)) => vec![x
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or(format!("{pre}: `eos_token_id` must be a 32-bit unsigned integer or a list of them"))?],
            Some(Value::Array(a)) => a
                .iter()
                .map(|x| {
                    x.as_u64()
                        .and_then(|x| u32::try_from(x).ok())
                        .ok_or_else(|| format!("{pre}: `eos_token_id` must be a 32-bit unsigned integer or a list of them"))
                })
                .collect::<Result<Vec<_>, _>>()?,
            Some(_) => return Err(format!("{pre}: `eos_token_id` must be a 32-bit unsigned integer or a list of them")),
        };
        if let Some(bad) = eos.iter().find(|&&id| id as usize >= vocab) {
            return Err(format!("{pre}: eos token {bad} is outside the vocabulary of {vocab}"));
        }
        let pad_token_id = t.get("pad_token_id").and_then(|x| x.as_u64()).map(|x| x as u32);
        if let Some(pad) = pad_token_id {
            if pad as usize >= vocab {
                return Err(format!("{pre}: pad token {pad} is outside the vocabulary of {vocab}"));
            }
        }

        // ---- the VL top level: M-RoPE, token ids, vision tower
        let (mrope_section, tokens, vision) = match variant {
            Variant::Flat => (None, None, None),
            Variant::Vl => {
                let rope_half = mla.qk_rope_head_dim / 2;
                // `mrope_section` sits at the top level on Ling-3.2-air but under `text_config` on Ling-3.3-flash; accept both.
                let mrope = match root.get("mrope_section") {
                    Some(v) if !v.is_null() => Some(v),
                    _ => t.get("mrope_section").filter(|v| !v.is_null()),
                };
                let section = match mrope {
                    None => DEFAULT_MROPE_SECTION,
                    Some(v) => {
                        let a =
                            v.as_array().filter(|a| a.len() == 3).ok_or("config.json: `mrope_section` must be a list of 3")?;
                        let mut out = [0usize; 3];
                        for (i, x) in a.iter().enumerate() {
                            out[i] = x
                                .as_u64()
                                .map(|x| x as usize)
                                .ok_or("config.json: `mrope_section` must be non-negative integers")?;
                        }
                        out
                    }
                };
                if section.iter().sum::<usize>() != rope_half {
                    return Err(format!(
                        "config.json: `mrope_section` {section:?} must sum to qk_rope_head_dim / 2 = {rope_half}"
                    ));
                }
                // the reference's M-RoPE interleaves the H and W pairs (`rope::rows`), so an asymmetric split cannot be served:
                // it would give two different rotations for the same pair index
                if section[1] != section[2] {
                    return Err(format!(
                        "config.json: `mrope_section` {section:?} has different H and W widths; the reference's M-RoPE needs them equal"
                    ));
                }
                let top = |k: &str| -> Result<u32, String> {
                    root.get(k)
                        .and_then(|x| x.as_u64())
                        .and_then(|x| u32::try_from(x).ok())
                        .ok_or_else(|| format!("config.json: `{k}` must be a 32-bit unsigned integer"))
                };
                let tokens = ImageTokens {
                    image: top("image_token_id")?,
                    video: top("video_token_id")?,
                    vision_start: top("vision_start_token_id")?,
                    vision_end: top("vision_end_token_id")?,
                    video_start: root
                        .get("video_start_token_id")
                        .or_else(|| t.get("video_start_token"))
                        .and_then(|x| x.as_u64())
                        .and_then(|x| u32::try_from(x).ok()),
                };
                if tokens.image as usize >= vocab || tokens.vision_start as usize >= vocab {
                    return Err(format!("config.json: image token ids must be inside the vocabulary of {vocab}"));
                }
                let vision = parse_vision(root.get("vision_config"), hidden)?;
                (Some(section), Some(tokens), Some(vision))
            }
        };

        // ---- external DSpark draft (`dspark_config`)
        let dspark = match root.get("dspark_config") {
            None | Some(Value::Null) => None,
            Some(_) => Some(LingDsparkConfig::from_json_root(root)?),
        };

        Ok(Self {
            variant,
            hidden,
            vocab,
            rms_eps,
            max_positions: u("max_position_embeddings")?,
            layers,
            mtp,
            mla,
            kda,
            ffn,
            expert_swiglu_limit_list,
            share_expert_swiglu_limit_list,
            post_silu_swiglu_clamp: variant == Variant::Vl,
            eos,
            pad_token_id,
            mrope_section,
            tokens,
            vision,
            csa,
            dspark,
            lm_head_bits: DEFAULT_LM_HEAD_BITS,
        })
    }

    pub fn from_dir(dir: &std::path::Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut cfg = Self::from_json(&root)?;
        // Ling-3.3-flash ships the draft config in `dspark/config.json` rather than embedding `dspark_config` in the root
        // `config.json`: pick it up here so `from_dir` sees the whole checkpoint.
        if cfg.dspark.is_none() {
            let dpath = dir.join("dspark").join("config.json");
            if dpath.is_file() {
                let dtext = std::fs::read_to_string(&dpath).map_err(|e| format!("{}: {e}", dpath.display()))?;
                let droot: Value = serde_json::from_str(&dtext).map_err(|e| format!("{}: {e}", dpath.display()))?;
                cfg.dspark = Some(LingDsparkConfig::from_json_root(&droot).map_err(|e| format!("{}: {e}", dpath.display()))?);
            }
        }
        Ok(cfg)
    }
}

/// `rope_scaling`: absent or null is the default RoPE; `rope_type` (or `type`) `default` is the default RoPE; `yarn` carries
/// its parameters. Anything else is refused (no other RoPE variant is implemented).
fn parse_rope_scaling(v: Option<&Value>, pre: &str) -> Result<RopeScaling, String> {
    let o = match v {
        None | Some(Value::Null) => return Ok(RopeScaling::Default),
        Some(Value::Object(o)) => o,
        Some(_) => return Err(format!("{pre}: `rope_scaling` must be an object or null")),
    };
    let kind = o.get("rope_type").or_else(|| o.get("type")).and_then(Value::as_str).unwrap_or("default");
    match kind {
        "default" => Ok(RopeScaling::Default),
        "yarn" => {
            let num = |k: &str| -> Result<f64, String> {
                o.get(k).and_then(Value::as_f64).ok_or_else(|| format!("{pre}: `rope_scaling.{k}` must be a number"))
            };
            let factor = num("factor")?;
            if !factor.is_finite() || factor < 1.0 {
                return Err(format!("{pre}: `rope_scaling.factor` must be at least 1"));
            }
            let original = o
                .get("original_max_position_embeddings")
                .and_then(Value::as_u64)
                .filter(|&x| x > 0)
                .ok_or_else(|| format!("{pre}: `rope_scaling.original_max_position_embeddings` must be a positive integer"))?
                as usize;
            let beta_fast = match o.get("beta_fast") {
                None => 32.0,
                Some(_) => num("beta_fast")?,
            };
            let beta_slow = match o.get("beta_slow") {
                None => 1.0,
                Some(_) => num("beta_slow")?,
            };
            if !(beta_fast > 0.0 && beta_slow > 0.0 && beta_fast > beta_slow) {
                return Err(format!("{pre}: `rope_scaling` needs beta_fast > beta_slow > 0"));
            }
            let mscale = o.get("mscale").map(|_| num("mscale")).transpose()?;
            let mscale_all_dim = o.get("mscale_all_dim").map(|_| num("mscale_all_dim")).transpose()?;
            Ok(RopeScaling::Yarn(Yarn {
                factor,
                original_max_position_embeddings: original,
                beta_fast,
                beta_slow,
                mscale,
                mscale_all_dim,
            }))
        }
        other => Err(format!("{pre}: `rope_scaling` type `{other}` is not implemented (default or yarn only)")),
    }
}

/// The VL `vision_config`: a `qwen3_moe_vit` with the merger projection disabled and GELU (tanh) MLPs.
fn parse_vision(v: Option<&Value>, text_hidden: usize) -> Result<VisionConfig, String> {
    let vc = v.filter(|x| x.is_object()).ok_or("config.json: a VL checkpoint needs a `vision_config` object")?;
    let get = |k: &str| -> Result<usize, String> {
        vc.get(k)
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .ok_or_else(|| format!("config.json vision_config: `{k}` must be a non-negative integer"))
    };
    match vc.get("model_type").and_then(Value::as_str) {
        Some("qwen3_moe_vit") => {}
        other => return Err(format!("config.json vision_config: model_type {other:?} is not `qwen3_moe_vit`")),
    }
    if vc.get("disable_merger_proj").and_then(Value::as_bool) != Some(true) {
        return Err(
            "config.json vision_config: only `disable_merger_proj: true` is implemented (the merger MLP is absent)".into()
        );
    }
    if let Some(act) = vc.get("hidden_act") {
        if act.as_str() != Some("gelu_pytorch_tanh") {
            return Err(format!("config.json vision_config: hidden_act {act} is not `gelu_pytorch_tanh`"));
        }
    }
    let out = VisionConfig {
        depth: get("depth")?,
        hidden: get("hidden_size")?,
        intermediate: get("intermediate_size")?,
        heads: get("num_heads")?,
        in_channels: get("in_channels")?,
        patch_size: get("patch_size")?,
        spatial_merge_size: get("spatial_merge_size")?,
        temporal_patch_size: get("temporal_patch_size")?,
        num_position_embeddings: get("num_position_embeddings")?,
        out_hidden_size: get("out_hidden_size")?,
    };
    if out.heads == 0 || out.hidden % out.heads != 0 || out.head_dim() % 4 != 0 {
        return Err("config.json vision_config: head_dim must be a multiple of 4 (2-D RoPE over halves)".into());
    }
    let side = out.position_grid();
    if side * side != out.num_position_embeddings {
        return Err("config.json vision_config: num_position_embeddings must be a square".into());
    }
    if out.spatial_merge_size == 0 || out.depth == 0 || out.patch_size == 0 || out.temporal_patch_size == 0 {
        return Err("config.json vision_config: depth, patch, temporal and merge sizes must be positive".into());
    }
    if out.in_channels != 3 {
        return Err("config.json vision_config: only RGB (in_channels 3) is implemented".into());
    }
    let _ = text_hidden; // the projector's output width is checked against the text hidden size where it is bound
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL: &str = include_str!("../../../../../testdata/ling31/config.json");
    const AIR: &str = include_str!("../../../../../testdata/ling32_air/config.json");

    fn air() -> Value {
        serde_json::from_str(AIR).unwrap()
    }

    #[test]
    fn real_config_parses() {
        let v: Value = serde_json::from_str(REAL).unwrap();
        let c = BailingConfig::from_json(&v).unwrap();
        assert_eq!(c.variant, Variant::Flat);
        assert_eq!(c.hidden, 4096);
        assert_eq!(c.vocab, 157184);
        assert_eq!(c.layers.len(), 72);
        assert_eq!(c.mtp.len(), 1);
        assert_eq!(c.mtp_layer_index(0), 72);
        assert_eq!(c.kda_layers().len(), 63);
        assert_eq!(c.mla_layers().len(), 9);
        assert_eq!(c.moe_layers().len(), 68);
        // layer 0..3 dense; 4..71 MoE
        assert!(c.layers[0].ffn == Ffn::Dense && c.layers[3].ffn == Ffn::Dense);
        assert!(c.layers[4].ffn == Ffn::Moe && c.layers[71].ffn == Ffn::Moe);
        // KDA layers
        assert_eq!(c.layers[0].mixer, Mixer::Kda);
        assert_eq!(c.layers[7].mixer, Mixer::MlaDsa { indexer: crate::family::IndexerMode::Full });
        assert_eq!(c.layers[71].mixer, Mixer::MlaDsa { indexer: crate::family::IndexerMode::Full });
        assert_eq!(c.layers[70].mixer, Mixer::Kda);
        // swiglu limits
        assert_eq!(c.routed_swiglu_limit(64), 0.0);
        assert_eq!(c.routed_swiglu_limit(65), 10.0);
        assert_eq!(c.routed_swiglu_limit(71), 10.0);
        assert_eq!(c.shared_swiglu_limit(63), 0.0);
        assert_eq!(c.shared_swiglu_limit(64), 10.0);
        assert_eq!(c.shared_swiglu_limit(71), 10.0);
        // MLA dims
        assert_eq!(c.mla.kv_a_group_n(), 640);
        assert_eq!(c.mla.qk_head_dim(), 192);
        assert_eq!(c.mla.q_lora_rank, Some(1536));
        assert_eq!(c.eos, vec![156895]);
        assert_eq!(c.pad_token_id, Some(156892));
        // KDA state bytes: 2*64*128*128*4 = 8,388,608
        assert_eq!(c.kda_state_bytes_one_buffer(), 8_388_608);
        assert_eq!(c.kda_conv_history_bytes_per_layer(), 8192 * 4 * 2);
        // the flat variant keeps the Ling-3.1 numerics: pre-SiLU clamp, no M-RoPE, no vision, 6-bit lm_head by default
        assert!(!c.post_silu_swiglu_clamp);
        assert!(c.mrope_section.is_none() && c.tokens.is_none() && c.vision.is_none());
        assert_eq!(c.lm_head_bits, DEFAULT_LM_HEAD_BITS);
        assert_eq!(c.mla.rope_scaling, RopeScaling::Default);
        assert!(!c.direct_q());
    }

    #[test]
    fn the_mtp_mla_cache_is_the_one_after_the_pack_trunk_mla_caches() {
        // Ling-3.1: 9 trunk MLA layers, so the MTP cache is ordinal 9 of 10 (the old hardcoded `MTP_MLA_ORD`, unchanged)
        let flat = BailingConfig::from_json(&serde_json::from_str::<Value>(REAL).unwrap()).unwrap();
        assert_eq!(flat.mtp_mla_ord(), 9);
        assert_eq!(flat.mla_layers().len() + flat.mtp.len(), 10);
        // Ling-3.2-Air: 7 trunk MLA layers (5, 11, ..., 41) + the MTP, so 8 caches and the MTP cache is ordinal 7. The old
        // constant 9 indexed past the end (`index out of bounds: the len is 8 but the index is 9`).
        let vl = BailingConfig::from_json(&air()).unwrap();
        assert_eq!(vl.mtp_mla_ord(), 7);
        assert_eq!(vl.mla_layers().len() + vl.mtp.len(), 8);
        assert!(vl.mtp_mla_ord() < vl.mla_layers().len() + vl.mtp.len());
    }

    #[test]
    fn real_ling32_air_config_parses_as_the_vl_variant() {
        let c = BailingConfig::from_json(&air()).unwrap();
        assert_eq!(c.variant, Variant::Vl);
        assert_eq!((c.hidden, c.vocab, c.max_positions), (2560, 157184, 262144));
        // 42 trunk layers: 35 KDA + 7 Gated MLA (5, 11, ..., 41), dense at 0..=1, MoE at 2..=41; the MTP layer is 42
        assert_eq!(c.layers.len(), 42);
        assert_eq!(c.kda_layers().len(), 35);
        assert_eq!(c.mla_layers(), vec![5, 11, 17, 23, 29, 35, 41]);
        assert_eq!(c.moe_layers().len(), 40);
        assert_eq!(c.mtp.len(), 1);
        assert_eq!(c.mtp_layer_index(0), 42);
        assert!(c.layers[1].ffn == Ffn::Dense && c.layers[2].ffn == Ffn::Moe);
        // direct q_proj, MLA dims and the default RoPE at theta 6e6 over the 64-wide rope
        assert!(c.direct_q());
        assert_eq!(c.mla.q_lora_rank, None);
        assert_eq!((c.mla.heads, c.mla.qk_head_dim(), c.mla.q_out()), (32, 192, 6144));
        assert_eq!(c.mla.kv_a_group_n(), 640);
        assert_eq!(c.mla.rope_theta, 6_000_000.0);
        assert_eq!(c.mla.rope_scaling, RopeScaling::Default);
        assert_eq!(c.mla.qk_rope_head_dim, 64);
        // FFN: 512 routed at 768, one shared at 768 (absent num_shared_experts defaults to 1)
        assert_eq!((c.ffn.routed_experts, c.ffn.moe_intermediate, c.ffn.shared_experts), (512, 768, 1));
        assert_eq!(c.ffn.dense_intermediate, 6144);
        // post-SiLU limit-only clamp, limits on layers 35..=41 (routed) and 34..=41 (shared)
        assert!(c.post_silu_swiglu_clamp);
        assert_eq!(c.routed_swiglu_limit(34), 0.0);
        assert_eq!(c.routed_swiglu_limit(35), 4.0);
        assert_eq!(c.routed_swiglu_limit(41), 4.0);
        assert_eq!(c.shared_swiglu_limit(33), 0.0);
        assert_eq!(c.shared_swiglu_limit(34), 5.0);
        assert_eq!(c.shared_swiglu_limit(40), 7.0);
        // M-RoPE section and the token ids of the VL prompt
        assert_eq!(c.mrope_section, Some([8, 12, 12]));
        let t = c.tokens.unwrap();
        assert_eq!((t.image, t.video, t.vision_start, t.vision_end), (157157, 156909, 157158, 157159));
        assert_eq!(t.video_start, Some(157160));
        // vision tower
        let v = c.vision.clone().unwrap();
        assert_eq!((v.depth, v.hidden, v.intermediate, v.heads), (27, 1152, 4304, 16));
        assert_eq!((v.patch_size, v.spatial_merge_size, v.temporal_patch_size, v.num_position_embeddings), (16, 2, 2, 2304));
        assert_eq!((v.head_dim(), v.position_grid(), v.patch_in(), v.merged_width()), (72, 48, 1536, 4608));
        assert_eq!(c.eos, vec![156895]);
        assert_eq!(c.pad_token_id, Some(156892));
        assert_eq!(c.lm_head_bits, DEFAULT_LM_HEAD_BITS);
        assert_eq!(c.clone().with_lm_head_bits(8).lm_head_bits, 8);
    }

    #[test]
    fn q_lora_rank_null_is_direct_and_an_integer_is_the_lora_pair() {
        let mut v = air();
        v["text_config"]["q_lora_rank"] = serde_json::json!(1536);
        assert_eq!(BailingConfig::from_json(&v).unwrap().mla.q_lora_rank, Some(1536));
        v["text_config"]["q_lora_rank"] = serde_json::json!(0);
        assert!(BailingConfig::from_json(&v).unwrap_err().contains("q_lora_rank"));
        let mut w = air();
        w["text_config"].as_object_mut().unwrap().remove("q_lora_rank");
        assert!(BailingConfig::from_json(&w).unwrap().direct_q(), "an absent q_lora_rank is the HF default None");
    }

    #[test]
    fn the_vl_variant_needs_its_text_config_and_its_vision_tower() {
        let mut v = air();
        v.as_object_mut().unwrap().remove("text_config");
        assert!(BailingConfig::from_json(&v).unwrap_err().contains("text_config"));
        let mut v = air();
        v.as_object_mut().unwrap().remove("vision_config");
        assert!(BailingConfig::from_json(&v).unwrap_err().contains("vision_config"));
        let mut v = air();
        v["vision_config"]["disable_merger_proj"] = serde_json::json!(false);
        assert!(BailingConfig::from_json(&v).unwrap_err().contains("disable_merger_proj"));
        let mut v = air();
        v["vision_config"]["model_type"] = serde_json::json!("siglip");
        assert!(BailingConfig::from_json(&v).unwrap_err().contains("qwen3_moe_vit"));
        let mut v = air();
        v["vision_config"]["num_position_embeddings"] = serde_json::json!(2300);
        assert!(BailingConfig::from_json(&v).unwrap_err().contains("square"));
    }

    #[test]
    fn mrope_section_is_read_from_the_top_level_and_must_fill_the_rope_pairs() {
        let c = BailingConfig::from_json(&air()).unwrap();
        assert_eq!(c.mrope_section, Some([8, 12, 12]));
        let mut v = air();
        v.as_object_mut().unwrap().remove("mrope_section");
        assert_eq!(BailingConfig::from_json(&v).unwrap().mrope_section, Some([12, 10, 10]), "the HF fallback");
        let mut w = air();
        w["mrope_section"] = serde_json::json!([8, 12, 11]);
        assert!(BailingConfig::from_json(&w).unwrap_err().contains("mrope_section"));
    }

    #[test]
    fn rope_scaling_default_and_yarn_parse_and_bad_ones_are_refused() {
        let mut v = air();
        v["text_config"]["rope_scaling"] =
            serde_json::json!({ "rope_type": "default", "rope_theta": 6000000, "partial_rotary_factor": 0.5 });
        assert_eq!(BailingConfig::from_json(&v).unwrap().mla.rope_scaling, RopeScaling::Default);
        v["text_config"]["rope_scaling"] = serde_json::json!({
            "rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 131072, "beta_fast": 32.0, "beta_slow": 1.0
        });
        match BailingConfig::from_json(&v).unwrap().mla.rope_scaling {
            RopeScaling::Yarn(y) => {
                assert_eq!((y.factor, y.original_max_position_embeddings, y.beta_fast, y.beta_slow), (2.0, 131072, 32.0, 1.0));
                assert_eq!((y.mscale, y.mscale_all_dim), (None, None));
            }
            other => panic!("expected yarn, got {other:?}"),
        }
        // defaults for beta_fast / beta_slow
        v["text_config"]["rope_scaling"] =
            serde_json::json!({ "type": "yarn", "factor": 4.0, "original_max_position_embeddings": 65536 });
        match BailingConfig::from_json(&v).unwrap().mla.rope_scaling {
            RopeScaling::Yarn(y) => assert_eq!((y.beta_fast, y.beta_slow), (32.0, 1.0)),
            other => panic!("expected yarn, got {other:?}"),
        }
        v["text_config"]["rope_scaling"] = serde_json::json!({ "rope_type": "linear", "factor": 2.0 });
        assert!(BailingConfig::from_json(&v).unwrap_err().contains("not implemented"));
        v["text_config"]["rope_scaling"] =
            serde_json::json!({ "rope_type": "yarn", "factor": 0.5, "original_max_position_embeddings": 8 });
        assert!(BailingConfig::from_json(&v).unwrap_err().contains("factor"));
    }

    #[test]
    fn rope_theta_is_read_from_the_config_not_a_constant() {
        let mut v = air();
        v["text_config"]["rope_theta"] = serde_json::json!(1000000);
        assert_eq!(BailingConfig::from_json(&v).unwrap().mla.rope_theta, 1_000_000.0);
    }

    #[test]
    fn absent_flat_defaults_match_hf_and_present_wrong_values_are_refused() {
        let mut v = air();
        let t = v["text_config"].as_object_mut().unwrap();
        t.remove("num_shared_experts");
        assert_eq!(BailingConfig::from_json(&v).unwrap().ffn.shared_experts, 1);
        let mut w = air();
        w["text_config"]["use_kda_lora"] = serde_json::json!(true);
        assert!(BailingConfig::from_json(&w).unwrap_err().contains("use_kda_lora"));
        let mut x = air();
        x["text_config"]["moe_shared_expert_intermediate_size"] = serde_json::json!(1280);
        assert!(BailingConfig::from_json(&x).unwrap_err().contains("moe_shared_expert_intermediate_size"));
        let mut y = air();
        y["text_config"]["score_function"] = serde_json::json!("softmax");
        assert!(BailingConfig::from_json(&y).unwrap_err().contains("sigmoid"));
    }

    #[test]
    fn mtp_off_parses() {
        let mut v: Value = serde_json::from_str(REAL).unwrap();
        v["num_nextn_predict_layers"] = serde_json::json!(0);
        let c = BailingConfig::from_json(&v).unwrap();
        assert!(c.mtp.is_empty());
        assert!(!c.has_mtp());
    }

    #[test]
    fn first_dense_defaults_only_when_absent() {
        let mut v: Value = serde_json::from_str(REAL).unwrap();
        v.as_object_mut().unwrap().remove("first_k_dense_replace");
        let c = BailingConfig::from_json(&v).unwrap();
        assert_eq!(c.moe_layers(), (DEFAULT_FFN_DENSE..c.layers.len()).collect::<Vec<_>>());

        for bad in [serde_json::json!("4"), serde_json::json!(4.0), serde_json::json!(-1), serde_json::json!(null)] {
            let mut v: Value = serde_json::from_str(REAL).unwrap();
            v["first_k_dense_replace"] = bad;
            let e = BailingConfig::from_json(&v).unwrap_err();
            assert!(e.contains("first_k_dense_replace"), "unexpected error: {e}");
        }
    }

    #[test]
    fn eos_token_ids_are_parsed_strictly() {
        for bad in [
            serde_json::json!("156895"),
            serde_json::json!(156895.0),
            serde_json::json!(-1),
            serde_json::json!(u64::from(u32::MAX) + 1),
            serde_json::json!([156895, "156896"]),
            serde_json::json!([null]),
            serde_json::json!({ "id": 156895 }),
        ] {
            let mut v: Value = serde_json::from_str(REAL).unwrap();
            v["eos_token_id"] = bad;
            let e = BailingConfig::from_json(&v).unwrap_err();
            assert!(e.contains("eos_token_id"), "unexpected error: {e}");
        }

        let mut v: Value = serde_json::from_str(REAL).unwrap();
        v["eos_token_id"] = serde_json::json!([156895, 156896]);
        assert_eq!(BailingConfig::from_json(&v).unwrap().eos, vec![156895, 156896]);
        let mut v: Value = serde_json::from_str(REAL).unwrap();
        v.as_object_mut().unwrap().remove("eos_token_id");
        assert!(BailingConfig::from_json(&v).unwrap().eos.is_empty());
    }

    #[test]
    fn an_attention_head_count_that_is_not_a_multiple_of_the_32_head_tile_is_refused() {
        // Ling-3.2-Air (32 heads) and Ling-3.1 (64) parse; a third shape that the MLA CTA grid would truncate fails closed
        assert_eq!(BailingConfig::from_json(&air()).unwrap().mla.heads, 32);
        assert_eq!(BailingConfig::from_json(&serde_json::from_str::<Value>(REAL).unwrap()).unwrap().mla.heads, 64);
        for bad in [48usize, 24, 40, 16, 65] {
            let mut v = air();
            v["text_config"]["num_attention_heads"] = serde_json::json!(bad);
            v["text_config"]["num_key_value_heads"] = serde_json::json!(bad);
            let e = BailingConfig::from_json(&v).unwrap_err();
            assert!(e.contains("multiple of 32"), "heads {bad}: unexpected error: {e}");
        }
        // zero heads is a multiple of 32 but no attention at all
        let mut v = air();
        v["text_config"]["num_attention_heads"] = serde_json::json!(0);
        v["text_config"]["num_key_value_heads"] = serde_json::json!(0);
        let e = BailingConfig::from_json(&v).unwrap_err();
        assert!(e.contains("num_attention_heads"), "zero heads: unexpected error: {e}");
    }

    /// The flat Ling-3.1 form is the shipped one, and `origin/main` parsed it strictly: every one of these keys was REQUIRED, and
    /// this parser must not accept a flat config that silently takes a default for any of them. Removing one at a time from the
    /// shipped fixture must fail, each with the key named.
    #[test]
    fn every_required_key_of_the_flat_ling31_form_is_still_required() {
        const FLAT: &str = include_str!("../../../../../testdata/ling31-flash-1019/config.json");
        let base: Value = serde_json::from_str(FLAT).unwrap();
        assert!(BailingConfig::from_json(&base).is_ok(), "the shipped flat fixture parses");
        for key in [
            "rope_interleave",
            "qk_head_dim",
            "num_key_value_heads",
            "num_shared_experts",
            "score_function",
            "scoring_func",
            "topk_method",
            "q_lora_rank",
        ] {
            let mut v = base.clone();
            v.as_object_mut().unwrap().remove(key);
            let e = BailingConfig::from_json(&v).err().unwrap_or_else(|| panic!("a flat config without `{key}` must not parse"));
            assert!(e.contains(key), "removing `{key}`: the refusal does not name it: {e}");
        }
        // a null q_lora_rank is the VL form's direct query, not the flat one's: the flat query is a LoRA pair, required as an integer
        let mut v = base.clone();
        v["q_lora_rank"] = Value::Null;
        assert!(BailingConfig::from_json(&v).is_err(), "a flat `q_lora_rank: null` must not parse");
        // and `rope_scaling` is ignored on the flat form (`origin/main` never read it): a YaRN block changes nothing there
        let mut v = base.clone();
        v["rope_scaling"] = serde_json::json!({"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768});
        let c = BailingConfig::from_json(&v).expect("rope_scaling is not read on the flat form");
        assert_eq!(c.mla.rope_scaling, RopeScaling::Default);
    }
}
