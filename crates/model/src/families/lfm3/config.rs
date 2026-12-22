//! LFM3-1.7B (`Lfm3ForCausalLM`, `model_type = "lfm3"`) and LFM3-VL-2B
//! (`Lfm3VlForConditionalGeneration`, `model_type = "lfm3_vl"`): the configuration
//! the REXL3 family is built for, read from the pack's `config.json` and refused
//! before any tensor is read unless every recipe fact matches.
//!
//! Pinned sources (see `docs/models/lfm3/INTERFACES.md`):
//!
//! * `LiquidAI/LFM3-1.7B` @ `f72dfe953f534820b0cbbbff63b003fd2d43ced5`
//! * `LiquidAI/LFM3-VL-2B` @ `f0d0e1df7bbbfad5bee7ea013f07ab1e9045645e`
//!
//! Both checkpoints share one 24-layer hybrid text trunk: 13 short-convolution
//! layers, 6 full-attention layers and 5 sliding-window (`window = 256`) layers.
//! The VL checkpoint nests the same trunk under `text_config` (its only
//! difference is `max_position_embeddings = 128000`) and wraps it with a
//! 14-layer vision tower and a two-layer projector.
//!
//! The upstream checkpoints tie `lm_head.weight` to `model.embed_tokens.weight`.
//! REXL3's DFlash2 engine refuses tied heads (`crates/model/src/draft.rs` takes
//! the target `lm_head` as an `Exl3Weights`), so the pack materializes the head
//! as its own EXL3 group and sets `tie_word_embeddings: false` (top level, and
//! in `text_config` for VL). A config that still ties the embeddings is refused
//! with a message that names why.

use serde_json::Value;
use std::path::Path;

/// `architectures[0]` of the text checkpoint.
pub const ARCHITECTURE: &str = "Lfm3ForCausalLM";
/// `architectures[0]` of the VL checkpoint.
pub const ARCHITECTURE_VL: &str = "Lfm3VlForConditionalGeneration";
/// `model_type` of the text checkpoint.
pub const MODEL_TYPE: &str = "lfm3";
/// `model_type` of the VL checkpoint.
pub const MODEL_TYPE_VL: &str = "lfm3_vl";
/// `model_type` of the nested text trunk of the VL checkpoint.
pub const TEXT_MODEL_TYPE: &str = "lfm3";
/// `model_type` of the vision tower.
pub const VISION_MODEL_TYPE: &str = "lfm3_vl_vision";
/// The one quantisation this engine serves.
pub const QUANT_METHOD: &str = "exl3";

/// Text geometry constants (pinned by `INTERFACES.md` §2.1).
pub const HIDDEN: usize = 2048;
pub const INTERMEDIATE: usize = 7680;
pub const LAYERS: usize = 24;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 128;
pub const VOCAB: usize = 128_000;
pub const CONV_L_CACHE: usize = 7;
pub const SLIDING_WINDOW: usize = 256;
/// `max_position_embeddings` of the text checkpoint.
pub const MAX_POSITIONS_TEXT: usize = 262_144;
/// `max_position_embeddings` of the VL checkpoint's `text_config`.
pub const MAX_POSITIONS_VL: usize = 128_000;
/// `norm_eps` of every text RMSNorm.
pub const NORM_EPS: f64 = 1e-5;

/// RoPE parameters of the full-attention layers.
pub const ROPE_FULL_THETA: f64 = 1_000_000.0;
pub const ROPE_FULL_PARTIAL_ROTARY_FACTOR: f64 = 0.5;
/// RoPE parameters of the sliding-attention layers.
pub const ROPE_SLIDING_THETA: f64 = 10_000.0;
pub const ROPE_SLIDING_PARTIAL_ROTARY_FACTOR: f64 = 1.0;

/// The 13 short-convolution layers, in order.
pub const CONV_LAYERS: [usize; 13] = [0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23];
/// The 6 full-attention layers, in order.
pub const FULL_ATTENTION_LAYERS: [usize; 6] = [2, 6, 10, 14, 18, 22];
/// The 5 sliding-window attention layers, in order.
pub const SLIDING_ATTENTION_LAYERS: [usize; 5] = [4, 8, 12, 16, 20];
/// The 24 `layer_types`, in exact order.
pub const TEXT_LAYER_TYPES: [&str; 24] = [
    "conv",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
];

/// Vision geometry constants (`INTERFACES.md` §2.2).
pub const VISION_HIDDEN: usize = 1024;
pub const VISION_INTERMEDIATE: usize = 2560;
pub const VISION_LAYERS: usize = 14;
pub const VISION_HEADS: usize = 16;
pub const VISION_KV_HEADS: usize = 8;
pub const VISION_HEAD_DIM: usize = 64;
pub const VISION_PATCH_SIZE: usize = 16;
pub const VISION_TEMPORAL_PATCH_SIZE: usize = 2;
pub const VISION_IN_CHANNELS: usize = 3;
pub const VISION_SPATIAL_MERGE_SIZE: usize = 2;
pub const VISION_CONV_KERNEL_SIZE: usize = 3;
pub const VISION_NORM_EPS: f64 = 1e-5;
pub const VISION_ROPE_THETA: f64 = 1_000_000.0;
/// The 8 short-convolution layers of the vision tower.
pub const VISION_CONV_LAYERS: [usize; 8] = [0, 1, 3, 5, 7, 9, 11, 13];
/// The 6 full-attention layers of the vision tower.
pub const VISION_FULL_ATTENTION_LAYERS: [usize; 6] = [2, 4, 6, 8, 10, 12];
/// The 14 `layer_types` of the vision tower, in exact order.
pub const VISION_LAYER_TYPES: [&str; 14] = [
    "conv",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
    "full_attention",
    "conv",
];

/// Projector geometry constants.
pub const PROJECTOR_DOWNSAMPLE_FACTOR: usize = 2;
pub const PROJECTOR_HIDDEN_SIZE: usize = 4096;
pub const PROJECTOR_HIDDEN_ACT: &str = "gelu";
pub const PROJECTOR_BIAS: bool = true;
pub const PROJECTOR_LAYER_NORM_EPS: f64 = 1e-6;

/// Special token ids (`INTERFACES.md` §5).
pub const PAD_TOKEN_ID: u32 = 124_893;
pub const BOS_TOKEN_ID: u32 = 124_894;
pub const EOS_TOKEN_ID: u32 = 124_900;
pub const VIDEO_TOKEN_ID: u32 = 125_029;
pub const IMAGE_TOKEN_ID: u32 = 125_030;
pub const VISION_START_TOKEN_ID: u32 = 125_009;
pub const VISION_END_TOKEN_ID: u32 = 125_010;

// ------------------------------------------------------------------------------------------------------------- JSON reading

struct Section<'a> {
    v: &'a Value,
    /// How the section is spelt in a message (`text_config`, `vision_config`, ...).
    name: &'static str,
}

impl Section<'_> {
    fn at(&self, k: &str) -> String {
        format!("config.json: {}.{k}", self.name)
    }
    fn get(&self, k: &str) -> Option<&Value> {
        self.v.get(k).filter(|x| !x.is_null())
    }
    fn usize(&self, k: &str) -> Result<usize, String> {
        self.get(k)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| format!("{} is missing or not a non-negative integer", self.at(k)))
    }
    fn f64(&self, k: &str) -> Result<f64, String> {
        self.get(k).and_then(Value::as_f64).ok_or_else(|| format!("{} is missing or not a number", self.at(k)))
    }
    fn f64_or(&self, k: &str, default: f64) -> Result<f64, String> {
        match self.get(k) {
            None => Ok(default),
            Some(_) => self.f64(k),
        }
    }
    fn bool(&self, k: &str) -> Result<bool, String> {
        self.get(k).and_then(Value::as_bool).ok_or_else(|| format!("{} is missing or not a boolean", self.at(k)))
    }
    fn bool_or(&self, k: &str, default: bool) -> Result<bool, String> {
        match self.get(k) {
            None => Ok(default),
            Some(_) => self.bool(k),
        }
    }
    fn str(&self, k: &str) -> Result<String, String> {
        self.get(k)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("{} is missing or not a string", self.at(k)))
    }
    fn str_or(&self, k: &str, default: &str) -> Result<String, String> {
        match self.get(k) {
            None => Ok(default.to_string()),
            Some(_) => self.str(k),
        }
    }
    fn strs(&self, k: &str) -> Result<Vec<String>, String> {
        self.get(k)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{} is missing or not a list", self.at(k)))?
            .iter()
            .map(|x| x.as_str().map(str::to_string).ok_or_else(|| format!("{} holds a non-string", self.at(k))))
            .collect()
    }
    fn section(&self, k: &'static str) -> Result<Section<'_>, String> {
        self.v
            .get(k)
            .filter(|v| v.is_object())
            .map(|v| Section { v, name: k })
            .ok_or_else(|| format!("config.json: {}.{k} is missing or not an object", self.name))
    }
    fn u32_id(&self, k: &str) -> Result<u32, String> {
        let v = self.usize(k)?;
        u32::try_from(v).map_err(|_| format!("{} does not fit a token id", self.at(k)))
    }
}

/// Refuse a value the recipe does not have, naming the key and both values.
fn expect<T: PartialEq + std::fmt::Display>(s: &Section, k: &str, got: T, want: T) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("{} is {got}, but this family is built for {want}", s.at(k)))
    }
}

fn expect_approx(s: &Section, k: &str, got: f64, want: f64) -> Result<(), String> {
    if (got - want).abs() <= 1e-12 * want.abs().max(1.0) {
        Ok(())
    } else {
        Err(format!("{} is {got}, but this family is built for {want}", s.at(k)))
    }
}

fn expect_strs(s: &Section, k: &str, got: &[String], want: &[&str]) -> Result<(), String> {
    if got.len() == want.len() && got.iter().zip(want).all(|(a, b)| a == b) {
        Ok(())
    } else {
        Err(format!("{} is {got:?}, but this family is built for {want:?}", s.at(k)))
    }
}

/// The vision component (`vision_config`) of LFM3-VL-2B.
#[derive(Clone, Debug, PartialEq)]
pub struct Lfm3VisionConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub spatial_merge_size: usize,
    pub conv_kernel_size: usize,
    pub norm_eps: f64,
    pub rope_theta: f64,
    pub layer_types: Vec<String>,
}

impl Lfm3VisionConfig {
    /// Indices of the vision tower's convolution layers.
    pub fn conv_layers(&self) -> Vec<usize> {
        self.layer_types.iter().enumerate().filter(|(_, t)| t.as_str() == "conv").map(|(i, _)| i).collect()
    }
    /// Indices of the vision tower's full-attention layers.
    pub fn full_attn_layers(&self) -> Vec<usize> {
        self.layer_types.iter().enumerate().filter(|(_, t)| t.as_str() == "full_attention").map(|(i, _)| i).collect()
    }
    /// Vision patches folded into one language-model token per axis.
    pub fn merge_size(&self) -> usize {
        self.spatial_merge_size
    }
}

/// The projector (`model.multi_modal_projector.*`) of LFM3-VL-2B.
#[derive(Clone, Debug, PartialEq)]
pub struct Lfm3ProjectorConfig {
    pub downsample_factor: usize,
    pub hidden_size: usize,
    pub hidden_act: String,
    pub bias: bool,
    pub layer_norm_eps: f64,
}

/// The validated configuration of an LFM3 text or VL pack.
#[derive(Clone, Debug, PartialEq)]
pub struct Lfm3Config {
    pub model_type: String,
    /// `true` for `lfm3_vl` (nested trunk, vision tower and projector).
    pub is_vl: bool,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub norm_eps: f64,
    pub conv_l_cache: usize,
    pub conv_bias: bool,
    pub sliding_window: usize,
    pub use_sandwich_norm: bool,
    pub max_position_embeddings: usize,
    pub layer_types: Vec<String>,
    pub rope_full_theta: f64,
    pub rope_full_partial_rotary_factor: f64,
    pub rope_sliding_theta: f64,
    pub rope_sliding_partial_rotary_factor: f64,
    /// Always `false` after parsing: a tied head is refused.
    pub tie_word_embeddings: bool,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
    pub vision: Option<Lfm3VisionConfig>,
    pub projector: Option<Lfm3ProjectorConfig>,
    /// `exl3` (the pack form); a present block naming anything else is refused.
    pub quant_method: String,
}

impl Lfm3Config {
    /// Read and validate the pack's `config.json` in `dir`.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        Self::from_json(&root)
    }

    /// Validate a parsed `config.json`. Every shape and schedule the kernels bake
    /// in is compared with the recipe; a different or missing value is an error
    /// that names the key.
    pub fn from_json(root: &Value) -> Result<Self, String> {
        let top = Section { v: root, name: "config.json" };
        let model_type =
            root.get("model_type").and_then(Value::as_str).ok_or("config.json: model_type is missing or not a string")?;
        let is_vl = match model_type {
            MODEL_TYPE => false,
            MODEL_TYPE_VL => true,
            other => {
                return Err(format!("config.json: model_type is `{other}`, this family is `{MODEL_TYPE}` or `{MODEL_TYPE_VL}`"))
            }
        };
        let arch = root
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .ok_or("config.json: architectures[0] is missing or not a string")?;
        let want_arch = if is_vl { ARCHITECTURE_VL } else { ARCHITECTURE };
        if arch != want_arch {
            return Err(format!("config.json: architectures[0] is `{arch}`, this family is `{want_arch}`"));
        }

        // The quantisation block is optional here (`Registry::probe` enforces `require_exl3`); if
        // present it must be the pack's exact `{"quant_method": "exl3"}`.
        let quant_method = match root.get("quantization_config") {
            None | Some(Value::Null) => QUANT_METHOD.to_string(),
            Some(qv @ Value::Object(_)) => {
                let q = Section { v: qv, name: "quantization_config" };
                let m = q.str("quant_method")?;
                if m != QUANT_METHOD {
                    return Err(format!(
                        "this engine serves EXL3 packs only; config.json: quantization_config.quant_method is `{m}`"
                    ));
                }
                m
            }
            Some(_) => return Err("config.json: quantization_config is not an object".into()),
        };

        // ----- text trunk (top level for `lfm3`, `text_config` for `lfm3_vl`)
        let t: Section<'_> = if is_vl {
            let tv = root
                .get("text_config")
                .filter(|v| v.is_object())
                .ok_or("config.json: text_config is missing (the VL config nests the language model under `text_config`)")?;
            let s = Section { v: tv, name: "text_config" };
            expect(&s, "model_type", s.str_or("model_type", TEXT_MODEL_TYPE)?.as_str(), TEXT_MODEL_TYPE)?;
            s
        } else {
            Section { v: root, name: "config.json" }
        };

        let hidden = t.usize("hidden_size")?;
        expect(&t, "hidden_size", hidden, HIDDEN)?;
        let intermediate = t.usize("intermediate_size")?;
        expect(&t, "intermediate_size", intermediate, INTERMEDIATE)?;
        let layers = t.usize("num_hidden_layers")?;
        expect(&t, "num_hidden_layers", layers, LAYERS)?;
        let heads = t.usize("num_attention_heads")?;
        expect(&t, "num_attention_heads", heads, HEADS)?;
        let kv_heads = t.usize("num_key_value_heads")?;
        expect(&t, "num_key_value_heads", kv_heads, KV_HEADS)?;
        let head_dim = t.usize("head_dim")?;
        expect(&t, "head_dim", head_dim, HEAD_DIM)?;
        let vocab = t.usize("vocab_size")?;
        expect(&t, "vocab_size", vocab, VOCAB)?;
        let norm_eps = t.f64("norm_eps")?;
        expect_approx(&t, "norm_eps", norm_eps, NORM_EPS)?;
        let conv_l_cache = t.usize("conv_L_cache")?;
        expect(&t, "conv_L_cache", conv_l_cache, CONV_L_CACHE)?;
        let conv_bias = t.bool("conv_bias")?;
        expect(&t, "conv_bias", conv_bias, false)?;
        let sliding_window = t.usize("sliding_window")?;
        expect(&t, "sliding_window", sliding_window, SLIDING_WINDOW)?;
        let use_sandwich_norm = t.bool("use_sandwich_norm")?;
        expect(&t, "use_sandwich_norm", use_sandwich_norm, true)?;
        let max_position_embeddings = t.usize("max_position_embeddings")?;
        let want_positions = if is_vl { MAX_POSITIONS_VL } else { MAX_POSITIONS_TEXT };
        expect(&t, "max_position_embeddings", max_position_embeddings, want_positions)?;
        let layer_types = t.strs("layer_types")?;
        expect_strs(&t, "layer_types", &layer_types, &TEXT_LAYER_TYPES)?;

        // ----- RoPE: full attention is zero-tail partial (32 pairs, theta 1e6); sliding is full Neox (theta 1e4)
        let rp = t
            .get("rope_parameters")
            .filter(|v| v.is_object())
            .ok_or_else(|| format!("{} is missing or not an object", t.at("rope_parameters")))?;
        let rp = Section { v: rp, name: if is_vl { "text_config.rope_parameters" } else { "rope_parameters" } };
        let full = rp.section("full_attention")?;
        expect(&full, "rope_type", full.str_or("rope_type", "default")?.as_str(), "default")?;
        let rope_full_theta = full.f64("rope_theta")?;
        expect_approx(&full, "rope_theta", rope_full_theta, ROPE_FULL_THETA)?;
        let rope_full_partial_rotary_factor = full.f64("partial_rotary_factor")?;
        expect_approx(&full, "partial_rotary_factor", rope_full_partial_rotary_factor, ROPE_FULL_PARTIAL_ROTARY_FACTOR)?;
        let sliding = rp.section("sliding_attention")?;
        expect(&sliding, "rope_type", sliding.str_or("rope_type", "default")?.as_str(), "default")?;
        let rope_sliding_theta = sliding.f64("rope_theta")?;
        expect_approx(&sliding, "rope_theta", rope_sliding_theta, ROPE_SLIDING_THETA)?;
        let rope_sliding_partial_rotary_factor = sliding.f64_or("partial_rotary_factor", ROPE_SLIDING_PARTIAL_ROTARY_FACTOR)?;
        expect_approx(&sliding, "partial_rotary_factor", rope_sliding_partial_rotary_factor, ROPE_SLIDING_PARTIAL_ROTARY_FACTOR)?;

        // ----- untied head: a pack keeps `lm_head` as its own EXL3 group
        let tie_top = top.bool_or("tie_word_embeddings", false)?;
        let tie_text = if is_vl { t.bool_or("tie_word_embeddings", false)? } else { false };
        if tie_top || tie_text {
            return Err("config.json: tie_word_embeddings true (the pack keeps lm_head as its own EXL3 group)".into());
        }

        // ----- special token ids
        let pad_token_id = top.u32_id("pad_token_id")?;
        expect(&top, "pad_token_id", pad_token_id, PAD_TOKEN_ID)?;
        let bos_token_id = top.u32_id("bos_token_id")?;
        expect(&top, "bos_token_id", bos_token_id, BOS_TOKEN_ID)?;
        let eos_token_id = top.u32_id("eos_token_id")?;
        expect(&top, "eos_token_id", eos_token_id, EOS_TOKEN_ID)?;

        // ----- vision tower and projector (VL only)
        let (vision, projector, image_token_id, video_token_id, vision_start_token_id, vision_end_token_id) = if is_vl {
            let v = top.section("vision_config")?;
            expect(&v, "model_type", v.str("model_type")?.as_str(), VISION_MODEL_TYPE)?;
            let vhidden = v.usize("hidden_size")?;
            expect(&v, "hidden_size", vhidden, VISION_HIDDEN)?;
            let vinter = v.usize("intermediate_size")?;
            expect(&v, "intermediate_size", vinter, VISION_INTERMEDIATE)?;
            let vlayers = v.usize("num_hidden_layers")?;
            expect(&v, "num_hidden_layers", vlayers, VISION_LAYERS)?;
            let vheads = v.usize("num_attention_heads")?;
            expect(&v, "num_attention_heads", vheads, VISION_HEADS)?;
            let vkv_heads = v.usize("num_key_value_heads")?;
            expect(&v, "num_key_value_heads", vkv_heads, VISION_KV_HEADS)?;
            let vhead_dim = match v.get("head_dim") {
                Some(_) => v.usize("head_dim")?,
                None => vhidden / vheads,
            };
            expect(&v, "head_dim", vhead_dim, VISION_HEAD_DIM)?;
            let patch_size = v.usize("patch_size")?;
            expect(&v, "patch_size", patch_size, VISION_PATCH_SIZE)?;
            let temporal_patch_size = v.usize("temporal_patch_size")?;
            expect(&v, "temporal_patch_size", temporal_patch_size, VISION_TEMPORAL_PATCH_SIZE)?;
            let in_channels = v.usize("in_channels")?;
            expect(&v, "in_channels", in_channels, VISION_IN_CHANNELS)?;
            let spatial_merge_size = v.usize("spatial_merge_size")?;
            expect(&v, "spatial_merge_size", spatial_merge_size, VISION_SPATIAL_MERGE_SIZE)?;
            let conv_kernel_size = v.usize("conv_kernel_size")?;
            expect(&v, "conv_kernel_size", conv_kernel_size, VISION_CONV_KERNEL_SIZE)?;
            let vnorm_eps = v.f64("norm_eps")?;
            expect_approx(&v, "norm_eps", vnorm_eps, VISION_NORM_EPS)?;
            let vrp = v
                .get("rope_parameters")
                .filter(|x| x.is_object())
                .ok_or("config.json: vision_config.rope_parameters is missing or not an object")?;
            let vrp = Section { v: vrp, name: "vision_config.rope_parameters" };
            expect(&vrp, "rope_type", vrp.str("rope_type")?.as_str(), "axial")?;
            let rope_theta = vrp.f64("rope_theta")?;
            expect_approx(&vrp, "rope_theta", rope_theta, VISION_ROPE_THETA)?;
            let vlayer_types = v.strs("layer_types")?;
            expect_strs(&v, "layer_types", &vlayer_types, &VISION_LAYER_TYPES)?;
            let vision = Lfm3VisionConfig {
                hidden: vhidden,
                intermediate: vinter,
                layers: vlayers,
                heads: vheads,
                kv_heads: vkv_heads,
                head_dim: vhead_dim,
                patch_size,
                temporal_patch_size,
                in_channels,
                spatial_merge_size,
                conv_kernel_size,
                norm_eps: vnorm_eps,
                rope_theta,
                layer_types: vlayer_types,
            };

            let downsample_factor = top.usize("downsample_factor")?;
            expect(&top, "downsample_factor", downsample_factor, PROJECTOR_DOWNSAMPLE_FACTOR)?;
            let projector_hidden_size = top.usize("projector_hidden_size")?;
            expect(&top, "projector_hidden_size", projector_hidden_size, PROJECTOR_HIDDEN_SIZE)?;
            let projector_hidden_act = top.str("projector_hidden_act")?;
            expect(&top, "projector_hidden_act", projector_hidden_act.as_str(), PROJECTOR_HIDDEN_ACT)?;
            let projector_bias = top.bool("projector_bias")?;
            expect(&top, "projector_bias", projector_bias, PROJECTOR_BIAS)?;
            let projector_layer_norm_eps = top.f64("projector_layer_norm_eps")?;
            expect_approx(&top, "projector_layer_norm_eps", projector_layer_norm_eps, PROJECTOR_LAYER_NORM_EPS)?;
            let projector = Lfm3ProjectorConfig {
                downsample_factor,
                hidden_size: projector_hidden_size,
                hidden_act: projector_hidden_act,
                bias: projector_bias,
                layer_norm_eps: projector_layer_norm_eps,
            };

            let img = top.u32_id("image_token_id")?;
            expect(&top, "image_token_id", img, IMAGE_TOKEN_ID)?;
            let vid = top.u32_id("video_token_id")?;
            expect(&top, "video_token_id", vid, VIDEO_TOKEN_ID)?;
            let vstart = top.u32_id("vision_start_token_id")?;
            expect(&top, "vision_start_token_id", vstart, VISION_START_TOKEN_ID)?;
            let vend = top.u32_id("vision_end_token_id")?;
            expect(&top, "vision_end_token_id", vend, VISION_END_TOKEN_ID)?;
            (Some(vision), Some(projector), Some(img), Some(vid), Some(vstart), Some(vend))
        } else {
            (None, None, None, None, None, None)
        };

        Ok(Self {
            model_type: model_type.to_string(),
            is_vl,
            hidden,
            intermediate,
            layers,
            heads,
            kv_heads,
            head_dim,
            vocab,
            norm_eps,
            conv_l_cache,
            conv_bias,
            sliding_window,
            use_sandwich_norm,
            max_position_embeddings,
            layer_types,
            rope_full_theta,
            rope_full_partial_rotary_factor,
            rope_sliding_theta,
            rope_sliding_partial_rotary_factor,
            tie_word_embeddings: false,
            pad_token_id,
            bos_token_id,
            eos_token_id,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            vision_end_token_id,
            vision,
            projector,
            quant_method,
        })
    }

    /// The indices of the short-convolution layers, in order (13).
    pub fn conv_layers(&self) -> Vec<usize> {
        self.layer_types.iter().enumerate().filter(|(_, t)| t.as_str() == "conv").map(|(i, _)| i).collect()
    }

    /// The indices of the full-attention layers, in order (6).
    pub fn full_attn_layers(&self) -> Vec<usize> {
        self.layer_types.iter().enumerate().filter(|(_, t)| t.as_str() == "full_attention").map(|(i, _)| i).collect()
    }

    /// The indices of the sliding-window attention layers, in order (5).
    pub fn swa_layers(&self) -> Vec<usize> {
        self.layer_types.iter().enumerate().filter(|(_, t)| t.as_str() == "sliding_attention").map(|(i, _)| i).collect()
    }

    /// The indices of every attention layer (full and sliding), in order (11).
    pub fn attention_layers(&self) -> Vec<usize> {
        self.layer_types
            .iter()
            .enumerate()
            .filter(|(_, t)| matches!(t.as_str(), "full_attention" | "sliding_attention"))
            .map(|(i, _)| i)
            .collect()
    }

    /// Number of short-convolution layers (13).
    pub fn conv_count(&self) -> usize {
        self.layer_types.iter().filter(|t| t.as_str() == "conv").count()
    }

    /// Number of full-attention layers (6).
    pub fn full_attn_count(&self) -> usize {
        self.layer_types.iter().filter(|t| t.as_str() == "full_attention").count()
    }

    /// Number of sliding-window attention layers (5).
    pub fn swa_count(&self) -> usize {
        self.layer_types.iter().filter(|t| t.as_str() == "sliding_attention").count()
    }

    /// `true` for the VL checkpoint (`lfm3_vl`).
    pub fn is_vl(&self) -> bool {
        self.is_vl
    }

    /// Prefix of every text trunk tensor in the pack: `model.` for `lfm3`,
    /// `model.language_model.` for `lfm3_vl`.
    pub fn text_prefix(&self) -> &'static str {
        if self.is_vl {
            "model.language_model."
        } else {
            "model."
        }
    }

    /// Width of one K (or V) row of the text attention: `kv_heads * head_dim` (512).
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Width of one query row of the text attention: `heads * head_dim` (2048).
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Channels of one short-convolution layer's `in_proj` (`3 * hidden` = 6144).
    pub fn conv_channels(&self) -> usize {
        3 * self.hidden
    }

    /// Stable family id (`lfm3`, shared by the text and VL checkpoints).
    pub fn family_id(&self) -> &'static str {
        "lfm3"
    }

    /// The vision specification, present only for the VL checkpoint.
    pub fn vision_spec(&self) -> Option<crate::family::VisionSpec> {
        super::plan::vision_spec(self)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// The committed upstream text config fixture (tied head, no pack quant block).
    pub const CONFIG: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/lfm3/config.json"));
    /// The committed upstream VL config fixture (tied head, no pack quant block).
    pub const VL_CONFIG: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/lfm3/config_vl.json"));

    /// Write `tie_word_embeddings: false` (top level, and `text_config` for VL) and the pack's
    /// `{"quant_method": "exl3"}` block onto a fixture, giving the pack config the loader reads.
    pub fn pack_form(text: &str) -> Value {
        let mut v: Value = serde_json::from_str(text).unwrap();
        v["tie_word_embeddings"] = Value::Bool(false);
        if let Some(t) = v.get_mut("text_config").filter(|t| t.is_object()) {
            t["tie_word_embeddings"] = Value::Bool(false);
        }
        match v.get("quantization_config") {
            Some(q) if q.is_object() => {}
            _ => v["quantization_config"] = serde_json::json!({"quant_method": "exl3"}),
        }
        v
    }

    pub fn real() -> Lfm3Config {
        Lfm3Config::from_json(&pack_form(CONFIG)).unwrap()
    }

    pub fn real_vl() -> Lfm3Config {
        Lfm3Config::from_json(&pack_form(VL_CONFIG)).unwrap()
    }

    fn with(edit: impl FnOnce(&mut Value)) -> Result<Lfm3Config, String> {
        let mut v = pack_form(CONFIG);
        edit(&mut v);
        Lfm3Config::from_json(&v)
    }

    fn with_vl(edit: impl FnOnce(&mut Value)) -> Result<Lfm3Config, String> {
        let mut v = pack_form(VL_CONFIG);
        edit(&mut v);
        Lfm3Config::from_json(&v)
    }

    #[test]
    fn the_real_text_config_parses_to_the_recipe() {
        let c = real();
        assert!(!c.is_vl());
        assert_eq!(c.model_type, "lfm3");
        assert_eq!((c.hidden, c.intermediate, c.layers), (2048, 7680, 24));
        assert_eq!((c.heads, c.kv_heads, c.head_dim), (16, 4, 128));
        assert_eq!(c.vocab, 128_000);
        assert_eq!((c.norm_eps, c.conv_l_cache, c.conv_bias, c.sliding_window), (1e-5, 7, false, 256));
        assert!(c.use_sandwich_norm);
        assert_eq!(c.max_position_embeddings, 262_144);
        assert_eq!((c.rope_full_theta, c.rope_full_partial_rotary_factor), (1e6, 0.5));
        assert_eq!((c.rope_sliding_theta, c.rope_sliding_partial_rotary_factor), (1e4, 1.0));
        assert!(!c.tie_word_embeddings);
        assert_eq!(c.text_prefix(), "model.");
        assert!(c.vision.is_none() && c.projector.is_none());
        assert_eq!(c.quant_method, "exl3");
        assert_eq!((c.kv_dim(), c.q_dim(), c.conv_channels()), (512, 2048, 6144));
        assert_eq!((c.pad_token_id, c.bos_token_id, c.eos_token_id), (124_893, 124_894, 124_900));
    }

    #[test]
    fn the_derived_text_facts_match_the_pack_inventory() {
        let c = real();
        assert_eq!(c.conv_layers(), CONV_LAYERS.to_vec());
        assert_eq!(c.full_attn_layers(), FULL_ATTENTION_LAYERS.to_vec());
        assert_eq!(c.swa_layers(), SLIDING_ATTENTION_LAYERS.to_vec());
        assert_eq!(c.attention_layers(), (0..24).filter(|l| !CONV_LAYERS.contains(l)).collect::<Vec<_>>());
        assert_eq!((c.conv_count(), c.full_attn_count(), c.swa_count()), (13, 6, 5));
        assert_eq!(c.layer_types.len(), 24);
        assert_eq!(c.family_id(), "lfm3");
    }

    #[test]
    fn the_real_vl_config_parses_to_the_recipe() {
        let c = real_vl();
        assert!(c.is_vl());
        assert_eq!(c.model_type, "lfm3_vl");
        assert_eq!(c.text_prefix(), "model.language_model.");
        assert_eq!(c.max_position_embeddings, 128_000);
        assert_eq!((c.hidden, c.intermediate, c.layers), (2048, 7680, 24));
        assert_eq!((c.heads, c.kv_heads, c.head_dim, c.vocab), (16, 4, 128, 128_000));
        assert_eq!((c.conv_count(), c.full_attn_count(), c.swa_count()), (13, 6, 5));
        assert_eq!(c.full_attn_layers(), vec![2, 6, 10, 14, 18, 22], "the VL text trunk shares the text layer schedule");
        let v = c.vision.as_ref().expect("the VL config carries a vision tower");
        assert_eq!((v.hidden, v.intermediate, v.layers), (1024, 2560, 14));
        assert_eq!((v.heads, v.kv_heads, v.head_dim), (16, 8, 64));
        assert_eq!((v.patch_size, v.temporal_patch_size, v.in_channels), (16, 2, 3));
        assert_eq!((v.spatial_merge_size, v.conv_kernel_size, v.merge_size()), (2, 3, 2));
        assert_eq!((v.norm_eps, v.rope_theta), (1e-5, 1e6));
        assert_eq!(v.conv_layers(), VISION_CONV_LAYERS.to_vec());
        assert_eq!(v.full_attn_layers(), VISION_FULL_ATTENTION_LAYERS.to_vec());
        let p = c.projector.as_ref().expect("the VL config carries a projector");
        assert_eq!(p.downsample_factor, 2);
        assert_eq!(p.hidden_size, 4096);
        assert_eq!(p.hidden_act, "gelu");
        assert!(p.bias);
        assert_eq!(p.layer_norm_eps, 1e-6);
        assert_eq!(
            (c.image_token_id, c.video_token_id, c.vision_start_token_id, c.vision_end_token_id),
            (Some(125_030), Some(125_029), Some(125_009), Some(125_010))
        );
    }

    #[test]
    fn an_upstream_tied_head_is_refused_by_name_until_the_pack_unties_it() {
        let raw: Value = serde_json::from_str(CONFIG).unwrap();
        let e = Lfm3Config::from_json(&raw).unwrap_err();
        assert!(e.contains("tie_word_embeddings true (the pack keeps lm_head as its own EXL3 group)"), "{e}");
        let raw_vl: Value = serde_json::from_str(VL_CONFIG).unwrap();
        let e = Lfm3Config::from_json(&raw_vl).unwrap_err();
        assert!(e.contains("tie_word_embeddings true (the pack keeps lm_head as its own EXL3 group)"), "{e}");
        // either location for VL is refused
        let e = with_vl(|v| v["text_config"]["tie_word_embeddings"] = Value::Bool(true)).unwrap_err();
        assert!(e.contains("tie_word_embeddings true"), "{e}");
        let e = with(|v| v["tie_word_embeddings"] = Value::Bool(true)).unwrap_err();
        assert!(e.contains("tie_word_embeddings true"), "{e}");
    }

    #[test]
    fn a_config_for_another_model_or_another_recipe_is_refused_by_name() {
        assert!(with(|v| v["architectures"] = serde_json::json!(["Lfm3VlForConditionalGeneration"]))
            .unwrap_err()
            .contains("architectures[0]"));
        assert!(with(|v| v["model_type"] = Value::from("lfm2")).unwrap_err().contains("lfm2"));
        assert!(with(|v| v["hidden_size"] = Value::from(2049)).unwrap_err().contains("hidden_size"));
        assert!(with(|v| v["intermediate_size"] = Value::from(4096)).unwrap_err().contains("intermediate_size"));
        assert!(with(|v| v["num_hidden_layers"] = Value::from(23)).unwrap_err().contains("num_hidden_layers"));
        assert!(with(|v| v["num_attention_heads"] = Value::from(32)).unwrap_err().contains("num_attention_heads"));
        assert!(with(|v| v["num_key_value_heads"] = Value::from(8)).unwrap_err().contains("num_key_value_heads"));
        assert!(with(|v| v["head_dim"] = Value::from(64)).unwrap_err().contains("head_dim"));
        assert!(with(|v| v["vocab_size"] = Value::from(128_256)).unwrap_err().contains("vocab_size"));
        assert!(with(|v| v["conv_L_cache"] = Value::from(4)).unwrap_err().contains("conv_L_cache"));
        assert!(with(|v| v["conv_bias"] = Value::Bool(true)).unwrap_err().contains("conv_bias"));
        assert!(with(|v| v["sliding_window"] = Value::from(128)).unwrap_err().contains("sliding_window"));
        assert!(with(|v| v["use_sandwich_norm"] = Value::Bool(false)).unwrap_err().contains("use_sandwich_norm"));
        assert!(with(|v| v["max_position_embeddings"] = Value::from(131_072)).unwrap_err().contains("max_position_embeddings"));
        assert!(with(|v| v["norm_eps"] = Value::from(1e-6)).unwrap_err().contains("norm_eps"));
        assert!(with(|v| v["layer_types"][0] = Value::from("full_attention")).unwrap_err().contains("layer_types"));
        assert!(with(|v| v["rope_parameters"]["full_attention"]["rope_theta"] = Value::from(1e4))
            .unwrap_err()
            .contains("rope_theta"));
        assert!(with(|v| v["rope_parameters"]["full_attention"]["partial_rotary_factor"] = Value::from(1.0))
            .unwrap_err()
            .contains("partial_rotary_factor"));
        assert!(with(|v| v["rope_parameters"]["sliding_attention"]["rope_theta"] = Value::from(1e6))
            .unwrap_err()
            .contains("rope_theta"));
        assert!(with(|v| v["eos_token_id"] = Value::from(1)).unwrap_err().contains("eos_token_id"));
        assert!(with(|v| v["quantization_config"] = serde_json::json!({"quant_method": "awq"}))
            .unwrap_err()
            .contains("EXL3 packs only"));
    }

    #[test]
    fn the_vl_wrapper_refuses_geometry_it_was_not_built_for() {
        assert!(with_vl(|v| v["architectures"] = serde_json::json!(["Lfm3ForCausalLM"]))
            .unwrap_err()
            .contains("architectures[0]"));
        assert!(with_vl(|v| v["text_config"]["max_position_embeddings"] = Value::from(262_144))
            .unwrap_err()
            .contains("max_position_embeddings"));
        assert!(with_vl(|v| v["text_config"]["hidden_size"] = Value::from(1024)).unwrap_err().contains("hidden_size"));
        assert!(with_vl(|v| v["vision_config"]["hidden_size"] = Value::from(2048))
            .unwrap_err()
            .contains("vision_config.hidden_size"));
        assert!(with_vl(|v| v["vision_config"]["num_hidden_layers"] = Value::from(12))
            .unwrap_err()
            .contains("num_hidden_layers"));
        assert!(with_vl(|v| v["vision_config"]["num_attention_heads"] = Value::from(8))
            .unwrap_err()
            .contains("num_attention_heads"));
        assert!(with_vl(|v| v["vision_config"]["patch_size"] = Value::from(14)).unwrap_err().contains("patch_size"));
        assert!(with_vl(|v| v["vision_config"]["layer_types"][0] = Value::from("full_attention"))
            .unwrap_err()
            .contains("layer_types"));
        assert!(with_vl(|v| v["vision_config"]["rope_parameters"]["rope_type"] = Value::from("default"))
            .unwrap_err()
            .contains("rope_type"));
        assert!(with_vl(|v| v["projector_hidden_size"] = Value::from(2048)).unwrap_err().contains("projector_hidden_size"));
        assert!(with_vl(|v| v["projector_hidden_act"] = Value::from("silu")).unwrap_err().contains("projector_hidden_act"));
        assert!(with_vl(|v| v["projector_bias"] = Value::Bool(false)).unwrap_err().contains("projector_bias"));
        assert!(with_vl(|v| v["downsample_factor"] = Value::from(4)).unwrap_err().contains("downsample_factor"));
        assert!(with_vl(|v| v["image_token_id"] = Value::from(1)).unwrap_err().contains("image_token_id"));
        assert!(with_vl(|v| v["vision_start_token_id"] = Value::from(1)).unwrap_err().contains("vision_start_token_id"));
    }

    #[test]
    fn a_missing_key_is_an_error_that_names_it() {
        let e = with(|v| {
            v.as_object_mut().unwrap().remove("hidden_size");
        })
        .unwrap_err();
        assert!(e.contains("hidden_size"), "{e}");
        let e = with_vl(|v| {
            v.as_object_mut().unwrap().remove("vision_config");
        })
        .unwrap_err();
        assert!(e.contains("vision_config"), "{e}");
        let e = with_vl(|v| {
            v.as_object_mut().unwrap().remove("text_config");
        })
        .unwrap_err();
        assert!(e.contains("text_config"), "{e}");
    }
}
