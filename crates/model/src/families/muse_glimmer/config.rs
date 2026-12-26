//! Muse-Glimmer-1.5-30B (`MuseGlimmerForConditionalGeneration`, `model_type = "muse_glimmer"`): the configuration the REXL3
//! family is built for, read from a pack's `config.json` and refused before any tensor is read unless every recipe fact
//! matches.
//!
//! Pinned source: `meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (the canonical spec is
//! `sage_exl3.muse_glimmer.spec`). The text trunk is 52 dense layers of width 6,656 with 32 query heads over 2 key/value heads
//! of 128. Layers `L % 4 == 3` (13 layers) are global NoPE attention (`layer_rope_theta[L] == 0`); the other 39 are
//! sliding-window attention with RoPE at theta 500,000. Every layer has four sandwich norms of `(1 + w) * rms(x)`, the two
//! pre-norms at `rms_norm_eps = 1e-5` and the two post-norms at `post_norm_eps = 1e-8`; the final `model.language_model.norm`
//! is the raw gamma (no `+ 1`) at `rms_norm_eps`. Attention is gated (`self_attn.gate_proj`) with weightless per-head QK-norm
//! and `scale = qk_scale_factor / sqrt(head_dim)` (`3.87 / sqrt(128)`); logits are scaled by `1 / sqrt(26)` and softcapped at
//! 20. The LM head is stored padded to 128 rows (`202,048 -> 202,112`).
//!
//! The upstream `config.json` nests these facts under `text_config` (`model_type = "muse_glimmer_text"`); a text-only
//! `MuseGlimmerForCausalLM` pack may carry them at the top level and either model type is accepted.
//!
//! Note on `sliding_window`: the upstream checkpoint's `config.json` and reference spec declare `2048`, and that is the
//! runtime window this family serves ([`SLIDING_WINDOW`]): the SWA ring (`alloc::SWA_RING_PAGES = 12`) holds 3,072 tokens =
//! the 2,048-token window plus one 1,024-row attention slice (`alloc::SWA_SLICE_ROWS`) with the slice-width margin
//! over. The parsed value is kept in [`MuseGlimmerConfig::sliding_window`] and must be exactly 2,048.

use serde_json::Value;
use std::path::Path;

/// `architectures[0]` of the full multimodal checkpoint.
pub const ARCHITECTURE: &str = "MuseGlimmerForConditionalGeneration";
/// `architectures[0]` of the text-only checkpoint.
pub const CAUSAL_LM_ARCHITECTURE: &str = "MuseGlimmerForCausalLM";
/// `model_type` of the full checkpoint.
pub const MODEL_TYPE: &str = "muse_glimmer";
/// `model_type` of the text trunk (`text_config.model_type`).
pub const TEXT_MODEL_TYPE: &str = "muse_glimmer_text";
/// The one quantisation this engine serves.
pub const QUANT_METHOD: &str = "exl3";
/// The codebook every EXL3 group of the pack uses.
pub const CODEBOOK: &str = "mul1";

/// Physical layers of the text trunck.
pub const LAYERS: usize = 52;
/// Residual-stream width (`hidden_size`).
pub const HIDDEN: usize = 6656;
/// SwiGLU intermediate width (`intermediate_size`).
pub const INTERMEDIATE: usize = 19968;
/// Query heads (`num_attention_heads`).
pub const HEADS: usize = 32;
/// Key/value heads (`num_key_value_heads`).
pub const KV_HEADS: usize = 2;
/// Width of one attention head (`head_dim`).
pub const HEAD_DIM: usize = 128;
/// Real vocabulary ids (`vocab_size`): the embedding has this many rows.
pub const VOCAB: usize = 202048;
/// The LM head a pack stores is zero-padded to a multiple of this many output rows.
pub const LM_HEAD_PAD: usize = 128;
/// The window (tokens) the sliding-window layers and their ring are built for: the upstream `config.json`'s `2048`.
pub const SLIDING_WINDOW: usize = 2048;
/// The window the upstream `config.json` declares (`sliding_window`); equal to [`SLIDING_WINDOW`] since the runtime aligned
/// with upstream, see the module note.
pub const UPSTREAM_SLIDING_WINDOW: usize = 2048;
/// The runtime window is the upstream one.
const _: () = assert!(SLIDING_WINDOW == UPSTREAM_SLIDING_WINDOW);
/// Largest context (`max_position_embeddings`).
pub const MAX_POSITION_EMBEDDINGS: usize = 1048576;
/// RoPE base on the sliding-window layers; the global NoPE layers carry `0.0`.
pub const ROPE_THETA: f64 = 500_000.0;
/// Epsilon of the pre-norms (`input_layernorm`, `pre_feedforward_layernorm`), `embed_norm`, QK-norm and final norm.
pub const RMS_NORM_EPS: f64 = 1e-5;
/// Epsilon of the post-norms (`post_attention_layernorm`, `post_feedforward_layernorm`).
pub const POST_NORM_EPS: f64 = 1e-8;
/// Query/key scaling factor: `attn_scale = qk_scale_factor / sqrt(head_dim)`.
pub const QK_SCALE_FACTOR: f64 = 3.87;
/// Logit multiplier before the softcap: `1 / sqrt(26)`.
pub const OUTPUT_MULTIPLIER: f64 = 0.19611613513818404;
/// Logit softcap (`final_logit_softcapping`).
pub const FINAL_LOGIT_SOFTCAPPING: f64 = 20.0;
/// Beginning-of-sequence token.
pub const BOS_TOKEN_ID: u32 = 200_000;
/// End-of-sequence token.
pub const EOS_TOKEN_ID: u32 = 200_001;
/// End-of-message token (also an end-of-reply marker on the served template).
pub const EOM_TOKEN_ID: u32 = 200_007;
/// End-of-turn token.
pub const EOT_TOKEN_ID: u32 = 200_008;
/// Padding token.
pub const PAD_TOKEN_ID: u32 = 200_018;
/// DFlash-2 draft mask token.
pub const DFLASH2_MASK_TOKEN: i32 = 201_818;
/// The target layers the companion DFlash-2 draft reads, in `fc` order.
pub const DFLASH2_TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];
/// The repeating schedule: every fourth layer (`L % 4 == 3`) is global NoPE attention.
pub const GLOBAL_LAYER_STRIDE: usize = 4;

// ------------------------------------------------------------------------------------------------ the vision tower's recipe

/// Vision tower transformer layers.
pub const VISION_LAYERS: usize = 50;
/// Vision tower hidden width.
pub const VISION_HIDDEN: usize = 1536;
/// Vision tower MLP width.
pub const VISION_INTERMEDIATE: usize = 8960;
/// Vision tower attention heads.
pub const VISION_HEADS: usize = 16;
/// Vision tower head dimension (`1536 / 16`).
pub const VISION_HEAD_DIM: usize = 96;
/// Vision patch side in pixels.
pub const VISION_PATCH: usize = 14;
/// Vision temporal patch size (static images repeat their patch).
pub const VISION_TEMPORAL: usize = 2;
/// Vision spatial merge (`2 x 2` patches become one language-model token).
pub const VISION_MERGE: usize = 2;
/// Learned position grid side (`32 x 32` entries, resampled bilinearly).
pub const VISION_POS_SIDE: usize = 32;
/// Vision LayerNorm epsilon.
pub const VISION_LN_EPS: f64 = 1e-5;
/// Vision axial 2-D RoPE base.
pub const VISION_ROPE_THETA: f64 = 10_000.0;
/// Values of one raw image patch (`temporal * 3 * 14 * 14`).
pub const VISION_PATCH_DIM: usize = VISION_TEMPORAL * 3 * VISION_PATCH * VISION_PATCH;
/// Vision patch-embedding output dimension (input of `model.vision_adapter.fc1`).
pub const VISION_OUT_HIDDEN: usize = 6144;
/// Vision adapter width.
pub const VISION_PROJECTOR_HIDDEN: usize = 4096;
/// The multimodal image placeholder token (`<|patch|>`).
pub const IMAGE_TOKEN_ID: u32 = 200_092;

/// How one vision layer mixes patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionLayerType {
    WindowAttention,
    FullAttention,
}

impl VisionLayerType {
    pub fn name(self) -> &'static str {
        match self {
            VisionLayerType::WindowAttention => "window_attention",
            VisionLayerType::FullAttention => "full_attention",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "window_attention" => Some(VisionLayerType::WindowAttention),
            "full_attention" => Some(VisionLayerType::FullAttention),
            _ => None,
        }
    }
    /// The schedule: `full_attention` on every 4th layer and on the last (indices 3, 7, ..., 47, 49).
    pub fn of_layer(layer: usize) -> Self {
        if (layer + 1) % 4 == 0 || layer == VISION_LAYERS - 1 {
            VisionLayerType::FullAttention
        } else {
            VisionLayerType::WindowAttention
        }
    }
}

/// The `vision_config` block of a multimodal Muse-Glimmer pack, every fact the kernels bake in checked against the recipe.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub patch_temporal: usize,
    pub merge_size: usize,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub layer_norm_eps: f64,
    pub rope_theta: f64,
    pub layer_types: Vec<VisionLayerType>,
}

impl VisionConfig {
    /// Full-attention layers, in order (13): 3, 7, ..., 47, 49.
    pub fn full_layers(&self) -> Vec<usize> {
        (0..self.layers).filter(|&l| self.layer_types[l] == VisionLayerType::FullAttention).collect()
    }
}

/// Width of the LM head a pack stores for `vocab` real ids: `vocab` rounded up to [`LM_HEAD_PAD`] (202,112 for 202,048).
pub fn padded_vocab(vocab: usize) -> usize {
    vocab.div_ceil(LM_HEAD_PAD) * LM_HEAD_PAD
}

/// The attention scale `qk_scale_factor / sqrt(head_dim)` in fp32 (the value the attention kernels take).
pub fn attention_scale(qk_scale_factor: f64, head_dim: usize) -> f32 {
    (qk_scale_factor / (head_dim as f64).sqrt()) as f32
}

/// The global NoPE attention layers (`L % 4 == 3`), in order: 13 layers (`3, 7, ..., 51`).
pub fn global_nope_layers() -> Vec<usize> {
    (0..LAYERS).filter(|l| l % GLOBAL_LAYER_STRIDE == GLOBAL_LAYER_STRIDE - 1).collect()
}

/// The sliding-window layers: every layer that is not global NoPE (39).
pub fn sliding_window_layers() -> Vec<usize> {
    (0..LAYERS).filter(|l| l % GLOBAL_LAYER_STRIDE != GLOBAL_LAYER_STRIDE - 1).collect()
}

/// How one layer mixes tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerType {
    /// Sliding-window causal attention with RoPE at [`ROPE_THETA`].
    SlidingAttention,
    /// Global causal attention without RoPE (NoPE).
    FullAttention,
}

impl LayerType {
    pub fn name(self) -> &'static str {
        match self {
            LayerType::SlidingAttention => "sliding_attention",
            LayerType::FullAttention => "full_attention",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "sliding_attention" => Some(LayerType::SlidingAttention),
            "full_attention" => Some(LayerType::FullAttention),
            _ => None,
        }
    }

    /// The schedule value for layer `layer`: `full_attention` iff `layer % 4 == 3`.
    pub fn of_layer(layer: usize) -> Self {
        if layer % GLOBAL_LAYER_STRIDE == GLOBAL_LAYER_STRIDE - 1 {
            LayerType::FullAttention
        } else {
            LayerType::SlidingAttention
        }
    }
}

/// The EXL3 pack's own quantisation block (`quantization_config`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quant {
    /// Always [`QUANT_METHOD`].
    pub quant_method: String,
    /// The codebook (`mul1`).
    pub codebook: String,
    /// `head_bits` when the pack declares it (the head's own width is read from its trellis at load).
    pub head_bits: Option<u8>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MuseGlimmerConfig {
    pub hidden: usize,
    /// Physical layers (52).
    pub layers: usize,
    pub intermediate: usize,
    /// Real vocabulary ids (`vocab_size`, 202,048): the embedding has this many rows.
    pub vocab: usize,
    /// Width of the LM head the pack stores: [`padded_vocab`] of `vocab` (202,112) until the pack's own head is bound.
    head_width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// The upstream `config.json`'s declared sliding window (2048; see the module note).
    pub sliding_window: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub post_norm_eps: f64,
    pub qk_scale_factor: f64,
    pub output_multiplier: f64,
    pub final_logit_softcapping: f64,
    /// Per-layer attention kind, 52 entries (`L % 4 == 3` is [`LayerType::FullAttention`]).
    pub layer_types: Vec<LayerType>,
    /// Per-layer RoPE theta, 52 entries (`0.0` on the global NoPE layers, [`ROPE_THETA`] on the sliding layers).
    pub layer_rope_theta: Vec<f64>,
    pub bos_token_id: u32,
    /// First end-of-sequence id (`200001`).
    pub eos_token_id: u32,
    /// Every end-of-sequence id the pack lists (at least `[200001]`; a pack may list `200008` too).
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
    pub quant: Quant,
    /// The vision tower's `vision_config`, when the pack's `config.json` carries one (the pack may still hold no vision tensors; the
    /// inventory tells the two apart).
    pub vision: Option<VisionConfig>,
}

/// Validate the `vision_config` block against the vision tower's recipe.
fn parse_vision_config(v: &Value) -> Result<VisionConfig, String> {
    let s = Section { v, name: "vision_config" };
    if let Some(mt) = s.get("model_type") {
        let mt = mt.as_str().ok_or_else(|| format!("{} is not a string", s.at("model_type")))?;
        if mt != "muse_glimmer_vision" {
            return Err(format!("{} is `{mt}`, this family is `muse_glimmer_vision`", s.at("model_type")));
        }
    }
    let hidden = s.usize("hidden_size")?;
    expect(&s, "hidden_size", hidden, VISION_HIDDEN)?;
    let intermediate = s.usize("intermediate_size")?;
    expect(&s, "intermediate_size", intermediate, VISION_INTERMEDIATE)?;
    let layers = s.usize("num_hidden_layers")?;
    expect(&s, "num_hidden_layers", layers, VISION_LAYERS)?;
    let heads = s.usize("num_attention_heads")?;
    expect(&s, "num_attention_heads", heads, VISION_HEADS)?;
    let head_dim = hidden / heads;
    if head_dim != VISION_HEAD_DIM {
        return Err(format!(
            "vision_config: hidden_size / num_attention_heads is {head_dim}, this tower is written for {VISION_HEAD_DIM}"
        ));
    }
    let patch_size = s.usize("patch_size")?;
    expect(&s, "patch_size", patch_size, VISION_PATCH)?;
    let patch_temporal = s.usize("patch_temporal")?;
    expect(&s, "patch_temporal", patch_temporal, VISION_TEMPORAL)?;
    let merge_size = s.usize("merge_size")?;
    expect(&s, "merge_size", merge_size, VISION_MERGE)?;
    let pos_emb_height = s.usize("pos_emb_height")?;
    expect(&s, "pos_emb_height", pos_emb_height, VISION_POS_SIDE)?;
    let pos_emb_width = s.usize("pos_emb_width")?;
    expect(&s, "pos_emb_width", pos_emb_width, VISION_POS_SIDE)?;
    let layer_norm_eps = s.f64("layer_norm_eps")?;
    expect(&s, "layer_norm_eps", layer_norm_eps, VISION_LN_EPS)?;
    let rope_theta = match s.get("rope_parameters") {
        Some(rp) => {
            let rp = Section { v: rp, name: "vision_config.rope_parameters" };
            if let Some(rt) = rp.get("rope_type") {
                let rt = rt.as_str().ok_or_else(|| format!("{} is not a string", rp.at("rope_type")))?;
                // the upstream config spells the base "default"; the tower's rotary is axial over (h, w)
                if rt != "default" && rt != "axial" {
                    return Err(format!("{} is `{rt}`, this tower is axial/default", rp.at("rope_type")));
                }
            }
            rp.f64("rope_theta")?
        }
        None => s.f64_or("rope_theta", VISION_ROPE_THETA)?,
    };
    expect(&s, "rope_theta", rope_theta, VISION_ROPE_THETA)?;
    if let Some(ha) = s.get("hidden_act") {
        let ha = ha.as_str().ok_or_else(|| format!("{} is not a string", s.at("hidden_act")))?;
        if ha != "gelu" {
            return Err(format!("{} is `{ha}`, this tower is written for `gelu`", s.at("hidden_act")));
        }
    }
    let layer_types: Vec<VisionLayerType> = match s.get("layer_types") {
        None => (0..layers).map(VisionLayerType::of_layer).collect(),
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| format!("{} is not a list", s.at("layer_types")))?;
            if arr.len() != layers {
                return Err(format!("{} holds {} entries, the recipe has {layers} layers", s.at("layer_types"), arr.len()));
            }
            arr.iter()
                .enumerate()
                .map(|(i, x)| {
                    let name = x.as_str().ok_or_else(|| format!("{} holds a non-string at {i}", s.at("layer_types")))?;
                    let lt = VisionLayerType::parse(name).ok_or_else(|| {
                        format!("{}[{i}] is `{name}`, not window_attention or full_attention", s.at("layer_types"))
                    })?;
                    let want = VisionLayerType::of_layer(i);
                    if lt != want {
                        return Err(format!(
                            "{}[{i}] is `{}`, but the 3:1 schedule puts `{}` there",
                            s.at("layer_types"),
                            lt.name(),
                            want.name()
                        ));
                    }
                    Ok(lt)
                })
                .collect::<Result<_, String>>()?
        }
    };
    Ok(VisionConfig {
        hidden,
        intermediate,
        layers,
        heads,
        head_dim,
        patch_size,
        patch_temporal,
        merge_size,
        pos_emb_height,
        pos_emb_width,
        layer_norm_eps,
        rope_theta,
        layer_types,
    })
}

struct Section<'a> {
    v: &'a Value,
    /// How the section is spelt in a message (`text_config`, `quantization_config`, ...).
    name: &'static str,
}

fn section<'a>(parent: &'a Value, key: &'static str, name: &'static str) -> Result<Section<'a>, String> {
    parent
        .get(key)
        .filter(|v| v.is_object())
        .map(|v| Section { v, name })
        .ok_or_else(|| format!("config.json: {key} is missing or not an object"))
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
    fn str(&self, k: &str) -> Result<String, String> {
        self.get(k)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("{} is missing or not a string", self.at(k)))
    }
    /// An optional number with a default when the key is absent or null.
    fn f64_or(&self, k: &str, default: f64) -> Result<f64, String> {
        match self.get(k) {
            None => Ok(default),
            Some(v) => v.as_f64().ok_or_else(|| format!("{} is not a number", self.at(k))),
        }
    }
    fn bool_or(&self, k: &str, default: bool) -> Result<bool, String> {
        match self.get(k) {
            None => Ok(default),
            Some(v) => v.as_bool().ok_or_else(|| format!("{} is not a boolean", self.at(k))),
        }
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

/// Read the end-of-sequence ids from `section` (or `root` when the section does not carry the key): a single integer or a
/// list of integers. The recipe's [`EOS_TOKEN_ID`] must be present.
fn read_eos(t: &Section, root: &Value, name: &str) -> Result<Vec<u32>, String> {
    let v = t.get(name).or_else(|| root.get(name)).ok_or_else(|| format!("config.json: {name} is missing"))?;
    let mut ids: Vec<u32> = Vec::new();
    match v {
        Value::Number(n) => {
            ids.push(
                n.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| format!("config.json: {name} is not a token id"))?,
            );
        }
        Value::Array(a) => {
            for x in a {
                let id = x
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| format!("config.json: {name} holds a non-integer"))?;
                ids.push(id);
            }
        }
        _ => return Err(format!("config.json: {name} is neither an integer nor a list of integers")),
    }
    if !ids.contains(&EOS_TOKEN_ID) {
        return Err(format!("config.json: {name} is {ids:?}, this family is built for {EOS_TOKEN_ID}"));
    }
    Ok(ids)
}

impl MuseGlimmerConfig {
    /// Read and validate the pack's `config.json`.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        Self::from_json(&root)
    }

    /// Validate a parsed `config.json`. Every shape and schedule the kernels bake in is compared with the recipe, and a
    /// different value is an error that names the key; a missing key is an error that names it too.
    pub fn from_json(root: &Value) -> Result<Self, String> {
        let model_type =
            root.get("model_type").and_then(Value::as_str).ok_or("config.json: model_type is missing or not a string")?;
        if model_type != MODEL_TYPE && model_type != TEXT_MODEL_TYPE {
            return Err(format!("config.json: model_type is `{model_type}`, this family is `{MODEL_TYPE}`"));
        }
        let arch = root
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .ok_or("config.json: architectures[0] is missing or not a string")?;
        if arch != ARCHITECTURE && arch != CAUSAL_LM_ARCHITECTURE {
            return Err(format!(
                "config.json: architectures[0] is `{arch}`, this family is `{ARCHITECTURE}` (or `{CAUSAL_LM_ARCHITECTURE}`)"
            ));
        }

        // ----- quantisation: the EXL3 pack's own block, when present
        let quant = match root.get("quantization_config") {
            None => Quant { quant_method: QUANT_METHOD.into(), codebook: CODEBOOK.into(), head_bits: None },
            Some(_) => {
                let q = section(root, "quantization_config", "quantization_config")?;
                let quant_method = q.str("quant_method")?;
                if quant_method != QUANT_METHOD {
                    return Err(format!(
                        "this engine serves EXL3 packs only; config.json: quantization_config.quant_method is `{quant_method}`"
                    ));
                }
                let codebook = match q.get("codebook") {
                    None => CODEBOOK.to_string(),
                    Some(v) => {
                        let c = v.as_str().ok_or_else(|| format!("{} is not a string", q.at("codebook")))?;
                        if c != CODEBOOK {
                            return Err(format!("{} is `{c}`, this family is built for `{CODEBOOK}` groups", q.at("codebook")));
                        }
                        c.to_string()
                    }
                };
                let head_bits = match q.get("head_bits") {
                    None => None,
                    Some(v) => {
                        let b = v.as_u64().ok_or_else(|| format!("{} is not a non-negative integer", q.at("head_bits")))?;
                        if b == 0 || b > 8 {
                            return Err(format!("{} is {b}, a bit width is 1..=8", q.at("head_bits")));
                        }
                        Some(b as u8)
                    }
                };
                Quant { quant_method, codebook, head_bits }
            }
        };

        // ----- text model: nested under `text_config`, or at the top level for a text-only pack
        let text_owned;
        let t: Section = match root.get("text_config") {
            Some(v) if v.is_object() => section(root, "text_config", "text_config")?,
            _ => {
                text_owned = Value::Object(root.as_object().cloned().unwrap_or_default());
                Section { v: &text_owned, name: "text_config" }
            }
        };
        if let Some(tm) = t.get("model_type") {
            let tm = tm.as_str().ok_or_else(|| format!("{} is not a string", t.at("model_type")))?;
            if tm != TEXT_MODEL_TYPE {
                return Err(format!("{} is `{tm}`, this family is `{TEXT_MODEL_TYPE}`", t.at("model_type")));
            }
        }
        let hidden = t.usize("hidden_size")?;
        expect(&t, "hidden_size", hidden, HIDDEN)?;
        let layers = t.usize("num_hidden_layers")?;
        expect(&t, "num_hidden_layers", layers, LAYERS)?;
        let intermediate = t.usize("intermediate_size")?;
        expect(&t, "intermediate_size", intermediate, INTERMEDIATE)?;
        let heads = t.usize("num_attention_heads")?;
        expect(&t, "num_attention_heads", heads, HEADS)?;
        let kv_heads = t.usize("num_key_value_heads")?;
        expect(&t, "num_key_value_heads", kv_heads, KV_HEADS)?;
        let head_dim = t.usize("head_dim")?;
        expect(&t, "head_dim", head_dim, HEAD_DIM)?;
        let vocab = t.usize("vocab_size")?;
        expect(&t, "vocab_size", vocab, VOCAB)?;
        let max_position_embeddings = t.usize("max_position_embeddings")?;
        expect(&t, "max_position_embeddings", max_position_embeddings, MAX_POSITION_EMBEDDINGS)?;
        let sliding_window = t.usize("sliding_window")?;
        expect(&t, "sliding_window", sliding_window, SLIDING_WINDOW)?;
        let rms_norm_eps = t.f64("rms_norm_eps")?;
        expect(&t, "rms_norm_eps", rms_norm_eps, RMS_NORM_EPS)?;
        let post_norm_eps = t.f64_or("post_norm_eps", POST_NORM_EPS)?;
        expect(&t, "post_norm_eps", post_norm_eps, POST_NORM_EPS)?;
        let qk_scale_factor = t.f64_or("qk_scale_factor", QK_SCALE_FACTOR)?;
        if (qk_scale_factor - QK_SCALE_FACTOR).abs() > 1e-9 {
            return Err(format!(
                "{} is {qk_scale_factor}, but this family is built for {QK_SCALE_FACTOR}",
                t.at("qk_scale_factor")
            ));
        }
        let output_multiplier = t.f64_or("output_multiplier", OUTPUT_MULTIPLIER)?;
        if (output_multiplier - OUTPUT_MULTIPLIER).abs() > 1e-12 {
            return Err(format!(
                "{} is {output_multiplier}, but this family is built for {OUTPUT_MULTIPLIER}",
                t.at("output_multiplier")
            ));
        }
        let final_logit_softcapping = t.f64_or("final_logit_softcapping", FINAL_LOGIT_SOFTCAPPING)?;
        expect(&t, "final_logit_softcapping", final_logit_softcapping, FINAL_LOGIT_SOFTCAPPING)?;
        let tie_word_embeddings = t.bool_or("tie_word_embeddings", false)?;
        expect(&t, "tie_word_embeddings", tie_word_embeddings, false)?;
        if let Some(bias) = t.get("attention_bias") {
            let bias = bias.as_bool().ok_or_else(|| format!("{} is not a boolean", t.at("attention_bias")))?;
            expect(&t, "attention_bias", bias, false)?;
        }

        // layer schedule: layer_types and layer_rope_theta, 52 entries
        let layer_types: Vec<LayerType> = match t.get("layer_types") {
            None => (0..layers).map(LayerType::of_layer).collect(),
            Some(v) => {
                let arr = v.as_array().ok_or_else(|| format!("{} is not a list", t.at("layer_types")))?;
                if arr.len() != layers {
                    return Err(format!("{} holds {} entries, the recipe has {layers} layers", t.at("layer_types"), arr.len()));
                }
                arr.iter()
                    .enumerate()
                    .map(|(i, x)| {
                        let s = x.as_str().ok_or_else(|| format!("{} holds a non-string at {i}", t.at("layer_types")))?;
                        let lt = LayerType::parse(s).ok_or_else(|| {
                            format!("{}[{i}] is `{s}`, not sliding_attention or full_attention", t.at("layer_types"))
                        })?;
                        let want = LayerType::of_layer(i);
                        if lt != want {
                            return Err(format!(
                                "{}[{i}] is `{}`, but the 3:1 schedule puts `{}` there",
                                t.at("layer_types"),
                                lt.name(),
                                want.name()
                            ));
                        }
                        Ok(lt)
                    })
                    .collect::<Result<_, String>>()?
            }
        };
        let layer_rope_theta: Vec<f64> = match t.get("layer_rope_theta") {
            None => layer_types.iter().map(|lt| if *lt == LayerType::FullAttention { 0.0 } else { ROPE_THETA }).collect(),
            Some(v) => {
                let arr = v.as_array().ok_or_else(|| format!("{} is not a list", t.at("layer_rope_theta")))?;
                if arr.len() != layers {
                    return Err(format!(
                        "{} holds {} entries, the recipe has {layers} layers",
                        t.at("layer_rope_theta"),
                        arr.len()
                    ));
                }
                arr.iter()
                    .enumerate()
                    .map(|(i, x)| {
                        let got = x.as_f64().ok_or_else(|| format!("{}[{i}] is not a number", t.at("layer_rope_theta")))?;
                        let want = if layer_types[i] == LayerType::FullAttention { 0.0 } else { ROPE_THETA };
                        if (got - want).abs() > 1e-6 {
                            return Err(format!(
                                "{}[{i}] is {got}, but the recipe's {} layer uses theta {want}",
                                t.at("layer_rope_theta"),
                                layer_types[i].name()
                            ));
                        }
                        Ok(got)
                    })
                    .collect::<Result<_, String>>()?
            }
        };

        // special tokens
        let bos_token_id = match t.get("bos_token_id").or_else(|| root.get("bos_token_id")) {
            None => BOS_TOKEN_ID,
            Some(v) => {
                let x = v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or("config.json: bos_token_id is not a token id")?;
                if x != BOS_TOKEN_ID {
                    return Err(format!("config.json: bos_token_id is {x}, this family is built for {BOS_TOKEN_ID}"));
                }
                x
            }
        };
        let eos_token_ids = read_eos(&t, root, "eos_token_id")?;
        let eos_token_id = eos_token_ids[0];

        // multimodal facts: when a `vision_config` is present it must be this tower, and the top-level projection/image facts match.
        let vision = match root.get("vision_config") {
            None | Some(Value::Null) => None,
            Some(v) if v.is_object() => Some(parse_vision_config(v)?),
            Some(_) => return Err("config.json: vision_config is not an object".into()),
        };
        if vision.is_some() {
            if let Some(tok) = root.get("image_token_id").filter(|x| !x.is_null()) {
                let tok = tok.as_u64().ok_or("config.json: image_token_id is not an integer")?;
                if tok != IMAGE_TOKEN_ID as u64 {
                    return Err(format!("config.json: image_token_id is {tok}, this family is built for {IMAGE_TOKEN_ID}"));
                }
            } else {
                return Err(format!("config.json: image_token_id is missing for a multimodal pack (expected {IMAGE_TOKEN_ID})"));
            }
            let o = root.get("out_hidden_size").filter(|x| !x.is_null()).and_then(Value::as_u64);
            if o != Some(VISION_OUT_HIDDEN as u64) {
                return Err(format!("config.json: out_hidden_size is {o:?}, this family is built for {VISION_OUT_HIDDEN}"));
            }
            let p = root.get("projector_hidden_size").filter(|x| !x.is_null()).and_then(Value::as_u64);
            if p != Some(VISION_PROJECTOR_HIDDEN as u64) {
                return Err(format!(
                    "config.json: projector_hidden_size is {p:?}, this family is built for {VISION_PROJECTOR_HIDDEN}"
                ));
            }
            if let Some(a) = root.get("projector_hidden_act").and_then(Value::as_str) {
                if a != "gelu" {
                    return Err(format!("config.json: projector_hidden_act is `{a}`, this family is built for `gelu`"));
                }
            }
        }

        Ok(Self {
            hidden,
            layers,
            intermediate,
            vocab,
            head_width: padded_vocab(vocab),
            heads,
            kv_heads,
            head_dim,
            sliding_window,
            max_position_embeddings,
            rms_norm_eps,
            post_norm_eps,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcapping,
            layer_types,
            layer_rope_theta,
            bos_token_id,
            eos_token_id,
            eos_token_ids,
            tie_word_embeddings,
            quant,
            vision,
        })
    }

    /// The global NoPE layers (`L % 4 == 3`), in order.
    pub fn full_attention_layers(&self) -> Vec<usize> {
        (0..self.layers).filter(|&l| !self.is_sliding(l)).collect()
    }

    /// The global NoPE layers (alias of [`Self::full_attention_layers`]).
    pub fn global_nope_layers(&self) -> Vec<usize> {
        self.full_attention_layers()
    }

    /// The sliding-window layers, in order.
    pub fn sliding_window_layers(&self) -> Vec<usize> {
        (0..self.layers).filter(|&l| self.is_sliding(l)).collect()
    }

    /// Whether layer `layer` is global NoPE attention.
    pub fn is_global(&self, layer: usize) -> bool {
        self.layer_types.get(layer) == Some(&LayerType::FullAttention)
    }

    /// Whether layer `layer` is sliding-window attention.
    pub fn is_sliding(&self, layer: usize) -> bool {
        !self.is_global(layer)
    }

    /// The RoPE theta of layer `layer` (`0.0` on global NoPE layers).
    pub fn rope_theta(&self, layer: usize) -> f64 {
        self.layer_rope_theta.get(layer).copied().unwrap_or(0.0)
    }

    /// Width of the LM head the pack stores (202,112 for a canonical pack; see [`Self::set_head_width`]).
    pub fn lm_head_width(&self) -> usize {
        self.head_width
    }

    /// Take the LM head's width from the pack being bound: a multiple of [`LM_HEAD_PAD`] that holds the vocabulary and is no
    /// wider than the padded vocabulary. A refused width leaves the config as it was.
    pub fn set_head_width(&mut self, width: usize) -> Result<(), String> {
        let padded = padded_vocab(self.vocab);
        if width % LM_HEAD_PAD != 0 || width < self.vocab || width > padded {
            return Err(format!(
                "LM head width {width} is not a multiple of {LM_HEAD_PAD} holding {} ids within {padded}",
                self.vocab
            ));
        }
        self.head_width = width;
        Ok(())
    }

    /// `kv_heads x head_dim`: the width of one K (or V) row (256).
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// `heads x head_dim`: the query, gate and attention-output width (4,096).
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The attention scale the kernels take: `qk_scale_factor / sqrt(head_dim)` in fp32.
    pub fn attn_scale(&self) -> f32 {
        attention_scale(self.qk_scale_factor, self.head_dim)
    }

    /// The logit multiplier in fp32.
    pub fn output_multiplier_f32(&self) -> f32 {
        self.output_multiplier as f32
    }

    /// The logit softcap in fp32.
    pub fn softcap_f32(&self) -> f32 {
        self.final_logit_softcapping as f32
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// The committed pack config (upstream Meta Muse-Glimmer-1.5-30B, EXL3 quantisation block).
    pub const CONFIG: &str = include_str!("../../../../../testdata/muse_glimmer/config.json");

    pub fn real() -> MuseGlimmerConfig {
        MuseGlimmerConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap()
    }

    fn with(edit: impl FnOnce(&mut Value)) -> Result<MuseGlimmerConfig, String> {
        let mut v: Value = serde_json::from_str(CONFIG).unwrap();
        edit(&mut v);
        MuseGlimmerConfig::from_json(&v)
    }

    #[test]
    fn the_real_config_parses_to_the_recipe() {
        let c = real();
        assert_eq!((c.hidden, c.layers, c.intermediate, c.vocab), (6656, 52, 19968, 202048));
        assert_eq!((c.heads, c.kv_heads, c.head_dim), (32, 2, 128));
        assert_eq!((c.sliding_window, c.max_position_embeddings), (2048, 1048576));
        assert_eq!(SLIDING_WINDOW, 2048);
        assert_eq!(SLIDING_WINDOW, UPSTREAM_SLIDING_WINDOW);
        assert_eq!((c.rms_norm_eps, c.post_norm_eps), (1e-5, 1e-8));
        assert_eq!((c.qk_scale_factor, c.output_multiplier, c.final_logit_softcapping), (3.87, 0.19611613513818404, 20.0));
        assert_eq!((c.bos_token_id, c.eos_token_id), (200000, 200001));
        assert_eq!(c.eos_token_ids, vec![200001]);
        assert!(!c.tie_word_embeddings);
        assert_eq!(c.quant, Quant { quant_method: "exl3".into(), codebook: "mul1".into(), head_bits: Some(6) });
        assert_eq!(c.layer_types.len(), 52);
        assert_eq!(c.layer_rope_theta.len(), 52);
        assert_eq!(c.layer_types[0], LayerType::SlidingAttention);
        assert_eq!(c.layer_types[3], LayerType::FullAttention);
        assert_eq!(c.layer_types[51], LayerType::FullAttention);
        assert_eq!(c.layer_rope_theta[0], 500000.0);
        assert_eq!(c.layer_rope_theta[3], 0.0);
    }

    #[test]
    fn the_derived_facts_match_the_pack_inventory() {
        let c = real();
        assert_eq!(c.global_nope_layers(), global_nope_layers());
        assert_eq!(c.global_nope_layers().len(), 13);
        assert_eq!(c.global_nope_layers(), vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]);
        assert_eq!(c.sliding_window_layers().len(), 39);
        assert_eq!(c.full_attention_layers(), c.global_nope_layers());
        assert_eq!(c.lm_head_width(), 202112, "202,048 rows + 64 dead rows, a multiple of 128");
        assert_eq!(padded_vocab(202048), 202112);
        assert_eq!(padded_vocab(202112), 202112);
        assert_eq!(padded_vocab(128), 128);
        assert_eq!(padded_vocab(1), 128);
        assert_eq!(c.kv_dim(), 256);
        assert_eq!(c.q_dim(), 4096);
        assert_eq!(c.rope_theta(0), 500000.0);
        assert_eq!(c.rope_theta(3), 0.0);
        assert!(c.is_sliding(0) && c.is_global(3) && !c.is_global(0));
        let want_scale = 3.87f64 / 128f64.sqrt();
        assert!((c.attn_scale() as f64 - want_scale).abs() < 1e-6, "{} vs {want_scale}", c.attn_scale());
        assert!((c.attn_scale() - 0.342_062_9).abs() < 1e-6);
        assert!((c.output_multiplier - 1.0 / 26f64.sqrt()).abs() < 1e-15);
        let mut from_pack = c.clone();
        from_pack.set_head_width(202112).unwrap();
        assert_eq!(from_pack.lm_head_width(), 202112);
        for bad in [202048usize, 202176, 203000] {
            let e = from_pack.set_head_width(bad).unwrap_err();
            assert!(e.contains(&bad.to_string()), "{bad}: {e}");
        }
    }

    #[test]
    fn the_post_norm_epsilon_defaults_to_1e_8_when_omitted() {
        let c = with(|v| {
            v["text_config"].as_object_mut().unwrap().remove("post_norm_eps");
        })
        .unwrap();
        assert_eq!(c.post_norm_eps, 1e-8);
        let c = with(|v| {
            v["text_config"].as_object_mut().unwrap().remove("qk_scale_factor");
            v["text_config"].as_object_mut().unwrap().remove("output_multiplier");
            v["text_config"].as_object_mut().unwrap().remove("final_logit_softcapping");
        })
        .unwrap();
        assert_eq!(c.qk_scale_factor, 3.87);
        assert_eq!(c.output_multiplier, OUTPUT_MULTIPLIER);
        assert_eq!(c.final_logit_softcapping, 20.0);
    }

    #[test]
    fn the_text_only_and_causal_lm_forms_are_accepted() {
        // architectures[0] MuseGlimmerForCausalLM, model_type muse_glimmer_text, text facts at the top level
        let v: Value = serde_json::from_str(CONFIG).unwrap();
        let tc = v["text_config"].as_object().unwrap().clone();
        let mut top = serde_json::Map::new();
        for (k, x) in tc {
            top.insert(k, x);
        }
        let mut root = Value::Object(top);
        root["architectures"] = serde_json::json!(["MuseGlimmerForCausalLM"]);
        root["model_type"] = Value::from("muse_glimmer_text");
        root["quantization_config"] = v["quantization_config"].clone();
        let c = MuseGlimmerConfig::from_json(&root).unwrap();
        assert_eq!((c.layers, c.hidden, c.vocab), (52, 6656, 202048));
        // the multimodal form with a different nested text model_type is refused by name
        let e = with(|v| v["text_config"]["model_type"] = Value::from("other_text")).unwrap_err();
        assert!(e.contains("other_text"), "{e}");
    }

    #[test]
    fn a_config_for_another_model_or_another_recipe_is_refused_by_name() {
        assert!(with(|v| v["architectures"] = serde_json::json!(["Qwen3_5ForConditionalGeneration"]))
            .unwrap_err()
            .contains("Qwen3_5"));
        assert!(with(|v| v["model_type"] = Value::from("qwen3_5")).unwrap_err().contains("qwen3_5"));
        assert!(with(|v| v["text_config"]["hidden_size"] = Value::from(6657)).unwrap_err().contains("hidden_size"));
        assert!(with(|v| v["text_config"]["num_hidden_layers"] = Value::from(51)).unwrap_err().contains("num_hidden_layers"));
        assert!(with(|v| v["text_config"]["vocab_size"] = Value::from(202112)).unwrap_err().contains("vocab_size"));
        assert!(with(|v| v["text_config"]["num_key_value_heads"] = Value::from(4)).unwrap_err().contains("num_key_value_heads"));
        assert!(with(|v| v["text_config"]["rms_norm_eps"] = Value::from(1e-6)).unwrap_err().contains("rms_norm_eps"));
        assert!(with(|v| v["text_config"]["post_norm_eps"] = Value::from(1e-5)).unwrap_err().contains("post_norm_eps"));
        assert!(with(|v| v["text_config"]["qk_scale_factor"] = Value::from(2.0)).unwrap_err().contains("qk_scale_factor"));
        assert!(with(|v| v["text_config"]["final_logit_softcapping"] = Value::from(30.0))
            .unwrap_err()
            .contains("final_logit_softcapping"));
        assert!(with(|v| v["text_config"]["sliding_window"] = Value::from(512)).unwrap_err().contains("sliding_window"));
        assert!(
            with(|v| v["text_config"]["sliding_window"] = Value::from(1024)).unwrap_err().contains("sliding_window"),
            "the old 1024-token window is no longer accepted"
        );
        assert!(with(|v| v["text_config"]["layer_types"][3] = Value::from("sliding_attention"))
            .unwrap_err()
            .contains("layer_types"));
        assert!(with(|v| v["text_config"]["layer_rope_theta"][0] = Value::from(0.0)).unwrap_err().contains("layer_rope_theta"));
        assert!(with(|v| v["text_config"]["eos_token_id"] = Value::from(1)).unwrap_err().contains("eos_token_id"));
        assert!(with(|v| v["quantization_config"]["quant_method"] = Value::from("modelopt")).unwrap_err().contains("modelopt"));
        assert!(with(|v| v["quantization_config"]["codebook"] = Value::from("mcg")).unwrap_err().contains("codebook"));
    }

    #[test]
    fn a_eos_list_and_a_omitted_quantization_block_are_accepted() {
        let c = with(|v| v["text_config"]["eos_token_id"] = serde_json::json!([200001, 200008])).unwrap();
        assert_eq!((c.eos_token_id, c.eos_token_ids.clone()), (200001, vec![200001, 200008]));
        let c = with(|v| {
            v.as_object_mut().unwrap().remove("quantization_config");
        })
        .unwrap();
        assert_eq!(c.quant.quant_method, "exl3");
        assert_eq!(c.quant.head_bits, None);
    }

    #[test]
    fn a_missing_key_is_an_error_that_names_it() {
        let e = with(|v| {
            v["text_config"].as_object_mut().unwrap().remove("hidden_size");
        })
        .unwrap_err();
        assert!(e.contains("text_config.hidden_size"), "{e}");
        let e = with(|v| {
            v.as_object_mut().unwrap().remove("architectures");
        })
        .unwrap_err();
        assert!(e.contains("architectures"), "{e}");
    }
}
