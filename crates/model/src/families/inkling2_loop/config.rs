//! Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`, `model_type = "inkling2_loop"`): the configuration the REXL3 family is built
//! for, read from the pack's `config.json` and refused before any tensor is read unless every recipe fact matches.
//!
//! Pinned source: `thinkingmachines/Inkling-2-Mini` @ `6e7c8248f75265bdd4fbab5273304243b5d8c2cb` (see
//! `docs/models/inkling2-mini/INTERFACES.md`).
//!
//! The recipe. 24 physical layers run as a prelude `L00..L05` (one pass), a core `L06..L17` that runs `num_passes = 3` times (each
//! pass restarts from the pre-loop states), and a coda `L18..L23` (one pass): 48 logical passes. Eight of them are full attention
//! (`L05`, `L11` x3, `L17` x3, `L23`) and keep a paged K/V cache; the other 40 are sliding-window (`w = 1024`) and keep a ring.
//! Every pass also keeps its own 4-tap short-convolution history.
//!
//! The upstream `quantization_config` is `modelopt` / `NVFP4` (the source precision, which this engine does not read). The family
//! reads only the EXL3 pack's own block: `quant_method == "exl3"` and an optional integer `vision_bits`. The committed
//! `testdata/config.json` is the upstream file with that block replaced by the pack form (`{"quant_method": "exl3",
//! "vision_bits": 6}`); every other key is upstream verbatim.

use gb_exl3::Bits;
use serde_json::Value;
use std::path::Path;

/// `architectures[0]` of the checkpoint.
pub const ARCHITECTURE: &str = "Inkling2LoopForConditionalGeneration";
/// `model_type` of the checkpoint.
pub const MODEL_TYPE: &str = "inkling2_loop";
const TEXT_MODEL_TYPE: &str = "inkling2_loop_text";
const VISION_MODEL_TYPE: &str = "inkling2_vision";
/// The one quantisation this engine serves.
pub const QUANT_METHOD: &str = "exl3";
/// `eos_token_id` of the checkpoint (`<|content_model_end_sampling|>`).
pub const EOS_TOKEN_ID: u32 = 200006;
/// The LM head a pack stores is zero-padded to a multiple of this many output rows.
pub const LM_HEAD_PAD: usize = 128;

/// Physical layers of the checkpoint.
pub const LAYERS: usize = 24;
/// The physical layers that are full attention; every other layer is sliding-window (`local_layer_ids` is the complement).
pub const FULL_ATTENTION_LAYERS: [usize; 4] = [5, 11, 17, 23];
/// Sliding-window size in tokens (`sliding_window_size`, also the drafter's).
pub const SLIDING_WINDOW: usize = 1024;
/// Routed experts and the number each token picks.
pub const EXPERTS: usize = 128;
pub const EXPERTS_PER_TOKEN: usize = 8;
/// Width of one routed expert (`intermediate_size`).
pub const EXPERT_INTERMEDIATE: usize = 1152;

/// Width of the LM head a pack stores for `vocab` real ids: `vocab` rounded up to [`LM_HEAD_PAD`] (201,088 for 201,024).
pub fn padded_vocab(vocab: usize) -> usize {
    vocab.div_ceil(LM_HEAD_PAD) * LM_HEAD_PAD
}

/// The physical layers the sliding-window kernels take, in order: every layer that is not full attention.
pub fn sliding_window_layers() -> Vec<usize> {
    (0..LAYERS).filter(|l| !FULL_ATTENTION_LAYERS.contains(l)).collect()
}

// ------------------------------------------------------------------------------------------------------------- JSON reading

struct Section<'a> {
    v: &'a Value,
    /// How the section is spelt in a message (`text_config`, `loop_config`, ...).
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
    fn bool(&self, k: &str) -> Result<bool, String> {
        self.get(k).and_then(Value::as_bool).ok_or_else(|| format!("{} is missing or not a boolean", self.at(k)))
    }
    fn str(&self, k: &str) -> Result<String, String> {
        self.get(k)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("{} is missing or not a string", self.at(k)))
    }
    fn usizes(&self, k: &str) -> Result<Vec<usize>, String> {
        self.get(k)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{} is missing or not a list", self.at(k)))?
            .iter()
            .map(|x| x.as_u64().map(|v| v as usize).ok_or_else(|| format!("{} holds a non-integer", self.at(k))))
            .collect()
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

fn expect_list(s: &Section, k: &str, got: &[usize], want: &[usize]) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("{} is {got:?}, but this family is built for {want:?}", s.at(k)))
    }
}

// ------------------------------------------------------------------------------------------------------------- the config

/// The `loop_config` of `text_config`: which physical layers loop, how often, and the controller rank.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopConfig {
    /// First looped physical layer (`L06`).
    pub core_start: usize,
    /// One past the last looped physical layer (`L17` is the last).
    pub core_end: usize,
    /// Passes over the core (`3`).
    pub num_passes: usize,
    /// Rank of the rank-64 `tanh` forget and gain gates of the pass-to-pass message gates.
    pub gate_rank: usize,
    pub is_varloop: bool,
}

/// The vision component (`vision_config`). The tower is not built; its shape is pinned so the inventory can check the pack.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub text_hidden_size: usize,
    pub temporal_patch_size: usize,
    pub native_patch_size: usize,
    pub adapter_merge_size: usize,
    pub projection_hidden_dim: usize,
    pub projector_bias: bool,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub mlp_ratio: f64,
    pub posemb_grid_size: usize,
    pub layer_norm_eps: f64,
}

impl VisionConfig {
    /// The tower's MLP width (`hidden x mlp_ratio`): 4,096.
    pub fn intermediate(&self) -> usize {
        (self.hidden as f64 * self.mlp_ratio).round() as usize
    }
}

/// The DSpark drafter (`mtp_config`): three layers, the first and third sliding-window, the second full attention.
#[derive(Clone, Debug, PartialEq)]
pub struct MtpConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub max_positions: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub markov_head_type: String,
    /// Hidden-state indices the drafter reads (into the 49 states of the 48 passes and the embedding).
    pub target_layer_ids: Vec<usize>,
}

/// The EXL3 pack's own quantisation block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quant {
    /// Always [`QUANT_METHOD`].
    pub quant_method: String,
    /// `None` keeps the 422 vision tensors plain BF16. `Some(b)` stores the 140 vision linears as EXL3 at `b` bits (`1..=8`, `Bits`).
    pub vision_bits: Option<u8>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Config {
    pub hidden: usize,
    /// Physical layers (24).
    pub layers: usize,
    /// Real vocabulary ids (`vocab_size`, 201,024): the embedding has this many rows.
    pub vocab: usize,
    /// The vocabulary the sampler sees (`unpadded_vocab_size`, 200,058): logits are sliced to this before the softcap.
    pub unpadded_vocab: usize,
    /// Width of the LM head the pack stores: [`padded_vocab`] of `vocab` (201,088) until the pack's own head is bound, since a
    /// head sidecar may pad the head to another multiple of [`LM_HEAD_PAD`] (the published 4.23 bpw pack: 200,064). Every buffer
    /// sized by the head, and the head GEMM's row stride, is this width.
    head_width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub swa_heads: usize,
    pub swa_kv_heads: usize,
    pub swa_head_dim: usize,
    pub sliding_window: usize,
    /// The sliding-window physical layers (`local_layer_ids`, 20 entries); the rest are full attention.
    pub local_layer_ids: Vec<usize>,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub q_bias: bool,
    pub o_bias: bool,
    pub rms_norm_eps: f64,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f64,
    pub use_value_norm_no_gamma: bool,
    pub qk_l2_clip_threshold: f64,
    pub rel_l2_clip_threshold: f64,
    pub sconv_kernel_size: usize,
    pub final_logit_softcapping: f64,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub experts: usize,
    pub experts_per_tok: usize,
    pub shared_experts: usize,
    pub intermediate: usize,
    pub mlp_gate_softcap: f64,
    pub mlp_up_softcap: f64,
    pub route_scale: f64,
    pub use_gate_bias: bool,
    pub loop_config: LoopConfig,
    pub vision: VisionConfig,
    pub mtp: MtpConfig,
    pub quant: Quant,
    pub eos_token_id: u32,
    /// `true` when `quantization_config` explicitly carried a `vision_bits` key (integer or `null`);
    /// `false` when the key was omitted (e.g. a minimal `{"quant_method": "exl3"}` pack) so the inventory auto-detects vision mode from the safetensors headers.
    vision_bits_declared: bool,
}

impl Inkling2Config {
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
        if model_type != MODEL_TYPE {
            return Err(format!("config.json: model_type is `{model_type}`, this family is `{MODEL_TYPE}`"));
        }
        let arch = root
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .ok_or("config.json: architectures[0] is missing or not a string")?;
        if arch != ARCHITECTURE {
            return Err(format!("config.json: architectures[0] is `{arch}`, this family is `{ARCHITECTURE}`"));
        }
        let eos = root.get("eos_token_id").and_then(Value::as_u64).ok_or("config.json: eos_token_id is missing")?;
        if eos != EOS_TOKEN_ID as u64 {
            return Err(format!("config.json: eos_token_id is {eos}, this family is built for {EOS_TOKEN_ID}"));
        }

        // ----- quantisation: the EXL3 pack's own block only
        let q = section(root, "quantization_config", "quantization_config")?;
        let quant_method = q.str("quant_method")?;
        if quant_method != QUANT_METHOD {
            return Err(format!(
                "this engine serves EXL3 packs only; config.json: quantization_config.quant_method is `{quant_method}`"
            ));
        }
        let vision_bits_declared = q.v.get("vision_bits").is_some();
        let vision_bits = match q.get("vision_bits") {
            None => None,
            Some(v) => {
                let b = v.as_u64().ok_or_else(|| format!("{} must be an integer", q.at("vision_bits")))?;
                let twice = b.checked_mul(2).and_then(|t| u8::try_from(t).ok());
                if twice.is_none_or(|t| Bits::from_twice(t).is_none()) {
                    return Err(format!(
                        "{} is {b}; it must be a width in Bits::ALL_TWICE (an integer 1..=8)",
                        q.at("vision_bits")
                    ));
                }
                Some(b as u8)
            }
        };

        // ----- text model
        let t = section(root, "text_config", "text_config")?;
        expect(&t, "model_type", t.str("model_type")?.as_str(), TEXT_MODEL_TYPE)?;
        let hidden = t.usize("hidden_size")?;
        expect(&t, "hidden_size", hidden, 2304)?;
        let layers = t.usize("num_hidden_layers")?;
        expect(&t, "num_hidden_layers", layers, LAYERS)?;
        let vocab = t.usize("vocab_size")?;
        expect(&t, "vocab_size", vocab, 201_024)?;
        let unpadded_vocab = t.usize("unpadded_vocab_size")?;
        expect(&t, "unpadded_vocab_size", unpadded_vocab, 200_058)?;
        let heads = t.usize("num_attention_heads")?;
        expect(&t, "num_attention_heads", heads, 24)?;
        let kv_heads = t.usize("num_key_value_heads")?;
        expect(&t, "num_key_value_heads", kv_heads, 8)?;
        let head_dim = t.usize("head_dim")?;
        expect(&t, "head_dim", head_dim, 128)?;
        let swa_heads = t.usize("swa_num_attention_heads")?;
        expect(&t, "swa_num_attention_heads", swa_heads, heads)?;
        let swa_kv_heads = t.usize("swa_num_key_value_heads")?;
        expect(&t, "swa_num_key_value_heads", swa_kv_heads, kv_heads)?;
        let swa_head_dim = t.usize("swa_head_dim")?;
        expect(&t, "swa_head_dim", swa_head_dim, head_dim)?;
        let sliding_window = t.usize("sliding_window_size")?;
        expect(&t, "sliding_window_size", sliding_window, SLIDING_WINDOW)?;
        let local_layer_ids = t.usizes("local_layer_ids")?;
        expect_list(&t, "local_layer_ids", &local_layer_ids, &sliding_window_layers())?;
        let d_rel = t.usize("d_rel")?;
        expect(&t, "d_rel", d_rel, 16)?;
        let rel_extent = t.usize("rel_extent")?;
        expect(&t, "rel_extent", rel_extent, 1024)?;
        let q_bias = t.bool("q_bias")?;
        expect(&t, "q_bias", q_bias, false)?;
        let o_bias = t.bool("o_bias")?;
        expect(&t, "o_bias", o_bias, false)?;
        let rms_norm_eps = t.f64("rms_norm_eps")?;
        expect(&t, "rms_norm_eps", rms_norm_eps, 1e-6)?;
        let log_scaling_n_floor = t.usize("log_scaling_n_floor")?;
        expect(&t, "log_scaling_n_floor", log_scaling_n_floor, 8192)?;
        let log_scaling_alpha = t.f64("log_scaling_alpha")?;
        expect(&t, "log_scaling_alpha", log_scaling_alpha, 0.1)?;
        let use_value_norm_no_gamma = t.bool("use_value_norm_no_gamma")?;
        expect(&t, "use_value_norm_no_gamma", use_value_norm_no_gamma, true)?;
        let qk_l2_clip_threshold = t.f64("qk_l2_clip_threshold")?;
        if !(qk_l2_clip_threshold.is_finite() && qk_l2_clip_threshold > 0.0) {
            return Err(format!("{} must be a positive number", t.at("qk_l2_clip_threshold")));
        }
        let rel_l2_clip_threshold = t.f64("rel_l2_clip_threshold")?;
        expect(&t, "rel_l2_clip_threshold", rel_l2_clip_threshold, 8.0)?;
        let sconv_kernel_size = t.usize("sconv_kernel_size")?;
        expect(&t, "sconv_kernel_size", sconv_kernel_size, 4)?;
        let final_logit_softcapping = t.f64("final_logit_softcapping")?;
        expect(&t, "final_logit_softcapping", final_logit_softcapping, 30.0)?;
        let n_layers_per_attn_res_block = t.usize("n_layers_per_attn_res_block")?;
        expect(&t, "n_layers_per_attn_res_block", n_layers_per_attn_res_block, 6)?;
        let attn_res_normalize_values = t.bool("attn_res_normalize_values")?;
        expect(&t, "attn_res_normalize_values", attn_res_normalize_values, true)?;
        let experts = t.usize("n_routed_experts")?;
        expect(&t, "n_routed_experts", experts, EXPERTS)?;
        let experts_per_tok = t.usize("num_experts_per_tok")?;
        expect(&t, "num_experts_per_tok", experts_per_tok, EXPERTS_PER_TOKEN)?;
        let shared_experts = t.usize("n_shared_experts")?;
        expect(&t, "n_shared_experts", shared_experts, 0)?;
        let intermediate = t.usize("intermediate_size")?;
        expect(&t, "intermediate_size", intermediate, EXPERT_INTERMEDIATE)?;
        let mlp_gate_softcap = t.f64("mlp_gate_softcap")?;
        expect(&t, "mlp_gate_softcap", mlp_gate_softcap, 4.0)?;
        let mlp_up_softcap = t.f64("mlp_up_softcap")?;
        expect(&t, "mlp_up_softcap", mlp_up_softcap, 25.0)?;
        let route_scale = t.f64("route_scale")?;
        expect(&t, "route_scale", route_scale, 8.0)?;
        let use_gate_bias = t.bool("use_gate_bias")?;
        expect(&t, "use_gate_bias", use_gate_bias, true)?;

        let lc = section(t.v, "loop_config", "text_config.loop_config")?;
        let loop_config = LoopConfig {
            core_start: lc.usize("core_start")?,
            core_end: lc.usize("core_end")?,
            num_passes: lc.usize("num_passes")?,
            gate_rank: lc.usize("gate_rank")?,
            is_varloop: lc.bool("is_varloop")?,
        };
        expect(&lc, "core_start", loop_config.core_start, 6)?;
        expect(&lc, "core_end", loop_config.core_end, 18)?;
        expect(&lc, "num_passes", loop_config.num_passes, 3)?;
        expect(&lc, "gate_rank", loop_config.gate_rank, 64)?;
        expect(&lc, "is_varloop", loop_config.is_varloop, false)?;

        // ----- vision (the tower is not built; its shape is what the inventory checks the pack against)
        let v = section(root, "vision_config", "vision_config")?;
        expect(&v, "model_type", v.str("model_type")?.as_str(), VISION_MODEL_TYPE)?;
        let vision = VisionConfig {
            text_hidden_size: v.usize("text_hidden_size")?,
            temporal_patch_size: v.usize("temporal_patch_size")?,
            native_patch_size: v.usize("native_patch_size")?,
            adapter_merge_size: v.usize("adapter_merge_size")?,
            projection_hidden_dim: v.usize("projection_hidden_dim")?,
            projector_bias: v.bool("projector_bias")?,
            hidden: v.usize("hidden_size")?,
            layers: v.usize("num_hidden_layers")?,
            heads: v.usize("num_attention_heads")?,
            mlp_ratio: v.f64("mlp_ratio")?,
            posemb_grid_size: v.usize("posemb_grid_size")?,
            layer_norm_eps: v.f64("layer_norm_eps")?,
        };
        expect(&v, "text_hidden_size", vision.text_hidden_size, hidden)?;
        expect(&v, "temporal_patch_size", vision.temporal_patch_size, 2)?;
        expect(&v, "native_patch_size", vision.native_patch_size, 20)?;
        expect(&v, "adapter_merge_size", vision.adapter_merge_size, 2)?;
        expect(&v, "projection_hidden_dim", vision.projection_hidden_dim, 4096)?;
        expect(&v, "projector_bias", vision.projector_bias, false)?;
        expect(&v, "hidden_size", vision.hidden, 1024)?;
        expect(&v, "num_hidden_layers", vision.layers, 23)?;
        expect(&v, "num_attention_heads", vision.heads, 16)?;
        expect(&v, "mlp_ratio", vision.mlp_ratio, 4.0)?;
        expect(&v, "posemb_grid_size", vision.posemb_grid_size, 32)?;

        // ----- DSpark drafter
        let m = section(root, "mtp_config", "mtp_config")?;
        let mtp = MtpConfig {
            hidden: m.usize("hidden_size")?,
            layers: m.usize("num_hidden_layers")?,
            heads: m.usize("num_attention_heads")?,
            kv_heads: m.usize("num_key_value_heads")?,
            head_dim: m.usize("head_dim")?,
            intermediate: m.usize("intermediate_size")?,
            max_positions: m.usize("max_position_embeddings")?,
            rms_norm_eps: m.f64("rms_norm_eps")?,
            rope_theta: m.f64("rope_theta")?,
            local_layer_ids: m.usizes("local_layer_ids")?,
            sliding_window: m.usize("sliding_window_size")?,
            block_size: m.usize("block_size")?,
            markov_rank: m.usize("markov_rank")?,
            markov_head_type: m.str("markov_head_type")?,
            target_layer_ids: m.usizes("target_layer_ids")?,
        };
        expect(&m, "hidden_size", mtp.hidden, hidden)?;
        expect(&m, "num_hidden_layers", mtp.layers, 3)?;
        expect(&m, "num_attention_heads", mtp.heads, heads)?;
        expect(&m, "num_key_value_heads", mtp.kv_heads, kv_heads)?;
        expect(&m, "head_dim", mtp.head_dim, head_dim)?;
        expect(&m, "intermediate_size", mtp.intermediate, 9216)?;
        expect(&m, "q_bias", m.bool("q_bias")?, false)?;
        expect(&m, "o_bias", m.bool("o_bias")?, false)?;
        expect_list(&m, "local_layer_ids", &mtp.local_layer_ids, &[0, 2])?;
        expect(&m, "sliding_window_size", mtp.sliding_window, SLIDING_WINDOW)?;
        expect(&m, "block_size", mtp.block_size, 8)?;
        expect(&m, "markov_rank", mtp.markov_rank, 256)?;
        expect(&m, "markov_head_type", mtp.markov_head_type.as_str(), "rnn_hidden")?;
        expect_list(&m, "target_layer_ids", &mtp.target_layer_ids, &[5, 23, 41, 48])?;

        Ok(Self {
            hidden,
            layers,
            vocab,
            unpadded_vocab,
            head_width: padded_vocab(vocab),
            heads,
            kv_heads,
            head_dim,
            swa_heads,
            swa_kv_heads,
            swa_head_dim,
            sliding_window,
            local_layer_ids,
            d_rel,
            rel_extent,
            q_bias,
            o_bias,
            rms_norm_eps,
            log_scaling_n_floor,
            log_scaling_alpha,
            use_value_norm_no_gamma,
            qk_l2_clip_threshold,
            rel_l2_clip_threshold,
            sconv_kernel_size,
            final_logit_softcapping,
            n_layers_per_attn_res_block,
            attn_res_normalize_values,
            experts,
            experts_per_tok,
            shared_experts,
            intermediate,
            mlp_gate_softcap,
            mlp_up_softcap,
            route_scale,
            use_gate_bias,
            loop_config,
            vision,
            mtp,
            quant: Quant { quant_method, vision_bits },
            eos_token_id: EOS_TOKEN_ID,
            vision_bits_declared,
        })
    }

    /// The full-attention physical layers (`L05`, `L11`, `L17`, `L23`), in order.
    pub fn full_attention_layers(&self) -> Vec<usize> {
        (0..self.layers).filter(|l| !self.local_layer_ids.contains(l)).collect()
    }

    /// Logical passes through the loop: prelude + core x `num_passes` + coda (48).
    pub fn logical_passes(&self) -> usize {
        let lc = &self.loop_config;
        lc.core_start + (lc.core_end - lc.core_start) * lc.num_passes + (self.layers - lc.core_end)
    }

    /// Width of the LM head the pack stores (201,088 for a canonical pack; see [`Self::set_head_width`]).
    pub fn lm_head_width(&self) -> usize {
        self.head_width
    }

    /// Take the LM head's width from the pack being bound: a multiple of [`LM_HEAD_PAD`] that holds the unpadded vocabulary and
    /// is no wider than the padded vocabulary. A refused width leaves the config as it was.
    ///
    /// # Errors
    /// Names the width and the rule it breaks.
    pub fn set_head_width(&mut self, width: usize) -> Result<(), String> {
        let padded = padded_vocab(self.vocab);
        if width % LM_HEAD_PAD != 0 || width < self.unpadded_vocab || width > padded {
            return Err(format!(
                "LM head width {width} is not a multiple of {LM_HEAD_PAD} holding {unp} ids within {padded}",
                unp = self.unpadded_vocab
            ));
        }
        self.head_width = width;
        Ok(())
    }

    /// `kv_heads x head_dim`: the width of one K (or V) row of a full-attention pass (1,024).
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// The vision vocabulary: `vision_bits` (`None` when the tower stays BF16).
    pub fn vision_bits(&self) -> Option<u8> {
        self.quant.vision_bits
    }

    /// Whether `quantization_config` explicitly declared `vision_bits` (integer or `null`).
    pub fn vision_bits_declared(&self) -> bool {
        self.vision_bits_declared
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// The committed pack config (real upstream values, pack quantisation block).
    pub const CONFIG: &str = include_str!("testdata/config.json");

    pub fn real() -> Inkling2Config {
        Inkling2Config::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap()
    }

    fn with(edit: impl FnOnce(&mut Value)) -> Result<Inkling2Config, String> {
        let mut v: Value = serde_json::from_str(CONFIG).unwrap();
        edit(&mut v);
        Inkling2Config::from_json(&v)
    }

    #[test]
    fn the_real_config_parses_to_the_recipe() {
        let c = real();
        assert_eq!((c.hidden, c.layers, c.vocab, c.unpadded_vocab), (2304, 24, 201_024, 200_058));
        assert_eq!((c.heads, c.kv_heads, c.head_dim), (24, 8, 128));
        assert_eq!((c.swa_heads, c.swa_kv_heads, c.swa_head_dim), (24, 8, 128));
        assert_eq!((c.sliding_window, c.d_rel, c.rel_extent, c.sconv_kernel_size), (1024, 16, 1024, 4));
        assert_eq!((c.experts, c.experts_per_tok, c.shared_experts, c.intermediate), (128, 8, 0, 1152));
        assert_eq!((c.mlp_gate_softcap, c.mlp_up_softcap, c.route_scale), (4.0, 25.0, 8.0));
        assert_eq!((c.final_logit_softcapping, c.log_scaling_n_floor, c.log_scaling_alpha), (30.0, 8192, 0.1));
        assert_eq!((c.n_layers_per_attn_res_block, c.rel_l2_clip_threshold), (6, 8.0));
        assert!((c.qk_l2_clip_threshold - 22.627_416_997_969_522).abs() < 1e-12);
        assert!(c.use_value_norm_no_gamma && c.attn_res_normalize_values && c.use_gate_bias && !c.q_bias && !c.o_bias);
        assert_eq!(c.eos_token_id, 200_006);
        assert_eq!(c.loop_config, LoopConfig { core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: false });
        assert_eq!(c.local_layer_ids.len(), 20);
    }

    #[test]
    fn the_derived_facts_match_the_pack_inventory() {
        let c = real();
        assert_eq!(c.logical_passes(), 48, "6 prelude + 12 core x 3 + 6 coda");
        assert_eq!(c.full_attention_layers(), vec![5, 11, 17, 23]);
        assert_eq!(c.full_attention_layers(), FULL_ATTENTION_LAYERS.to_vec());
        assert_eq!(sliding_window_layers().len(), 20);
        assert_eq!(c.lm_head_width(), 201_088, "201,024 rows + 64 dead rows, a multiple of 128");
        let mut from_pack = c.clone();
        from_pack.set_head_width(200_064).unwrap();
        assert_eq!(from_pack.lm_head_width(), 200_064, "a pack may pad the head to a different multiple of 128");
        for bad in [199_936usize, 200_000, 202_240] {
            let e = from_pack.set_head_width(bad).unwrap_err();
            assert!(e.contains(&bad.to_string()), "{bad}: {e}");
        }
        assert_eq!(from_pack.lm_head_width(), 200_064, "a refused width leaves the config as it was");
        assert_eq!(c.kv_dim(), 1024);
        assert_eq!(c.vision.intermediate(), 4096);
        assert_eq!(c.vision.layers, 23);
        assert_eq!(c.mtp.layers, 3);
        assert_eq!(c.mtp.target_layer_ids, vec![5, 23, 41, 48]);
    }

    #[test]
    fn the_quantisation_block_is_the_exl3_pack_form() {
        let c = real();
        assert_eq!(c.quant, Quant { quant_method: "exl3".into(), vision_bits: Some(6) });
        assert_eq!(c.vision_bits(), Some(6));
        // null means the vision tower stays plain BF16
        let plain = with(|v| v["quantization_config"]["vision_bits"] = Value::Null).unwrap();
        assert_eq!(plain.vision_bits(), None);
        // absent means the same
        let absent = with(|v| {
            v["quantization_config"].as_object_mut().unwrap().remove("vision_bits");
        })
        .unwrap();
        assert_eq!(absent.quant.vision_bits, None);
        // every width in Bits::ALL_TWICE is an integer 1..=8
        for b in 1..=8 {
            let c = with(|v| v["quantization_config"]["vision_bits"] = Value::from(b)).unwrap();
            assert_eq!(c.vision_bits(), Some(b as u8));
        }
    }

    #[test]
    fn only_exl3_is_read_and_the_upstream_nvfp4_block_is_refused_by_name() {
        let e = with(|v| v["quantization_config"] = serde_json::json!({"quant_method": "modelopt", "quant_algo": "NVFP4"}))
            .unwrap_err();
        assert!(e.contains("EXL3 packs only") && e.contains("modelopt"), "{e}");
        for bad in [serde_json::json!(0), serde_json::json!(9), serde_json::json!(1.5), serde_json::json!("6")] {
            let e = with(|v| v["quantization_config"]["vision_bits"] = bad.clone()).unwrap_err();
            assert!(e.contains("vision_bits"), "{bad}: {e}");
        }
    }

    #[test]
    fn a_config_for_another_model_or_another_recipe_is_refused_by_name() {
        assert!(with(|v| v["architectures"] = serde_json::json!(["Qwen3_5ForConditionalGeneration"]))
            .unwrap_err()
            .contains("Qwen3_5"));
        assert!(with(|v| v["model_type"] = Value::from("qwen3_5")).unwrap_err().contains("qwen3_5"));
        assert!(with(|v| v["text_config"]["local_layer_ids"] = serde_json::json!([0, 1, 2]))
            .unwrap_err()
            .contains("local_layer_ids"));
        assert!(with(|v| v["text_config"]["loop_config"]["num_passes"] = Value::from(2)).unwrap_err().contains("num_passes"));
        assert!(with(|v| v["text_config"]["loop_config"]["core_end"] = Value::from(17)).unwrap_err().contains("core_end"));
        assert!(with(|v| v["text_config"]["vocab_size"] = Value::from(201_088)).unwrap_err().contains("vocab_size"));
        assert!(with(|v| v["text_config"]["n_routed_experts"] = Value::from(256)).unwrap_err().contains("n_routed_experts"));
        assert!(with(|v| v["text_config"]["n_shared_experts"] = Value::from(1)).unwrap_err().contains("n_shared_experts"));
        assert!(with(|v| v["mtp_config"]["local_layer_ids"] = serde_json::json!([0, 1]))
            .unwrap_err()
            .contains("mtp_config.local_layer_ids"));
        assert!(with(|v| v["eos_token_id"] = Value::from(1)).unwrap_err().contains("eos_token_id"));
    }

    #[test]
    fn a_missing_key_is_an_error_that_names_it() {
        let e = with(|v| {
            v["text_config"].as_object_mut().unwrap().remove("hidden_size");
        })
        .unwrap_err();
        assert!(e.contains("text_config.hidden_size"), "{e}");
        let e = with(|v| {
            v.as_object_mut().unwrap().remove("vision_config");
        })
        .unwrap_err();
        assert!(e.contains("vision_config"), "{e}");
    }

    #[test]
    fn the_padded_head_rounds_up_to_128() {
        assert_eq!(padded_vocab(201_024), 201_088);
        assert_eq!(padded_vocab(201_088), 201_088);
        assert_eq!(padded_vocab(128), 128);
        assert_eq!(padded_vocab(1), 128);
    }
}
