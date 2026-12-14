//! Qwen3.8-Flash-Next configuration (`Qwen4ExpForConditionalGeneration`, model type `qwen4_exp`): parsing and the shape checks
//! that refuse a pack the kernels were not built for, before any weight is read.
//!
//! The model, as far as the engine is concerned: 48 decoder layers of gated delta net (36) and grouped-query attention with a QSA
//! sparse-attention indexer (12, every fourth), a 512-expert top-10 MoE with a shared expert on every layer, four low-rank
//! hyper-connection residual streams, a hashed n-gram embedding stage (PLE) before one layer, and one MTP layer.

use crate::family::{Ffn, LayerSpec, Mixer, Residual};
use gb_cuda::attention::AttnShape;
use gb_cuda::gdn::GdnShape;
use serde_json::Value;
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct FlashNextConfig {
    /// Which model of the recipe this is (from `model_type`): it picks the sizes `check_shapes` accepts and the draft that fits.
    pub member: Member,
    pub hidden: usize,
    pub layers: usize,
    pub layer_types: Vec<String>,
    pub vocab: usize,
    pub rms_norm_eps: f64,
    // full attention
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    // gated delta net
    pub lin_key_heads: usize,
    pub lin_value_heads: usize,
    pub lin_key_dim: usize,
    pub lin_value_dim: usize,
    pub lin_conv_kernel: usize,
    // mixture of experts
    pub experts: usize,
    pub experts_per_tok: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    // hyper-connections
    pub hc_streams: usize,
    pub hc_lowrank: usize,
    // QSA indexer
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_kv_heads: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    // n-gram embedding stage
    pub ple_layer_ids: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel: usize,
    pub eos_token_id: u32,
    // drafting
    pub mtp_layers: usize,
    pub quant_method: String,
}

impl FlashNextConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        Self::from_json(&root)
    }

    /// Every field is read from the pack; a missing key is an error naming it (no silent default for a shape).
    pub fn from_json(root: &Value) -> Result<Self, String> {
        let t = root.get("text_config").unwrap_or(root);
        let u = |k: &str| -> Result<usize, String> {
            t.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: text_config.{k} is missing or not an integer"))
        };
        let f = |k: &str| -> Result<f64, String> {
            t.get(k).and_then(|v| v.as_f64()).ok_or_else(|| format!("config.json: text_config.{k} is missing or not a number"))
        };
        let rope = t.get("rope_parameters").ok_or("config.json: text_config.rope_parameters is missing")?;
        let rope_theta =
            rope.get("rope_theta").and_then(|v| v.as_f64()).ok_or("config.json: rope_parameters.rope_theta is missing")?;
        let partial = rope.get("partial_rotary_factor").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let head_dim = u("head_dim")?;
        let layer_types: Vec<String> = t
            .get("layer_types")
            .and_then(|v| v.as_array())
            .ok_or("config.json: text_config.layer_types is missing")?
            .iter()
            .map(|x| x.as_str().map(String::from).ok_or_else(|| "config.json: layer_types holds a non-string".to_string()))
            .collect::<Result<_, _>>()?;
        let ple_layer_ids = t
            .get("ple_layer_ids")
            .and_then(|v| v.as_array())
            .ok_or("config.json: text_config.ple_layer_ids is missing")?
            .iter()
            .map(|x| x.as_u64().map(|v| v as usize).ok_or_else(|| "config.json: ple_layer_ids holds a non-integer".to_string()))
            .collect::<Result<_, _>>()?;
        // eos may be one id or a list; the n-gram hashes use the first
        let eos = t.get("eos_token_id").or_else(|| root.get("eos_token_id"));
        let eos_token_id = eos
            .and_then(|v| v.as_u64().or_else(|| v.as_array().and_then(|a| a.first()).and_then(|x| x.as_u64())))
            .ok_or("config.json: eos_token_id is missing")? as u32;
        let quant_method = root
            .get("quantization_config")
            .and_then(|q| q.get("quant_method"))
            .and_then(|v| v.as_str())
            .unwrap_or("none")
            .to_string();
        Ok(Self {
            member: Member::of(root),
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            layer_types,
            vocab: u("vocab_size")?,
            rms_norm_eps: f("rms_norm_eps")?,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim,
            rotary_dim: (head_dim as f64 * partial).round() as usize,
            rope_theta,
            max_position_embeddings: u("max_position_embeddings")?,
            lin_key_heads: u("linear_num_key_heads")?,
            lin_value_heads: u("linear_num_value_heads")?,
            lin_key_dim: u("linear_key_head_dim")?,
            lin_value_dim: u("linear_value_head_dim")?,
            lin_conv_kernel: u("linear_conv_kernel_dim")?,
            experts: u("num_experts")?,
            experts_per_tok: u("num_experts_per_tok")?,
            moe_intermediate: u("moe_intermediate_size")?,
            shared_intermediate: u("shared_expert_intermediate_size")?,
            hc_streams: u("hc_count")?,
            hc_lowrank: u("hc_lowrank")?,
            indexer_heads: u("indexer_n_heads")?,
            indexer_head_dim: u("indexer_head_dim")?,
            indexer_kv_heads: u("indexer_kv_heads")?,
            indexer_budget: u("indexer_budget")?,
            indexer_compress_ratio: u("indexer_compress_ratio")?,
            ple_layer_ids,
            ngram_size: u("ngram_size")?,
            heads_per_ngram: u("heads_per_ngram")?,
            ple_embed_dim: u("ple_embed_dim")?,
            ple_conv_kernel: u("ple_conv_kernel_size")?,
            eos_token_id,
            mtp_layers: t.get("mtp_num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            quant_method,
        })
    }

    pub fn full_layers(&self) -> usize {
        self.layer_types.iter().filter(|t| t.as_str() == "full_attention").count()
    }

    pub fn linear_layers(&self) -> usize {
        self.layer_types.iter().filter(|t| t.as_str() == "linear_attention").count()
    }

    /// Channels of a gated delta net layer's convolution (q, k and v).
    pub fn conv_channels(&self) -> usize {
        2 * self.lin_key_heads * self.lin_key_dim + self.lin_value_heads * self.lin_value_dim
    }

    /// The trunk's layers, in order: every layer is MoE with four hyper-connection streams.
    pub fn layer_specs(&self) -> Vec<LayerSpec> {
        let residual = Residual::Mhc { streams: self.hc_streams };
        self.layer_types
            .iter()
            .map(|t| LayerSpec { mixer: if t == "full_attention" { Mixer::Gqa } else { Mixer::Gdn }, ffn: Ffn::Moe, residual })
            .collect()
    }

    /// The MTP layer(s): full attention (with its own indexer) and the same MoE.
    pub fn mtp_specs(&self) -> Vec<LayerSpec> {
        let residual = Residual::Mhc { streams: self.hc_streams };
        (0..self.mtp_layers).map(|_| LayerSpec { mixer: Mixer::Gqa, ffn: Ffn::Moe, residual }).collect()
    }

    /// The geometry the Flash-Next kernels implement. Anything else is refused by name before a weight is read: a pack with
    /// another shape would load and then compute a different function.
    /// The kernel builds this config's layers run on, or the first size no build exists for. The engine reads every head count and
    /// row width from here, never from a kernel module's default constants.
    pub fn geom(&self) -> Result<Geom, String> {
        let gdn = GdnShape::from_counts(self.lin_key_heads, self.lin_value_heads, self.lin_key_dim, self.lin_value_dim)
            .ok_or_else(|| {
                format!("no gated delta net build for {} key x {} value heads", self.lin_key_heads, self.lin_value_heads)
            })?;
        let attn = AttnShape::from_counts(self.heads, self.kv_heads)
            .filter(|&s| self.head_dim == gb_cuda::attention::HEAD_DIM && gb_cuda::qsa::attend_q_heads(s).is_some())
            .ok_or_else(|| {
                format!("no attention build with a sparse path for {} query over {} KV heads", self.heads, self.kv_heads)
            })?;
        let heads = self.ngram_size.saturating_sub(1) * self.heads_per_ngram;
        let ple_row = if heads == 0 { 0 } else { self.ple_embed_dim / heads };
        if heads == 0 || ple_row * heads != self.ple_embed_dim || !gb_cuda::ple::ROWS_BUILT.contains(&ple_row) {
            return Err(format!("no n-gram row decode for ple_embed_dim {} in {heads} heads", self.ple_embed_dim));
        }
        // the window MoE's K chunks: Flash-Next's 10 at its width, and at 2,048 the count measured inside Qwen4-35B-A3B
        let moe_kc = [gb_cuda::fmoe::DEFAULT_KC, QWEN4_MOE_KC]
            .into_iter()
            .find(|&kc| gb_cuda::fmoe::kc_valid(self.hidden, kc))
            .ok_or_else(|| format!("no window MoE chunking for hidden_size {}", self.hidden))?;
        Ok(Geom { gdn, attn, ple_row, moe_kc })
    }

    /// Every size of this config the member's kernels do not implement, by name (empty: the pack runs).
    pub fn shape_problems(&self) -> Vec<String> {
        let q4 = self.member == Member::Qwen4Moe;
        let pick = |flash_next: usize, qwen4: usize| if q4 { qwen4 } else { flash_next };
        let mut bad = Vec::new();
        let mut want = |name: &str, got: usize, exp: usize| {
            if got != exp {
                bad.push(format!("{name} {got} (the kernels implement {exp})"));
            }
        };
        want("hidden_size", self.hidden, pick(2560, 2048));
        if q4 {
            want("vocab_size", self.vocab, 248_320);
        }
        want("num_attention_heads", self.heads, pick(24, 16));
        want("num_key_value_heads", self.kv_heads, 2);
        want("head_dim", self.head_dim, 256);
        want("rotary dims", self.rotary_dim, 64);
        want("linear_num_key_heads", self.lin_key_heads, 16);
        want("linear_num_value_heads", self.lin_value_heads, pick(48, 32));
        want("linear_key_head_dim", self.lin_key_dim, 128);
        want("linear_value_head_dim", self.lin_value_dim, 128);
        want("linear_conv_kernel_dim", self.lin_conv_kernel, 4);
        if q4 {
            want("num_experts", self.experts, 256);
            want("num_experts_per_tok", self.experts_per_tok, 8);
            want("moe_intermediate_size", self.moe_intermediate, 512);
            want("shared_expert_intermediate_size", self.shared_intermediate, 512);
        }
        want("hc_count", self.hc_streams, 4);
        if q4 {
            want("hc_lowrank", self.hc_lowrank, 256);
        }
        want("indexer_n_heads", self.indexer_heads, 4);
        want("indexer_head_dim", self.indexer_head_dim, 128);
        want("indexer_kv_heads", self.indexer_kv_heads, 1);
        want("indexer_budget", self.indexer_budget, 2048);
        want("indexer_compress_ratio", self.indexer_compress_ratio, 4);
        want("ngram_size", self.ngram_size, 3);
        if q4 {
            want("heads_per_ngram", self.heads_per_ngram, 8);
        }
        want("ple_conv_kernel_size", self.ple_conv_kernel, 4);
        want("ple_embed_dim", self.ple_embed_dim, self.hidden);
        want("ple_layer_ids (count)", self.ple_layer_ids.len(), 1);
        if q4 && self.mtp_layers > 1 {
            bad.push(format!("mtp_num_hidden_layers {} (the MTP head is one layer)", self.mtp_layers));
        }
        if self.layer_types.len() != self.layers {
            bad.push(format!("layer_types has {} entries for {} layers", self.layer_types.len(), self.layers));
        }
        if let Some(t) = self.layer_types.iter().find(|t| t.as_str() != "full_attention" && t.as_str() != "linear_attention") {
            bad.push(format!("layer type `{t}`"));
        }
        if self.ple_layer_ids.first().is_some_and(|&i| i == 0 || i > self.layers) {
            bad.push(format!("ple_layer_ids {:?} (the stage runs before decoder layer id - 1)", self.ple_layer_ids));
        }
        bad
    }

    /// The bring-up switch for a Qwen4 probe pack that has no n-gram table yet: `REXL3_BRINGUP_QWEN4_NO_NGRAM=1` runs the model with
    /// the n-gram stage SKIPPED (the stage's weights and the table are neither required nor loaded). That is not the model's
    /// function: it exists to compare the layers of a partial pack with the reference, and the boot says so. Call it after
    /// [`FlashNextConfig::check_shapes`]. Returns whether it applied.
    pub fn bringup_skip_ngram(&mut self) -> bool {
        if self.member != Member::Qwen4Moe
            || self.ple_layer_ids.is_empty()
            || std::env::var("REXL3_BRINGUP_QWEN4_NO_NGRAM").as_deref() != Ok("1")
        {
            return false;
        }
        eprintln!(
            "rexl3 level=warn event=bringup_no_ngram note=\"REXL3_BRINGUP_QWEN4_NO_NGRAM=1: the n-gram stage is skipped; this is not the model's function\""
        );
        self.ple_layer_ids.clear();
        true
    }

    /// The sizes the member's kernels are built for. Anything else is refused by name before a weight is read.
    pub fn check_shapes(&self) -> Result<(), String> {
        let bad = self.shape_problems();
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!("{} pack not supported: {}", self.member.name(), bad.join("; ")))
        }
    }
}

/// K chunks for Qwen4-35B-A3B's window MoE (H = 2048, 256 experts, top-8 + shared, expert width 512: MiniCPM-V-4.7's shape, measured
/// again inside this model). The whole model on a 4-bit pack, one GB10, depth 4,096, three runs a count (the ignored bench
/// `bench_prefill_and_decode` of tests/qwen4_moe_forward.rs with this constant changed):
///
/// | K chunks | 8-row verify window, ms | serial step, ms (runs 2 and 3) |
/// |---|---|---|
/// | 4 | 26.33 / 26.31 / 26.42 | 14.05 / 14.24 |
/// | 8 | 25.17 / 25.21 / 25.20 | 13.79 / 13.69 |
/// | 16 | 25.38 / 25.44 / 25.46 | 13.93 / 13.69 |
///
/// 8 is 4.4% ahead of 4 on the window (which repeats to 0.1%) and about 3% on a serial step; 16 is no better than 8.
pub const QWEN4_MOE_KC: usize = 8;

/// Which model of the Flash-Next recipe a config describes: the recipe is one engine, the members differ in widths, in the draft
/// that fits them and in what the draft reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Member {
    /// Qwen3.8-Flash-Next (hidden 2,560; and every config that does not say otherwise).
    #[default]
    FlashNext,
    /// Qwen4-35B-A3B (`model_type` `qwen4_moe`; hidden 2,048).
    Qwen4Moe,
}

/// What a DFlash2 draft reads as the tap of trunk layer `L`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapRead {
    /// The mean of the hyper-connection streams after layer `L` (`fn_mhc::hc_tap`).
    StreamMean,
    /// The hidden-wide read layer `L + 1`'s attention pre-mix makes of the streams after layer `L` (the layer's own input, copied).
    NextAttnMix,
}

impl Member {
    /// The member a `config.json` names.
    pub fn of(root: &Value) -> Self {
        match root.get("model_type").and_then(|v| v.as_str()) {
            Some("qwen4_moe") => Self::Qwen4Moe,
            _ => Self::FlashNext,
        }
    }
    pub const fn name(self) -> &'static str {
        match self {
            Self::FlashNext => "Qwen3.8-Flash-Next",
            Self::Qwen4Moe => "Qwen4-MoE",
        }
    }
    /// The DFlash2 draft geometry that fits the member.
    pub const fn draft_geom(self) -> &'static crate::draft::DraftGeom {
        match self {
            Self::FlashNext => &crate::draft::DraftGeom::FLASH_NEXT,
            Self::Qwen4Moe => &crate::draft::DraftGeom::QWEN4_MOE,
        }
    }
    /// What the member's draft was trained to read at a tap. Qwen4's reads the next layer's attention input: measured on the bf16
    /// reference with the published drafter, that read drafts 3.8 accepted tokens a block of 8 and the stream mean 2.7.
    pub const fn tap_read(self) -> TapRead {
        match self {
            Self::FlashNext => TapRead::StreamMean,
            Self::Qwen4Moe => TapRead::NextAttnMix,
        }
    }
}

/// The kernel builds one member of the Flash-Next recipe runs on ([`FlashNextConfig::geom`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geom {
    /// The gated delta net build (value heads per key head, conv channels, state slot sizes).
    pub gdn: GdnShape,
    /// The grouped-query attention build of the full-attention layers and the MTP layer, and of the sparse attention over it.
    pub attn: AttnShape,
    /// Elements of one n-gram table row (`ple_embed_dim / heads`).
    pub ple_row: usize,
    /// K chunks of the window MoE's gate/up pass (`fmoe::Shape::kc`: `hidden / 128` must be a multiple).
    pub moe_kc: usize,
}

impl Geom {
    /// Qwen3.8-Flash-Next: 48 value heads, 24 query over 2 KV heads, n-gram rows of 160 (the module defaults of the kernels).
    pub const FLASH_NEXT: Geom =
        Geom { gdn: GdnShape::Hv48, attn: AttnShape::Q24Kv2, ple_row: gb_cuda::ple::ROW, moe_kc: gb_cuda::fmoe::DEFAULT_KC };

    /// u16 words of one packed n-gram table row at `bits` bits a code.
    pub const fn ple_row_words(&self, bits: usize) -> usize {
        1 + self.ple_row * bits / 16
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub const FLASH_NEXT_CONFIG: &str = include_str!("../../../../../testdata/qwen_flash_next/config.json");

    fn real() -> FlashNextConfig {
        FlashNextConfig::from_json(&serde_json::from_str(FLASH_NEXT_CONFIG).unwrap()).unwrap()
    }

    #[test]
    fn the_real_config_parses_to_the_shapes_the_kernels_implement() {
        let c = real();
        assert_eq!((c.hidden, c.layers, c.vocab), (2560, 48, 248_320));
        assert_eq!((c.full_layers(), c.linear_layers()), (12, 36));
        assert_eq!((c.heads, c.kv_heads, c.head_dim, c.rotary_dim), (24, 2, 256, 64));
        assert_eq!(c.rope_theta, 1e7);
        assert_eq!((c.experts, c.experts_per_tok, c.moe_intermediate, c.shared_intermediate), (512, 10, 640, 640));
        assert_eq!((c.hc_streams, c.hc_lowrank), (4, 320));
        assert_eq!((c.indexer_heads, c.indexer_head_dim, c.indexer_budget, c.indexer_compress_ratio), (4, 128, 2048, 4));
        assert_eq!((c.ple_layer_ids.clone(), c.ngram_size, c.heads_per_ngram, c.ple_embed_dim), (vec![2], 3, 8, 2560));
        assert_eq!((c.eos_token_id, c.mtp_layers, c.quant_method.as_str()), (248_044, 1, "exl3"));
        assert_eq!(c.conv_channels(), 10_240);
        c.check_shapes().unwrap();
        assert_eq!(c.geom().unwrap(), Geom::FLASH_NEXT);
        assert_eq!(Geom::FLASH_NEXT.ple_row_words(5), super::super::inventory::ngram_row_words(5));
        // every fourth layer is full attention
        let specs = c.layer_specs();
        assert_eq!(specs.len(), 48);
        for (i, s) in specs.iter().enumerate() {
            assert_eq!(s.mixer, if i % 4 == 3 { Mixer::Gqa } else { Mixer::Gdn }, "layer {i}");
            assert_eq!((s.ffn, s.residual), (Ffn::Moe, Residual::Mhc { streams: 4 }));
        }
        assert_eq!(c.mtp_specs().len(), 1);
    }

    #[test]
    fn a_shape_the_kernels_do_not_implement_is_refused_by_name() {
        for (key, val, word) in [
            ("num_key_value_heads", serde_json::json!(4), "num_key_value_heads 4"),
            ("indexer_budget", serde_json::json!(4096), "indexer_budget 4096"),
            ("hc_count", serde_json::json!(2), "hc_count 2"),
            ("ngram_size", serde_json::json!(4), "ngram_size 4"),
        ] {
            let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
            v["text_config"][key] = val;
            let e = FlashNextConfig::from_json(&v).unwrap().check_shapes().unwrap_err();
            assert!(e.contains(word), "{key}: {e}");
        }
    }

    #[test]
    fn a_missing_shape_key_is_an_error_naming_it() {
        let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v["text_config"].as_object_mut().unwrap().remove("indexer_head_dim");
        let e = FlashNextConfig::from_json(&v).unwrap_err();
        assert!(e.contains("indexer_head_dim"), "{e}");
    }
}
