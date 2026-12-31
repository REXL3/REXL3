//! MiniCPM5-15B-A2.5B (`MiniCPM5MoEForCausalLM`, model type `minicpm5_moe`): configuration parsing and the shape checks
//! that refuse a pack the kernels were not built for, before any weight is read.
//!
//! The model, as far as the engine is concerned: 28 decoder layers of plain-residual grouped-query attention (32 query
//! heads over 2 KV heads of 128, full RoPE at theta 5e6, no q/k norm) whose output is multiplied by a sigmoid gate read
//! from the query projection (`use_gated_attention`; `q_proj` is `[2 x 32 x 128, 2048]`, each head's 256 rows a 128-wide
//! query followed by its 128-wide gate — the reference's `q_gate_proj`, renamed on load from the checkpoint's
//! `q_proj`). Layer 0 is a dense SwiGLU MLP of 8,192; layers 1-27 are a 160-expert top-16 MoE (expert intermediate 512,
//! one shared expert of 512) behind a DeepSeek-style sigmoid router with a zero `e_score_correction_bias`, a single
//! group (`n_group`/`topk_group` 1), top-k weights renormalised over their sum (+1e-20) and scaled by
//! `routed_scaling_factor` 3.66. Final RMSNorm (eps 1e-6, T5-style: fp32 variance, cast back, then the weight), lm_head
//! untied, vocab 130,560, checkpoint `max_position_embeddings` 524,288 with runtime context capped at 262,144 tokens
//! (verified NIAH recall ceiling). No MTP layer and no vision tower; an external DSpark drafter
//! (`openbmb/MiniCPM5-15B-A2.5B-DSpark`, 5 layers of 32 query over 2 KV heads of 128, block 7) is the targeted one.
//!
//! Every fact here was read from the checkpoint's `config.json` (openbmb/MiniCPM5-15B-A2.5B, revision 060a3266) and the
//! reference implementation (`transformers` `minicpm5_moe`).

use crate::family::{Ffn, LayerSpec, Mixer, Residual};
use serde_json::Value;

/// The reference's defaults for keys the checkpoint omits (DeepSeek-V3 router fields the template carries).
pub const DEFAULT_GROUPS: usize = 1;
pub const DEFAULT_TOPK_GROUP: usize = 1;

/// Verified runtime context ceiling for MiniCPM5-MoE. The `openbmb/MiniCPM5-15B-A2.5B` checkpoint declares
/// `max_position_embeddings = 524_288`, so checkpoints with `524_288` still load cleanly, while serving and memory
/// planning refuse requests above this verified 262,144-token NIAH recall ceiling.
pub const MAX_SUPPORTED_CONTEXT: usize = 262_144;

#[derive(Clone, Debug, PartialEq)]
pub struct MiniCpm5MoeConfig {
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    // attention
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub gated_attention: bool,
    // FFN
    pub dense_intermediate: usize,
    pub moe_intermediate: usize,
    pub experts: usize,
    pub experts_per_tok: usize,
    pub shared_experts: usize,
    pub first_k_dense: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub norm_topk_prob: bool,
    pub route_scale: f64,
    pub hidden_act: String,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub quant_method: String,
}

impl MiniCpm5MoeConfig {
    pub fn from_dir(dir: &std::path::Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        Self::from_json(&root)
    }

    /// Every shape is read from the config; a missing key is an error naming it. The router fields the checkpoint
    /// omits (`n_group`, `topk_group`, `norm_topk_prob`) take the reference's defaults.
    pub fn from_json(root: &Value) -> Result<Self, String> {
        let u = |k: &str| -> Result<usize, String> {
            root.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: {k} is missing or not an integer"))
        };
        let f = |k: &str| -> Result<f64, String> {
            root.get(k).and_then(|v| v.as_f64()).ok_or_else(|| format!("config.json: {k} is missing or not a number"))
        };
        let b = |k: &str, default: bool| -> Result<bool, String> {
            match root.get(k) {
                None => Ok(default),
                Some(v) => v.as_bool().ok_or_else(|| format!("config.json: {k} is not a boolean")),
            }
        };
        let token = |k: &str| -> Result<Option<u32>, String> {
            match root.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .map(Some)
                    .ok_or_else(|| format!("config.json: {k} is not a token id")),
            }
        };
        let eos_token_ids = match root.get("eos_token_id") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|x| u32::try_from(x).ok())
                        .ok_or_else(|| "config.json: eos_token_id holds a non-token id".to_string())
                })
                .collect::<Result<_, _>>()?,
            Some(v) => v
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .map(|x| vec![x])
                .ok_or_else(|| "config.json: eos_token_id is not a token id".to_string())?,
        };
        if let Some(scaling) = root.get("rope_scaling").filter(|v| !v.is_null()) {
            return Err(format!(
                "config.json: rope_scaling {scaling} is not supported (the MiniCPM5-MoE kernels implement plain RoPE only)"
            ));
        }
        let hidden_act = root
            .get("hidden_act")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "config.json: hidden_act is missing or not a string".to_string())?
            .to_string();
        let quant_method = root
            .get("quantization_config")
            .and_then(|q| q.get("quant_method"))
            .and_then(|v| v.as_str())
            .unwrap_or("none")
            .to_string();
        Ok(Self {
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            vocab: u("vocab_size")?,
            rms_norm_eps: f("rms_norm_eps")?,
            rope_theta: f("rope_theta")?,
            max_position_embeddings: u("max_position_embeddings")?,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            gated_attention: b("use_gated_attention", true)?,
            dense_intermediate: u("intermediate_size")?,
            moe_intermediate: u("moe_intermediate_size")?,
            experts: u("n_routed_experts")?,
            experts_per_tok: u("num_experts_per_tok")?,
            shared_experts: u("n_shared_experts")?,
            first_k_dense: u("first_k_dense_replace")?,
            n_group: match root.get("n_group") {
                None => DEFAULT_GROUPS,
                Some(v) => v.as_u64().map(|x| x as usize).ok_or("config.json: n_group is not an integer")?,
            },
            topk_group: match root.get("topk_group") {
                None => DEFAULT_TOPK_GROUP,
                Some(v) => v.as_u64().map(|x| x as usize).ok_or("config.json: topk_group is not an integer")?,
            },
            norm_topk_prob: b("norm_topk_prob", true)?,
            route_scale: f("routed_scaling_factor")?,
            hidden_act,
            tie_word_embeddings: b("tie_word_embeddings", false)?,
            bos_token_id: token("bos_token_id")?,
            eos_token_ids,
            pad_token_id: token("pad_token_id")?,
            quant_method,
        })
    }

    /// The trunk's layer recipe: every layer is plain-residual grouped-query attention; layers below
    /// `first_k_dense_replace` are dense SwiGLU MLPs, the rest are the routed MoE.
    pub fn layer_specs(&self) -> Vec<LayerSpec> {
        (0..self.layers)
            .map(|i| LayerSpec {
                mixer: Mixer::Gqa,
                ffn: if i < self.first_k_dense { Ffn::Dense } else { Ffn::Moe },
                residual: Residual::Plain,
            })
            .collect()
    }

    /// No MTP layers in the checkpoint: its drafter is the external DSpark model.
    pub fn mtp_specs(&self) -> Vec<LayerSpec> {
        Vec::new()
    }

    /// Rotary dimension: full head dim (no `partial_rotary_factor` in this model).
    pub fn rotary_dim(&self) -> usize {
        self.head_dim
    }

    /// Width of the query projection rows: query (heads x head_dim) and its gate, interleaved per head by the
    /// reference's `q_gate_proj` view (`[heads, 2 x head_dim]`, chunked in two).
    pub fn q_gate_rows(&self) -> usize {
        if self.gated_attention {
            2 * self.heads * self.head_dim
        } else {
            self.heads * self.head_dim
        }
    }

    /// Layer indices that run the routed MoE.
    pub fn moe_layers(&self) -> Vec<usize> {
        (self.first_k_dense..self.layers).collect()
    }

    /// Shared-expert intermediate width (`n_shared_experts` widths of `moe_intermediate_size`).
    pub fn shared_intermediate(&self) -> usize {
        self.shared_experts * self.moe_intermediate
    }

    /// Reject a config whose geometry the kernels are not built for, naming every problem. Unlike [`Self::check_shapes`],
    /// this does not require an EXL3 quantization marker, so the pack-layout exporter can read a source checkpoint's config.
    pub fn check_geometry(&self) -> Result<(), String> {
        let mut bad = Vec::new();
        let mut want = |name: &str, got: usize, exp: usize| {
            if got != exp {
                bad.push(format!("{name} {got} (the kernels implement {exp})"));
            }
        };
        want("hidden_size", self.hidden, 2048);
        want("num_hidden_layers", self.layers, 28);
        want("vocab_size", self.vocab, 130_560);
        want("num_attention_heads", self.heads, 32);
        want("num_key_value_heads", self.kv_heads, 2);
        want("head_dim", self.head_dim, 128);
        want("intermediate_size", self.dense_intermediate, 8192);
        want("moe_intermediate_size", self.moe_intermediate, 512);
        want("n_routed_experts", self.experts, 160);
        want("num_experts_per_tok", self.experts_per_tok, 16);
        want("n_shared_experts", self.shared_experts, 1);
        want("first_k_dense_replace", self.first_k_dense, 1);
        want("n_group", self.n_group, 1);
        want("topk_group", self.topk_group, 1);
        want("max_position_embeddings", self.max_position_embeddings, 524_288);
        if (self.rms_norm_eps - 1e-6).abs() > 1e-12 {
            bad.push(format!("rms_norm_eps {}: only 1e-6 is built", self.rms_norm_eps));
        }
        if (self.rope_theta - 5_000_000.0).abs() > 1e-6 {
            bad.push(format!("rope_theta {}: only 5,000,000 is built", self.rope_theta));
        }
        if (self.route_scale - 3.66).abs() > 1e-9 {
            bad.push(format!("routed_scaling_factor {}: only 3.66 is built", self.route_scale));
        }
        if !self.norm_topk_prob {
            bad.push("norm_topk_prob false: the router kernel renormalises the top-k weights".into());
        }
        if !self.gated_attention {
            bad.push("use_gated_attention false: every MiniCPM5-MoE checkpoint gates its attention output".into());
        }
        if self.hidden_act != "silu" {
            bad.push(format!("hidden_act {:?}: only silu is built", self.hidden_act));
        }
        if self.tie_word_embeddings {
            bad.push("tie_word_embeddings true: the pack keeps lm_head untied".into());
        }
        if self.vocab % 128 != 0 {
            bad.push(format!("vocab_size {} is not a multiple of 128 (EXL3 pads the head to 128)", self.vocab));
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!("MiniCPM5-MoE pack not supported: {}", bad.join("; ")))
        }
    }

    /// Reject a config whose shapes the kernels are not built for, or which is not an EXL3 pack, naming every problem.
    pub fn check_shapes(&self) -> Result<(), String> {
        self.check_geometry()?;
        if self.quant_method != "exl3" {
            Err(format!(
                "MiniCPM5-MoE pack not supported: quantization_config.quant_method {}: not an EXL3 pack",
                self.quant_method
            ))
        } else {
            Ok(())
        }
    }

    /// Effective runtime context ceiling: capped at [`MAX_SUPPORTED_CONTEXT`] even though the checkpoint declares
    /// `max_position_embeddings = 524_288`.
    pub fn max_supported_context(&self) -> usize {
        self.max_position_embeddings.min(MAX_SUPPORTED_CONTEXT)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// openbmb/MiniCPM5-15B-A2.5B's `config.json` (revision 060a3266) as a pack carries it: with a `quantization_config`.
    pub const MINICPM5_CONFIG: &str = include_str!("../../../../../testdata/minicpm5_moe/config.json");

    /// The checkpoint's own config: no `quantization_config`.
    pub fn source_config() -> Value {
        let mut v: Value = serde_json::from_str(MINICPM5_CONFIG).unwrap();
        v.as_object_mut().unwrap().remove("quantization_config");
        v
    }

    pub fn real() -> MiniCpm5MoeConfig {
        MiniCpm5MoeConfig::from_json(&serde_json::from_str(MINICPM5_CONFIG).unwrap()).unwrap()
    }

    #[test]
    fn the_real_config_parses_to_the_shapes_the_kernels_implement() {
        let c = real();
        assert_eq!((c.hidden, c.layers, c.vocab), (2048, 28, 130_560));
        assert_eq!((c.heads, c.kv_heads, c.head_dim, c.rotary_dim()), (32, 2, 128, 128));
        assert_eq!((c.rope_theta, c.max_position_embeddings), (5_000_000.0, 524_288));
        assert_eq!((c.experts, c.experts_per_tok, c.moe_intermediate, c.shared_experts), (160, 16, 512, 1));
        assert_eq!((c.dense_intermediate, c.first_k_dense, c.shared_intermediate()), (8192, 1, 512));
        assert_eq!((c.n_group, c.topk_group, c.norm_topk_prob, c.route_scale), (1, 1, true, 3.66));
        assert_eq!((c.bos_token_id, c.eos_token_ids.clone(), c.pad_token_id), (Some(0), vec![1, 130_073], Some(1)));
        assert_eq!((c.gated_attention, c.tie_word_embeddings, c.hidden_act.as_str()), (true, false, "silu"));
        assert_eq!(c.quant_method, "exl3");
        assert_eq!(MiniCpm5MoeConfig::from_json(&source_config()).unwrap().quant_method, "none");
        assert_eq!(c.q_gate_rows(), 8192);
        c.check_shapes().unwrap();
        // layer 0 dense, layers 1-27 MoE; every layer plain-residual Gqa; no MTP layers
        for (i, s) in c.layer_specs().iter().enumerate() {
            assert_eq!(s.mixer, Mixer::Gqa, "layer {i}");
            assert_eq!(s.ffn, if i == 0 { Ffn::Dense } else { Ffn::Moe }, "layer {i}");
            assert_eq!(s.residual, Residual::Plain, "layer {i}");
        }
        assert_eq!(c.layer_specs().len(), 28);
        assert_eq!(c.moe_layers(), (1..28).collect::<Vec<_>>());
        assert!(c.mtp_specs().is_empty());
    }

    #[test]
    fn wrong_shapes_are_refused_by_name() {
        for (patch, needle) in [
            (serde_json::json!({"num_key_value_heads": 4}), "num_key_value_heads 4"),
            (serde_json::json!({"hidden_size": 4096}), "hidden_size 4096"),
            (serde_json::json!({"head_dim": 256}), "head_dim 256"),
            (serde_json::json!({"n_routed_experts": 128}), "n_routed_experts 128"),
            (serde_json::json!({"num_experts_per_tok": 8}), "num_experts_per_tok 8"),
            (serde_json::json!({"n_shared_experts": 2}), "n_shared_experts 2"),
            (serde_json::json!({"n_group": 8}), "n_group 8"),
            (serde_json::json!({"topk_group": 4}), "topk_group 4"),
            (serde_json::json!({"norm_topk_prob": false}), "norm_topk_prob false"),
            (serde_json::json!({"routed_scaling_factor": 1.0}), "routed_scaling_factor 1"),
            (serde_json::json!({"rope_theta": 10000.0}), "rope_theta 10000"),
            (serde_json::json!({"max_position_embeddings": 262144}), "max_position_embeddings 262144"),
            (serde_json::json!({"vocab_size": 130561}), "vocab_size 130561"),
            (serde_json::json!({"tie_word_embeddings": true}), "tie_word_embeddings true"),
            (serde_json::json!({"use_gated_attention": false}), "use_gated_attention false"),
            (serde_json::json!({"hidden_act": "gelu"}), "hidden_act \"gelu\""),
            (serde_json::json!({"first_k_dense_replace": 2}), "first_k_dense_replace 2"),
            (serde_json::json!({"quantization_config": {"quant_method": "gguf"}}), "not an EXL3 pack"),
        ] {
            let mut v: Value = serde_json::from_str(MINICPM5_CONFIG).unwrap();
            for (k, val) in patch.as_object().unwrap() {
                v[k] = val.clone();
            }
            let e = MiniCpm5MoeConfig::from_json(&v).and_then(|c| c.check_shapes()).unwrap_err();
            assert!(e.contains(needle), "refusal {e:?} does not name {needle:?}");
        }
    }

    #[test]
    fn the_router_fields_the_checkpoint_omits_take_the_reference_defaults() {
        let src = source_config();
        for k in ["n_group", "topk_group", "norm_topk_prob"] {
            assert!(src.get(k).is_none(), "the source checkpoint does not carry {k}");
        }
        // absent keys are the default (the pack carries them once the quantizer writes them)
        let mut v: Value = serde_json::from_str(MINICPM5_CONFIG).unwrap();
        for k in ["n_group", "topk_group", "norm_topk_prob"] {
            v.as_object_mut().unwrap().remove(k);
        }
        let c = MiniCpm5MoeConfig::from_json(&v).unwrap();
        assert_eq!((c.n_group, c.topk_group, c.norm_topk_prob), (DEFAULT_GROUPS, DEFAULT_TOPK_GROUP, true));
        c.check_shapes().unwrap();
    }

    #[test]
    fn a_missing_key_is_an_error_naming_it() {
        for key in ["hidden_size", "head_dim", "routed_scaling_factor", "first_k_dense_replace", "rope_theta"] {
            let mut v = source_config();
            v.as_object_mut().unwrap().remove(key);
            let e = MiniCpm5MoeConfig::from_json(&v).err().unwrap();
            assert!(e.contains(key), "{key}: {e}");
        }
    }

    #[test]
    fn rope_scaling_must_be_null_or_absent() {
        // Explicit null succeeds.
        let mut v: Value = serde_json::from_str(MINICPM5_CONFIG).unwrap();
        v["rope_scaling"] = Value::Null;
        MiniCpm5MoeConfig::from_json(&v).and_then(|c| c.check_shapes()).unwrap();

        // Omitted key succeeds.
        v.as_object_mut().unwrap().remove("rope_scaling");
        MiniCpm5MoeConfig::from_json(&v).and_then(|c| c.check_shapes()).unwrap();

        // Any non-null value is explicitly refused.
        for bad in [
            serde_json::json!({"rope_type": "yarn", "factor": 2.0}),
            serde_json::json!({"type": "linear", "factor": 4.0}),
            serde_json::json!({}),
            serde_json::json!("linear"),
        ] {
            let mut v: Value = serde_json::from_str(MINICPM5_CONFIG).unwrap();
            v["rope_scaling"] = bad;
            let e = MiniCpm5MoeConfig::from_json(&v).unwrap_err();
            assert!(e.contains("rope_scaling"), "refusal {e:?} does not name rope_scaling");
        }
    }

    #[test]
    fn real_config_loads_and_caps_supported_context_at_262144() {
        let c = real();
        assert_eq!(c.max_position_embeddings, 524_288);
        c.check_shapes().unwrap();
        assert_eq!(MAX_SUPPORTED_CONTEXT, 262_144);
        assert_eq!(c.max_supported_context(), 262_144);

        let src = MiniCpm5MoeConfig::from_json(&source_config()).unwrap();
        assert_eq!(src.max_position_embeddings, 524_288);
        src.check_geometry().unwrap();
        assert_eq!(src.max_supported_context(), 262_144);
    }
}
