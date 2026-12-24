//! Nemotron 3.5 Decision 8B (`NemotronForDecision`, model type `ministral3`): checkpoint configuration parsing.
//!
//! The served checkpoint is a bidirectional Ministral3 text trunk: 34 dense decoder layers, 32 query heads over 8 KV
//! heads of 128 dimensions, YaRN RoPE, `use_cache: false` and `is_causal: false`. The decision protocol sidecar is
//! `decision.json`; `decision_template.jinja` is intentionally not parsed as a template program here: its exact output
//! is implemented and pinned in `prompt.rs`.

use gb_cuda::decision_glue::ActQuant;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// YaRN RoPE parameters as the checkpoint's `rope_parameters` object states them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YarnRope {
    pub theta: f64,
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub llama_4_scaling_beta: f64,
    pub mscale: f64,
    pub mscale_all_dim: f64,
}

impl YarnRope {
    fn from_json(root: &Value) -> Result<Self, String> {
        let obj = root
            .get("rope_parameters")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "config.json: rope_parameters is missing or not an object".to_string())?;
        let f = |k: &str| -> Result<f64, String> {
            obj.get(k)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| format!("config.json: rope_parameters.{k} is missing or not a number"))
        };
        let u = |k: &str| -> Result<usize, String> {
            obj.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: rope_parameters.{k} is missing or not an integer"))
        };
        match obj.get("rope_type").and_then(|v| v.as_str()) {
            Some("yarn") => {}
            other => return Err(format!("config.json: rope_parameters.rope_type {other:?}: only \"yarn\" is built")),
        }
        Ok(Self {
            theta: f("rope_theta")?,
            factor: f("factor")?,
            original_max_position_embeddings: u("original_max_position_embeddings")?,
            beta_fast: f("beta_fast")?,
            beta_slow: f("beta_slow")?,
            llama_4_scaling_beta: f("llama_4_scaling_beta")?,
            mscale: f("mscale")?,
            mscale_all_dim: f("mscale_all_dim")?,
        })
    }

    /// `0.1 * mscale * ln(scale) + 1`, the YaRN paper's Eq. 21.
    pub fn mscale_of(scale: f64, mscale: f64) -> f64 {
        if scale <= 1.0 {
            1.0
        } else {
            0.1 * mscale * scale.ln() + 1.0
        }
    }

    /// Transformers' YaRN attention factor: `yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, mscale_all_dim)`.
    pub fn attention_factor(&self) -> f64 {
        Self::mscale_of(self.factor, self.mscale) / Self::mscale_of(self.factor, self.mscale_all_dim)
    }

    /// The query gain of Llama-4-style scaling at an absolute position: `1 + beta ln(1 + floor(pos / original))`.
    pub fn llama_4_query_scale(&self, position: usize) -> f64 {
        1.0 + self.llama_4_scaling_beta * (1.0 + (position / self.original_max_position_embeddings) as f64).ln()
    }
}

/// The checkpoint's mixed ModelOpt quantization map. Tensor names are the checkpoint names without the `.weight`
/// suffix, exactly as `quantization_config.quantized_layers` keys them.
#[derive(Clone, Debug, PartialEq)]
pub struct MixedQuantization {
    pub quant_method: String,
    pub quant_algo: String,
    pub layers: BTreeMap<String, QuantizedProjection>,
    pub ignore: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizedProjection {
    Fp8,
    Nvfp4 { group_size: usize },
}

impl MixedQuantization {
    fn from_json(root: &Value) -> Result<Option<Self>, String> {
        let Some(q) = root.get("quantization_config") else {
            return Ok(None);
        };
        // An EXL3 pack's quantization block is the pack writer's facts, not a per-projection ModelOpt map.
        if q.get("quant_method").and_then(|v| v.as_str()) == Some("exl3") {
            return Ok(None);
        }
        let text = |k: &str| -> Result<String, String> {
            q.get(k)
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| format!("config.json: quantization_config.{k} is missing"))
        };
        let mut layers = BTreeMap::new();
        let entries = q
            .get("quantized_layers")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "config.json: quantization_config.quantized_layers is missing or not an object".to_string())?;
        for (name, spec) in entries {
            let algo = spec
                .get("quant_algo")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("config.json: quantized layer {name}: quant_algo is missing"))?;
            let parsed = match algo {
                "FP8" => QuantizedProjection::Fp8,
                "NVFP4" => QuantizedProjection::Nvfp4 {
                    group_size: spec
                        .get("group_size")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize)
                        .ok_or_else(|| format!("config.json: quantized layer {name}: NVFP4 group_size is missing"))?,
                },
                other => return Err(format!("config.json: quantized layer {name}: quant_algo {other:?} is not built")),
            };
            layers.insert(name.clone(), parsed);
        }
        let ignore = q
            .get("ignore")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        Ok(Some(Self { quant_method: text("quant_method")?, quant_algo: text("quant_algo")?, layers, ignore }))
    }
}

/// The activation quantizer of one linear in an EXL3 pack (`quantization_config.decision_activation`).
///
/// The source checkpoint's per-projection scale tensors are not carried into the pack. This sidecar-shaped metadata is
/// therefore the only place the server can learn whether the trained projection used FP8 or NVFP4 activation
/// quantization, and under which static input scale. `lm_head` is present too and must be `plain`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionActivation {
    pub projections: BTreeMap<String, ActQuant>,
}

impl DecisionActivation {
    fn from_json(root: &Value) -> Result<Option<Self>, String> {
        let Some(q) = root.get("quantization_config") else {
            return Ok(None);
        };
        if q.get("quant_method").and_then(|v| v.as_str()) != Some("exl3") {
            return Ok(None);
        }
        let da = q
            .get("decision_activation")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "config.json: quantization_config.decision_activation is missing or not an object".to_string())?;
        if da.get("version").and_then(|v| v.as_u64()) != Some(1) {
            return Err("config.json: quantization_config.decision_activation.version is not 1".into());
        }
        let entries = da
            .get("projections")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "config.json: decision_activation.projections is missing or not an object".to_string())?;
        let mut projections = BTreeMap::new();
        for (name, spec) in entries {
            let spec = spec.as_object().ok_or_else(|| format!("config.json: decision_activation.{name} is not an object"))?;
            let mode = spec
                .get("mode")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("config.json: decision_activation.{name}.mode is missing"))?;
            let input_scale = |input_scale: f64| -> Result<f32, String> {
                if !input_scale.is_finite() || input_scale <= 0.0 {
                    return Err(format!("config.json: decision_activation.{name}.input_scale must be positive and finite"));
                }
                Ok(input_scale as f32)
            };
            let act = match mode {
                "plain" => ActQuant::Plain,
                "fp8" => ActQuant::Fp8 {
                    input_scale: input_scale(spec.get("input_scale").and_then(|v| v.as_f64()).unwrap_or(f64::NAN))?,
                },
                "nvfp4" => ActQuant::Nvfp4 {
                    input_scale: input_scale(spec.get("input_scale").and_then(|v| v.as_f64()).unwrap_or(f64::NAN))?,
                },
                other => {
                    return Err(format!("config.json: decision_activation.{name}.mode {other:?} is not plain, fp8 or nvfp4"))
                }
            };
            act.validate().map_err(|e| format!("config.json: decision_activation.{name}: {e}"))?;
            projections.insert(name.clone(), act);
        }
        Ok(Some(Self { projections }))
    }

    /// Every trunk projection and the untied head, no more and no less; the head is never activation-quantized.
    fn check_complete(&self, layers: usize) -> Result<(), String> {
        let mut want = std::collections::BTreeSet::new();
        want.insert("lm_head".to_string());
        for layer in 0..layers {
            for suffix in super::weights::PROJECTIONS {
                want.insert(format!("model.layers.{layer}.{suffix}"));
            }
        }
        for name in &want {
            if !self.projections.contains_key(name) {
                return Err(format!("config.json: decision_activation is missing {name}"));
            }
        }
        if self.projections.get("lm_head") != Some(&ActQuant::Plain) {
            return Err("config.json: decision_activation.lm_head must be plain".into());
        }
        if let Some(name) = self.projections.keys().find(|n| !want.contains(*n)) {
            return Err(format!("config.json: decision_activation.{name} is not a linear the model reads"));
        }
        Ok(())
    }
}

/// Everything the family needs out of `config.json` before the weights are read.
#[derive(Clone, Debug, PartialEq)]
pub struct NemotronDecisionConfig {
    pub hidden: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    pub model_max_length: usize,
    pub mask_token_id: u32,
    pub state_end_token_id: Option<u32>,
    pub rope: YarnRope,
    pub quantization: Option<MixedQuantization>,
    /// The activation quantizers of an EXL3 pack (`None` for a dense-source checkpoint).
    pub decision_activation: Option<DecisionActivation>,
    /// Whether this directory is an EXL3 pack (`quantization_config.quant_method == "exl3"`). `quantization` is the
    /// ModelOpt source map otherwise; both are `None` for a BF16 checkpoint.
    pub exl3: bool,
}

impl NemotronDecisionConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        Self::from_json(&root)
    }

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
        let b = |k: &str| -> Result<bool, String> {
            root.get(k).and_then(|v| v.as_bool()).ok_or_else(|| format!("config.json: {k} is missing or not a boolean"))
        };
        let cfg = Self {
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            intermediate: u("intermediate_size")?,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            vocab: u("vocab_size")?,
            rms_norm_eps: f("rms_norm_eps")?,
            max_position_embeddings: u("max_position_embeddings")?,
            model_max_length: u("model_max_length")?,
            mask_token_id: u("mask_token_id")? as u32,
            state_end_token_id: root.get("state_end_token_id").and_then(|v| v.as_u64()).map(|v| v as u32),
            rope: YarnRope::from_json(root)?,
            quantization: MixedQuantization::from_json(root)?,
            decision_activation: DecisionActivation::from_json(root)?,
            exl3: root.get("quantization_config").and_then(|q| q.get("quant_method")).and_then(|v| v.as_str()) == Some("exl3"),
        };
        if cfg.exl3 {
            let da = cfg
                .decision_activation
                .as_ref()
                .ok_or_else(|| "config.json: an EXL3 decision pack needs quantization_config.decision_activation".to_string())?;
            da.check_complete(cfg.layers)?;
        } else if cfg.decision_activation.is_some() {
            return Err("config.json: decision_activation is only valid in an EXL3 pack".into());
        }
        if b("is_causal")? {
            return Err("config.json: is_causal true: Nemotron Decision requires bidirectional attention".into());
        }
        if b("use_cache")? {
            return Err("config.json: use_cache true: Nemotron Decision is prefill-only".into());
        }
        if b("attention_bias")? || b("mlp_bias")? {
            return Err("config.json: attention_bias/mlp_bias true: only bias-free projections are built".into());
        }
        if root.get("hidden_act").and_then(|v| v.as_str()) != Some("silu") {
            return Err("config.json: hidden_act is not \"silu\"".into());
        }
        if root.get("tie_word_embeddings").and_then(|v| v.as_bool()) != Some(false) {
            return Err("config.json: tie_word_embeddings true: the decision head is untied".into());
        }
        Ok(cfg)
    }

    /// Refuse shapes other than the checkpoint/kernel geometry, naming every mismatch.
    pub fn check_shapes(&self) -> Result<(), String> {
        let mut errs = Vec::new();
        let want = |name: &str, got: usize, expected: usize, errs: &mut Vec<String>| {
            if got != expected {
                errs.push(format!("{name} {got}: only {expected} is built"));
            }
        };
        want("num_hidden_layers", self.layers, 34, &mut errs);
        want("hidden_size", self.hidden, 4096, &mut errs);
        want("intermediate_size", self.intermediate, 14336, &mut errs);
        want("num_attention_heads", self.heads, 32, &mut errs);
        want("num_key_value_heads", self.kv_heads, 8, &mut errs);
        want("head_dim", self.head_dim, 128, &mut errs);
        want("vocab_size", self.vocab, 131072, &mut errs);
        want("max_position_embeddings", self.max_position_embeddings, 262144, &mut errs);
        want("model_max_length", self.model_max_length, 131073, &mut errs);
        if self.mask_token_id != 100 {
            errs.push(format!("mask_token_id {}: only 100 is the decision readout", self.mask_token_id));
        }
        if self.state_end_token_id != Some(101) {
            errs.push(format!("state_end_token_id {:?}: only 101 is the trained state separator", self.state_end_token_id));
        }
        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs.join("; "))
        }
    }

    /// One trunk layer; every layer has the same bidirectional GQA mixer and dense SiLU MLP.
    pub fn layer_specs(&self) -> Vec<crate::family::LayerSpec> {
        (0..self.layers)
            .map(|_| crate::family::LayerSpec {
                mixer: crate::family::Mixer::Gqa,
                ffn: crate::family::Ffn::Dense,
                residual: crate::family::Residual::Plain,
            })
            .collect()
    }
}

/// Label sets, temperatures and request limits of `decision.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionMetadata {
    pub choice_labels: Vec<String>,
    pub score_labels: Vec<String>,
    pub noul_labels: [String; 2],
    pub noul_options: [String; 2],
    pub choice_temperature: f64,
    pub score_temperature: f64,
    pub noul_temperature: f64,
    pub max_candidates_per_read: usize,
    pub max_questions: usize,
    pub max_input_tokens: usize,
    pub state_end_token_id: u32,
    pub readout_token_id: u32,
    pub default_layout: crate::families::nemotron_decision::mask::DecisionLayout,
}

impl DecisionMetadata {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("decision.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("decision.json: {e}"))?;
        Self::from_json(&root)
    }

    pub fn from_json(root: &Value) -> Result<Self, String> {
        let labels =
            root.get("labels").and_then(|v| v.as_object()).ok_or_else(|| "decision.json: labels is missing".to_string())?;
        let list = |kind: &str| -> Result<Vec<String>, String> {
            let out: Vec<String> = labels
                .get(kind)
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("decision.json: labels.{kind} is missing or not a list"))?
                .iter()
                .map(|v| v.as_str().map(str::to_string).ok_or_else(|| format!("decision.json: labels.{kind} holds a non-string")))
                .collect::<Result<_, _>>()?;
            if out.len() < 2
                || out.iter().any(String::is_empty)
                || out.iter().collect::<std::collections::BTreeSet<_>>().len() != out.len()
            {
                return Err(format!("decision.json: labels.{kind} must be distinct nonempty labels"));
            }
            Ok(out)
        };
        let temperature = |kind: &str| -> Result<f64, String> {
            let t = root.get("temperature").and_then(|v| v.get(kind)).and_then(|v| v.as_f64()).unwrap_or(1.0);
            if !t.is_finite() || t <= 0.0 {
                return Err(format!("decision.json: temperature.{kind} must be finite and positive"));
            }
            Ok(t)
        };
        let u = |k: &str| -> Result<usize, String> {
            root.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| format!("decision.json: {k} is missing or not an integer"))
        };
        let choice_labels = list("choice")?;
        let score_labels = list("score")?;
        let noul = list("noul")?;
        if noul.len() != 2 {
            return Err("decision.json: labels.noul must have exactly two labels".into());
        }
        let options: Vec<String> = root
            .get("noul_options")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "decision.json: noul_options is missing".to_string())?
            .iter()
            .map(|v| v.as_str().map(str::to_string).ok_or_else(|| "decision.json: noul_options holds a non-string".to_string()))
            .collect::<Result<_, _>>()?;
        if options != ["false", "true"] {
            return Err("decision.json: noul_options must be [\"false\", \"true\"] in that order".into());
        }
        let max_candidates_per_read = u("max_candidates_per_read")?;
        let max_questions = u("max_questions")?;
        let max_input_tokens = u("max_input_tokens")?;
        if max_candidates_per_read < 2 || max_questions == 0 || max_input_tokens == 0 {
            return Err(
                "decision.json: max_questions/max_input_tokens must be positive and max_candidates_per_read at least 2".into()
            );
        }
        let layout = match root.get("decision_attention_layout").and_then(|v| v.as_str()).unwrap_or("state_sees_own_question") {
            "state_sees_own_question" => crate::families::nemotron_decision::mask::DecisionLayout::StateSeesOwnQuestion,
            "state_sees_no_questions" => crate::families::nemotron_decision::mask::DecisionLayout::StateSeesNoQuestions,
            other => return Err(format!("decision.json: decision_attention_layout {other:?} is not supported")),
        };
        Ok(Self {
            choice_labels,
            score_labels,
            noul_labels: [noul[0].clone(), noul[1].clone()],
            noul_options: [options[0].clone(), options[1].clone()],
            choice_temperature: temperature("choice")?,
            score_temperature: temperature("score")?,
            noul_temperature: temperature("noul")?,
            max_candidates_per_read,
            max_questions,
            max_input_tokens,
            state_end_token_id: u("state_end_token_id")? as u32,
            readout_token_id: u("readout_token_id")? as u32,
            default_layout: layout,
        })
    }

    pub fn labels(&self, kind: &str) -> Option<&[String]> {
        match kind {
            "choice" => Some(&self.choice_labels),
            "score" => Some(&self.score_labels),
            "noul" => Some(&self.noul_labels),
            _ => None,
        }
    }

    pub fn temperature(&self, kind: &str) -> f64 {
        match kind {
            "choice" => self.choice_temperature,
            "score" => self.score_temperature,
            "noul" => self.noul_temperature,
            _ => 1.0,
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// The reference checkpoint's decision sidecar, compacted but field-for-field identical in what the parser reads.
    pub const DECISION_JSON_MINIMAL: &str = r#"{
      "labels": {"choice": ["A", "B", "C", "KA", "KB"], "score": ["A", "B", "C", "KA", "KB"], "noul": ["A", "B"]},
      "temperature": {"choice": 1.0, "score": 1.0, "noul": 1.0},
      "noul_options": ["false", "true"],
      "max_candidates_per_read": 1024,
      "max_questions": 512,
      "max_input_tokens": 131072,
      "state_end_token_id": 101,
      "readout_token_id": 100,
      "decision_attention_layout": "state_sees_own_question"
    }"#;

    /// The reference checkpoint's model config values (without the 600-line quantization target list).
    pub const CONFIG_JSON_MINIMAL: &str = r#"{
      "architectures": ["NemotronForDecision"],
      "attention_bias": false,
      "attention_dropout": 0.0,
      "bos_token_id": 1,
      "eos_token_id": 11,
      "head_dim": 128,
      "hidden_act": "silu",
      "hidden_size": 4096,
      "intermediate_size": 14336,
      "mask_token_id": 100,
      "max_position_embeddings": 262144,
      "model_max_length": 131073,
      "mlp_bias": false,
      "model_type": "ministral3",
      "num_attention_heads": 32,
      "num_hidden_layers": 34,
      "num_key_value_heads": 8,
      "rms_norm_eps": 1e-05,
      "rope_parameters": {
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 16.0,
        "llama_4_scaling_beta": 0.1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 16384,
        "rope_theta": 5000000.0,
        "rope_type": "yarn"
      },
      "tie_word_embeddings": false,
      "use_cache": false,
      "vocab_size": 131072,
      "is_causal": false,
      "state_end_token_id": 101,
      "quantization_config": {
        "quant_algo": "MIXED_PRECISION",
        "quant_method": "modelopt",
        "quantized_layers": {
          "model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"},
          "model.layers.0.mlp.gate_proj": {"quant_algo": "NVFP4", "group_size": 16}
        },
        "ignore": ["lm_head", "model.embed_tokens"]
      }
    }"#;

    /// The published checkpoint's own `config.json` and `decision.json` (`testdata/nemotron_decision/README.md`).
    pub const REFERENCE_CONFIG_JSON: &str = include_str!("../../../../../testdata/nemotron_decision/config.json");
    pub const REFERENCE_DECISION_JSON: &str = include_str!("../../../../../testdata/nemotron_decision/decision.json");

    pub fn reference_config() -> NemotronDecisionConfig {
        let c = NemotronDecisionConfig::from_json(&serde_json::from_str(REFERENCE_CONFIG_JSON).unwrap()).unwrap();
        c.check_shapes().unwrap();
        c
    }

    pub fn reference_metadata() -> DecisionMetadata {
        DecisionMetadata::from_json(&serde_json::from_str(REFERENCE_DECISION_JSON).unwrap()).unwrap()
    }

    #[test]
    fn the_published_config_json_parses_to_the_served_geometry_and_its_238_quantized_projections() {
        let c = reference_config();
        assert_eq!((c.layers, c.hidden, c.intermediate, c.heads, c.kv_heads, c.head_dim), (34, 4096, 14336, 32, 8, 128));
        assert_eq!((c.vocab, c.max_position_embeddings, c.model_max_length), (131072, 262144, 131073));
        assert_eq!((c.mask_token_id, c.state_end_token_id, c.rms_norm_eps), (100, Some(101), 1e-5));
        assert_eq!(
            c.rope,
            YarnRope {
                theta: 5_000_000.0,
                factor: 16.0,
                original_max_position_embeddings: 16384,
                beta_fast: 32.0,
                beta_slow: 1.0,
                llama_4_scaling_beta: 0.1,
                mscale: 1.0,
                mscale_all_dim: 1.0,
            }
        );
        let q = c.quantization.as_ref().unwrap();
        assert_eq!((q.quant_method.as_str(), q.quant_algo.as_str()), ("modelopt", "MIXED_PRECISION"));
        assert_eq!(q.ignore, vec!["lm_head", "model.embed_tokens"]);
        assert_eq!(q.layers.len(), 34 * 7);
        let nvfp4 = q.layers.values().filter(|a| **a == QuantizedProjection::Nvfp4 { group_size: 16 }).count();
        let fp8 = q.layers.values().filter(|a| **a == QuantizedProjection::Fp8).count();
        assert_eq!((nvfp4, fp8), (139, 99), "the model card's 139 NVFP4 and 99 FP8 decoder projections");
        // the minimal fixture the other tests use states the same model
        let minimal = NemotronDecisionConfig::from_json(&serde_json::from_str(CONFIG_JSON_MINIMAL).unwrap()).unwrap();
        assert_eq!(NemotronDecisionConfig { quantization: None, ..minimal }, NemotronDecisionConfig { quantization: None, ..c });
    }

    #[test]
    fn the_published_decision_json_parses_to_its_labels_limits_and_tokens() {
        let m = reference_metadata();
        assert_eq!((m.choice_labels.len(), m.score_labels.len()), (256, 256));
        assert_eq!(m.choice_labels, m.score_labels);
        assert_eq!((m.choice_labels[0].as_str(), m.choice_labels[25].as_str(), m.choice_labels[26].as_str()), ("A", "Z", "a"));
        assert_eq!(
            (m.choice_labels[61].as_str(), m.choice_labels[62].as_str(), m.choice_labels[255].as_str()),
            ("9", "AA", "KB")
        );
        assert_eq!(m.noul_labels, ["A", "B"]);
        assert_eq!(m.noul_options, ["false", "true"]);
        assert_eq!((m.choice_temperature, m.score_temperature, m.noul_temperature), (1.0, 1.0, 1.0));
        assert_eq!((m.max_candidates_per_read, m.max_questions, m.max_input_tokens), (1024, 512, 131072));
        assert_eq!((m.state_end_token_id, m.readout_token_id), (101, 100));
        assert_eq!(m.default_layout, crate::families::nemotron_decision::mask::DecisionLayout::StateSeesOwnQuestion);
        // the sidecar and config.json name the same two tokens
        let c = reference_config();
        assert_eq!((m.readout_token_id, Some(m.state_end_token_id)), (c.mask_token_id, c.state_end_token_id));
        // the minimal fixture is the same sidecar with a short label list
        let minimal = DecisionMetadata::from_json(&serde_json::from_str(DECISION_JSON_MINIMAL).unwrap()).unwrap();
        assert_eq!((minimal.max_candidates_per_read, minimal.max_questions, minimal.max_input_tokens), (1024, 512, 131072));
    }

    #[test]
    fn the_reference_config_parses_and_checks_the_exact_decision_geometry() {
        let root: Value = serde_json::from_str(CONFIG_JSON_MINIMAL).unwrap();
        let c = NemotronDecisionConfig::from_json(&root).unwrap();
        c.check_shapes().unwrap();
        assert_eq!((c.layers, c.hidden, c.intermediate, c.heads, c.kv_heads, c.head_dim), (34, 4096, 14336, 32, 8, 128));
        assert_eq!((c.vocab, c.max_position_embeddings, c.model_max_length), (131072, 262144, 131073));
        assert_eq!(c.rope.theta, 5_000_000.0);
        assert_eq!(c.rope.factor, 16.0);
        assert_eq!(c.rope.original_max_position_embeddings, 16384);
        assert_eq!(c.rope.attention_factor(), 1.0);
        assert_eq!(c.quantization.as_ref().unwrap().quant_method, "modelopt");
        assert_eq!(
            c.quantization.as_ref().unwrap().layers["model.layers.0.mlp.gate_proj"],
            QuantizedProjection::Nvfp4 { group_size: 16 }
        );
    }

    #[test]
    fn causal_or_cached_configs_are_refused_before_weights_are_read() {
        let mut root: Value = serde_json::from_str(CONFIG_JSON_MINIMAL).unwrap();
        root["is_causal"] = json_true();
        assert!(NemotronDecisionConfig::from_json(&root).unwrap_err().contains("is_causal"));
        let mut root: Value = serde_json::from_str(CONFIG_JSON_MINIMAL).unwrap();
        root["use_cache"] = json_true();
        assert!(NemotronDecisionConfig::from_json(&root).unwrap_err().contains("use_cache"));
    }

    fn json_true() -> Value {
        Value::Bool(true)
    }

    #[test]
    fn decision_metadata_validates_labels_temperatures_limits_and_layout() {
        let root: Value = serde_json::from_str(DECISION_JSON_MINIMAL).unwrap();
        let m = DecisionMetadata::from_json(&root).unwrap();
        assert_eq!(m.choice_labels.last().map(String::as_str), Some("KB"));
        assert_eq!(m.noul_labels, ["A", "B"]);
        assert_eq!(m.noul_options, ["false", "true"]);
        assert_eq!((m.max_candidates_per_read, m.max_questions, m.max_input_tokens), (1024, 512, 131072));
        assert_eq!((m.state_end_token_id, m.readout_token_id), (101, 100));
        assert_eq!(m.default_layout, crate::families::nemotron_decision::mask::DecisionLayout::StateSeesOwnQuestion);

        let mut bad = root.clone();
        bad["noul_options"] = serde_json::json!(["true", "false"]);
        assert!(DecisionMetadata::from_json(&bad).unwrap_err().contains("noul_options"));
        let mut bad = root.clone();
        bad["decision_attention_layout"] = serde_json::json!("state_sees_all_questions");
        assert!(DecisionMetadata::from_json(&bad).unwrap_err().contains("decision_attention_layout"));
    }

    #[test]
    fn llama_4_query_scaling_steps_at_original_context_boundaries() {
        let root: Value = serde_json::from_str(CONFIG_JSON_MINIMAL).unwrap();
        let c = NemotronDecisionConfig::from_json(&root).unwrap();
        assert_eq!(c.rope.llama_4_query_scale(0), 1.0);
        assert_eq!(c.rope.llama_4_query_scale(16383), 1.0);
        assert!((c.rope.llama_4_query_scale(16384) - (1.0 + 0.1 * 2.0f64.ln())).abs() < 1e-12);
        assert!((c.rope.llama_4_query_scale(32768) - (1.0 + 0.1 * 3.0f64.ln())).abs() < 1e-12);
    }
}
