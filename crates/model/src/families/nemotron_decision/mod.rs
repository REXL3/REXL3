//! Nemotron 3.5 Decision 8B (`NemotronForDecision`, `ministral3`): a bidirectional, prefill-only decision model.
//!
//! The checkpoint answers typed questions about a state in one forward pass: no token is generated, the answer is read
//! from the logits of the option labels at a readout token. This family is everything between the checkpoint and
//! `gb_engine`'s decision read (`Engine::decision_score_submit`):
//!
//! | module | what it is |
//! | --- | --- |
//! | [`config`] | `config.json` and `decision.json` |
//! | [`pyjson`], [`prompt`] | the trained prompt: Python's `json.dumps` bytes, the template's frames, request text kept from becoming control tokens |
//! | [`mask`] | the two attention layouts as key ranges, the packed positions, the grouping of questions into reads |
//! | [`readout`] | label tokens and the softmax over them |
//! | [`yarn`] | the YaRN tables and the Llama-4 query gain |
//! | [`weights`] | the checkpoint's layout, checked as a closed world, and the FP8 / NVFP4 / BF16 loader |
//! | [`trunk`] | the forward, written once over nine operations, and its CPU reference (`HostOps`) |
//! | [`device`] | the same operations as CUDA launches (`CudaOps`) |
//! | [`backend`], [`engine`] | the `gb_engine::Backend` and the boot |
//!
//! # What is proven where
//!
//! Everything that runs on the CPU is tested on the CPU, against the published checkpoint's own files where there is
//! one (`testdata/nemotron_decision/`) and against the reference implementation's rules where there is code
//! (`decision_utils.py` of the BF16 repository, Transformers' `decision` module and `modeling_ministral3.py`, vLLM's
//! activation quantizers): the protocol, the loader, and the whole forward as its CPU reference through the real
//! backend and the real engine.
//!
//! What runs on the GPU is experimental until a maintainer GB10 run records the gate on this head.
//! `crates/cuda/tests/decision_kernels.rs` is the host-twin comparison for the three device kernels. A development
//! GB10 run of that file reported 6/6, and an EXL3 pack of this family exists, but those numbers are not a gate on
//! this public head and the 131,072-token window has not been recorded here. One decision read is capped at 32,768
//! rows (`backend::DECISION_READ_ROW_CAP`) so it fits the default 1,800 s prefill budget; a faster attention kernel
//! can raise that cap. All five `REQUIRED` names therefore stay out of `family::BUILT_COMPONENTS`; a default boot
//! needs `REXL3_ALLOW_UNGATED_COMPONENTS=1`.

pub mod backend;
pub mod config;
pub mod device;
pub mod engine;
pub mod inventory;
pub mod mask;
pub mod memory;
pub mod prompt;
pub mod pyjson;
pub mod readout;
pub mod trunk;
pub mod weights;
pub mod yarn;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, MemorySource, ModelFamily};
use crate::memory::MemoryOptions;
use config::{DecisionMetadata, NemotronDecisionConfig};
use gb_engine::ServeEngine;
use gb_sched::{MemoryError, MemoryProfile};
use serde_json::Value;
use std::path::Path;

pub const ARCH: &str = "NemotronForDecision";
pub const MODEL_TYPE: &str = "ministral3";

/// The decision protocol: the sidecars, the trained prompt, the attention layouts, the label readout. CPU code, tested
/// against the checkpoint's files and the reference preparation.
pub const PROTOCOL: &str = "nemotron_decision_protocol";
/// The ModelOpt mixed FP8 / NVFP4 (and BF16) checkpoint: the closed-world layout check against the published header and
/// the exact decoders. CPU code; the device half is an upload of the decoded bytes.
pub const LOADER: &str = "modelopt_fp8_nvfp4_loader";
/// `csrc/decision_attn.cu`: the two-range bidirectional attention kernel, gated by `decision_kernels`.
pub const ATTENTION: &str = "bidirectional_attention_q32kv8_h128";
/// `csrc/decision_rope.cu`: rotate-half RoPE with the YaRN tables and the Llama-4 gain, gated by `decision_kernels`.
pub const ROPE: &str = "yarn_rope_llama4_scaling";
/// The prefill on the device: `csrc/decision_glue.cu`, the tensor-core GEMM at this model's shapes and `device::CudaOps`
/// around them, gated by `decision_kernels` and `verify_parity.py`.
pub const PREFILL_ENGINE: &str = "decision_prefill_engine";

/// What the family needs, CPU components first.
pub const REQUIRED: &[&str] = &[PROTOCOL, LOADER, ATTENTION, ROPE, PREFILL_ENGINE];
/// The components that run on the GPU. They stay out of `family::BUILT_COMPONENTS` until a maintainer gate.
pub const DEVICE_COMPONENTS: &[&str] = &[ATTENTION, ROPE, PREFILL_ENGINE];

pub struct NemotronDecisionFamily;

impl ModelFamily for NemotronDecisionFamily {
    fn id(&self) -> &'static str {
        "nemotron_decision"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &[ARCH]
    }
    fn model_types(&self) -> &'static [&'static str] {
        &[MODEL_TYPE]
    }

    /// The read pool is sized by `--kv-tokens` (`engine::plan_for`).
    fn kv_tokens_adjustable(&self) -> bool {
        true
    }

    /// A decision checkpoint is not an autoregressive chat model and cannot use prefix-cache reuse across independently
    /// masked bidirectional reads.
    fn prefix_cache(&self) -> bool {
        false
    }

    /// This family's checkpoints are not EXL3 packs: the published one is NVIDIA ModelOpt mixed FP8 / NVFP4, and its
    /// `config.json` says `quant_method: modelopt`, which the registry's shared EXL3 check refuses for every other
    /// family. The family therefore answers for its own format: [`probe`](Self::probe) accepts a ModelOpt
    /// `MIXED_PRECISION` map of FP8 and NVFP4 projections (or no quantization at all, the BF16 release) and refuses
    /// anything else by name, and `build` checks every tensor against that map before a byte of weights is read
    /// (`weights::plan_weights`).
    fn quantization_from_tensors(&self) -> bool {
        true
    }

    fn pack_layout(&self, config: &Value) -> Option<Result<crate::pack_layout::PackLayout, String>> {
        Some(NemotronDecisionConfig::from_json(config).and_then(|mut cfg| {
            // The pack writer asks for the layout of a source checkpoint too; its quantization map is not the pack's.
            cfg.exl3 = true;
            cfg.check_shapes().map(|_| inventory::layout(&cfg))
        }))
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let root = read_config(dir)?;
        let cfg = NemotronDecisionConfig::from_json(&root).map_err(FamilyError::Config)?;
        cfg.check_shapes().map_err(FamilyError::Config)?;
        if !cfg.exl3 {
            if let Some(quant) = &cfg.quantization {
                weights::validate_mixed_quantization(&cfg, quant)
                    .map_err(|e| FamilyError::Config(format!("config.json: {e}")))?;
            }
        }
        trunk::Geometry::of(&cfg).check().map_err(FamilyError::Config)?;
        let meta = DecisionMetadata::from_dir(dir).map_err(FamilyError::Config)?;
        if meta.readout_token_id != cfg.mask_token_id || Some(meta.state_end_token_id) != cfg.state_end_token_id {
            return Err(FamilyError::Config(format!(
                "decision.json tokens readout {} / state-end {} do not match config.json readout {} / state-end {:?}",
                meta.readout_token_id, meta.state_end_token_id, cfg.mask_token_id, cfg.state_end_token_id
            )));
        }
        Ok(FamilyPlan {
            family: self.id(),
            dir: dir.to_path_buf(),
            layers: cfg.layer_specs(),
            mtp_layers: Vec::new(),
            memory: Box::new(NemotronDecisionMemorySource(cfg)),
            vision: None,
            // The decision endpoint tokenizes the checkpoint-owned protocol prompt directly; there is no chat template
            // or speculative decode path.
            chat_format: "nemotron_decision",
            drafters: Vec::new(),
            required_components: REQUIRED.to_vec(),
        })
    }

    /// Start the engine (`engine::build`). The five `REQUIRED` names stay out of `BUILT_COMPONENTS` until a
    /// maintainer GB10 gate, so a default boot is refused by name. `REXL3_ALLOW_UNGATED_COMPONENTS=1` is the
    /// bring-up override (`serve::ungated_override`).
    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() && std::env::var("REXL3_ALLOW_UNGATED_COMPONENTS").as_deref() != Ok("1") {
            return Err(plan.not_built("Nemotron 3.5 Decision engine"));
        }
        engine::build(&plan, ctx.options)
    }
}

fn read_config(dir: &Path) -> Result<Value, FamilyError> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| FamilyError::Config(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| FamilyError::Config(format!("config.json: {e}")))
}

pub struct NemotronDecisionMemorySource(pub NemotronDecisionConfig);

impl MemorySource for NemotronDecisionMemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        memory::memory_profile(&self.0, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::config::tests::{CONFIG_JSON_MINIMAL, DECISION_JSON_MINIMAL, REFERENCE_CONFIG_JSON, REFERENCE_DECISION_JSON};
    use super::*;
    use crate::family::{Registry, BUILT_COMPONENTS};

    fn dir_with(name: &str, cfg: &str, decision: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-nemotron-decision-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        std::fs::write(dir.join("decision.json"), decision).unwrap();
        dir
    }

    #[test]
    fn the_registry_probes_the_published_checkpoints_files() {
        let dir = dir_with("probe", REFERENCE_CONFIG_JSON, REFERENCE_DECISION_JSON);
        // a ModelOpt config, which the shared EXL3 check refuses for every other family, reaches this one
        let (fam, plan) = Registry::global().probe(&dir).unwrap();
        assert_eq!((fam.id(), plan.family), ("nemotron_decision", "nemotron_decision"));
        assert!(fam.quantization_from_tensors() && !fam.prefix_cache());
        assert_eq!(plan.layers.len(), 34);
        assert!(plan.mtp_layers.is_empty() && plan.drafters.is_empty() && plan.vision.is_none());
        assert_eq!(plan.chat_format, "nemotron_decision");
        assert_eq!(plan.required_components, REQUIRED.to_vec());
        let profile = plan.memory_profile(&MemoryOptions::serving_defaults()).unwrap();
        assert_eq!(profile.family(), "nemotron_decision");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The family lands experimental: none of the five `REQUIRED` names is in `BUILT_COMPONENTS`, so a probe
    /// reports them missing and a default boot needs `REXL3_ALLOW_UNGATED_COMPONENTS=1`.
    #[test]
    fn nemotron_decision_components_stay_ungated() {
        assert!(REQUIRED.iter().all(|c| !BUILT_COMPONENTS.contains(c)));
        assert!(DEVICE_COMPONENTS.iter().all(|c| REQUIRED.contains(c) && !BUILT_COMPONENTS.contains(c)));
        let dir = dir_with("gate", CONFIG_JSON_MINIMAL, DECISION_JSON_MINIMAL);
        let (_, plan) = Registry::global().probe(&dir).unwrap();
        assert_eq!(plan.missing_components(), REQUIRED);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mismatched_sidecar_tokens_are_refused_at_the_probe() {
        let mut decision: Value = serde_json::from_str(DECISION_JSON_MINIMAL).unwrap();
        decision["readout_token_id"] = serde_json::json!(99);
        let dir = dir_with("tokens", CONFIG_JSON_MINIMAL, &decision.to_string());
        let e = match Registry::global().probe(&dir) {
            Ok(_) => panic!("mismatched decision tokens unexpectedly probed"),
            Err(e) => e,
        };
        assert!(format!("{e:?}").contains("do not match"), "{e:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A complete `decision_activation` block as the pack writer emits it: every trunk projection and the head.
    fn decision_activation_json() -> Value {
        let mut projections = serde_json::Map::new();
        projections.insert("lm_head".into(), serde_json::json!({"mode": "plain"}));
        for layer in 0..34 {
            for suffix in super::weights::PROJECTIONS {
                projections.insert(
                    format!("model.layers.{layer}.{suffix}"),
                    serde_json::json!({"mode": if layer % 2 == 0 { "fp8" } else { "nvfp4" }, "input_scale": 0.5}),
                );
            }
        }
        serde_json::json!({"version": 1, "projections": projections})
    }

    #[test]
    fn a_quantization_this_family_does_not_load_is_refused_at_the_probe_by_name() {
        let probe = |name: &str, edit: &dyn Fn(&mut Value)| -> String {
            let mut cfg: Value = serde_json::from_str(CONFIG_JSON_MINIMAL).unwrap();
            edit(&mut cfg);
            let dir = dir_with(name, &cfg.to_string(), DECISION_JSON_MINIMAL);
            let r = match Registry::global().probe(&dir) {
                Ok(_) => "probed".to_string(),
                Err(e) => e.to_string(),
            };
            std::fs::remove_dir_all(dir).unwrap();
            r
        };
        // an EXL3 pack probes now that the EXL3 loader is built — but only with its activation metadata complete
        let e = probe("exl3meta", &|c| {
            c["quantization_config"] =
                serde_json::json!({"quant_method": "exl3", "decision_activation": decision_activation_json()});
        });
        assert_eq!(e, "probed", "{e}");
        let e = probe("exl3", &|c| c["quantization_config"]["quant_method"] = serde_json::json!("exl3"));
        assert!(e.contains("decision_activation"), "{e}");
        // the metadata is validated: a quantized head, a missing projection, an unknown name are each refused by name
        let e = probe("exl3head", &|c| {
            let mut da = decision_activation_json();
            da["projections"]["lm_head"] = serde_json::json!({"mode": "fp8", "input_scale": 1.0});
            c["quantization_config"] = serde_json::json!({"quant_method": "exl3", "decision_activation": da});
        });
        assert!(e.contains("lm_head must be plain"), "{e}");
        let e = probe("exl3missing", &|c| {
            let mut da = decision_activation_json();
            da["projections"].as_object_mut().unwrap().remove("model.layers.3.self_attn.o_proj");
            c["quantization_config"] = serde_json::json!({"quant_method": "exl3", "decision_activation": da});
        });
        assert!(e.contains("missing model.layers.3.self_attn.o_proj"), "{e}");
        let e = probe("exl3extra", &|c| {
            let mut da = decision_activation_json();
            da["projections"]["model.layers.0.self_attn.rotary_emb"] = serde_json::json!({"mode": "plain"});
            c["quantization_config"] = serde_json::json!({"quant_method": "exl3", "decision_activation": da});
        });
        assert!(e.contains("rotary_emb") && e.contains("not a linear the model reads"), "{e}");
        let e = probe("exl3badmode", &|c| {
            let mut da = decision_activation_json();
            da["projections"]["model.layers.0.self_attn.q_proj"] = serde_json::json!({"mode": "int8"});
            c["quantization_config"] = serde_json::json!({"quant_method": "exl3", "decision_activation": da});
        });
        assert!(e.contains("int8") && e.contains("not plain, fp8 or nvfp4"), "{e}");
        let e = probe("algo", &|c| {
            c["quantization_config"]["quantized_layers"]["model.layers.0.self_attn.q_proj"]["quant_algo"] =
                serde_json::json!("INT8")
        });
        assert!(e.contains("INT8"), "{e}");
        let e = probe("layer", &|c| {
            c["quantization_config"]["quantized_layers"]["model.layers.40.mlp.up_proj"] = serde_json::json!({"quant_algo": "FP8"})
        });
        assert!(e.contains("layer 40 is outside 34 layers"), "{e}");
        // the BF16 release has no quantization_config at all: it probes
        let e = probe("bf16", &|c| {
            c.as_object_mut().unwrap().remove("quantization_config");
        });
        assert_eq!(e, "probed");
    }
}
