//! MiniCPM5-15B-A2.5B (`MiniCPM5MoEForCausalLM`, model type `minicpm5_moe`): the family, built end to end — probe,
//! inventory, weight binding, kernels, the serial forward, the pure-KV prefix cache, the backend and the serving
//! engine. The components M2..M7 proved are in `BUILT_COMPONENTS`:
//!
//! * `attention_q32kv2_h128`: dense causal grouped-query attention at 32 query heads over 2 KV heads of 128 (the built
//!   `attention.cu` shapes are head dim 256; the q16kv2/QSA path is the Flash-Next sparse attention and the MLA/KDA
//!   families have their own);
//! * `gated_attention_gate`: the per-head sigmoid gate read from the second half of each head's rows in the query
//!   projection (`q_gate_proj`, the checkpoint's `q_proj`), multiplied onto the attention output before `o_proj`;
//! * `router_sigmoid_top16`: the DeepSeek-style noaux-TC router at 160 experts, top-16, one group, weights
//!   renormalised over their sum (+1e-20) and scaled by 3.66, logits in fp32 (the built `moe_noaux_tc` is DeepSeek's
//!   own geometry; this one's flags and sizes are the reference's);
//! * `moe_experts_160x512`: routed experts at 160 x (2048 -> 512 -> 2048) with the shared expert of 512;
//! * `rope_524k_theta5e6`: full-head-dim RoPE tables for 524,288 positions at theta 5e6;
//! * `forward_minicpm5_moe`: the serial forward, prefill, windows and engine at this model's shapes;
//! * `dspark_drafter_minicpm5`: the external DSpark drafter (`openbmb/MiniCPM5-15B-A2.5B-DSpark`: 5 layers, 32 query
//!   / 2 KV heads of 128, hidden 2048, block 7, taps [1, 7, 13, 19, 25] of 28, Markov rank 256, confidence head, mask
//!   token 5), its context K and V riding in the target's page ids so the prefix cache shares and restores them. The
//!   `dspark_drafter` of MiniCPM-V-4.7 is the same pipeline at another geometry (8 query heads over 2 of 256, block 15);
//!   what the component certifies here is this family's wiring of it ([`dspark`], [`spec`]).
//!
//! The chat template is `<|im_start|>` framing with `<think>` blocks and the attribute-style tool call
//! (`<function name="..."><param name="...">`); its format module is `server::formats::minicpm5`.

pub mod alloc;
pub mod backend;
pub mod boot;
pub mod config;
pub mod device;
pub mod dspark;
pub mod engine;
pub mod inventory;
pub mod memory;
pub mod model;
pub mod prefix;
pub mod spec;
pub mod state;
pub mod weights;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, MemorySource, ModelFamily};
use crate::memory::MemoryOptions;
use config::MiniCpm5MoeConfig;
use gb_engine::ServeEngine;
use gb_sched::{MemoryError, MemoryProfile};
use serde_json::Value;
use std::path::Path;

/// Everything a MiniCPM5-MoE engine runs on. The shared built ones are the EXL3 linear, the dense MLP and the plain
/// residual; the unbuilt ones are this model's own geometry.
pub const REQUIRED: &[&str] = &[
    "exl3_linear",
    "dense_mlp",
    "plain_residual",
    "attention_q32kv2_h128",
    "gated_attention_gate",
    "router_sigmoid_top16",
    "moe_experts_160x512",
    "rope_524k_theta5e6",
    "forward_minicpm5_moe",
];

pub struct MiniCpm5MoeFamily;

impl ModelFamily for MiniCpm5MoeFamily {
    fn id(&self) -> &'static str {
        "minicpm5_moe"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["MiniCPM5MoEForCausalLM", "MiniCPM5MoeForCausalLM"]
    }
    fn model_types(&self) -> &'static [&'static str] {
        &["minicpm5_moe"]
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let root = read_config(dir)?;
        crate::family::require_exl3(&root)?;
        let cfg = MiniCpm5MoeConfig::from_json(&root).map_err(FamilyError::Config)?;
        cfg.check_shapes().map_err(FamilyError::Config)?;
        Ok(FamilyPlan {
            family: self.id(),
            dir: dir.to_path_buf(),
            layers: cfg.layer_specs(),
            mtp_layers: cfg.mtp_specs(),
            memory: Box::new(MiniCpm5MoeMemorySource(cfg)),
            vision: None,
            chat_format: "minicpm5",
            drafters: vec!["dspark", "copy"],
            required_components: REQUIRED.to_vec(),
        })
    }

    fn pack_layout(&self, config: &Value) -> Option<Result<crate::pack_layout::PackLayout, String>> {
        Some(MiniCpm5MoeConfig::from_json(config).and_then(|c| c.check_geometry().map(|()| inventory::layout(&c))))
    }

    /// `--prefix-cache on/auto/MiB` (`prefix.rs`, `backend.rs`): the pure-KV cache, page reference counting plus the
    /// restore-side copy-on-write of a partial trailing page, bound to the pack's fingerprint and the pinned GEMM.
    fn prefix_cache(&self) -> bool {
        true
    }

    /// `--prefix-cache pool` (`boot::plan_boot` in pool mode, `Backend::prefix_pool_room`): entries keep the KV pool's
    /// idle pages, the pool planner carves its write-ahead reserve, and the engine evicts against the room the backend
    /// reports. The shared pool planner is single-sequence, so pool mode serves one slot.
    fn prefix_cache_in_pool(&self) -> bool {
        true
    }

    /// `--window-rows` sizes the engine's verify window cap inside the row-invariant 1..=64 the forward test proves
    /// (`boot::check_boot_options` refuses 0 and anything over `forward::WINDOW_ROWS`; the scratch is allocated at the
    /// full width either way, so only the engine's row budget moves).
    fn window_rows_adjustable(&self) -> bool {
        true
    }

    /// `--kv-tokens` sizes the shared KV pool (`boot::plan_boot` reads `ServeOptions::kv_tokens` through
    /// `requested_kv_tokens_for_window`); a family that left this false would refuse the flag the planner already honours.
    fn kv_tokens_adjustable(&self) -> bool {
        true
    }

    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("MiniCPM5-MoE engine"));
        }
        Ok(Box::new(engine::build_engine(ctx.options)?))
    }
}

fn read_config(dir: &Path) -> Result<Value, FamilyError> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| FamilyError::Config(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| FamilyError::Config(format!("config.json: {e}")))
}

/// The memory model of a MiniCPM5-MoE pack, ready to be evaluated at any serving settings.
pub struct MiniCpm5MoeMemorySource(pub MiniCpm5MoeConfig);

impl MemorySource for MiniCpm5MoeMemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        memory::memory_profile(&self.0, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::config::tests::{source_config, MINICPM5_CONFIG};
    use super::*;
    use crate::family::{Ffn, Mixer, Registry, Residual};

    fn dir_with(name: &str, cfg: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-minicpm5-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        dir
    }

    #[test]
    fn the_registry_sends_a_minicpm5_pack_here_and_the_plan_names_what_is_missing() {
        let dir = dir_with("probe", MINICPM5_CONFIG);
        let (fam, plan) = Registry::global().probe(&dir).unwrap();
        assert_eq!((fam.id(), plan.family), ("minicpm5_moe", "minicpm5_moe"));
        assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (28, 0));
        assert!(plan.layers.iter().all(|l| l.mixer == Mixer::Gqa && l.residual == Residual::Plain));
        assert_eq!(plan.layers.iter().filter(|l| l.ffn == Ffn::Dense).count(), 1);
        assert_eq!(plan.layers.iter().filter(|l| l.ffn == Ffn::Moe).count(), 27);
        assert_eq!(plan.layers[0].ffn, Ffn::Dense);
        assert!(plan.layers[1..].iter().all(|l| l.ffn == Ffn::Moe));
        assert_eq!((plan.chat_format, plan.drafters.clone()), ("minicpm5", vec!["dspark", "copy"]));
        assert!(plan.vision.is_none());
        // every component is built now: the plan is complete, and build() attempts the real engine load (which fails
        // cleanly here because the temp dir holds a config and no shards)
        assert_eq!(plan.missing_components(), Vec::<&str>::new());
        assert!(fam.prefix_cache() && fam.prefix_cache_in_pool() && fam.window_rows_adjustable());
        let p = plan.memory_profile(&MemoryOptions::serving_defaults()).unwrap();
        assert_eq!(p.family(), "minicpm5_moe");
        assert_eq!(p.kv_bytes_per_token(), 28_672);
        let e = MiniCpm5MoeFamily.build(plan, &BuildCtx { options: &crate::serve::ServeOptions::new(dir.clone()) });
        let e = match e {
            Err(e) => e.to_string(),
            Ok(_) => panic!("built an engine from a dir with no shards"),
        };
        assert!(e.contains("config.json") || e.contains("model.safetensors") || e.contains("shard") || e.contains("pack"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_old_checkpoint_spelling_and_the_model_type_both_route_here() {
        // the checkpoint's own config names `MiniCPM5MoEForCausalLM` (old capitalisation); transformers rewrites it,
        // and this family accepts both spellings, plus the model_type when `architectures` is absent
        let mut v: Value = serde_json::from_str(MINICPM5_CONFIG).unwrap();
        v["architectures"] = serde_json::json!(["MiniCPM5MoeForCausalLM"]);
        let dir = dir_with("caps", &v.to_string());
        assert_eq!(Registry::global().probe(&dir).unwrap().0.id(), "minicpm5_moe");
        let mut v: Value = serde_json::from_str(MINICPM5_CONFIG).unwrap();
        v.as_object_mut().unwrap().remove("architectures");
        std::fs::write(dir.join("config.json"), v.to_string()).unwrap();
        assert_eq!(Registry::global().probe(&dir).unwrap().0.id(), "minicpm5_moe");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_non_exl3_or_misshapen_pack_is_refused_at_the_probe() {
        let dir = dir_with("refusals", MINICPM5_CONFIG);
        // the bf16 source checkpoint is not a pack this engine serves
        let src = source_config();
        std::fs::write(dir.join("config.json"), src.to_string()).unwrap();
        let e = MiniCpm5MoeFamily.probe(&dir).err().unwrap();
        assert!(format!("{e}").contains("EXL3"), "{e}");
        // a geometry the kernels are not built for is refused by name
        let mut v: Value = serde_json::from_str(MINICPM5_CONFIG).unwrap();
        v["num_experts_per_tok"] = serde_json::json!(8);
        std::fs::write(dir.join("config.json"), v.to_string()).unwrap();
        let e = MiniCpm5MoeFamily.probe(&dir).err().unwrap();
        assert!(format!("{e}").contains("num_experts_per_tok 8"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn family_build_and_capabilities_enforce_the_262144_context_cap() {
        let dir = dir_with("ctx-cap", MINICPM5_CONFIG);
        // The real checkpoint config (max_position_embeddings: 524288) probes cleanly and reports the 262,144 cap.
        let caps = crate::capabilities::for_pack(&dir).unwrap();
        assert_eq!(caps.family, "minicpm5_moe");
        let mem = caps.memory.as_ref().unwrap().as_ref().unwrap();
        assert_eq!(mem["at"]["max_context"], 262_144);
        assert!(caps.shape_rules.iter().any(|r| r.contains("262,144")));

        // Requesting --max-model-len > 262,144 is refused immediately with the verified context-cap error.
        for bad in [262_145usize, 524_288] {
            let (_, plan) = Registry::global().probe(&dir).unwrap();
            let mut o = crate::serve::ServeOptions::new(dir.clone());
            o.max_model_len = bad;
            let e = match MiniCpm5MoeFamily.build(plan, &BuildCtx { options: &o }) {
                Err(e) => e.to_string(),
                Ok(_) => panic!("expected refusal for max_model_len={bad}"),
            };
            assert!(e.contains("--max-model-len") && e.contains("262144") && e.contains("context cap"), "bad={bad}: {e}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
