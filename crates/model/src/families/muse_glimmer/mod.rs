//! Muse-Glimmer-1.5-30B (`MuseGlimmerForConditionalGeneration` / `MuseGlimmerForCausalLM`, `model_type = "muse_glimmer"`):
//! the REXL3 family, its plan and its engine.
//!
//! * [`ModelFamily::probe`] reads and validates `config.json` ([`config::MuseGlimmerConfig::from_dir`]) and the main shards'
//!   safetensors headers against the 417-group / 210-plain-tensor recipe ([`inventory::read_main`] +
//!   [`inventory::check_main_shards`]). The EXL3 format is proven from the tensors, so a pack whose config carries no
//!   `quantization_config` is still served when its tensors are EXL3 groups matching the recipe; an explicit EXL3
//!   `quantization_config` is checked too (method `exl3`, codebook `mul1`).
//! * The memory model ([`memory`]), the chat format (`muse_glimmer`), the drafters (`dflash2`, `copy`) and the required
//!   components are reported to the engine core.
//! * [`ModelFamily::build`] runs [`engine::build_engine`] once every component the plan requires is built.

pub mod alloc;
pub mod backend;
pub mod config;
pub mod dflash2;
pub mod engine;
pub mod inventory;
pub mod memory;
pub mod model;
pub mod vision;
pub mod vision_serve;
pub mod weights;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, ModelFamily, VisionSpec};
use gb_engine::ServeEngine;
use std::path::Path;

/// The chat format the server formats prompts with (`crates/server/src/formats/muse_glimmer.rs`).
pub const CHAT_FORMAT: &str = "muse_glimmer";
/// The drafters this family offers: the DFlash-2 companion (`--draft DIR`) and the copy drafter.
pub const DRAFTERS: [&str; 2] = ["dflash2", "copy"];
/// The components the serving engine requires (`family::BUILT_COMPONENTS` must list every one for `build` to run).
pub const REQUIRED_COMPONENTS: [&str; 6] =
    ["exl3_linear", "dense_mlp", "plain_residual", "dflash2", "muse_glimmer_attn", "muse_glimmer_forward"];

pub struct MuseGlimmerFamily;

impl ModelFamily for MuseGlimmerFamily {
    fn id(&self) -> &'static str {
        "muse_glimmer"
    }

    fn architectures(&self) -> &'static [&'static str] {
        &[config::ARCHITECTURE, config::CAUSAL_LM_ARCHITECTURE]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &[config::MODEL_TYPE, config::TEXT_MODEL_TYPE]
    }

    /// The EXL3 format is proven from the pack's tensors: a config without `quantization_config` is served when its headers
    /// match the recipe (an explicit EXL3 block is validated by [`config::MuseGlimmerConfig::from_json`]).
    fn quantization_from_tensors(&self) -> bool {
        true
    }

    /// The engine snapshots and restores a prompt (`backend::MuseGlimmerBackend::with_prefix_cache`: the global KV pages, the
    /// SWA rings and the DFlash-2 context ring), so a prefix cache may be enabled for this family.
    fn prefix_cache(&self) -> bool {
        true
    }

    /// [`engine::build_engine`] sizes the scratch and the verify windows from `ServeOptions::window_rows` (up to 128 rows).
    fn window_rows_adjustable(&self) -> bool {
        true
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let cfg = config::MuseGlimmerConfig::from_dir(dir).map_err(FamilyError::Config)?;
        let main = inventory::read_main(dir).map_err(FamilyError::Config)?;
        // the headers must bind to the recipe: this is where EXL3 is proven for a config that does not say so
        inventory::check_main_shards(&cfg, &main).map_err(|errs| FamilyError::Config(errs.join("; ")))?;
        Ok(plan_for(dir, cfg))
    }

    fn image_preprocessor(
        &self,
        dir: &Path,
        o: &crate::serve::ServeOptions,
    ) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, ModelError> {
        image_preprocessor(dir, o)
    }

    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("the Muse-Glimmer serving engine"));
        }
        Ok(Box::new(engine::build_engine(ctx.options)?))
    }
}

/// What the family tells the engine core about a pack whose config and headers have been checked: no shared `Mixer` schedule
/// (the 52 layers run in the family's own forward), the chat format `muse_glimmer`, the DFlash-2 and copy drafters, and — when
/// the pack's headers carry the 809 BF16 vision tensors — the vision tower.
pub fn plan_for(dir: &Path, cfg: config::MuseGlimmerConfig) -> FamilyPlan {
    let has_vision =
        cfg.vision.is_some() && inventory::read_main(dir).map(|shards| inventory::pack_has_vision(&shards)).unwrap_or(false);
    let vision = has_vision.then(|| VisionSpec {
        tower: "vision_muse_glimmer",
        patch_size: config::VISION_PATCH,
        merge_size: config::VISION_MERGE,
        temporal_patch_size: config::VISION_TEMPORAL,
        out_hidden: config::HIDDEN,
        image_token_id: config::IMAGE_TOKEN_ID,
        max_image_tokens: 4096,
    });
    FamilyPlan {
        family: "muse_glimmer",
        dir: dir.to_path_buf(),
        layers: Vec::new(),
        mtp_layers: Vec::new(),
        memory: Box::new(memory::MuseGlimmerMemorySource::for_pack(cfg, has_vision)),
        vision,
        chat_format: CHAT_FORMAT,
        drafters: DRAFTERS.to_vec(),
        required_components: REQUIRED_COMPONENTS.to_vec(),
    }
}

/// Muse-Glimmer's image preprocessing (`gb_vision::muse_glimmer::MuseGlimmerPreprocessing`), from the pack's
/// `processor_config.json` and the server's `--max-image-tokens` budget. `None` for a text-only pack: its headers hold no
/// vision tensors (even when `config.json` carries a `vision_config` block).
pub fn image_preprocessor(
    dir: &Path,
    o: &crate::serve::ServeOptions,
) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, ModelError> {
    let cfg = config::MuseGlimmerConfig::from_dir(dir).map_err(ModelError::Config)?;
    if cfg.vision.is_none() {
        return Ok(None);
    }
    let has_vision = inventory::read_main(dir).map(|shards| inventory::pack_has_vision(&shards)).unwrap_or(false);
    if !has_vision {
        return Ok(None);
    }
    let path = dir.join("processor_config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| ModelError::Config(format!("{}: {e}", path.display())))?;
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| ModelError::Config(format!("{}: {e}", path.display())))?;
    let pp = gb_vision::muse_glimmer::MuseGlimmerPreprocessing::from_processor_config(&json, o.max_image_tokens)
        .map_err(ModelError::Config)?;
    Ok(Some(std::sync::Arc::new(pp)))
}

#[cfg(test)]
mod tests {
    use super::config::tests::{real, CONFIG};
    use super::inventory::tests::synthetic_main;
    use super::*;
    use crate::family::missing_components;
    use crate::memory::MemoryOptions;
    use crate::serve::ServeOptions;

    fn dir_with(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-muse-glimmer-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), CONFIG).unwrap();
        dir
    }

    /// Write a header-only safetensors file with the rows of `shard` (the probe reads headers only).
    fn write_header_only(path: &Path, shard: &inventory::ShardRows) {
        let mut header = serde_json::Map::new();
        for t in &shard.tensors {
            header.insert(
                t.name.clone(),
                serde_json::json!({ "dtype": t.dtype, "shape": t.shape, "data_offsets": [t.begin, t.end] }),
            );
        }
        let mut json = serde_json::Value::Object(header).to_string().into_bytes();
        while (8 + json.len()) % 64 != 0 {
            json.push(b' ');
        }
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&json);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn the_family_is_named_by_architecture_and_model_type_and_proves_exl3_from_tensors() {
        let f = MuseGlimmerFamily;
        assert_eq!(f.id(), "muse_glimmer");
        assert_eq!(f.architectures(), &["MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM"]);
        assert_eq!(f.model_types(), &["muse_glimmer", "muse_glimmer_text"]);
        assert!(f.quantization_from_tensors());
        assert!(f.prefix_cache());
        assert!(f.window_rows_adjustable());
        assert_eq!(f.max_tp_ranks(), 1);
    }

    #[test]
    fn the_plan_reports_the_chat_format_the_drafters_the_components_and_the_memory_model() {
        let dir = dir_with("plan");
        let plan = plan_for(&dir, real());
        assert_eq!(plan.family, "muse_glimmer");
        assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (0, 0));
        assert_eq!(plan.chat_format, "muse_glimmer");
        assert_eq!(plan.drafters, vec!["dflash2", "copy"]);
        assert_eq!(
            plan.required_components,
            vec!["exl3_linear", "dense_mlp", "plain_residual", "dflash2", "muse_glimmer_attn", "muse_glimmer_forward"]
        );
        assert_eq!(plan.required_components, REQUIRED_COMPONENTS.to_vec());
        assert_eq!(plan.missing_components(), missing_components(&REQUIRED_COMPONENTS));
        assert!(plan.vision.is_none());
        let p = plan.memory_profile(&MemoryOptions::serving_defaults()).unwrap();
        assert_eq!(p.family(), "muse_glimmer");
        assert_eq!(p.kv_bytes_per_token(), memory::kv_bytes_per_token(&real(), memory::KvDtype::Bf16));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn probe_refuses_a_pack_with_no_main_shard_by_name() {
        let dir = dir_with("noshard");
        let e = MuseGlimmerFamily.probe(&dir).err().expect("probed a pack with no shard");
        assert!(e.to_string().contains(inventory::SINGLE_SHARD), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn probe_binds_a_pack_whose_header_matches_the_recipe_and_refuses_one_that_does_not() {
        let cfg = real();
        let main = synthetic_main(&cfg, 8);
        let dir = dir_with("bind");
        write_header_only(&dir.join(inventory::SINGLE_SHARD), &main);
        let plan = MuseGlimmerFamily.probe(&dir).expect("the synthetic main shard binds to the recipe");
        assert_eq!(plan.family, "muse_glimmer");
        assert_eq!(plan.chat_format, "muse_glimmer");
        // drop one tensor: the binding refuses and names it
        let mut short = main.clone();
        short.tensors.retain(|t| !t.name.starts_with("model.language_model.layers.0.input_layernorm"));
        write_header_only(&dir.join(inventory::SINGLE_SHARD), &short);
        let e = MuseGlimmerFamily.probe(&dir).err().expect("a pack missing a norm probed");
        assert!(e.to_string().contains("layers.0.input_layernorm.weight"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn build_attempts_a_real_engine_load_and_fails_cleanly_without_shards() {
        let dir = dir_with("build");
        let plan = plan_for(&dir, real());
        if !plan.missing_components().is_empty() {
            // until `family::BUILT_COMPONENTS` lists the two muse_glimmer components the family refuses by name
            let e = MuseGlimmerFamily.build(plan, &BuildCtx { options: &ServeOptions::new(dir.clone()) }).err().expect("refused");
            assert!(e.to_string().contains("not built"), "{e}");
        } else {
            let e = match MuseGlimmerFamily.build(plan, &BuildCtx { options: &ServeOptions::new(dir.clone()) }) {
                Err(e) => e.to_string(),
                Ok(_) => panic!("built an engine from a dir with no shards"),
            };
            assert!(e.contains(inventory::SINGLE_SHARD), "{e}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
