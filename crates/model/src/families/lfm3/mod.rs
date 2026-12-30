//! LFM3-1.7B (`Lfm3ForCausalLM`, `model_type = "lfm3"`) and LFM3-VL-2B
//! (`Lfm3VlForConditionalGeneration`, `model_type = "lfm3_vl"`): the REXL3 family.
//!
//! Canonical interface contract: `docs/models/lfm3/INTERFACES.md`.
//!
//! The text trunk is a 24-layer hybrid: 13 short-convolution layers, 6 full-attention layers
//! (zero-tail partial RoPE, theta 1e6) and 5 sliding-window attention layers (full NeoX RoPE,
//! theta 1e4, window 256), with sandwich RMSNorms, a sigmoid per-head attention output gate,
//! a SwiGLU FFN and an untied EXL3 `lm_head`. LFM3-VL-2B wraps the same trunk with a 14-layer
//! plain-BF16 vision tower and a two-layer projector. DFlash2 drafting uses the shared
//! [`crate::draft::Draft`] at [`draft::DraftGeom::LFM3_1_7B`].

pub mod alloc;
pub mod backend;
pub mod config;
pub mod device;
pub mod dflash2;
pub mod engine;
pub mod inventory;
pub mod memory;
pub mod model;
pub mod plan;
pub mod pool;
pub mod vision;
pub mod weights;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, ModelFamily};
use config::Lfm3Config;
use gb_engine::ServeEngine;
use std::path::Path;

/// The single-file main shard name of a canonical pack.
pub const MAIN_SHARD: &str = inventory::SINGLE_SHARD;

pub struct Lfm3Family;

impl ModelFamily for Lfm3Family {
    fn id(&self) -> &'static str {
        "lfm3"
    }

    fn architectures(&self) -> &'static [&'static str] {
        &[config::ARCHITECTURE, config::ARCHITECTURE_VL]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &[config::MODEL_TYPE, config::MODEL_TYPE_VL]
    }

    /// The backend snapshots the 6 full-attention KV caches, the 5 sliding-window rings, the 13
    /// short-conv states and (when loaded) the DFlash2 context ring (`backend::Lfm3Backend::with_prefix_cache`).
    fn prefix_cache(&self) -> bool {
        true
    }

    /// The entries can share the pages of the slots' windows instead ([`pool`], `backend::Lfm3Backend::with_pool_prefix_cache`).
    fn prefix_cache_in_pool(&self) -> bool {
        true
    }

    /// The pack layout of the config's model. The layout is the pack's whether the config is a pack's or the upstream
    /// checkpoint's (which still ties the head), so a tied source head is read untied, as the pack writer writes it.
    fn pack_layout(&self, config: &serde_json::Value) -> Option<Result<crate::pack_layout::PackLayout, String>> {
        let mut c = config.clone();
        if let Some(obj) = c.as_object_mut() {
            if obj.get("tie_word_embeddings").and_then(serde_json::Value::as_bool) == Some(true) {
                obj.insert("tie_word_embeddings".into(), serde_json::Value::Bool(false));
            }
            if let Some(t) = obj.get_mut("text_config").and_then(serde_json::Value::as_object_mut) {
                if t.get("tie_word_embeddings").and_then(serde_json::Value::as_bool) == Some(true) {
                    t.insert("tie_word_embeddings".into(), serde_json::Value::Bool(false));
                }
            }
        }
        Some(Lfm3Config::from_json(&c).map(|cfg| inventory::pack_layout(&cfg)))
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let cfg = Lfm3Config::from_dir(dir).map_err(FamilyError::Config)?;
        let main = inventory::read_main(dir).map_err(FamilyError::Config)?;
        // closed-world inventory + binding: every tensor of the 143 EXL3 groups and 144 plain text
        // tensors (plus 138 vision/projector for VL) is checked against the recipe before serving
        weights::Lfm3Weights::new(&cfg, dir, main).map_err(FamilyError::Config)?;
        Ok(plan_for(dir, cfg))
    }

    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("the LFM3 serving engine"));
        }
        Ok(Box::new(engine::build_engine(ctx.options)?))
    }

    /// LFM3-VL-2B's smart-resize preprocessing (patch 16, temporal 2, merge 2, mean = std = 0.5).
    fn image_preprocessor(
        &self,
        dir: &Path,
        _o: &crate::serve::ServeOptions,
    ) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, ModelError> {
        let cfg = Lfm3Config::from_dir(dir).map_err(ModelError::Config)?;
        if cfg.is_vl() {
            let p: std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor> =
                std::sync::Arc::new(vision::Lfm3VisionPreprocessing::lfm3_vl_2b());
            Ok(Some(p))
        } else {
            Ok(None)
        }
    }
}

/// What the family tells the engine core about a pack whose config has been read. The shards
/// are checked by `probe`, not here.
pub fn plan_for(dir: &Path, cfg: Lfm3Config) -> FamilyPlan {
    FamilyPlan {
        family: "lfm3",
        dir: dir.to_path_buf(),
        layers: Vec::new(),
        mtp_layers: Vec::new(),
        memory: Box::new(memory::Lfm3MemorySource::new(cfg.clone())),
        vision: plan::vision_spec(&cfg),
        chat_format: plan::CHAT_FORMAT,
        drafters: plan::DRAFTERS.to_vec(),
        required_components: plan::required_components(&cfg),
    }
}

#[cfg(test)]
mod tests {
    use super::config::tests::{pack_form, real, real_vl, CONFIG, VL_CONFIG};
    use super::inventory::tests::synthetic_main;
    use super::*;
    use crate::memory::MemoryOptions;

    fn dir_with(tag: &str, config: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-lfm3-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        dir
    }

    /// Write a header-only safetensors file with the rows of `shard` (the probe reads headers).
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
        let data_start = bytes.len() as u64;
        let max_end = shard.tensors.iter().map(|t| t.end).max().unwrap_or(0);
        // header only, then a sparse hole for the (never-read) payload so the offsets validate
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(path).unwrap();
        f.write_all(&bytes).unwrap();
        f.set_len(data_start + max_end).unwrap();
    }

    #[test]
    fn the_family_is_named_by_architecture_and_model_type() {
        let f = Lfm3Family;
        assert_eq!(f.id(), "lfm3");
        assert_eq!(f.architectures(), &["Lfm3ForCausalLM", "Lfm3VlForConditionalGeneration"]);
        assert_eq!(f.model_types(), &["lfm3", "lfm3_vl"]);
        assert!(f.prefix_cache());
        assert!(!f.window_rows_adjustable());
        assert_eq!(f.max_tp_ranks(), 1);
    }

    #[test]
    fn the_plan_reports_the_chat_format_drafters_and_vision_spec() {
        let dir = dir_with("plan", &pack_form(CONFIG).to_string());
        let plan = plan_for(&dir, real());
        assert_eq!(plan.family, "lfm3");
        assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (0, 0));
        assert_eq!(plan.chat_format, "lfm3");
        assert_eq!(plan.drafters, vec!["dflash2", "copy"]);
        assert_eq!(plan.vision, None, "text checkpoint has no vision tower");
        assert_eq!(
            plan.required_components,
            vec!["exl3_linear", "lfm3_forward", "lfm3_conv7", "lfm3_gqa_gated", "lfm3_tree_verify"]
        );

        let dir_vl = dir_with("plan-vl", &pack_form(VL_CONFIG).to_string());
        let plan_vl = plan_for(&dir_vl, real_vl());
        let v = plan_vl.vision.as_ref().expect("VL plan carries a vision spec");
        assert_eq!((v.tower, v.patch_size, v.merge_size, v.temporal_patch_size), ("vision_lfm3", 16, 2, 2));
        assert_eq!(v.out_hidden, 2048);
        assert_eq!(v.image_token_id, 125_030);
        assert_eq!(v.max_image_tokens, 4096);
        assert!(plan_vl.required_components.contains(&"vision_lfm3"));
        assert_eq!(plan_vl.required_components.len(), 6);

        let p = plan_for(&dir, real()).memory_profile(&MemoryOptions::serving_defaults()).unwrap();
        assert_eq!(p.family(), "lfm3");
        assert_eq!(p.kv_bytes_per_token(), 12_288);
        assert_eq!(p.state_bytes_per_seq(), 5_562_368);
        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(dir_vl).unwrap();
    }

    #[test]
    fn probe_binds_a_text_pack_whose_headers_match_the_recipe_and_refuses_a_broken_one() {
        let cfg = real();
        let main = synthetic_main(&cfg, 16);
        let dir = dir_with("probe-text", &pack_form(CONFIG).to_string());
        write_header_only(&dir.join(MAIN_SHARD), &main);
        let plan = Lfm3Family.probe(&dir).expect("text header shard binds to the recipe");
        assert_eq!(plan.family, "lfm3");
        assert_eq!(main.tensors.len(), 716);
        // drop the head's scale tensor: the binding refuses and names it
        let mut short = main.clone();
        short.tensors.retain(|t| t.name != "lm_head.suh");
        write_header_only(&dir.join(MAIN_SHARD), &short);
        let e = Lfm3Family.probe(&dir).err().expect("a pack missing lm_head.suh probes");
        assert!(e.to_string().contains("lm_head.suh"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn probe_binds_a_vl_pack_with_vision_and_projector_and_refuses_missing_vision() {
        let cfg = real_vl();
        let main = synthetic_main(&cfg, 16);
        let dir = dir_with("probe-vl", &pack_form(VL_CONFIG).to_string());
        write_header_only(&dir.join(MAIN_SHARD), &main);
        let plan = Lfm3Family.probe(&dir).expect("VL header shard binds to the recipe");
        assert_eq!(plan.family, "lfm3");
        assert_eq!(main.tensors.len(), 854);
        assert!(plan.vision.is_some());
        // drop one vision tensor: refused naming it
        let mut short = main.clone();
        short.tensors.retain(|t| t.name != "model.vision_tower.patchifier.weight");
        write_header_only(&dir.join(MAIN_SHARD), &short);
        let e = Lfm3Family.probe(&dir).err().expect("a VL pack missing the patchifier probes");
        assert!(e.to_string().contains("model.vision_tower.patchifier.weight"), "{e}");
        // a text pack is not a VL pack
        let cfg_t = real();
        write_header_only(&dir.join(MAIN_SHARD), &synthetic_main(&cfg_t, 16));
        assert!(Lfm3Family.probe(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn probe_refuses_a_directory_with_no_shard_by_name() {
        let dir = dir_with("noshard", &pack_form(CONFIG).to_string());
        let e = Lfm3Family.probe(&dir).err().expect("probed without a shard");
        assert!(e.to_string().contains(MAIN_SHARD), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn build_refuses_a_dir_without_shards_cleanly() {
        let dir = dir_with("build", &pack_form(CONFIG).to_string());
        let plan = plan_for(&dir, real());
        let o = crate::serve::ServeOptions::new(dir.clone());
        // With components unregistered this refuses as NotBuilt; with them registered it refuses the missing shard.
        let e = match Lfm3Family.build(plan, &BuildCtx { options: &o }) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("built an engine from a dir with no shards"),
        };
        assert!(e.contains("not built") || e.contains(MAIN_SHARD), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
