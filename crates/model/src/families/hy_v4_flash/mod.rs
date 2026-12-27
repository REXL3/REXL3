//! Tencent HY4-Flash family.

pub mod alloc;
pub mod backend;
pub mod bind;
pub mod config;
pub mod device;
pub mod dfly;
pub mod engine;
pub mod engram;
#[cfg(test)]
mod fast_sim;
pub mod graphs;
pub mod inventory;
pub mod load;
pub mod memory;
#[cfg(test)]
mod mla_sim;
pub mod model;
pub mod ops;
pub mod plan;
pub mod prefix;
pub mod role_config;
pub mod roles;
#[cfg(test)]
mod rollback_sim;
pub mod tp;
pub mod tp_boot;
pub mod tp_runtime;
pub mod vision;
#[cfg(test)]
mod wave4_sim;
#[cfg(test)]
mod wave5_sim;
#[cfg(test)]
mod wave6_sim;
pub mod weights;

pub use config::HyV4FlashConfig;
pub use memory::HyV4FlashMemorySource;
pub use role_config::Hy4Config;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, ModelFamily, VisionSpec};
use gb_engine::ServeEngine;
use std::path::Path;

pub const CHAT_FORMAT: &str = "hy_v4";
pub const REQUIRED: &[&str] =
    &["exl3_linear", "hy_v4_flash_ihc", "hy_v4_flash_gated_mla", "hy_v4_flash_latent_moe", "hy_v4_flash_dfly2"];

pub struct HyV4FlashFamily;

impl ModelFamily for HyV4FlashFamily {
    fn id(&self) -> &'static str {
        "hy_v4_flash"
    }

    fn architectures(&self) -> &'static [&'static str] {
        &[config::ARCH, config::ARCH_TEXT]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &[config::MODEL_TYPE]
    }

    fn quantization_from_tensors(&self) -> bool {
        true
    }

    /// HY4-Flash snapshots and restores a slot's device state at a cut (`prefix.rs`, `docs/PREFIX_CACHE.md`).
    fn prefix_cache(&self) -> bool {
        true
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let cfg = HyV4FlashConfig::from_dir(dir).map_err(FamilyError::Config)?;
        let vision = VisionSpec {
            tower: "vision_hy_v4_flash",
            patch_size: cfg.vision.patch_size,
            merge_size: cfg.vision.merge_size,
            temporal_patch_size: cfg.vision.temporal_patch_size,
            out_hidden: cfg.vision.out_hidden,
            image_token_id: cfg.image_token_id,
            max_image_tokens: cfg.vision.max_image_tokens,
        };
        Ok(FamilyPlan {
            family: self.id(),
            dir: dir.to_path_buf(),
            layers: cfg.layer_specs(),
            mtp_layers: cfg.dfly_specs(),
            memory: Box::new(HyV4FlashMemorySource(cfg)),
            vision: Some(vision),
            chat_format: CHAT_FORMAT,
            drafters: vec!["mtp", "copy"],
            required_components: REQUIRED.to_vec(),
        })
    }

    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("the HY4-Flash sm_121 serving engine"));
        }
        if let Some(t) = ctx.options.tp.as_ref().filter(|t| t.is_group()) {
            tp::check_tp_plain(ctx.options)?;
            let listener = crate::lockstep::listen(&t.peer)?;
            return Ok(Box::new(crate::families::hy_v4_flash::engine::build_engine_group(ctx.options, listener)?));
        }
        Ok(Box::new(crate::families::hy_v4_flash::engine::build_engine(ctx.options)?))
    }

    fn max_tp_ranks(&self) -> usize {
        4
    }

    fn run_follower(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<(), ModelError> {
        tp_boot::follow(plan, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::{ModelFamily, Registry};
    use crate::memory::MemoryOptions;
    use std::path::Path;

    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families/hy_v4_flash/testdata")
    }

    #[test]
    fn probe_describes_the_teacher_dfly_vision_and_memory_profile() {
        let family = HyV4FlashFamily;
        let plan = family.probe(&fixture()).unwrap();
        assert_eq!(plan.family, "hy_v4_flash");
        assert_eq!(Registry::global().probe(&fixture()).unwrap().0.id(), "hy_v4_flash");
        assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (42, 5));
        assert_eq!(plan.drafters, vec!["mtp", "copy"]);
        assert_eq!(plan.vision.as_ref().unwrap().tower, "vision_hy_v4_flash");
        assert!(
            plan.missing_components().is_empty(),
            "all HY4-Flash text/dfly components must be built: {:?}",
            plan.missing_components()
        );
        assert!(family.quantization_from_tensors());
        let profile = plan.memory_profile(&MemoryOptions { mtp: true, ..MemoryOptions::serving_defaults() }).unwrap();
        assert_eq!(profile.kv_bytes_per_token(), 12 * 400 + 12 * 128 * 2 / 4);
        let c = config::HyV4FlashConfig::from_dir(&fixture()).unwrap();
        let want = alloc::prefill_chunk();
        assert_eq!(alloc::prefill_chunk(), want, "the process chunk is the default tier");
        assert_eq!(want, alloc::PREFILL_CHUNK_DEFAULT);
        assert_eq!(profile.state_bytes_per_seq(), memory::swa_ring_bytes(&c, want), "the profile prices the chunk");
        assert_eq!(
            profile.scratch_bytes(),
            memory::chunk_scratch_bytes(&c, want, MemoryOptions::serving_defaults().max_context)
                + memory::fixed_scratch_bytes(&c)
        );
        assert_eq!(
            profile.drafter_state_bytes_per_slot(),
            memory::dfly_query_bytes(&config::HyV4FlashConfig::from_dir(&fixture()).unwrap())
        );
    }
}
