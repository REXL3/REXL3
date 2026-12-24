//! Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`, `Inkling2LoopForConditionalGeneration`): the REXL3 family, as far as it is
//! built. Canonical interfaces: `docs/models/inkling2-mini/INTERFACES.md`.
//!
//! What this module does today:
//!
//! * [`ModelFamily::probe`] reads `config.json`, reads the main shards (`model.safetensors.index.json` naming one or more
//!   `model-0000N-of-0000M.safetensors`, or the single `model-00001-of-00001.safetensors`) and the optional DSpark sidecar
//!   (`mtp.safetensors`), checks them against the recipe (`inventory`) and binds them (`weights`). The EXL3 format is proven from
//!   the tensors (`quantization_from_tensors`), so a pack whose config carries no `quantization_config` is still served when its
//!   tensors say EXL3 and match the recipe.
//! * The memory model (`memory`), the pass schedule and vision spec (`plan`), the chat format (`inkling2`) and the drafters are
//!   reported to the engine core.
//! * [`ModelFamily::build`] refuses by name. The forward (`inkling2_loop_forward`), the sliding-window attention, the sconv, the
//!   attention residual, the routed MoE and the DSpark drafter are written as CUDA kernels (`gb_cuda::inkling2_loop`, `csrc`) with
//!   host mirrors that the unit tests check, but no GPU gate has run them yet. Components move into `BUILT_COMPONENTS` only in the
//!   commit that gates them on the real pack (`family.rs`), so until then the engine is refused by name, not started half-built.
//!
//! The loop schedule has no slot in the shared `Mixer` vocabulary (a sliding-window mixer is not there), so `FamilyPlan::layers` is
//! empty and `mtp_layers` is empty: the 48 passes are [`plan::passes`], and the family's own forward is what runs them.

pub mod alloc;
pub mod backend;
pub mod bootplan;
pub mod config;
pub mod device;
pub mod dflash2;
pub mod dspark;
pub mod engine;
pub mod inventory;
pub mod memory;
pub mod model;
pub mod moe_fast;
pub mod plan;
pub mod vision;
pub mod weights;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, ModelFamily, PlanQuery};
use config::Inkling2Config;
use gb_engine::ServeEngine;
use std::path::Path;

/// The main shard of a single-file pack (`INTERFACES.md` section 1). A multi-shard pack is named by its index instead.
pub const MAIN_SHARD: &str = inventory::SINGLE_SHARD;
/// The bundled DSpark drafter sidecar.
pub const SIDECAR: &str = "mtp.safetensors";

pub struct Inkling2LoopFamily;

impl ModelFamily for Inkling2LoopFamily {
    fn id(&self) -> &'static str {
        "inkling2_loop"
    }

    fn architectures(&self) -> &'static [&'static str] {
        &[config::ARCHITECTURE]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &[config::MODEL_TYPE]
    }

    fn quantization_from_tensors(&self) -> bool {
        true
    }

    /// The engine snapshots and restores a prompt (`backend::Inkling2Backend::with_prefix_cache`: the full-attention KV, the SWA rings,
    /// the short-conv histories and the taps), so `--prefix-cache on` is served. The cache is off by default (`PrefixCacheOption::Auto`
    /// carves nothing for this family).
    fn prefix_cache(&self) -> bool {
        true
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let cfg = Inkling2Config::from_dir(dir).map_err(FamilyError::Config)?;
        let main = inventory::read_main(dir).map_err(FamilyError::Config)?;
        let sidecar_path = dir.join(SIDECAR);
        let sidecar =
            if sidecar_path.is_file() { Some(inventory::read_shard(&sidecar_path).map_err(FamilyError::Config)?) } else { None };
        // the tensors must bind to the recipe: this is where the EXL3 format is proven for a config that does not say so
        weights::Inkling2Weights::new(&cfg, dir, main, sidecar).map_err(FamilyError::Config)?;
        Ok(plan_for(dir, cfg))
    }

    fn boot_plan(&self, o: &crate::serve::ServeOptions, q: &PlanQuery<'_>) -> Option<Result<String, ModelError>> {
        Some(bootplan::plan(o, q.windows, q.expert_bits, q.json))
    }

    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("the Inkling-2-Mini serving engine"));
        }
        Ok(Box::new(engine::build_engine(ctx.options)?))
    }
}

/// What the family tells the engine core about a pack whose config has been read. The shards are checked by `probe`, not here.
pub fn plan_for(dir: &Path, cfg: Inkling2Config) -> FamilyPlan {
    FamilyPlan {
        family: "inkling2_loop",
        dir: dir.to_path_buf(),
        layers: Vec::new(),
        mtp_layers: Vec::new(),
        memory: Box::new(memory::Inkling2MemorySource::new(cfg.clone())),
        vision: Some(plan::vision_spec(&cfg)),
        chat_format: plan::CHAT_FORMAT,
        drafters: plan::DRAFTERS.to_vec(),
        required_components: plan::REQUIRED_COMPONENTS.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::config::tests::{real, CONFIG};
    use super::inventory::tests::synthetic_main;
    use super::inventory::ShardRows;
    use super::*;
    use crate::family::{missing_components, BUILT_COMPONENTS};
    use crate::memory::MemoryOptions;
    use crate::serve::ServeOptions;

    fn dir_with(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-inkling2-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), CONFIG).unwrap();
        dir
    }

    /// Write a header-only safetensors file with the rows of `shard` (the data section is not written: the probe reads headers).
    fn write_header_only(path: &Path, shard: &inventory::ShardRows) {
        let mut header = serde_json::Map::new();
        for t in &shard.tensors {
            header.insert(
                t.name.clone(),
                serde_json::json!({ "dtype": t.dtype, "shape": t.shape, "data_offsets": [t.begin, t.end] }),
            );
        }
        let mut json = serde_json::Value::Object(header).to_string().into_bytes();
        // the checkpoint writer pads the header with spaces so the data section starts on a 64-byte boundary
        while (8 + json.len()) % 64 != 0 {
            json.push(b' ');
        }
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&json);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn the_family_is_named_by_architecture_and_model_type_and_proves_exl3_from_tensors() {
        let f = Inkling2LoopFamily;
        assert_eq!(f.id(), "inkling2_loop");
        assert_eq!(f.architectures(), &["Inkling2LoopForConditionalGeneration"]);
        assert_eq!(f.model_types(), &["inkling2_loop"]);
        assert!(f.quantization_from_tensors());
        assert!(f.prefix_cache() && !f.window_rows_adjustable() && f.max_tp_ranks() == 1);
    }

    #[test]
    fn the_plan_reports_the_schedule_the_chat_format_the_drafters_and_the_vision_tower() {
        let dir = dir_with("plan");
        let plan = plan_for(&dir, real());
        assert_eq!(plan.family, "inkling2_loop");
        assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (0, 0), "the loop has no shared mixer for its passes");
        assert_eq!(plan.chat_format, "inkling2");
        assert_eq!(plan.drafters, vec!["mtp", "copy"]);
        let v = plan.vision.as_ref().unwrap();
        assert_eq!((v.tower, v.out_hidden, v.image_token_id), ("vision_inkling2", 2304, 200_054));
        assert_eq!(plan.unbuilt_vision(), None, "the vision tower is registered in BUILT_COMPONENTS");
        // the pass schedule is 48 passes over 24 physical layers
        assert_eq!(plan::passes(&real()).len(), 48);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn every_required_component_is_named_and_built() {
        let dir = dir_with("missing");
        let plan = plan_for(&dir, real());
        assert_eq!(plan.required_components, plan::REQUIRED_COMPONENTS.to_vec());
        let missing = plan.missing_components();
        assert_eq!(missing, missing_components(&plan::REQUIRED_COMPONENTS));
        assert!(missing.is_empty(), "every inkling2_loop component is built: {missing:?}");
        assert!(plan::REQUIRED_COMPONENTS.iter().all(|c| BUILT_COMPONENTS.contains(c)));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn build_attempts_real_engine_load_and_fails_cleanly_without_shards() {
        let dir = dir_with("build");
        let plan = plan_for(&dir, real());
        let o = ServeOptions::new(dir.clone());
        let e = match Inkling2LoopFamily.build(plan, &BuildCtx { options: &o }) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("built an engine from a dir with no shards"),
        };
        assert!(e.contains(MAIN_SHARD), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_memory_model_evaluates_at_serving_settings_and_matches_the_plan() {
        let dir = dir_with("memory");
        let plan = plan_for(&dir, real());
        let p = plan.memory_profile(&MemoryOptions::serving_defaults()).unwrap();
        assert_eq!(p.family(), "inkling2_loop");
        assert_eq!(p.kv_bytes_per_token(), memory::kv_bytes_per_token(&real(), memory::KvDtype::Bf16, false));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn probe_refuses_a_pack_with_no_main_shard_by_name() {
        let dir = dir_with("noshard");
        let e = Inkling2LoopFamily.probe(&dir).err().expect("probed a pack with no shard");
        assert!(e.to_string().contains(MAIN_SHARD), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn probe_binds_a_pack_whose_header_matches_the_recipe_and_refuses_one_that_does_not() {
        let cfg = real();
        let main = synthetic_main(&cfg, 4);
        let dir = dir_with("bind");
        write_header_only(&dir.join(MAIN_SHARD), &main);
        let plan = Inkling2LoopFamily.probe(&dir).expect("the synthetic main shard binds to the recipe");
        assert_eq!(plan.family, "inkling2_loop");
        // drop one tensor: the binding refuses and names the shard
        let mut short = main.clone();
        short.tensors.retain(|t| !t.name.starts_with("model.llm.unembed"));
        write_header_only(&dir.join(MAIN_SHARD), &short);
        let e = Inkling2LoopFamily.probe(&dir).err().expect("a pack missing unembed probed");
        assert!(e.to_string().contains(MAIN_SHARD), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Write the header-only shards of `parts` and the index that names them, as the packer writes a multi-shard pack.
    fn write_multi_shard_pack(dir: &Path, parts: &[ShardRows]) {
        let mut weight_map = serde_json::Map::new();
        let mut total = 0u64;
        for s in parts {
            write_header_only(&dir.join(&s.file), s);
            for t in &s.tensors {
                weight_map.insert(t.name.clone(), serde_json::json!(s.file));
                total += t.bytes();
            }
        }
        let index = serde_json::json!({ "metadata": { "total_size": total }, "weight_map": weight_map });
        std::fs::write(dir.join(inventory::MODEL_INDEX), index.to_string()).unwrap();
    }

    #[test]
    fn a_two_shard_pack_named_by_its_index_probes_and_a_broken_index_is_refused_by_name() {
        let cfg = real();
        let [s1, s2] =
            inventory::tests::split_at(&synthetic_main(&cfg, 12), "model.llm.layers.12.mlp.experts.0.gate_proj.trellis");
        let dir = dir_with("multi");
        write_multi_shard_pack(&dir, &[s1.clone(), s2.clone()]);
        assert!(!dir.join(MAIN_SHARD).exists(), "no single-file shard: the index is the only way in");
        let plan = Inkling2LoopFamily.probe(&dir).expect("the 2-shard pack probes");
        assert_eq!(plan.family, "inkling2_loop");
        // an index that moves a tensor to the other shard is refused, naming the tensor
        let mut bad = serde_json::Map::new();
        for s in [&s1, &s2] {
            for t in &s.tensors {
                bad.insert(t.name.clone(), serde_json::json!(s.file));
            }
        }
        bad.insert("model.llm.norm.weight".into(), serde_json::json!(s2.file));
        let total: u64 = s1.tensors.iter().chain(s2.tensors.iter()).map(|t| t.bytes()).sum();
        let index = serde_json::json!({ "metadata": { "total_size": total }, "weight_map": bad });
        std::fs::write(dir.join(inventory::MODEL_INDEX), index.to_string()).unwrap();
        let e = Inkling2LoopFamily.probe(&dir).err().expect("a mis-indexed tensor probed");
        assert!(e.to_string().contains("model.llm.norm.weight"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_shipping_registry_serves_this_family_through_its_architecture() {
        use crate::family::Registry;
        assert!(Registry::global().served().contains(&"Inkling2LoopForConditionalGeneration"));
        assert!(Registry::global().families().iter().any(|f| f.id() == "inkling2_loop"));
        let by_arch = serde_json::json!({"architectures": ["Inkling2LoopForConditionalGeneration"]});
        assert_eq!(Registry::global().detect(&by_arch).map(|f| f.id()), Ok("inkling2_loop"));
    }
}
