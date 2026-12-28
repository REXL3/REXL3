//! Qwen3.8-Flash-Next (`Qwen4ExpForConditionalGeneration`): text forward, MTP, prefix cache, and the vision tower with its
//! multimodal prefill.
//!
//! The text components and the vision tower are built. `unbuilt_vision` is `None`, so images are served; a pack whose
//! `vision_config` the loader refuses still serves text, and refuses images by name at request time (`engine::build_engine`).
//! GPU correctness is gated separately.

pub mod backend;
pub mod config;
pub mod device;
pub mod dflash;
pub mod engine;
pub mod graph_cache;
pub mod inventory;
pub mod memory;
pub mod model;
pub mod mtp_budget;
pub mod ngram;
pub mod prefix;
pub mod spec;
pub mod tp;
pub mod tp_boot;
pub mod weights;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, MemorySource, ModelFamily, VisionSpec};
use crate::memory::MemoryOptions;
use config::FlashNextConfig;
use gb_cuda::qfn_kv::QfnKvFmt;
use gb_engine::ServeEngine;
use gb_sched::{MemoryError, MemoryProfile};
use serde_json::Value;
use std::path::Path;

/// Everything a Flash-Next engine runs on. The built ones are shared with the other families.
pub const REQUIRED: &[&str] =
    &["exl3_linear", "gdn", "gqa_attention_kv2", "qsa_indexer", "ngram_embedding", "hc_lowrank", "moe_softmax_topk"];

pub struct FlashNextFamily;

impl ModelFamily for FlashNextFamily {
    fn id(&self) -> &'static str {
        "qwen_flash_next"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"]
    }
    fn model_types(&self) -> &'static [&'static str] {
        &["qwen4_exp", "qwen4_exp_text"]
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let root = read_config(dir)?;
        crate::family::require_exl3(&root)?;
        let cfg = FlashNextConfig::from_json(&root).map_err(FamilyError::Config)?;
        cfg.check_shapes().map_err(FamilyError::Config)?;
        let mut required: Vec<&'static str> = REQUIRED.to_vec();
        let mut drafters = vec!["copy"];
        if cfg.mtp_layers > 0 {
            required.push("mtp_flash_next");
            drafters.insert(0, "mtp");
        }
        let vision = vision_spec(&root);
        // Vision is optional: preflight refuses image input via unbuilt_vision,
        // while a text-only request may start this engine.
        Ok(FamilyPlan {
            family: self.id(),
            dir: dir.to_path_buf(),
            layers: cfg.layer_specs(),
            mtp_layers: cfg.mtp_specs(),
            memory: Box::new(FlashNextMemorySource(cfg)),
            vision,
            chat_format: "qwen",
            drafters,
            required_components: required,
        })
    }

    fn kv_tokens_adjustable(&self) -> bool {
        true
    }
    fn prefix_cache(&self) -> bool {
        true
    }

    /// `--prefix-cache pool` (`engine::build_engine`): the cache keeps its entries in the KV pool's idle pages and plans no pages of its own
    /// (`engine::plan_for_slots`), at any slot count (the planner's write-ahead reserve).
    fn prefix_cache_in_pool(&self) -> bool {
        true
    }

    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("Qwen3.8-Flash-Next engine"));
        }
        let o = ctx.options;
        // a tensor-parallel group (`tp_boot.rs`): what it cannot run is refused by name, then rank 0's rendezvous socket is bound before
        // anything is read, so rank 1 can connect while this rank plans and loads. Without a group nothing changes.
        if let Some(tp) = o.tp.as_ref().filter(|t| t.is_group()) {
            tp_boot::check_tp_options(o)?;
            let listener = crate::lockstep::listen(&tp.peer)?;
            return tp_boot::build_leader(o, &listener, tp);
        }
        Ok(Box::new(engine::build_engine(o)?))
    }

    /// Up to eight ranks: the trunk on each and disjoint owned routed experts, with local slot combines and a canonical
    /// rank-ordered f32 sum (`tp.rs`, `model_tp.rs`). Deterministic per topology and chunked == whole, not TP=1
    /// bit identity. `tests/flash_next_tp.rs` covers TP=2 and TP=4 determinism and SP/tail chunk equivalence on GPU.
    fn max_tp_ranks(&self) -> usize {
        tp_boot::MAX_TP_RANKS
    }

    fn run_follower(&self, _plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<(), ModelError> {
        tp_boot::follow(ctx)
    }

    /// The Qwen3.8 smart-resize preprocessing (`gb_vision::Preprocessing`), the one the Qwen3.5/3.8 family uses: a Flash-Next image
    /// is preprocessed the same way. `--max-image-tokens` is enforced by the server's limits (the image is refused, not shrunk).
    fn image_preprocessor(
        &self,
        _dir: &Path,
        _o: &crate::serve::ServeOptions,
    ) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, ModelError> {
        Ok(Some(std::sync::Arc::new(gb_vision::Preprocessing::qwen38())))
    }

    /// The boot's build: from the pack gate's scan, which the build would otherwise repeat. Rank 0 of a tensor-parallel group plans from a
    /// scan of its own, as its followers do, so a group drops the gate's scan and takes [`ModelFamily::build`].
    fn build_scanned(
        &self,
        plan: FamilyPlan,
        ctx: &BuildCtx<'_>,
        scanned: crate::serve::ScannedPacks,
    ) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("Qwen3.8-Flash-Next engine"));
        }
        if ctx.options.tp.as_ref().is_some_and(|t| t.is_group()) {
            drop(scanned);
            return self.build(plan, ctx);
        }
        Ok(Box::new(engine::build_engine_scanned(ctx.options, scanned)?))
    }
}

fn read_config(dir: &Path) -> Result<Value, FamilyError> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| FamilyError::Config(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| FamilyError::Config(format!("config.json: {e}")))
}

/// The vision component from `vision_config`, when the pack has a complete one (the tower is built: a pack without one serves text,
/// and a request with images is refused by naming it).
fn vision_spec(root: &Value) -> Option<VisionSpec> {
    let v = root.get("vision_config")?;
    let get = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
    let image = root.get("image_token_id").and_then(|x| x.as_u64())?;
    Some(VisionSpec {
        tower: "vision_flash_next",
        patch_size: get("patch_size")?,
        merge_size: get("spatial_merge_size")?,
        temporal_patch_size: get("temporal_patch_size")?,
        out_hidden: get("out_hidden_size")?,
        image_token_id: image as u32,
        max_image_tokens: 4096,
    })
}

/// The memory model of a Flash-Next pack, ready to be evaluated at any serving settings.
///
/// The profile is priced in the format the process serves, exactly as the boot prices it: `--kv-dtype` is the flag's surface and
/// takes only `bf16`, so a flagged or default boot is the bf16 plan, and the experimental `REXL3_QFN_KV=int8|q4` override prices
/// its own pages so the capabilities output matches the cache the process allocates. A value the format reader refuses is
/// refused here rather than silently planned as bf16.
pub struct FlashNextMemorySource(pub FlashNextConfig);

impl MemorySource for FlashNextMemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        let kv_fmt = QfnKvFmt::configured().map_err(MemoryError::Inconsistent)?;
        memory::memory_profile_with_kv(&self.0, opts, kv_fmt)
    }
}

#[cfg(test)]
mod tests {
    use super::config::tests::FLASH_NEXT_CONFIG;
    use super::*;
    use crate::family::{Ffn, Mixer, Registry, Residual};

    fn dir_with(name: &str, cfg: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-fn-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        dir
    }

    #[test]
    fn the_memory_source_prices_the_format_the_process_serves() {
        // the flag's surface is exact (bf16), so a flagged or default boot is the bf16 plan byte for byte, whoever asks
        let dir = dir_with("memory-source", FLASH_NEXT_CONFIG);
        let cfg = FlashNextConfig::from_dir(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let opts =
            MemoryOptions { window_rows: 16, prefill_rows: 512, max_context: 131_072, mtp: false, vision: None, trees: false };
        let served = FlashNextMemorySource(cfg.clone()).profile(&opts).unwrap();
        assert_eq!(served, super::memory::memory_profile(&cfg, &opts).unwrap());
        assert_eq!(
            served,
            super::memory::memory_profile_with_kv(&cfg, &opts, gb_cuda::qfn_kv::QfnKvFmt::Bf16).unwrap(),
            "the capabilities output and the boot plan agree on the default format"
        );
    }

    #[test]
    fn the_registry_sends_a_flash_next_pack_here_and_the_plan_names_what_is_missing() {
        let dir = dir_with("probe", FLASH_NEXT_CONFIG);
        let (fam, plan) = Registry::global().probe(&dir).unwrap();
        assert_eq!((fam.id(), plan.family), ("qwen_flash_next", "qwen_flash_next"));
        assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (48, 1));
        assert_eq!(plan.layers.iter().filter(|l| l.mixer == Mixer::Gqa).count(), 12);
        assert!(plan
            .layers
            .iter()
            .chain(&plan.mtp_layers)
            .all(|l| l.ffn == Ffn::Moe && l.residual == Residual::Mhc { streams: 4 }));
        assert_eq!((plan.chat_format, plan.drafters.clone()), ("qwen", vec!["mtp", "copy"]));
        assert!(plan.missing_components().is_empty(), "text components are built");
        assert_eq!(plan.unbuilt_vision(), None, "vision_flash_next is built: images are served, not refused");
        assert!(fam.prefix_cache());
        // the family prepares images the way Qwen3.5/3.8 does (Qwen3.8's smart resize)
        let o = crate::serve::ServeOptions::new(dir.clone());
        let pre = fam.image_preprocessor(&dir, &o).unwrap().expect("a preprocessor for a built tower");
        use gb_vision::preprocessor::ImagePreprocessor;
        assert_eq!(pre.family(), gb_vision::Preprocessing::qwen38().family());
        // the plan's memory model evaluates at serving settings
        let p = plan.memory_profile(&MemoryOptions { mtp: true, vision: None, ..MemoryOptions::serving_defaults() }).unwrap();
        assert_eq!(p.family(), "qwen_flash_next");
        // A build with an unsupported window refuses before loading weights or CUDA.
        let mut o = crate::serve::ServeOptions::new(dir.clone());
        o.window_rows = 128;
        let e = match FlashNextFamily.build(plan, &BuildCtx { options: &o }) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("built with unsupported window width"),
        };
        assert!(e.contains("--window-rows"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_group_takes_the_build_that_knows_ranks_when_the_gate_hands_over_its_scan() {
        let dir = dir_with("scanned-group", FLASH_NEXT_CONFIG);
        // one bf16 tensor: enough for `Pack::open`
        let header = br#"{"x.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut f = (header.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(header);
        f.extend_from_slice(&[0, 0x3f, 0, 0x40]);
        std::fs::write(dir.join("model.safetensors"), f).unwrap();
        let mut o = crate::serve::ServeOptions::new(dir.clone());
        o.tp = Some(crate::serve::TpOptions::new(2, 0, "127.0.0.1:29600"));
        o.spec = gb_spec::SpecMode::Mtp;
        let scanned = crate::serve::ScannedPacks { target: crate::pack::Pack::open(&dir).unwrap(), draft: None };
        let plan = FlashNextFamily.probe(&dir).unwrap();
        // the refusal of an option a group cannot run comes from the group's build; one node would go on to read the pack
        let e = match FlashNextFamily.build_scanned(plan, &BuildCtx { options: &o }, scanned) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("built a group from a pack of one tensor"),
        };
        assert!(e.contains("tensor-parallel group does not support") && e.contains("--spec mtp"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_text_only_pack_without_mtp_drops_those_components() {
        let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v.as_object_mut().unwrap().remove("vision_config");
        v["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(0);
        let dir = dir_with("text", &v.to_string());
        let plan = FlashNextFamily.probe(&dir).unwrap();
        assert!(plan.vision.is_none() && plan.mtp_layers.is_empty());
        assert_eq!(plan.drafters, vec!["copy"]);
        assert!(
            !plan.required_components.contains(&"mtp_flash_next") && !plan.required_components.contains(&"vision_flash_next")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_non_exl3_or_misshapen_pack_is_refused_at_the_probe() {
        let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v["quantization_config"]["quant_method"] = serde_json::json!("gguf");
        let dir = dir_with("gguf", &v.to_string());
        let e = FlashNextFamily.probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("EXL3"), "{e:?}");
        let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v["text_config"]["num_key_value_heads"] = serde_json::json!(4);
        std::fs::write(dir.join("config.json"), v.to_string()).unwrap();
        let e = FlashNextFamily.probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("num_key_value_heads 4"), "{e:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
