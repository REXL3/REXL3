//! NemoChonk (`mistralai/NemoChonk-Nano-95B-A7B-Preview`): 40 blocks over three residual streams, 32 Gated DeltaProduct mixers
//! and 8 sparse-attention layers, a latent mixture of experts on 28 blocks and a dense feed-forward on 4.
//!
//! **What exists here.** The reader of the checkpoint's `params.json` ([`config`]), the block recipe, the memory model
//! ([`memory`]), the pack layout with its closed-world check ([`inventory`]), the device loader ([`weights`]), the trunk forward
//! ([`forward`], with its verify windows in [`verify`]), the MTP drafter ([`mtp`], [`mtp_device`]), and the engine's backend over
//! them ([`backend`], booted by [`engine`]). `build` boots the pack and the server serves it: every one of
//! [`REQUIRED_COMPONENTS`] is in `BUILT_COMPONENTS` with its row-invariance test, golden hash and oracle comparison (listed
//! there), and so is the vision tower of both models ([`vision`], [`vision_serve`]).
//!
//! **Registered.** The family is in `families::FAMILIES`; its plan names the chat format the server registers for it
//! (`mistral_v15`, over the Tekken tokenizer).
//!
//! **Two directory shapes are read.** A directory in the publisher's layout has `params.json` and no `config.json`; the
//! registry finds the family through [`ModelFamily::claims_params`]. A pack this project writes carries a small `config.json`
//! naming [`config::ARCHITECTURE`] beside the same `params.json`, so the tools that key on `config.json` (the chat-format
//! registry, the pack layout export) find it the usual way. Either way `params.json` is the one source of the geometry, and
//! either way the weights must be this project's EXL3 pack: the checkpoint as published is refused by `probe`.
//!
//! **A truncated pack.** A pack's `config.json` may carry `rexl3_truncated: {"sublayers": N, "mtp": false, "vision": false}`
//! ([`config::TRUNCATE_KEY`], [`config::Truncation`]) to serve only the first blocks of the trunk under the final readout and
//! the head, without the drafter and the tower: a bring-up shape, so that a pack of the first blocks boots before the full one
//! exists. Its output is not the model's. The plan, the memory model and the layout all read the cut configuration, so a
//! truncated pack plans no drafter cache and no tower, and a tensor past the cut is refused by name.
//!
//! **The format is proven from the tensors** ([`ModelFamily::quantization_from_tensors`]): neither shape has a
//! `quantization_config`. `probe` reads the shard headers and requires [`FORMAT_WITNESS`], the EXL3 form of a linear every
//! trunk of this family has, so the published checkpoint (the same linear as a plain `.weight`), an empty file and a file
//! that is not safetensors are refused by name. That is a witness, not the binding of every tensor to the recipe: `build` binds
//! them ([`inventory::check_dir`], headers only) before the loader ([`weights`]) reads a byte, so the forward loads its
//! weights through the layout (`tensor_inventory_nemochonk`).

pub mod backend;
#[cfg(test)]
#[path = "tests/churn.rs"]
mod churn;
pub mod config;
pub mod engine;
pub mod forward;
pub mod graph;
pub mod inventory;
pub mod memory;
pub mod mtp;
pub mod mtp_device;
pub mod pool;
pub mod prefix;
pub mod split;
pub mod step;
pub mod tp_arm;
pub mod tp_boot;
pub mod tp_runtime;
pub mod verify;
pub mod vision;
pub mod vision_serve;
pub mod weights;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, ModelFamily, PlanQuery, VisionSpec};
use config::NemoChonkConfig;
use gb_cuda::nck_geom::Geom;
use gb_engine::ServeEngine;
use serde_json::Value;
use std::path::Path;

/// The chat format's id (the server registers it: `mistral_v15`, over the Tekken tokenizer).
pub const CHAT_FORMAT: &str = "mistral_v15";
/// The tensor whose presence shows a directory is an EXL3 pack of this family: the trellis of the first sublayer's query
/// projection. The first sublayer is a mixer in every trunk, cut or whole, and a pack stores its projection as an EXL3 group;
/// the published checkpoint stores the same linear as `layers.0.attention.wq.weight`.
pub const FORMAT_WITNESS: &str = "layers.0.attention.wq.trellis";
/// The vision tower of the 95B model and of the 422B one, whose adapter ends at another width: gated apart, like the other components. The
/// server refuses images for a model until its name is in `BUILT_COMPONENTS`.
pub const VISION_TOWER: &str = "vision_nemochonk";
pub const VISION_TOWER_FLASH: &str = "vision_nemochonk_d5632";
/// The drafters this family offers: the checkpoint's own multi-token-prediction block, and the copy drafter.
pub const DRAFTERS: [&str; 2] = ["mtp", "copy"];
/// The components the family needs, all in `BUILT_COMPONENTS` (the comment there gives the gates each passed): the pack layout,
/// the three residual streams, the Gated DeltaProduct mixer (24 heads x 3 updates, key 128, value 64), the sparse attention of 16
/// query heads over one FP8 KV head and its FP8 token indexer, the latent MoE (top 10 of 512 experts at width 768), the dense
/// feed-forward (12,288), the MTP drafter and the trunk forward.
pub const REQUIRED_COMPONENTS: [&str; 9] = [
    "tensor_inventory_nemochonk",
    "wide_residual_s3",
    "gdp_h24_k128_v64",
    "attention_q16kv1_fp8",
    "dsa_token_index_fp8",
    "latent_moe_top10_l768",
    "dense_relu2_h12288",
    "mtp_nemochonk",
    "forward_nemochonk",
];
/// The same nine for the 422B model, whose kernels are other instances with their own gates: 40 recurrence heads, 32 query heads over
/// the KV head, 8 indexer heads, 1,536-wide experts, a 22,528-wide dense feed-forward, and the layout, drafter and trunk of its shapes.
/// All in `BUILT_COMPONENTS` (docs/NEMOCHONK.md, "Gates of the 422B model", gives the gates each passed).
pub const REQUIRED_COMPONENTS_FLASH: [&str; 9] = [
    "tensor_inventory_nemochonk_d5632",
    "wide_residual_s3_d5632",
    "gdp_h40_k128_v64",
    "attention_q32kv1_fp8",
    "dsa_token_index8_fp8",
    "latent_moe_top10_l1536",
    "dense_relu2_h22528",
    "mtp_nemochonk_d5632",
    "forward_nemochonk_d5632",
];

/// The components a model of this family needs.
pub fn required_components(cfg: &NemoChonkConfig) -> &'static [&'static str] {
    if cfg.geom == Geom::NANO {
        &REQUIRED_COMPONENTS
    } else {
        &REQUIRED_COMPONENTS_FLASH
    }
}

pub struct NemoChonkFamily;

impl ModelFamily for NemoChonkFamily {
    fn id(&self) -> &'static str {
        "nemochonk"
    }

    fn architectures(&self) -> &'static [&'static str] {
        &[config::ARCHITECTURE]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &[config::MODEL_TYPE]
    }

    fn claims_params(&self, params: &Value) -> bool {
        config::claims(params)
    }

    fn quantization_from_tensors(&self) -> bool {
        true
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let cfg = NemoChonkConfig::from_dir(dir).map_err(FamilyError::Config)?;
        proves_exl3(dir).map_err(FamilyError::Config)?;
        Ok(plan_for(dir, cfg))
    }

    /// The layout of the whole model `params` describes. A pack's `config.json` holds no geometry, so a directory is read through
    /// [`ModelFamily::pack_layout_of_dir`].
    fn pack_layout(&self, params: &Value) -> Option<Result<crate::pack_layout::PackLayout, String>> {
        if !config::claims(params) {
            return Some(Err(format!(
                "the NemoChonk geometry is in {}: read the directory, not its config.json",
                config::PARAMS_FILE
            )));
        }
        Some(NemoChonkConfig::from_json(params).map(|c| inventory::layout(&c)))
    }

    /// The layout of the pack in `dir`: `params.json`, cut by the `config.json` marker when there is one.
    fn pack_layout_of_dir(&self, dir: &Path) -> Option<Result<crate::pack_layout::PackLayout, String>> {
        Some(NemoChonkConfig::from_dir(dir).map(|c| inventory::layout(&c)))
    }

    /// The backend snapshots and restores a slot by copy (`prefix`); a hit equals a cold prompt bit for bit (`backend`'s tests, the
    /// engine's cached-equals-cold test included).
    fn prefix_cache(&self) -> bool {
        true
    }

    /// `--prefix-cache pool`: the entries keep the attention pages of the slots' own pool by reference (`pool`), at any slot count, on one
    /// node and on two.
    fn prefix_cache_in_pool(&self) -> bool {
        true
    }

    /// The slots the boot would hold at each window, from the pack's tensor bytes and the memory free now (`engine::boot_plan`).
    fn boot_plan(&self, o: &crate::serve::ServeOptions, q: &PlanQuery<'_>) -> Option<Result<String, ModelError>> {
        Some(engine::boot_plan(o, q))
    }

    /// A plan that names a component outside `BUILT_COMPONENTS` is refused before a byte loads, unless the bring-up override the serve
    /// layer reads is set (`serve::start` then names every ungated component).
    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        built(&plan)?;
        if let Some(t) = ctx.options.tp.as_ref().filter(|t| t.is_group()) {
            // listening before anything is read, so the follower can connect and be refused by name
            return Ok(Box::new(tp_boot::build_group(ctx.options, crate::lockstep::listen(&t.peer)?)?));
        }
        // the loader checks every tensor of the pack against the layout before a byte is read (`inventory::check_dir`)
        Ok(Box::new(engine::build_engine(ctx.options)?))
    }

    fn image_preprocessor(
        &self,
        dir: &Path,
        o: &crate::serve::ServeOptions,
    ) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, ModelError> {
        let cfg = NemoChonkConfig::from_dir(dir).map_err(ModelError::Config)?;
        Ok(match &cfg.vision {
            Some(v) => Some(std::sync::Arc::new(image_preprocessing(v, o.max_image_tokens)?)),
            None => None,
        })
    }

    /// Two ranks for the Flash geometry; the boot refuses a group of a smaller model by name ([`tp_boot::check`]).
    fn max_tp_ranks(&self) -> usize {
        2
    }

    fn run_follower(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<(), ModelError> {
        built(&plan)?;
        tp_boot::follow(ctx)
    }
}

/// Refuses a plan with an ungated component, on every rank alike, unless the bring-up override is set.
fn built(plan: &FamilyPlan) -> Result<(), ModelError> {
    if !plan.missing_components().is_empty() && std::env::var("REXL3_ALLOW_UNGATED_COMPONENTS").as_deref() != Ok("1") {
        return Err(plan.not_built("the NemoChonk engine"));
    }
    Ok(())
}

/// Refuses `dir` unless one of its safetensors headers names [`FORMAT_WITNESS`]. Headers only: no tensor data is read. A
/// shard whose header cannot be read is a refusal that names the file, whatever the other shards hold.
fn proves_exl3(dir: &Path) -> Result<(), String> {
    let mut shards: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors") && p.is_file())
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(format!("{}: {} and no *.safetensors beside it", dir.display(), config::PARAMS_FILE));
    }
    let mut found = false;
    for shard in &shards {
        let (_, header) = gb_exl3::checkpoint::read_header(shard).map_err(|e| e.to_string())?;
        found |= header.contains_key(FORMAT_WITNESS);
    }
    if found {
        Ok(())
    } else {
        Err(format!(
            "{}: no shard holds `{FORMAT_WITNESS}`: not an EXL3 pack of this family (the checkpoint as published is quantized \
             into a pack first)",
            dir.display()
        ))
    }
}

/// The most language-model tokens one image takes: the merged grid of the largest image, and one break or end token a row.
pub fn max_image_tokens(v: &config::VisionShape) -> usize {
    let side = v.max_image / (v.patch * v.merge);
    side * side + side
}

/// The image preprocessing of a server that lets an image take `max_tokens` prompt tokens: an image that would take more is scaled down.
pub fn image_preprocessing(v: &config::VisionShape, max_tokens: usize) -> Result<gb_vision::pixtral::Pixtral, ModelError> {
    if (v.patch, v.merge) != (gb_vision::pixtral::PATCH, gb_vision::pixtral::MERGE) {
        return Err(ModelError::Config(format!(
            "the tower's {}-pixel patches in squares of {}x{} are not the preprocessing's",
            v.patch, v.merge, v.merge
        )));
    }
    gb_vision::pixtral::Pixtral::new(v.max_image, max_tokens).map_err(|e| ModelError::Config(e.to_string()))
}

/// What the family tells the engine core about a checkpoint whose `params.json` has been read. The layer list stays empty: the
/// core's layer triples have no Gated DeltaProduct mixer and no three-stream residual, and the family keeps its own recipe
/// ([`NemoChonkConfig::blocks`]), as the looped family does.
pub fn plan_for(dir: &Path, cfg: NemoChonkConfig) -> FamilyPlan {
    let vision = cfg.vision.as_ref().map(|v| VisionSpec {
        tower: if cfg.geom == Geom::NANO { VISION_TOWER } else { VISION_TOWER_FLASH },
        patch_size: v.patch,
        merge_size: v.merge,
        temporal_patch_size: 1,
        out_hidden: cfg.geom.dim,
        image_token_id: v.image_token_id,
        max_image_tokens: max_image_tokens(v),
    });
    let drafters = if cfg.mtp.is_some() { DRAFTERS.to_vec() } else { vec!["copy"] };
    FamilyPlan {
        family: "nemochonk",
        dir: dir.to_path_buf(),
        layers: Vec::new(),
        mtp_layers: Vec::new(),
        required_components: required_components(&cfg).to_vec(),
        memory: Box::new(memory::NemoChonkMemorySource::new(cfg)),
        vision,
        chat_format: CHAT_FORMAT,
        drafters,
    }
}

#[cfg(test)]
mod tests {
    use super::config::tests::PARAMS;
    use super::*;
    use crate::family::{missing_components, Registry, BUILT_COMPONENTS, PARAMS_FILE};
    use crate::memory::MemoryOptions;

    const PACK_CONFIG: &str = include_str!("../../../../../testdata/nemochonk/config.json");

    /// A scratch directory with these files, removed when the value drops.
    struct Scratch(std::path::PathBuf);
    impl std::ops::Deref for Scratch {
        type Target = Path;
        fn deref(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn dir_with(tag: &str, files: &[(&str, &str)]) -> Scratch {
        let dir = std::env::temp_dir().join(format!("rexl3-nemochonk-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, text) in files {
            std::fs::write(dir.join(name), text).unwrap();
        }
        Scratch(dir)
    }

    /// A header-only safetensors file naming one tensor (the probe reads headers, never data). The header is padded to 120
    /// bytes, so its 8-byte length prefix is text too.
    fn shard_naming(tensor: &str) -> String {
        let mut json = format!(r#"{{"{tensor}":{{"dtype":"I16","shape":[1,1,16],"data_offsets":[0,32]}}}}"#);
        assert!(json.len() <= 120);
        while json.len() < 120 {
            json.push(' ');
        }
        let mut file = String::from_utf8((json.len() as u64).to_le_bytes().to_vec()).unwrap();
        file.push_str(&json);
        file
    }

    /// The shard of a pack: it names the witness.
    fn pack_shard() -> String {
        shard_naming(FORMAT_WITNESS)
    }

    fn registry() -> Registry {
        Registry::new(&[&NemoChonkFamily, &crate::families::qwen::QwenFamily]).unwrap()
    }

    #[test]
    fn a_pack_with_no_config_json_is_found_by_its_params_and_planned() {
        let dir = dir_with("params-only", &[(PARAMS_FILE, PARAMS), ("model-00001-of-00001.safetensors", &pack_shard())]);
        let (family, plan) = registry().probe(&dir).unwrap();
        assert_eq!(family.id(), "nemochonk");
        assert_eq!(plan.family, "nemochonk");
        assert_eq!(plan.drafters, ["mtp", "copy"]);
        assert!(plan.layers.is_empty() && plan.mtp_layers.is_empty());
        let v = plan.vision.clone().unwrap();
        // 1,540 px / 14 px patches / 2 x 2 merge = 55 a side: 3,025 image tokens and 55 row ends
        assert_eq!(
            (v.tower, v.patch_size, v.merge_size, v.out_hidden, v.image_token_id, v.max_image_tokens),
            (VISION_TOWER, 14, 2, 3072, 10, 3080)
        );
        assert_eq!(plan.unbuilt_vision(), None);
        let p = plan.memory_profile(&MemoryOptions { mtp: true, vision: None, ..MemoryOptions::serving_defaults() }).unwrap();
        assert_eq!(p.kv_bytes_per_token(), 5_280 + 660);
        assert_eq!(p.state_bytes_per_seq(), 28_409_856);
    }

    #[test]
    fn the_published_checkpoint_and_files_that_are_not_shards_are_refused_by_name() {
        // the checkpoint as published: the same linear as a plain weight, in either directory shape
        let plain = shard_naming("layers.0.attention.wq.weight");
        let dir = dir_with("source", &[(PARAMS_FILE, PARAMS), ("consolidated-00001-of-00001.safetensors", &plain)]);
        let e = registry().probe(&dir).err().unwrap().to_string();
        assert!(e.contains("no shard holds `layers.0.attention.wq.trellis`") && e.contains("not an EXL3 pack"), "{e}");
        let dir = dir_with(
            "source-config",
            &[("config.json", PACK_CONFIG), (PARAMS_FILE, PARAMS), ("consolidated.safetensors", &plain)],
        );
        let e = registry().probe(&dir).err().unwrap().to_string();
        assert!(e.contains("not an EXL3 pack"), "{e}");
        // an empty file and a file that is not safetensors are refused and named, even beside a good shard
        for (tag, junk) in [("empty", ""), ("junk", "not a safetensors file at all")] {
            let dir = dir_with(tag, &[(PARAMS_FILE, PARAMS), ("a.safetensors", junk), ("b.safetensors", &pack_shard())]);
            let e = registry().probe(&dir).err().unwrap().to_string();
            assert!(e.contains("a.safetensors"), "{e}");
        }
        // the witness in a later shard is enough
        let dir = dir_with("second", &[(PARAMS_FILE, PARAMS), ("a.safetensors", &plain), ("b.safetensors", &pack_shard())]);
        assert_eq!(registry().probe(&dir).unwrap().0.id(), "nemochonk");
    }

    #[test]
    fn a_pack_with_a_config_json_is_found_by_its_architecture_and_reads_the_same_params() {
        let dir = dir_with("pack", &[("config.json", PACK_CONFIG), (PARAMS_FILE, PARAMS), ("model.safetensors", &pack_shard())]);
        let (family, plan) = registry().probe(&dir).unwrap();
        assert_eq!((family.id(), plan.family), ("nemochonk", "nemochonk"));
        // by model type when the config names no architecture
        let dir = dir_with(
            "pack-type",
            &[("config.json", r#"{"model_type":"nemochonk"}"#), (PARAMS_FILE, PARAMS), ("model.safetensors", &pack_shard())],
        );
        assert_eq!(registry().probe(&dir).unwrap().0.id(), "nemochonk");
        // the config.json alone is not a checkpoint
        let dir = dir_with("pack-bare", &[("config.json", PACK_CONFIG), ("model.safetensors", &pack_shard())]);
        let e = registry().probe(&dir).err().unwrap().to_string();
        assert!(e.contains(PARAMS_FILE), "{e}");
    }

    #[test]
    fn a_truncated_pack_plans_its_own_blocks() {
        let config = r#"{"architectures": ["NemoChonkForCausalLM"], "model_type": "nemochonk",
            "rexl3_truncated": {"sublayers": 7, "mtp": false, "vision": false, "note": "bring-up"}}"#;
        let dir = dir_with("truncated", &[("config.json", config), (PARAMS_FILE, PARAMS), ("model.safetensors", &pack_shard())]);
        let (_, plan) = registry().probe(&dir).unwrap();
        // no drafter block in a truncated trunk, and no tower when the marker leaves it out
        assert_eq!(plan.drafters, ["copy"]);
        assert!(plan.vision.is_none());
        let opts = MemoryOptions { mtp: false, vision: None, ..MemoryOptions::serving_defaults() };
        let p = plan.memory_profile(&opts).unwrap();
        // one attention layer and three Gated DeltaProduct layers
        assert_eq!((p.kv_bytes_per_token(), p.recurrent_layers(), p.state_bytes_per_seq()), (660, 3, 3 * 887_808));
        assert!(plan.memory_profile(&MemoryOptions { mtp: true, ..opts }).is_err());
        // a cut inside a block is refused by name
        let bad = config.replace("\"sublayers\": 7", "\"sublayers\": 6");
        let dir =
            dir_with("truncated-bad", &[("config.json", &bad), (PARAMS_FILE, PARAMS), ("model.safetensors", &pack_shard())]);
        let e = registry().probe(&dir).err().unwrap().to_string();
        assert!(e.contains("config.json: `rexl3_truncated/sublayers` is 6"), "{e}");
    }

    #[test]
    fn the_layout_is_read_from_the_directory_and_a_short_pack_is_refused_in_bounded_words() {
        let config = r#"{"architectures": ["NemoChonkForCausalLM"], "model_type": "nemochonk",
            "rexl3_truncated": {"sublayers": 7, "mtp": false, "vision": false}}"#;
        let dir = dir_with("layout-dir", &[("config.json", config), (PARAMS_FILE, PARAMS), ("model.safetensors", &pack_shard())]);
        // the directory gives the cut model's layout; a config.json value alone has no geometry
        let l = NemoChonkFamily.pack_layout_of_dir(&dir).unwrap().unwrap();
        assert_eq!(l.counts().0, 1024 + 15 + 4 + 4 + 2 + 2 + 1);
        let root: Value = serde_json::from_str(config).unwrap();
        assert!(NemoChonkFamily.pack_layout(&root).unwrap().unwrap_err().contains("geometry is in params.json"));
        let whole: Value = serde_json::from_str(PARAMS).unwrap();
        assert_eq!(
            NemoChonkFamily.pack_layout(&whole).unwrap().unwrap().counts(),
            inventory::layout(&config::tests::real()).counts()
        );
        // a shard with one linear: every other tensor is a finding, named up to the bound and counted after it
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let e = inventory::check_dir(&dir, &cfg).unwrap_err();
        let n: usize = e.split(" (").nth(1).and_then(|t| t.split(' ').next()).and_then(|t| t.parse().ok()).expect(&e);
        assert!(n > 1_000, "{n}: every tensor but the witness's trellis is missing");
        assert!(e.contains(&format!("and {} more findings", n - inventory::FINDINGS_NAMED)), "{e}");
        assert!(e.len() < 4_000, "{}", e.len());
    }

    /// A bring-up pack may keep the MTP block beside a cut trunk only by saying so, and its layout is the cut's plus the block's.
    #[test]
    fn a_cut_pack_keeps_the_drafter_only_when_it_says_the_block_reads_the_cut() {
        let flash = include_str!("../../../../../testdata/nemochonk/params_flash.json");
        let read = |marker: &str| {
            let config = format!(
                r#"{{"architectures": ["NemoChonkForCausalLM"], "model_type": "nemochonk", "rexl3_truncated": {marker}}}"#
            );
            NemoChonkConfig::from_dir(&dir_with("cut-mtp", &[(PARAMS_FILE, flash), ("config.json", &config)]))
        };
        let names = |c: &NemoChonkConfig| -> std::collections::BTreeSet<String> {
            inventory::layout(c).tensors_at(2).keys().cloned().collect()
        };
        let whole = config::NemoChonkConfig::from_json(&serde_json::from_str(flash).unwrap()).unwrap();
        let plain = read(r#"{"sublayers": 9, "mtp": false, "vision": false}"#).unwrap();
        let kept = read(r#"{"sublayers": 9, "mtp": true, "vision": false, "mtp_reads_cut": true}"#).unwrap();
        assert_eq!((kept.sublayers(), kept.truncated_from, kept.mtp, kept.vision), (9, Some(92), whole.mtp, None));
        let mut want = names(&plain);
        want.extend(names(&whole).into_iter().filter(|n| n.starts_with("mtp_")));
        assert_eq!(names(&kept), want);
        assert!(want.len() > names(&plain).len() + 1000);
        for (marker, says) in [
            (r#"{"sublayers": 9, "mtp": true, "vision": false}"#, "keeps the MTP block with 9 of the 92"),
            (r#"{"sublayers": 9, "mtp": true, "vision": false, "mtp_reads_cut": false}"#, "keeps the MTP block with 9 of the 92"),
            (r#"{"sublayers": 9, "mtp": false, "vision": false, "mtp_reads_cut": true}"#, "needs `mtp: true` and a cut trunk"),
            (r#"{"sublayers": 92, "mtp": true, "vision": false, "mtp_reads_cut": true}"#, "needs `mtp: true` and a cut trunk"),
            (r#"{"sublayers": 9, "mtp": true, "vision": false, "mtp_reads_cut": 1}"#, "`rexl3_truncated/mtp_reads_cut` is 1"),
        ] {
            let e = read(marker).unwrap_err();
            assert!(e.contains(says), "{e}");
        }
    }

    /// The 422B model's kernels are other instances than Nano's, so none of Nano's gated names stands for one of them.
    #[test]
    fn the_flash_plan_names_its_own_components() {
        let flash = include_str!("../../../../../testdata/nemochonk/params_flash.json");
        let dir = dir_with("flash-parts", &[(PARAMS_FILE, flash), ("model.safetensors", &pack_shard())]);
        let plan = NemoChonkFamily.probe(&dir).unwrap();
        assert_eq!(plan.required_components, REQUIRED_COMPONENTS_FLASH);
        let v = plan.vision.clone().unwrap();
        assert_eq!((v.tower, v.out_hidden, v.max_image_tokens), (VISION_TOWER_FLASH, 5632, 3080));
        assert_eq!(plan.unbuilt_vision(), None);
        assert!(REQUIRED_COMPONENTS_FLASH.iter().all(|c| !REQUIRED_COMPONENTS.contains(c)));
        assert_eq!(plan.missing_components(), Vec::<&str>::new());
    }

    #[test]
    fn every_required_component_and_both_towers_are_built() {
        // each name joined BUILT_COMPONENTS with its row-invariance test, golden hash and oracle comparison (the comment there)
        assert_eq!(missing_components(&REQUIRED_COMPONENTS), Vec::<&str>::new());
        assert!(BUILT_COMPONENTS.contains(&VISION_TOWER) && BUILT_COMPONENTS.contains(&VISION_TOWER_FLASH));
        let dir = dir_with("build", &[(PARAMS_FILE, PARAMS), ("model.safetensors", &pack_shard())]);
        let plan = NemoChonkFamily.probe(&dir).unwrap();
        assert!(plan.missing_components().is_empty(), "{:?}", plan.missing_components());
        assert!(NemoChonkFamily.prefix_cache(), "the backend snapshots and restores a slot");
    }

    /// The server's token limit an image bounds its longest side, so an image is scaled down and the tower is sized for no more.
    #[test]
    fn the_preprocessing_keeps_to_the_servers_token_limit() {
        let dir = dir_with("pixels", &[(PARAMS_FILE, PARAMS), ("model.safetensors", &pack_shard())]);
        let mut o = crate::serve::ServeOptions::new(dir.to_path_buf());
        for (limit, canvas, tokens) in [(3080, (1540, 1540), 3080), (4096, (1540, 1540), 3080), (1000, (868, 868), 992)] {
            o.max_image_tokens = limit;
            let plan = NemoChonkFamily.image_preprocessor(&dir, &o).unwrap().unwrap().plan(4000, 4000).unwrap();
            assert_eq!((plan.canvas, plan.tokens), (canvas, tokens), "{limit}");
        }
        o.max_image_tokens = 1;
        assert!(NemoChonkFamily.image_preprocessor(&dir, &o).is_err());
    }

    #[test]
    fn a_directory_that_is_not_a_checkpoint_is_refused() {
        // params.json with no weights beside it
        let dir = dir_with("noweights", &[(PARAMS_FILE, PARAMS)]);
        let e = registry().probe(&dir).err().unwrap().to_string();
        assert!(e.contains("no *.safetensors"), "{e}");
        // a params.json this family claims and refuses: the refusal names the field
        let bad = PARAMS.replace("\"num_householder\": 3", "\"num_householder\": 2");
        assert_ne!(bad, PARAMS);
        let dir = dir_with("badfield", &[(PARAMS_FILE, &bad), ("model.safetensors", &pack_shard())]);
        let e = registry().probe(&dir).err().unwrap().to_string();
        assert!(e.contains("params.json: `gdp/num_householder` is 2"), "{e}");
        // a params.json no family reads
        let dir = dir_with("foreign", &[(PARAMS_FILE, r#"{"dim": 4096, "n_layers": 32}"#), ("model.safetensors", &pack_shard())]);
        let e = registry().probe(&dir).err().unwrap().to_string();
        assert!(e.contains("no family reads this params.json"), "{e}");
        // and one that is not JSON
        let dir = dir_with("notjson", &[(PARAMS_FILE, "{"), ("model.safetensors", &pack_shard())]);
        assert!(registry().probe(&dir).err().unwrap().to_string().contains("params.json"));
    }

    #[test]
    fn a_config_json_always_decides_when_there_is_one() {
        // another family's config beside this family's params: the config.json path runs and its own checks apply
        // (the two names are all the registry's detection reads of a config.json)
        let qwen = r#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5"}"#;
        let dir = dir_with("mixed", &[("config.json", qwen), (PARAMS_FILE, PARAMS), ("model.safetensors", &pack_shard())]);
        assert_eq!(registry().detect(&serde_json::from_str(qwen).unwrap()).unwrap().id(), "qwen3_5");
        // and the probe goes to that family, whose own checks decide: this family's params.json is never consulted
        match registry().probe(&dir) {
            Ok((family, _)) => assert_eq!(family.id(), "qwen3_5"),
            Err(e) => assert!(!e.to_string().contains(PARAMS_FILE) && !e.to_string().contains("EXL3 pack of this family"), "{e}"),
        }
    }

    /// A family that claims every params.json, with or without the tensor proof.
    struct Greedy(bool);
    impl ModelFamily for Greedy {
        fn id(&self) -> &'static str {
            if self.0 {
                "greedy_proven"
            } else {
                "greedy"
            }
        }
        fn architectures(&self) -> &'static [&'static str] {
            if self.0 {
                &["GreedyProven"]
            } else {
                &["Greedy"]
            }
        }
        fn claims_params(&self, _: &Value) -> bool {
            true
        }
        fn quantization_from_tensors(&self) -> bool {
            self.0
        }
        fn probe(&self, _: &Path) -> Result<FamilyPlan, FamilyError> {
            Err(FamilyError::Config("the greedy family was reached".into()))
        }
        fn build(&self, plan: FamilyPlan, _: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
            Err(plan.not_built("greedy"))
        }
    }

    #[test]
    fn the_registry_refuses_two_claims_and_a_claim_without_the_tensor_proof() {
        let dir = dir_with("claims", &[(PARAMS_FILE, PARAMS), ("model.safetensors", &pack_shard())]);
        let two = Registry::new(&[&NemoChonkFamily, &Greedy(true)]).unwrap();
        let e = two.probe(&dir).err().unwrap().to_string();
        assert!(e.contains("claimed by more than one family: nemochonk, greedy_proven"), "{e}");
        let unproven = Registry::new(&[&Greedy(false)]).unwrap();
        let e = unproven.probe(&dir).err().unwrap().to_string();
        assert!(e.contains("`greedy` claims this checkpoint but does not prove its format from the tensors"), "{e}");
        // one proven claim reaches the family
        let one = Registry::new(&[&Greedy(true)]).unwrap();
        assert!(one.probe(&dir).err().unwrap().to_string().contains("the greedy family was reached"));
        // the registered family claims it through its params.json, and only it
        let (family, _) = Registry::global().probe(&dir).unwrap();
        assert_eq!(family.id(), "nemochonk");
        // and a directory with neither file fails as before, naming config.json
        let empty = dir_with("no-files", &[]);
        assert!(Registry::global().probe(&empty).err().unwrap().to_string().contains("config.json"));
    }
}
