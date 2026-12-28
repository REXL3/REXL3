//! Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, model type `qwen4_moe`): the probe, the pack layout, the memory model and
//! the capability report.
//!
//! The model is the Flash-Next recipe (`families::qwen_flash_next`: gated delta net and gated grouped-query attention with a QSA
//! indexer, a softmax top-k MoE with a shared expert, four low-rank hyper-connection streams, a hashed n-gram stage, one MTP
//! layer) at the widths of the MiniCPM-V-4.7 builds (hidden 2,048, 16 query heads over 2 KV heads, 32 GDN value heads, 256
//! experts of 512), with a 27-block vision tower. The math is that family's; the shapes are new to it.
//!
//! The engine is that family's (`families::qwen_flash_next::engine`): its config names the member (`config::Member`, from
//! `model_type`), the member picks the sizes the shape check accepts, the kernel builds the model runs on (`config::Geom`), the
//! DFlash2 draft that fits and what that draft reads at a tap. A pack written to this family's layout ([`inventory::layout`]) binds
//! in that engine's weight map (a test here says so for every text tensor).
//!
//! What is gated. The kernels at this model's sizes are gated at kernel level (golden hashes, CPU references, row invariance:
//! `gdn_hv32`, `attention_q16kv2`, `coopmk_h2048_i512`, the 16-head sparse attention, the 128-wide n-gram row decode, the
//! 16-over-2 draft attention), and the forward at model level on the release pack (`crates/model/tests/qwen4_moe_forward.rs`:
//! against the transformers reference on held-out rows, tiled prefill on several grids and windows equal to serial bit for bit).
//! Its own components are therefore in `BUILT_COMPONENTS`:
//!
//! * `qsa_indexer_q16`: the sparse attention for 16 query heads in groups of 8;
//! * `ngram_embedding_row128`: the n-gram stage with table rows of 128 codes (the coded table or the stored rows);
//! * `hc_lowrank_h2048_r256`: the hyper-connection pre-mix at width 2,048 and rank 256 on the generic kernels (the specialised
//!   decode path is built for 2,560 / 320 only; measured at 88% of its byte roof a decode step, so no specialised kernel is needed);
//! * `forward_qwen4_moe`: the serial forward, prefill, windows and engine at this geometry.
//!
//! Not built: `vision_qwen4_moe`, the tower with a 2,048-wide merger, its splice into the hyper-connection trunk and the image
//! rows' positions in the indexer. A server asked for images refuses by naming it. [`BRINGUP_ENV`] still boots a plan with a
//! missing component (a new geometry of this family) with a warning.

pub mod config;
pub mod inventory;
pub mod memory;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, MemorySource, ModelFamily, VisionSpec};
use crate::memory::MemoryOptions;
use config::Qwen4MoeConfig;
use gb_engine::ServeEngine;
use gb_sched::{MemoryError, MemoryProfile};
use serde_json::Value;
use std::path::Path;

/// Everything a Qwen4-MoE engine runs on: the components it shares with its two twins, then its own.
pub const REQUIRED: &[&str] = &[
    "exl3_linear",
    "gdn_hv32",
    "attention_q16kv2",
    "coopmk_h2048_i512",
    "moe_softmax_topk",
    "hc_lowrank",
    "qsa_indexer_q16",
    "ngram_embedding_row128",
    "hc_lowrank_h2048_r256",
    "forward_qwen4_moe",
];

/// The server's switch past the component gate (`serve::ungated_override`): with it set to `1` this family builds its engine before
/// the forward is gated against the reference, and the server names every ungated component on stderr and in the boot facts.
pub const BRINGUP_ENV: &str = "REXL3_ALLOW_UNGATED_COMPONENTS";

pub struct Qwen4MoeFamily;

impl ModelFamily for Qwen4MoeFamily {
    fn id(&self) -> &'static str {
        "qwen4_moe"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["Qwen4MoeForConditionalGeneration"]
    }
    fn model_types(&self) -> &'static [&'static str] {
        &["qwen4_moe"]
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let root = read_config(dir)?;
        crate::family::require_exl3(&root)?;
        let cfg = Qwen4MoeConfig::from_json(&root).map_err(FamilyError::Config)?;
        cfg.check_shapes().map_err(FamilyError::Config)?;
        let mut required = REQUIRED.to_vec();
        let mut drafters = vec!["copy"];
        if cfg.text.mtp_layers > 0 {
            // the head's tensors are the Flash-Next head's, name for name; its forward is wired with the engine
            required.push("mtp_flash_next");
            drafters.insert(0, "mtp");
        }
        Ok(FamilyPlan {
            family: self.id(),
            dir: dir.to_path_buf(),
            layers: cfg.text.layer_specs(),
            mtp_layers: cfg.text.mtp_specs(),
            vision: vision_spec(&cfg),
            chat_format: "qwen4",
            drafters,
            required_components: required,
            memory: Box::new(Qwen4MoeMemorySource(cfg)),
        })
    }

    fn pack_layout(&self, config: &Value) -> Option<Result<crate::pack_layout::PackLayout, String>> {
        Some(Qwen4MoeConfig::from_json(config).and_then(|c| c.check_shapes().and_then(|()| inventory::layout(&c))))
    }

    fn kv_tokens_adjustable(&self) -> bool {
        true
    }
    /// The engine's prefix cache is Flash-Next's (snapshot and restore of the GDN state, the paged KV, the indexer pools and the
    /// draft ring at this member's widths); on the release pack a cache hit gives the cold reply token for token.
    fn prefix_cache(&self) -> bool {
        true
    }

    /// `--prefix-cache pool` for this member too: it is the same engine (`build` below), so the pool-page cache is planned and kept as for
    /// Flash-Next (`qwen_flash_next::engine::plan_for_slots`).
    fn prefix_cache_in_pool(&self) -> bool {
        true
    }

    /// The engine is the Flash-Next engine at this model's widths (`families::qwen_flash_next::engine`, which reads the member from
    /// the config's `model_type`). A plan that names a component outside `BUILT_COMPONENTS` is refused by naming it, unless
    /// [`BRINGUP_ENV`] opts into the ungated bring-up build.
    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() {
            if std::env::var(BRINGUP_ENV).ok().as_deref() != Some("1") {
                return Err(plan.not_built("Qwen4-MoE engine"));
            }
        }
        Ok(Box::new(crate::families::qwen_flash_next::engine::build_engine(ctx.options)?))
    }

    fn image_preprocessor(
        &self,
        _dir: &Path,
        _o: &crate::serve::ServeOptions,
    ) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, ModelError> {
        Ok(Some(std::sync::Arc::new(gb_vision::Preprocessing::qwen38())))
    }
}

fn read_config(dir: &Path) -> Result<Value, FamilyError> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| FamilyError::Config(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| FamilyError::Config(format!("config.json: {e}")))
}

/// The vision component, when the config has a tower: the Flash-Next-width tower is built for this family
/// (`vision_qwen4_moe` is in `BUILT_COMPONENTS`), and its features are priced at this model's own hidden rows (2,048).
fn vision_spec(cfg: &Qwen4MoeConfig) -> Option<VisionSpec> {
    let v = cfg.vision.as_ref()?;
    Some(VisionSpec {
        tower: "vision_qwen4_moe",
        patch_size: v.patch_size,
        merge_size: v.merge_size,
        temporal_patch_size: v.temporal_patch_size,
        out_hidden: v.out_hidden,
        image_token_id: cfg.image_token_id?,
        max_image_tokens: 4096,
    })
}

/// The memory model of a Qwen4-MoE pack, ready to be evaluated at any serving settings.
///
/// The profile is priced in the format the process serves, exactly as the boot prices it: `--kv-dtype` is the flag's surface and
/// takes only `bf16`, so a flagged or default boot is the bf16 plan, and the experimental `REXL3_QFN_KV=int8|q4` override prices
/// its own pages so the capabilities output matches the cache the process allocates. A value the format reader refuses is
/// refused here rather than silently planned as bf16.
pub struct Qwen4MoeMemorySource(pub Qwen4MoeConfig);

impl MemorySource for Qwen4MoeMemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        let kv_fmt = gb_cuda::qfn_kv::QfnKvFmt::configured().map_err(MemoryError::Inconsistent)?;
        memory::memory_profile_with_kv(&self.0, opts, kv_fmt)
    }
}

#[cfg(test)]
mod tests {
    use super::config::tests::QWEN4_CONFIG;
    use super::*;
    use crate::family::{Ffn, Mixer, Registry, Residual};

    fn pack_config() -> Value {
        serde_json::from_str(QWEN4_CONFIG).unwrap()
    }

    fn dir_with(name: &str, cfg: &Value) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-qwen4-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        dir
    }

    #[test]
    fn the_memory_source_prices_the_format_the_process_serves() {
        // the flag's surface is exact (bf16), so a flagged or default boot is the bf16 plan byte for byte, whoever asks
        let cfg = Qwen4MoeConfig::from_json(&pack_config()).unwrap();
        let opts =
            MemoryOptions { window_rows: 16, prefill_rows: 512, max_context: 131_072, mtp: false, vision: None, trees: false };
        let served = Qwen4MoeMemorySource(cfg.clone()).profile(&opts).unwrap();
        assert_eq!(served, super::memory::memory_profile(&cfg, &opts).unwrap());
    }

    #[test]
    fn the_registry_sends_a_qwen4_pack_here_and_the_plan_is_built() {
        let dir = dir_with("probe", &pack_config());
        let (fam, plan) = Registry::global().probe(&dir).unwrap();
        assert_eq!((fam.id(), plan.family), ("qwen4_moe", "qwen4_moe"));
        assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (40, 1));
        assert_eq!(plan.layers.iter().filter(|l| l.mixer == Mixer::Gqa).count(), 10);
        assert!(plan
            .layers
            .iter()
            .chain(&plan.mtp_layers)
            .all(|l| l.ffn == Ffn::Moe && l.residual == Residual::Mhc { streams: 4 }));
        assert_eq!((plan.chat_format, plan.drafters.clone()), ("qwen4", vec!["mtp", "copy"]));
        // every component the text model and vision tower run on is built
        assert!(plan.missing_components().is_empty(), "{:?}", plan.missing_components());
        assert_eq!(plan.unbuilt_vision(), None);
        assert!(fam.prefix_cache(), "the cache is offered on this family");
        let p = plan.memory_profile(&MemoryOptions { mtp: true, vision: None, ..MemoryOptions::serving_defaults() }).unwrap();
        assert_eq!(p.family(), "qwen4_moe");
        // a plan that names a component outside BUILT_COMPONENTS is still refused by name, before any device work
        let mut plan = plan;
        plan.required_components.push("forward_qwen4_moe_unbuilt_probe");
        if std::env::var(BRINGUP_ENV).ok().as_deref() != Some("1") {
            let o = crate::serve::ServeOptions::new(dir.clone());
            let e = match Qwen4MoeFamily.build(plan, &BuildCtx { options: &o }) {
                Err(e) => e.to_string(),
                Ok(_) => panic!("built without its components"),
            };
            assert!(e.contains("forward_qwen4_moe_unbuilt_probe") && e.contains("not built"), "{e}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The tower is built for this family: the plan names it, the family's preprocessing is Qwen3.8's smart resize, and its
    /// feature rows are priced at this model's own hidden width. A pack whose vision config is another width is refused by name.
    #[test]
    fn the_vision_tower_is_built_and_priced_at_this_familys_width() {
        let dir = dir_with("vision", &pack_config());
        let (fam, plan) = Registry::global().probe(&dir).unwrap();
        let spec = plan.vision.clone().expect("the config carries a tower");
        assert_eq!((spec.tower, spec.out_hidden), ("vision_qwen4_moe", 2048), "this model's hidden width, not Flash-Next's 2560");
        assert_eq!((spec.patch_size, spec.merge_size, spec.temporal_patch_size), (16, 2, 2));
        assert!(plan.unbuilt_vision().is_none(), "the tower is a built component");
        let o = crate::serve::ServeOptions::new(dir.clone());
        assert!(fam.image_preprocessor(&dir, &o).unwrap().is_some(), "the Qwen3.8 smart resize is this family's preprocessing");
        let opts =
            MemoryOptions { vision: Some(crate::memory::VisionOptions::SERVER_DEFAULT), ..MemoryOptions::serving_defaults() };
        let p = plan.memory_profile(&opts).unwrap();
        let v = p.vision().expect("a request with a tower in flight is priced");
        // 4,096 tokens x 2,048 x 2 B = 16 MiB of feature rows per image, and the encoder's scratch beside them
        assert_eq!(v.feature_bytes_per_image, 4096 * 2048 * 2);
        assert!(v.encoder_scratch_bytes > 0 && v.weight_bytes.is_none(), "the loader measures the weights");
        let none = plan.memory_profile(&MemoryOptions { vision: None, ..MemoryOptions::serving_defaults() }).unwrap();
        assert!(none.vision().is_none(), "nothing is priced without vision");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_layout_is_declared_for_a_source_checkpoint_and_for_a_pack() {
        // the checkpoint's own config (no `quantization_config`): what the quantizer reads before it writes a pack
        let source = super::config::tests::source_config();
        assert!(source.get("quantization_config").is_none());
        let dir = dir_with("layout", &source);
        let from_source = crate::pack_layout::for_model(&dir).unwrap();
        std::fs::write(dir.join("config.json"), pack_config().to_string()).unwrap();
        let from_pack = crate::pack_layout::for_model(&dir).unwrap();
        assert_eq!(from_source.sha256(), from_pack.sha256());
        assert_eq!(from_source.family, "qwen4_moe");
        // a config of another geometry is refused by name, not laid out
        let mut bad = source.clone();
        bad["text_config"]["hc_lowrank"] = serde_json::json!(320);
        let e = Qwen4MoeFamily.pack_layout(&bad).unwrap().unwrap_err();
        assert!(e.contains("hc_lowrank 320"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_non_exl3_or_misshapen_pack_is_refused_at_the_probe() {
        let mut v = pack_config();
        v["quantization_config"]["quant_method"] = serde_json::json!("gguf");
        let dir = dir_with("gguf", &v);
        let e = Qwen4MoeFamily.probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("EXL3"), "{e:?}");
        let mut v = pack_config();
        v["text_config"]["num_attention_heads"] = serde_json::json!(24);
        std::fs::write(dir.join("config.json"), v.to_string()).unwrap();
        let e = Qwen4MoeFamily.probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("num_attention_heads 24"), "{e:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The other member of the recipe drafts with its own geometry: Qwen4-35B-A3B's draft taps layers 19..35, has 16 query over 2
    /// key/value heads, and reads the next layer's attention input. With `REXL3_QWEN4_DRAFT_DIR` (CPU, headers only) the local pack
    /// passes the structural check for that target and is refused for a Flash-Next target by name.
    #[test]
    fn the_qwen4_member_taps_its_own_layers_and_its_draft_fits_only_it() {
        use crate::draft::DraftGeom;
        use crate::families::qwen_flash_next::config::{FlashNextConfig, Member, TapRead};
        use crate::families::qwen_flash_next::dflash::{check_dir, tap_of_in};
        use config::tests::QWEN4_CONFIG;
        let q4 = FlashNextConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/qwen4_moe/config.json")).unwrap(),
        )
        .unwrap();
        let f = FlashNextConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/qwen_flash_next/config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!((q4.member, f.member), (Member::Qwen4Moe, Member::FlashNext));
        assert_eq!((q4.member.tap_read(), f.member.tap_read()), (TapRead::NextAttnMix, TapRead::StreamMean));
        let g = q4.member.draft_geom();
        assert_eq!((g.tap_layers, g.q_heads, g.kv_heads, g.hidden), ([19, 23, 27, 31, 35], 16, 2, 2048));
        assert_eq!((19..40).filter_map(|l| tap_of_in(g, l)).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4]);
        assert_eq!(f.member.draft_geom(), &DraftGeom::FLASH_NEXT);
        // each member's config passes its own shape check and names the kernel builds it runs on
        q4.check_shapes().unwrap();
        let geom = q4.geom().unwrap();
        assert_eq!(
            (geom.gdn, geom.attn, geom.ple_row, geom.moe_kc),
            (
                gb_cuda::gdn::GdnShape::Hv32,
                gb_cuda::attention::AttnShape::Q16Kv2,
                128,
                crate::families::qwen_flash_next::config::QWEN4_MOE_KC
            )
        );
        assert_eq!(f.geom().unwrap(), crate::families::qwen_flash_next::config::Geom::FLASH_NEXT);
        let Ok(dir) = std::env::var("REXL3_QWEN4_DRAFT_DIR") else {
            eprintln!("not run: REXL3_QWEN4_DRAFT_DIR is unset (the draft pack half)");
            return;
        };
        let c = check_dir(std::path::Path::new(&dir), &q4).unwrap();
        assert_eq!(c.geometry, g.name);
        let e = check_dir(std::path::Path::new(&dir), &f).unwrap_err().to_string();
        assert!(e.contains("hidden") || e.contains("2048"), "{e}");
        eprintln!("ran: the draft at {dir} fits the Qwen4 target ({}) and is refused for Flash-Next", c.fingerprint);
    }
}
