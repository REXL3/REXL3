//! The Bailing Moe V3 family (`BailingMoeV3ForCausalLM`, `model_type` `bailing_hybrid` / `bailing_moe_v3`): probe and `build`
//! for Ling-3.1-flash-1019 (and its EXL3-SAGE quantized pack `vcruz305/Ling-3.1-flash-1019-EXL3-SAGE-1.51bpw`). The pack is
//! mapped and loaded, the state and scratch are allocated, and a `BailingBackend` runs the serial forward; with `--spec mtp|auto`
//! the pack's `L72` NextN layer is the drafter.
//!
//! Composition: 72 trunk layers (`L0..3` KDA + dense SwiGLU; `L4..71` KDA except `(lid+1)%8==0` layers which are Gated MLA,
//! all MoE with 512 routed + 1 shared expert), MTP `L72` (Gated MLA + MoE), KDA safe-gate decay, Gated MLA with latent 512 +
//! rope 64 (+ a 576→640 padded `kv_a_proj_with_mqa` group), and per-layer SwiGLU clamps (`10.0` on routed 65..=71, shared
//! 64..=71). Residuals are plain.

pub mod alloc;
pub mod backend;
pub mod bind;
pub mod config;
pub mod contract;
pub mod counters;
pub mod device;
pub mod dspark;
pub mod engine;
pub mod inventory;
pub mod load;
pub mod memory;
pub mod model;
pub mod plan;
pub mod rope;
pub mod spill;
pub mod vision;
pub mod vision_device;
pub mod vision_serve;
pub mod weights;

pub use bind::{map_dspark, LayoutError, Problem};
pub use config::{BailingConfig, CsaIndexerConfig, LingDsparkConfig, Variant};
pub use inventory::{GroupInfo, PackInventory, TensorInfo};
pub use plan::{ItemPart, LoadItem, LoadPlan, PlanTotals, ReadExtent, Region, RegionKind};
pub use weights::{BailingWeights, CsaWeights, DSparkProj, DSparkWeights, IndexerWeights, Xform};

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, ModelFamily};
use gb_engine::ServeEngine;
use std::path::Path;

/// The plain bf16/bf16 linear shim: `gb_cuda::bf16_linear::forward` (x fp16, w bf16, y fp16/f32).
pub mod ffi_glue {
    use gb_cuda::bf16_linear;
    use gb_cuda::rt::CudaError;
    use gb_cuda::rt::{DevBuf, Stream};
    /// `y [m, n] = x [m, k] @ w^T [n, k]` (`x` fp16, `w` bf16, `y` fp16/f32).
    pub fn bf16_linear(
        x: &DevBuf,
        w: &DevBuf,
        y: &mut DevBuf,
        m: usize,
        k: usize,
        n: usize,
        y_f32: bool,
        st: &Stream,
    ) -> Result<(), CudaError> {
        bf16_linear::forward(x, w, y, m, k, n, y_f32, st)
    }
}

/// The components the text model needs. `mla_gated` is not in `BUILT_COMPONENTS` until the Gated MLA kernels (the CUDA
/// workstream) land; until then a probe succeeds and a build refuses at the first step with a named error.
const REQUIRED: &[&str] = &["exl3_linear", "kda", "moe", "mla_gated"];

/// The pack's NextN layer is a drafter (`--spec mtp|auto`): the probe offers it, the plan charges its cache and scratch when the
/// mode uses it.
pub const MTP_BUILT: bool = true;

pub struct BailingFamily;

impl ModelFamily for BailingFamily {
    fn id(&self) -> &'static str {
        "bailing_moe_v3"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["BailingMoeV3ForCausalLM", "BailingMoeV3VLForConditionalGeneration"]
    }
    fn model_types(&self) -> &'static [&'static str] {
        &["bailing_hybrid", "bailing_moe_v3", "bailing_moe_v3_vl"]
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let cfg = BailingConfig::from_dir(dir).map_err(FamilyError::Config)?;
        let mut drafters: Vec<&'static str> = Vec::new();
        // The external Ling-3.3 DSpark draft (`dspark_config` + a draft index on disk): offered alongside the target's
        // own NextN layer when present, so a `num_nextn_predict_layers = 0` Ling-3.3 pack drafts with DSpark.
        if cfg.dspark.is_some() && dspark::draft_dir(dir).is_some() {
            drafters.push("dspark");
        }
        if MTP_BUILT && cfg.has_mtp() {
            drafters.push("mtp");
        }
        drafters.push("copy");
        Ok(FamilyPlan {
            family: self.id(),
            dir: dir.to_path_buf(),
            layers: cfg.layers.clone(),
            mtp_layers: cfg.mtp.clone(),
            memory: Box::new(memory::BailingMemorySource(cfg.clone())),
            vision: vision_spec(&cfg),
            chat_format: "bailing_moe_v3",
            drafters,
            required_components: REQUIRED.to_vec(),
        })
    }

    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        let o = ctx.options;
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("the Bailing-3.1 engine"));
        }
        Ok(Box::new(engine::build_engine(o)?))
    }

    fn image_preprocessor(
        &self,
        dir: &Path,
        o: &crate::serve::ServeOptions,
    ) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, ModelError> {
        let cfg = BailingConfig::from_dir(dir).map_err(ModelError::Config)?;
        if cfg.vision.is_none() {
            return Ok(None);
        }
        Ok(Some(std::sync::Arc::new(vision_serve::preprocessor(o.max_image_tokens))))
    }

    fn kv_tokens_adjustable(&self) -> bool {
        true
    }
    /// The Bailing family proves snapshot/restore (the 63 KDA slot states, the 10 MLA page caches and the MTP
    /// drafter's host state), so `--prefix-cache` may be enabled for it.
    fn prefix_cache(&self) -> bool {
        true
    }

    fn max_tp_ranks(&self) -> usize {
        1
    }
}

/// A Bailing pack mapped, from its headers alone.
pub struct BailingPack {
    pub config: BailingConfig,
    pub weights: BailingWeights,
    pub plan: LoadPlan,
}

/// The vision spec the family declares for a VL checkpoint: the device tower of `vision_serve` serves its images. A text checkpoint
/// declares none, so its image requests are refused by the server (no preprocessor, no vision slot).
pub fn vision_spec(cfg: &BailingConfig) -> Option<crate::family::VisionSpec> {
    let (v, t) = (cfg.vision.as_ref()?, cfg.tokens.as_ref()?);
    Some(crate::family::VisionSpec {
        tower: vision::TOWER,
        patch_size: v.patch_size,
        merge_size: v.spatial_merge_size,
        temporal_patch_size: v.temporal_patch_size,
        out_hidden: cfg.hidden,
        image_token_id: t.image,
        max_image_tokens: crate::memory::VisionOptions::SERVER_DEFAULT.max_image_tokens,
    })
}

impl BailingPack {
    pub fn from_inventory(inv: &PackInventory, config: BailingConfig) -> Result<Self, LayoutError> {
        let weights = BailingWeights::map(inv, &config)?;
        // the head's width is the pack's own: `lm_head.bits` read from its trellis, never assumed
        let config = config.with_lm_head_bits((weights.lm_head.bits.twice() / 2) as usize);
        let plan = weights.load_plan().map_err(|e| LayoutError { problems: vec![Problem::HeaderIssue(e)] })?;
        Ok(Self { config, weights, plan })
    }

    pub fn map_pack(dir: &Path) -> Result<Self, String> {
        let config = BailingConfig::from_dir(dir)?;
        let ck = gb_exl3::checkpoint::scan(dir, false).map_err(|e| e.to_string())?;
        let inv = PackInventory::from_checkpoint(&ck)?;
        Self::from_inventory(&inv, config).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod ling32_harness;

#[cfg(test)]
pub(crate) mod tests {
    use super::weights::{Dst, MixerWeights, MlaQProj};
    use super::*;
    use serde_json::Value;
    use std::collections::BTreeMap;

    const REAL: &str = include_str!("../../../../../testdata/ling31/config.json");

    fn real_config() -> BailingConfig {
        BailingConfig::from_json(&serde_json::from_str(REAL).unwrap()).unwrap()
    }

    /// A synthetic single-shard header map for the whole pack, from the real tensor inventory: every plain tensor and every
    /// EXL3 group part at its real shape. Bits are per-group (the trellis last dim = 16 x bits); the routed experts of a layer
    /// share a per-layer (gate/up, down) bit pair, as the recipe does.
    fn add(h: &mut BTreeMap<String, Value>, name: &str, dtype: &str, shape: &[usize]) {
        let e = serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [0, 1] });
        h.insert(name.to_string(), e);
    }
    fn group(h: &mut BTreeMap<String, Value>, prefix: &str, k: usize, n: usize, bits: f64) {
        let b = (bits * 16.0) as usize;
        add(h, &format!("{prefix}.trellis"), "I16", &[k / 16, n / 16, b]);
        add(h, &format!("{prefix}.suh"), "F16", &[k]);
        add(h, &format!("{prefix}.svh"), "F16", &[n]);
        add(h, &format!("{prefix}.mul1"), "I32", &[]);
    }
    /// The query path of a Gated MLA: the LoRA pair (Ling-3.1) or the direct `q_proj` (Ling-3.2), at 5.0 / 4.0 bits.
    fn q_headers(h: &mut BTreeMap<String, Value>, a: &str, cfg: &BailingConfig) {
        let (hidden, mla) = (cfg.hidden, &cfg.mla);
        match mla.q_lora_rank {
            Some(q_rank) => {
                group(h, &format!("{a}q_a_proj"), hidden, q_rank, 5.0);
                add(h, &format!("{a}q_a_layernorm.weight"), "BF16", &[q_rank]);
                group(h, &format!("{a}q_b_proj"), q_rank, mla.heads * mla.qk_head_dim(), 4.0);
            }
            None => group(h, &format!("{a}q_proj"), hidden, mla.q_out(), 5.0),
        }
    }
    /// The VL checkpoint's 333 vision and projector tensors (`model.visual.*`, `linear_proj.*`), at their real shapes.
    fn vision_headers(h: &mut BTreeMap<String, Value>, cfg: &BailingConfig) {
        let v = cfg.vision.as_ref().expect("a VL config");
        let (d, mlp, text) = (v.hidden, v.intermediate, cfg.hidden);
        let p = "model.visual.";
        add(h, &format!("{p}patch_embed.proj.weight"), "BF16", &[d, 3, 2, 16, 16]);
        add(h, &format!("{p}patch_embed.proj.bias"), "BF16", &[d]);
        add(h, &format!("{p}pos_embed.weight"), "BF16", &[v.num_position_embeddings, d]);
        for i in 0..v.depth {
            let b = format!("{p}blocks.{i}.");
            for n in ["norm1", "norm2"] {
                add(h, &format!("{b}{n}.weight"), "BF16", &[d]);
                add(h, &format!("{b}{n}.bias"), "BF16", &[d]);
            }
            add(h, &format!("{b}attn.qkv.weight"), "BF16", &[3 * d, d]);
            add(h, &format!("{b}attn.qkv.bias"), "BF16", &[3 * d]);
            add(h, &format!("{b}attn.proj.weight"), "BF16", &[d, d]);
            add(h, &format!("{b}attn.proj.bias"), "BF16", &[d]);
            add(h, &format!("{b}mlp.linear_fc1.weight"), "BF16", &[mlp, d]);
            add(h, &format!("{b}mlp.linear_fc1.bias"), "BF16", &[mlp]);
            add(h, &format!("{b}mlp.linear_fc2.weight"), "BF16", &[d, mlp]);
            add(h, &format!("{b}mlp.linear_fc2.bias"), "BF16", &[d]);
        }
        add(h, &format!("{p}merger.norm.weight"), "BF16", &[d]);
        add(h, &format!("{p}merger.norm.bias"), "BF16", &[d]);
        add(h, "linear_proj.0.weight", "BF16", &[text, v.merged_width()]);
        add(h, "linear_proj.0.bias", "BF16", &[text]);
        add(h, "linear_proj.2.weight", "BF16", &[text, text]);
        add(h, "linear_proj.2.bias", "BF16", &[text]);
    }

    fn synthetic_headers(cfg: &BailingConfig) -> BTreeMap<String, Value> {
        synthetic_headers_with(cfg, 6.0)
    }

    /// The Ling-3.2-air contract: the 5.0-bpw attention and experts, an 8-bit `lm_head`, and the vision tower.
    pub(crate) fn synthetic_headers_vl(cfg: &BailingConfig) -> BTreeMap<String, Value> {
        let mut h = synthetic_headers_with(cfg, 8.0);
        vision_headers(&mut h, cfg);
        h
    }

    fn synthetic_headers_with(cfg: &BailingConfig, lm_bits: f64) -> BTreeMap<String, Value> {
        let mut h: BTreeMap<String, Value> = BTreeMap::new();
        add(&mut h, "model.word_embeddings.weight", "BF16", &[cfg.vocab, cfg.hidden]);
        add(&mut h, "model.norm.weight", "BF16", &[cfg.hidden]);
        group(&mut h, "lm_head", cfg.hidden, cfg.vocab, lm_bits);

        let hidden = cfg.hidden;
        let kda = &cfg.kda;
        let mla = &cfg.mla;
        let ffn = &cfg.ffn;
        for (i, spec) in cfg.layers.iter().enumerate() {
            let p = format!("model.layers.{i}.");
            add(&mut h, &format!("{p}input_layernorm.weight"), "BF16", &[hidden]);
            add(&mut h, &format!("{p}post_attention_layernorm.weight"), "BF16", &[hidden]);
            match spec.mixer {
                crate::family::Mixer::Kda => {
                    let a = format!("{p}attention.");
                    let channels = kda.channels();
                    group(&mut h, &format!("{a}qkv_proj"), hidden, 3 * channels, 4.0);
                    group(&mut h, &format!("{a}f_proj"), hidden, channels, 4.0);
                    group(&mut h, &format!("{a}g_proj"), hidden, channels, 4.0);
                    group(&mut h, &format!("{a}o_proj"), channels, hidden, 5.0);
                    add(&mut h, &format!("{a}b_proj.weight"), "BF16", &[kda.heads, hidden]);
                    add(&mut h, &format!("{a}A_log"), "F32", &[kda.heads]);
                    add(&mut h, &format!("{a}dt_bias"), "F32", &[channels]);
                    add(&mut h, &format!("{a}q_conv1d.weight"), "BF16", &[channels, 1, kda.conv_kernel]);
                    add(&mut h, &format!("{a}k_conv1d.weight"), "BF16", &[channels, 1, kda.conv_kernel]);
                    add(&mut h, &format!("{a}v_conv1d.weight"), "BF16", &[channels, 1, kda.conv_kernel]);
                    add(&mut h, &format!("{a}o_norm.weight"), "BF16", &[kda.head_dim]);
                }
                crate::family::Mixer::MlaDsa { .. } => {
                    let a = format!("{p}attention.");
                    q_headers(&mut h, &a, cfg);
                    group(&mut h, &format!("{a}kv_a_proj_with_mqa"), hidden, mla.kv_a_group_n(), 5.0);
                    add(&mut h, &format!("{a}kv_a_layernorm.weight"), "BF16", &[mla.kv_lora_rank]);
                    add(
                        &mut h,
                        &format!("{a}kv_b_proj.weight"),
                        "F16",
                        &[mla.heads * (mla.qk_nope_head_dim + mla.v_head_dim), mla.kv_lora_rank],
                    );
                    add(&mut h, &format!("{a}g_proj.weight"), "BF16", &[mla.heads, hidden]);
                    group(&mut h, &format!("{a}dense"), mla.heads * mla.v_head_dim, hidden, 5.0);
                }
                other => panic!("unexpected mixer {other:?}"),
            }
            match spec.ffn {
                crate::family::Ffn::Dense => {
                    let m = format!("{p}mlp.");
                    group(&mut h, &format!("{m}gate_proj"), hidden, ffn.dense_intermediate, 4.0);
                    group(&mut h, &format!("{m}up_proj"), hidden, ffn.dense_intermediate, 4.0);
                    group(&mut h, &format!("{m}down_proj"), ffn.dense_intermediate, hidden, 4.0);
                }
                crate::family::Ffn::Moe => {
                    let m = format!("{p}mlp.");
                    add(&mut h, &format!("{m}gate.weight"), "BF16", &[ffn.routed_experts, hidden]);
                    add(&mut h, &format!("{m}gate.expert_bias"), "F32", &[ffn.routed_experts]);
                    // mixed-K: gate/up 2.0 in the first four layers, 1.5 after; down 2.0 / 1.5
                    let ku = if i < 4 { 2.0 } else { 1.5 };
                    let kd = if i < 4 { 2.0 } else { 1.5 };
                    for e in 0..ffn.routed_experts {
                        let ep = format!("{m}experts.{e}.");
                        group(&mut h, &format!("{ep}gate_proj"), hidden, ffn.moe_intermediate, ku);
                        group(&mut h, &format!("{ep}up_proj"), hidden, ffn.moe_intermediate, ku);
                        group(&mut h, &format!("{ep}down_proj"), ffn.moe_intermediate, hidden, kd);
                    }
                    let s = format!("{m}shared_experts.");
                    group(&mut h, &format!("{s}gate_proj"), hidden, ffn.moe_intermediate, 4.0);
                    group(&mut h, &format!("{s}up_proj"), hidden, ffn.moe_intermediate, 4.0);
                    group(&mut h, &format!("{s}down_proj"), ffn.moe_intermediate, hidden, 5.0);
                }
                other => panic!("unexpected ffn {other:?}"),
            }
        }
        for (j, _) in cfg.mtp.iter().enumerate() {
            let i = cfg.mtp_layer_index(j);
            let p = format!("model.layers.{i}.");
            add(&mut h, &format!("{p}eh_proj.weight"), "BF16", &[hidden, 2 * hidden]);
            add(&mut h, &format!("{p}enorm.weight"), "BF16", &[hidden]);
            add(&mut h, &format!("{p}hnorm.weight"), "BF16", &[hidden]);
            add(&mut h, &format!("{p}final_layernorm.weight"), "BF16", &[hidden]);
            // the MTP layer body: Gated MLA + MoE (the headers for layer 72 use the same slots as the trunk)
            add(&mut h, &format!("{p}input_layernorm.weight"), "BF16", &[hidden]);
            add(&mut h, &format!("{p}post_attention_layernorm.weight"), "BF16", &[hidden]);
            let a = format!("{p}attention.");
            q_headers(&mut h, &a, cfg);
            group(&mut h, &format!("{a}kv_a_proj_with_mqa"), hidden, mla.kv_a_group_n(), 5.0);
            add(&mut h, &format!("{a}kv_a_layernorm.weight"), "BF16", &[mla.kv_lora_rank]);
            add(
                &mut h,
                &format!("{a}kv_b_proj.weight"),
                "F16",
                &[mla.heads * (mla.qk_nope_head_dim + mla.v_head_dim), mla.kv_lora_rank],
            );
            add(&mut h, &format!("{a}g_proj.weight"), "BF16", &[mla.heads, hidden]);
            group(&mut h, &format!("{a}dense"), mla.heads * mla.v_head_dim, hidden, 5.0);
            let m = format!("{p}mlp.");
            add(&mut h, &format!("{m}gate.weight"), "BF16", &[ffn.routed_experts, hidden]);
            add(&mut h, &format!("{m}gate.expert_bias"), "F32", &[ffn.routed_experts]);
            for e in 0..ffn.routed_experts {
                let ep = format!("{m}experts.{e}.");
                group(&mut h, &format!("{ep}gate_proj"), hidden, ffn.moe_intermediate, 1.5);
                group(&mut h, &format!("{ep}up_proj"), hidden, ffn.moe_intermediate, 1.5);
                group(&mut h, &format!("{ep}down_proj"), ffn.moe_intermediate, hidden, 1.5);
            }
            let s = format!("{m}shared_experts.");
            group(&mut h, &format!("{s}gate_proj"), hidden, ffn.moe_intermediate, 4.0);
            group(&mut h, &format!("{s}up_proj"), hidden, ffn.moe_intermediate, 4.0);
            group(&mut h, &format!("{s}down_proj"), ffn.moe_intermediate, hidden, 5.0);
        }
        h
    }

    #[test]
    fn the_synthetic_pack_maps_with_zero_problems() {
        let cfg = real_config();
        let headers = synthetic_headers(&cfg);
        let inv = PackInventory::from_headers(&headers).unwrap();
        assert!(inv.refused.is_empty(), "refused: {:?}", inv.refused);
        let weights = BailingWeights::map(&inv, &cfg).unwrap();
        let plan = weights.load_plan().unwrap();
        plan.validate().unwrap();
        // every tensor of the pack is claimed exactly once
        assert_eq!(inv.plain.len() + inv.groups.len(), 771 + 106_496);
        // the plan's items cover every uploaded part: each group's 3 uploaded parts, and every plain tensor but the embedding
        // (which is a sidecar)
        assert_eq!(plan.items.len(), inv.groups.len() * 3 + (inv.plain.len() - 1));
        // the embedding is in its own sidecar region (never allocated: 0 bytes)
        assert_eq!(plan.regions.iter().filter(|r| r.kind == RegionKind::Sidecar).count(), 1);
        let sidecar = plan.regions.iter().find(|r| r.kind == RegionKind::Sidecar).unwrap();
        assert_eq!(sidecar.bytes, 0);
    }

    #[test]
    fn a_tensor_that_is_not_in_the_pack_is_missing_by_name() {
        let cfg = real_config();
        let mut headers = synthetic_headers(&cfg);
        headers.remove("model.layers.0.attention.b_proj.weight");
        let inv = PackInventory::from_headers(&headers).unwrap();
        let e = BailingWeights::map(&inv, &cfg).unwrap_err();
        assert!(e
            .problems
            .iter()
            .any(|p| matches!(p, Problem::Missing { name, .. } if name == "model.layers.0.attention.b_proj.weight")));
    }

    #[test]
    fn an_unexpected_tensor_is_refused_by_name() {
        let cfg = real_config();
        let mut headers = synthetic_headers(&cfg);
        headers.insert(
            "model.layers.0.attention.surprise.weight".to_string(),
            serde_json::json!({ "dtype": "BF16", "shape": [4], "data_offsets": [0, 1] }),
        );
        let inv = PackInventory::from_headers(&headers).unwrap();
        let e = BailingWeights::map(&inv, &cfg).unwrap_err();
        assert!(e
            .problems
            .iter()
            .any(|p| matches!(p, Problem::Unexpected { name, .. } if name == "model.layers.0.attention.surprise.weight")));
    }

    #[test]
    fn a_wrong_shape_is_a_named_problem() {
        let cfg = real_config();
        let mut headers = synthetic_headers(&cfg);
        headers.insert(
            "model.layers.0.attention.b_proj.weight".to_string(),
            serde_json::json!({ "dtype": "BF16", "shape": [32, 4096], "data_offsets": [0, 1] }),
        );
        let inv = PackInventory::from_headers(&headers).unwrap();
        let e = BailingWeights::map(&inv, &cfg).unwrap_err();
        assert!(e
            .problems
            .iter()
            .any(|p| matches!(p, Problem::Shape { name, .. } if name == "model.layers.0.attention.b_proj.weight")));
    }

    /// The 24-shard stub pack (written by the pack subagent): headers only, no payload. Every real tensor name, shape, dtype and
    /// group parse is read from the shards' headers and mapped; a header-only stub has no data bytes, so the payload-scanning
    /// `scan` cannot price its groups (offsets run past the short files) — the header path is the ground truth here.
    #[test]
    fn the_stub_pack_scans_and_maps_with_zero_problems() {
        let dir = std::env::var("LING31_STUB_PACK")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("ling31_stub_pack"));
        let shards: Vec<_> = std::fs::read_dir(&dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if shards.len() != 24 {
            eprintln!("not run: expected 24 stub shards, found {}", shards.len());
            return;
        }
        let cfg = BailingConfig::from_dir(&dir).unwrap();
        let mut headers: BTreeMap<String, Value> = BTreeMap::new();
        for shard in &shards {
            let raw = std::fs::read(shard).unwrap();
            let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
            let hdr: Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
            let map = hdr.as_object().unwrap();
            for (k, v) in map {
                headers.insert(k.clone(), v.clone());
            }
        }
        let inv = PackInventory::from_headers(&headers).unwrap();
        assert!(inv.refused.is_empty(), "refused groups: {:?}", inv.refused.iter().take(5).collect::<Vec<_>>());
        // the real pack's counts: 106,496 groups (x4 parts) + 771 plain tensors
        assert_eq!(inv.groups.len(), 106_496);
        assert_eq!(inv.plain.len(), 771);
        assert_eq!(inv.tensor_count(), 106_496 * 4 + 771);
        let weights = BailingWeights::map(&inv, &cfg).unwrap();
        let plan = weights.load_plan().unwrap();
        plan.validate().unwrap();
    }

    // ------------------------------------------------------------------------------------------------ Ling-3.2-air (VL)

    const AIR: &str = include_str!("../../../../../testdata/ling32_air/config.json");

    pub(crate) fn air_config() -> BailingConfig {
        BailingConfig::from_json(&serde_json::from_str(AIR).unwrap()).unwrap()
    }

    #[test]
    fn the_vl_synthetic_pack_maps_with_zero_layout_errors_direct_q_and_an_8_bit_head() {
        let cfg = air_config();
        let headers = synthetic_headers_vl(&cfg);
        let inv = PackInventory::from_headers(&headers).unwrap();
        assert!(inv.refused.is_empty(), "refused: {:?}", inv.refused);
        let weights = BailingWeights::map(&inv, &cfg).unwrap_or_else(|e| panic!("{e}"));
        let plan = weights.load_plan().unwrap();
        plan.validate().unwrap();

        // 43 layers + the MTP layer: 35 KDA, 8 Gated MLA (7 trunk + MTP), 2 dense, 41 MoE (40 trunk + MTP)
        assert_eq!(weights.layers.len(), 42);
        assert_eq!(weights.mtp.len(), 1);
        let mla = weights
            .layers
            .iter()
            .chain(weights.mtp.iter().map(|m| &m.layer))
            .filter(|l| matches!(l.mixer, MixerWeights::Mla(_)))
            .count();
        assert_eq!(mla, 8);
        for l in weights.layers.iter().chain(weights.mtp.iter().map(|m| &m.layer)) {
            if let MixerWeights::Mla(m) = &l.mixer {
                assert!(matches!(m.q, MlaQProj::Direct { .. }), "layer {}: the Ling-3.2 query is direct", l.index);
            }
        }
        // the 8-bit head: its trellis is 16 x 8 = 128 int16 words per 16 x 16 tile
        assert_eq!(weights.lm_head.bits.twice(), 16);
        assert_eq!(weights.lm_head.k, 2560);
        assert_eq!(weights.lm_head.n, 157184);

        // every group of the pack: KDA 4 x 35, MLA 3 x 8, dense 3 x 2, MoE (512 x 3 + shared 3) x 41, and the head
        assert_eq!(inv.groups.len(), 35 * 4 + 8 * 3 + 2 * 3 + 41 * (512 * 3 + 3) + 1);
        assert_eq!(inv.groups.len(), 63_270);
        // every plain tensor: 2 norms x 43 layers, KDA 7 x 35, MLA 3 x 8, router pair x 41, MTP 4, embedding, final norm, vision 333
        assert_eq!(inv.plain.len(), 2 * 43 + 7 * 35 + 3 * 8 + 2 * 41 + 4 + 2 + 333);
        assert_eq!(inv.plain.len(), 776);
        // one sidecar (the embedding), the trunk regions, the experts, and the vision region at zero bytes: the tower's tensors
        // carry `Dst::NONE` (they are read from the shards by `vision_serve::load_tower`, never uploaded), so no 828 MiB region
        // is allocated, under `--no-vision` too (`bind.rs::vision_tower`)
        assert_eq!(plan.regions.iter().filter(|r| r.kind == RegionKind::Sidecar).count(), 1);
        let vision = plan.regions.iter().find(|r| r.kind == RegionKind::Vision).expect("a vision region");
        assert_eq!(vision.bytes, 0, "the tower's tensors are not placed in a device region");
        let v = weights.vision.as_ref().expect("the VL pack binds its tower");
        assert_eq!(v.blocks.len(), 27);
        assert_eq!(v.plain_tensors().len(), 329 + 4);
        assert!(v.plain_tensors().iter().all(|t| t.dst == Dst::NONE), "every vision tensor is `Dst::NONE`");
        // the plan places every uploaded part: the groups' three parts and every plain tensor but the embedding and the 333
        // vision tensors
        assert_eq!(plan.items.len(), inv.groups.len() * 3 + (inv.plain.len() - 1 - 333));
    }

    #[test]
    fn the_vl_pack_loads_its_head_width_from_the_trellis_and_the_config_follows() {
        let cfg = air_config();
        assert_eq!(cfg.lm_head_bits, 6, "the config alone does not know the head width");
        let inv = PackInventory::from_headers(&synthetic_headers_vl(&cfg)).unwrap();
        let pack = BailingPack::from_inventory(&inv, cfg).unwrap();
        assert_eq!(pack.config.lm_head_bits, 8, "K=8 `lm_head` read from the pack");
        let mut six_headers = synthetic_headers_with(&air_config(), 6.0);
        vision_headers(&mut six_headers, &air_config());
        let six = PackInventory::from_headers(&six_headers).unwrap();
        assert_eq!(BailingPack::from_inventory(&six, air_config()).unwrap().config.lm_head_bits, 6);
    }

    #[test]
    fn a_vision_tensor_in_a_text_pack_and_a_missing_projector_are_named_problems() {
        let mut headers = synthetic_headers_vl(&air_config());
        headers.remove("linear_proj.0.weight");
        let inv = PackInventory::from_headers(&headers).unwrap();
        let e = BailingWeights::map(&inv, &air_config()).unwrap_err();
        assert!(e.problems.iter().any(|p| matches!(p, Problem::Missing { name, .. } if name == "linear_proj.0.weight")));
        // a text-only config refuses a checkpoint that carries the tower
        let flat = synthetic_headers_vl(&air_config());
        let inv = PackInventory::from_headers(&flat).unwrap();
        let flat_cfg = BailingConfig { variant: Variant::Flat, vision: None, tokens: None, mrope_section: None, ..air_config() };
        let e = BailingWeights::map(&inv, &flat_cfg).unwrap_err();
        assert!(e.problems.iter().any(|p| matches!(p, Problem::Unexpected { name, .. } if name.starts_with("model.visual."))));
    }

    #[test]
    fn a_wrong_direct_q_shape_is_a_named_problem() {
        let cfg = air_config();
        let mut headers = synthetic_headers_vl(&cfg);
        // the direct q_proj is [hidden -> heads x qk_head_dim] = [2560 -> 6144]; a 4096-wide one is a wrong group shape
        headers.remove("model.layers.5.attention.q_proj.trellis");
        headers.remove("model.layers.5.attention.q_proj.suh");
        headers.remove("model.layers.5.attention.q_proj.svh");
        headers.remove("model.layers.5.attention.q_proj.mul1");
        group(&mut headers, "model.layers.5.attention.q_proj", 2560, 4096, 5.0);
        let inv = PackInventory::from_headers(&headers).unwrap();
        let e = BailingWeights::map(&inv, &cfg).unwrap_err();
        assert!(e.problems.iter().any(|p| matches!(p, Problem::GroupShape { prefix, .. } if prefix.ends_with("q_proj"))));
    }

    #[test]
    fn ling32_air_is_detected_by_architecture_and_by_model_type_and_probes_its_vision_tower() {
        let root: Value = serde_json::from_str(AIR).unwrap();
        let fam = crate::family::Registry::global().detect(&root).unwrap();
        assert_eq!(fam.id(), "bailing_moe_v3");
        let mut by_type = root.clone();
        by_type.as_object_mut().unwrap().remove("architectures");
        assert_eq!(crate::family::Registry::global().detect(&by_type).unwrap().id(), "bailing_moe_v3");

        let dir = std::env::temp_dir().join(format!("ling32_air_probe_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), AIR).unwrap();
        let plan = BailingFamily.probe(&dir).unwrap();
        assert_eq!(plan.layers.len(), 42);
        assert_eq!(plan.mtp_layers.len(), 1);
        let vision = plan.vision.as_ref().expect("the VL checkpoint declares its tower");
        assert_eq!((vision.patch_size, vision.merge_size, vision.out_hidden, vision.image_token_id), (16, 2, 2560, 157157));
        // the tower is built: images are served on the device (or on the host reference when the device refuses the tower)
        assert_eq!(plan.unbuilt_vision(), None, "the device tower is in BUILT_COMPONENTS");
        assert_eq!(super::vision::TOWER, "vision_bailing_vl");
        // the flat Ling-3.1 probe declares no vision at all
        let flat = std::env::temp_dir().join(format!("ling31_probe_{}", std::process::id()));
        std::fs::create_dir_all(&flat).unwrap();
        std::fs::write(flat.join("config.json"), serde_json::to_string(&real_config_json()).unwrap()).unwrap();
        assert!(BailingFamily.probe(&flat).unwrap().vision.is_none());
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&flat);
    }

    fn real_config_json() -> Value {
        serde_json::from_str(REAL).unwrap()
    }
}
