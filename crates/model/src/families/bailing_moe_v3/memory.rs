//! The Bailing-3.1 memory model: Gated MLA latent + rope per token on 10 layers (9 trunk + the MTP head), Kimi delta attention
//! state and conv history per slot on the 63 KDA layers, and the activation scratch. Every figure is the arithmetic of `alloc.rs`.

use super::alloc::{self, AllocPlan};
use super::config::BailingConfig;
use super::vision;
use crate::family::MemorySource;
use crate::kvtables::BLOCK_TOKENS;
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape};

/// The blanket reserve (same as GLM/Qwen).
pub const ACTIVATION_RESERVE: u64 = 512 << 20;

pub struct BailingMemorySource(pub BailingConfig);

impl MemorySource for BailingMemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        memory_profile(&self.0, opts)
    }
}

pub fn engine_options(opts: &MemoryOptions) -> MemoryOptions {
    MemoryOptions { window_rows: alloc::WINDOW_ROWS, prefill_rows: alloc::prefill_chunk_for(opts.prefill_rows), ..*opts }
}

pub fn memory_profile(cfg: &BailingConfig, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    if opts.mtp && !cfg.has_mtp() && cfg.dspark.is_none() {
        return Err(MemoryError::Inconsistent(
            "bailing_moe_v3: speculation with the pack's MTP head was asked for but the pack has no NextN layer".into(),
        ));
    }
    let window = opts.window_rows as u64;
    let opts = &MemoryOptions { prefill_rows: alloc::prefill_chunk_for(opts.prefill_rows), ..*opts };
    let shape =
        StepShape { page_tokens: BLOCK_TOKENS as u64, window_rows: window, scratch_rows: (opts.prefill_rows as u64).max(window) };
    MemoryProfile::new(&BailingMemory { cfg, opts: *opts }, shape)
}

pub struct BailingMemory<'a> {
    pub cfg: &'a BailingConfig,
    pub opts: MemoryOptions,
}

impl MemoryModel for BailingMemory<'_> {
    fn family(&self) -> &str {
        "bailing_moe_v3"
    }

    /// Gated MLA: per token, per layer, fp16 latent `kv_lora_rank` + fp16 rope `qk_rope_head_dim`. 9 trunk layers, plus the
    /// MTP layer's own cache when it drafts. A Ling-3.3 CSA pack adds the 9 pooled indexer planes (`128 x 2 / 4 = 64 B` per
    /// token per layer, 576 B a token in all).
    fn kv_layout(&self) -> KvLayout {
        let trunk = self.cfg.mla_layers().len() as u64;
        let layers = trunk + if self.opts.mtp && self.cfg.has_mtp() { 1 } else { 0 };
        let latent = self.cfg.mla.kv_lora_rank as u64;
        let rope = self.cfg.mla.qk_rope_head_dim as u64;
        let mut layout = KvLayout::new().with(KvLayerClass {
            name: "mla_gated",
            layers,
            planes: vec![KvPlane::per_token("latent", latent, 2), KvPlane::per_token("rope", rope, 2)],
        });
        if let Some(c) = &self.cfg.csa {
            layout = layout.with(KvLayerClass {
                name: "csa_indexer",
                layers: trunk,
                planes: vec![KvPlane::pooled("indexer_k", c.head_dim as u64, c.compress_ratio as u64, 2)],
            });
        }
        layout
    }

    fn recurrent_layers(&self) -> u64 {
        self.cfg.kda_layers().len() as u64
    }

    /// A slot's state: the 63 KDA pools (two fp32 state buffers, the conv history and the parity word each), allocated per slot up
    /// front. The slot's block-table row is sized by the KV pool and priced with it (`engine::post_alloc_reserve_bytes`).
    fn state_bytes_per_seq(&self) -> u64 {
        AllocPlan::slot_items(self.cfg).iter().map(|i| i.bytes).sum()
    }

    /// MemoryProfile prices records at its 64-row scheduling window, while the runtime keeps 128 physical rows per KDA
    /// layer (the window plus its drafts). Scale the per-row figure so `window_record_bytes()` equals the real allocation.
    fn window_record_bytes_per_row(&self) -> u64 {
        let physical: u64 = AllocPlan::window_row_items(self.cfg).iter().map(|i| i.bytes).sum();
        physical * alloc::KDA_WINDOW_RECORD_ROWS as u64 / alloc::WINDOW_ROWS as u64
    }

    /// Every buffer of a forward for a prefill chunk of `rows` rows (`AllocPlan::scratch_items`), the shared prefill KDA record and the
    /// KDA workspace included. A speculating DSpark pack adds its draft scratch.
    fn scratch_bytes(&self, rows: u64) -> u64 {
        let dspark = self.opts.mtp && self.cfg.dspark.is_some();
        AllocPlan::scratch_items_with(self.cfg, alloc::prefill_chunk_for(rows as usize), dspark).iter().map(|i| i.bytes).sum()
    }

    fn activation_reserve(&self) -> u64 {
        ACTIVATION_RESERVE
    }

    /// Nothing: the MTP head's latent cache is per token (the 10th layer in every page), its buffers for a call are in the scratch,
    /// and its tap rings and draft head are allocated after the plan (`engine::post_alloc_reserve_bytes`). A DSpark draft
    /// contributes its 3-layer SWA-2048 K/V cache and the target tap rings at `target_layer_ids` per slot.
    fn drafter_state_bytes_per_slot(&self) -> u64 {
        match (&self.cfg.dspark, self.opts.mtp) {
            (Some(d), true) => alloc::dspark_state_bytes_per_slot(d),
            _ => 0,
        }
    }

    /// The VL variant's vision tower (`vision.rs`): the weights exactly from the config (the 333 bf16 tensors), the encoder's
    /// working buffers, the device copy of the weights and the feature buffer at the largest image the server accepts (the processor's own cap, 4,096 tokens, or
    /// the server's `--max-image-tokens` if smaller). `None` for a text checkpoint and when images are not served.
    fn vision(&self) -> Option<gb_sched::VisionMemory> {
        let (v, o) = (self.cfg.vision.as_ref()?, self.opts.vision?);
        let text = self.cfg.hidden;
        let tokens = o.max_image_tokens.min(vision::MAX_IMAGE_TOKENS);
        let max_patches = tokens * v.spatial_merge_size * v.spatial_merge_size;
        Some(gb_sched::VisionMemory {
            weight_bytes: Some(vision::weight_bytes(v, text)),
            // the device tower's own fp16 copy of the weights is held for the life of the process, so it is priced with the scratch
            encoder_scratch_bytes: vision::scratch_bytes(v, max_patches, text) + vision::device_weight_bytes(v, text),
            feature_bytes_per_image: vision::feature_bytes(tokens, text),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::alloc::AllocParams;
    use super::*;
    use serde_json::Value;

    const REAL: &str = include_str!("../../../../../testdata/ling31/config.json");
    const GIB: u64 = 1 << 30;

    fn real() -> BailingConfig {
        BailingConfig::from_json(&serde_json::from_str(REAL).unwrap()).unwrap()
    }

    fn opts() -> MemoryOptions {
        engine_options(&MemoryOptions { prefill_rows: 128, ..MemoryOptions::serving_defaults() })
    }

    #[test]
    fn kv_per_token_by_hand() {
        let c = real();
        let p = memory_profile(&c, &opts()).unwrap();
        // 9 trunk MLA layers x (latent 512 + rope 64) x 2 B
        assert_eq!(p.kv_bytes_per_token(), 9 * (512 + 64) * 2);
        assert_eq!(p.kv_bytes_per_token(), 10_368);
        let pt = crate::kvtables::BLOCK_TOKENS as u64;
        assert_eq!(p.kv_page_bytes(), 9 * pt * 1152);
        assert_eq!(p.kv_bytes_per_token() * 262_144, 2_717_908_992);
        assert!((p.kv_bytes_per_token() * 262_144) as f64 / GIB as f64 > 2.5);
        // with MTP: a 10th layer
        let with_mtp = memory_profile(&c, &MemoryOptions { mtp: true, ..opts() }).unwrap();
        assert_eq!(with_mtp.kv_bytes_per_token(), 10 * 1152);
        assert_eq!(with_mtp.kv_page_bytes(), 10 * pt * 1152);
    }

    #[test]
    fn state_and_records_by_hand() {
        let c = real();
        assert_eq!(c.kda_state_bytes_one_buffer(), 8_388_608);
        assert_eq!(c.kda_record_bytes_per_row_per_layer(), 82_176);
        let p = memory_profile(&c, &opts()).unwrap();
        assert_eq!(p.recurrent_layers(), 63);
        // what `kda::Pool::new` allocates per slot and layer: both state buffers, the conv history (3 raw rows of the 24,576-wide
        // q|k|v, bf16) and the parity word
        let layer = c.kda_state_bytes_one_buffer() + 3 * 3 * 8192 * 2 + 4;
        assert_eq!(layer, 8_536_068);
        assert_eq!(p.state_bytes_per_seq(), 63 * layer);
        assert_eq!(p.state_bytes_per_seq(), 537_772_284);
        assert_eq!(p.drafter_state_bytes_per_slot(), 0);
        assert_eq!(p.window_record_bytes_per_row(), 2 * 63 * 82_176);
        assert_eq!(p.window_record_bytes(), 63 * 82_176 * alloc::KDA_WINDOW_RECORD_ROWS as u64);
    }

    #[test]
    fn the_scratch_is_the_alloc_plans_and_grows_with_the_chunk() {
        let c = real();
        let at = |rows: usize| memory_profile(&c, &engine_options(&MemoryOptions { prefill_rows: rows, ..opts() })).unwrap();
        let p = at(512);
        let want: u64 = AllocPlan::scratch_items(&c, 512).iter().map(|i| i.bytes).sum();
        assert_eq!(p.scratch_bytes(), want);
        // the shared prefill KDA record of 512 rows is in it (one record, not 63)
        assert!(p.scratch_bytes() >= 512 * 82_176);
        assert!(at(128).scratch_bytes() < p.scratch_bytes());
        // the server's default `--prefill-chunk` (4096) clamps to this family's widest chunk
        assert_eq!(at(4096).scratch_bytes(), at(alloc::MAX_PREFILL_CHUNK).scratch_bytes());
    }

    #[test]
    fn mtp_speculation_needs_an_mtp_layer() {
        let mut v: Value = serde_json::from_str(REAL).unwrap();
        v["num_nextn_predict_layers"] = serde_json::json!(0);
        let c = BailingConfig::from_json(&v).unwrap();
        assert!(memory_profile(&c, &opts()).is_ok());
        let e = memory_profile(&c, &MemoryOptions { mtp: true, ..opts() }).unwrap_err();
        assert!(matches!(e, MemoryError::Inconsistent(m) if m.contains("no NextN layer")));
    }

    /// The planner prices the bytes the runtime allocates, not an approximation: `Scratch::new`'s buffers plus the KDA
    /// records and workspace, at the family's default chunk and at smaller ones. Any buffer added to the
    /// runtime without a matching item in `alloc::AllocPlan::scratch_items` breaks this.
    #[test]
    fn scratch_and_record_bytes_equal_the_runtime_allocation() {
        if !gb_cuda::rt::kernels_built() {
            eprintln!("not run: this build has no CUDA kernels");
            return;
        }
        for prefill in [super::alloc::DEFAULT_PREFILL_CHUNK, 128, 512, 2048] {
            let c = real();
            let prefill = alloc::prefill_chunk_for(prefill);
            let s = match crate::families::bailing_moe_v3::model::Scratch::new(&c, prefill) {
                Ok(s) => s,
                // a stub build (no nvcc) cannot allocate device buffers: the runtime side of this check needs a GPU
                Err(_) if cfg!(rexl3_no_cuda) => return,
                Err(e) => panic!("scratch alloc at {prefill} rows: {e}"),
            };
            let allocated = s.allocated_bytes() + crate::families::bailing_moe_v3::model::kda_alloc_bytes(&c, prefill);
            let scratch: u64 = AllocPlan::scratch_items(&c, prefill).iter().map(|i| i.bytes).sum();
            let windows: u64 =
                AllocPlan::window_row_items(&c).iter().map(|i| i.bytes).sum::<u64>() * alloc::KDA_WINDOW_RECORD_ROWS as u64;
            let planned = scratch + windows;
            assert_eq!(allocated, planned, "prefill_rows={prefill}: the plan must price exactly what is allocated");
            // The profile carries the same two numbers, without double-counting the window records in scratch.
            let p = memory_profile(&c, &MemoryOptions { prefill_rows: prefill, mtp: true, ..opts() }).unwrap();
            assert_eq!(p.scratch_bytes(), scratch, "the profile's scratch is the plan's items");
            assert_eq!(p.window_record_bytes(), windows, "the profile prices all 128 physical record rows");
            eprintln!(
                "prefill_rows={prefill}: scratch+records {} B ({:.3} GiB), engine_reserve {:.3} GiB",
                allocated,
                allocated as f64 / (1u64 << 30) as f64,
                p.engine_reserve_bytes() as f64 / (1u64 << 30) as f64,
            );
        }
    }

    /// The shared prefill record: one `prefill_rows` record for every KDA layer, plus 63 small window records — the
    /// change that makes 2,048-row slices fit (63 prefill-sized records would be ~10 GiB at 2,048 rows).
    #[test]
    fn the_prefill_record_is_shared_across_the_kda_layers() {
        let c = real();
        let rows = alloc::DEFAULT_PREFILL_CHUNK;
        let per_row = c.kda_record_bytes_per_row_per_layer();
        let naive = c.kda_layers().len() as u64 * rows as u64 * per_row;
        let shared = crate::families::bailing_moe_v3::model::kda_alloc_bytes(&c, rows);
        assert!(naive > 4 * shared, "{naive} vs {shared}");
        assert_eq!(
            shared,
            (63 * alloc::KDA_WINDOW_RECORD_ROWS as u64 + rows as u64) * per_row
                + rows as u64 * alloc::kda_workspace_bytes_per_row(&c) as u64
        );
    }

    #[test]
    fn the_profile_reports_its_engine_reserve() {
        let c = real();
        for prefill in [128, 512, 2048, 4096] {
            let p = memory_profile(&c, &MemoryOptions { prefill_rows: prefill, mtp: true, ..opts() }).unwrap();
            eprintln!(
                "prefill_rows={prefill} -> scratch {:.4} GiB, engine_reserve {:.4} GiB, window_record {:.4} GiB",
                p.scratch_bytes() as f64 / (1u64 << 30) as f64,
                p.engine_reserve_bytes() as f64 / (1u64 << 30) as f64,
                p.window_record_bytes() as f64 / (1u64 << 30) as f64,
            );
        }
    }

    // -------------------------------------------------------------------------------------------- Ling-3.2-air (VL)

    const AIR: &str = include_str!("../../../../../testdata/ling32_air/config.json");
    const GIB_F: f64 = (1u64 << 30) as f64;
    use gb_cuda::exl3_linear::linear_workspace_bytes;

    fn air() -> BailingConfig {
        BailingConfig::from_json(&serde_json::from_str(AIR).unwrap()).unwrap()
    }

    /// The Ling-3.2-air memory profile and AllocPlan at 64K, 128K, 256K and 1M context: the KV bytes are exact (7 trunk Gated MLA
    /// layers plus the MTP layer, 1,152 B per token per layer), the plan's totals grow by exactly the pages added, and the VL
    /// vision reserve is the config's own.
    #[test]
    fn ling32_air_memory_profile_and_alloc_plan_at_64k_128k_256k_and_1m() {
        let c = air();
        let block = crate::kvtables::BLOCK_TOKENS as u64;
        let mut prev_total: Option<(u64, u64)> = None;
        for ctx in [65_536usize, 131_072, 262_144, 1_048_576] {
            let o = engine_options(&MemoryOptions {
                max_context: ctx,
                prefill_rows: 4096,
                mtp: true,
                ..MemoryOptions::serving_defaults()
            });
            let p = memory_profile(&c, &o).unwrap_or_else(|e| panic!("ctx {ctx}: {e}"));
            // 7 trunk MLA layers + the MTP layer, latent 512 + rope 64 at 2 bytes
            assert_eq!(p.kv_bytes_per_token(), 8 * (512 + 64) * 2, "ctx {ctx}");
            assert_eq!(p.kv_page_bytes(), 8 * block * 1152);
            assert_eq!(p.recurrent_layers(), 35, "35 KDA layers carry state");
            // per KDA layer: both fp32 state buffers (2 x 32 heads x 128 x 128 x 4), three raw qkv rows of conv history (3 x 3 x 4,096 x 2),
            // and the parity word
            assert_eq!(p.state_bytes_per_seq(), 35 * (c.kda_state_bytes_one_buffer() + 3 * 3 * 4096 * 2 + 4));
            let kv_bytes = p.kv_bytes_per_token() * ctx as u64;
            eprintln!(
                "ctx {ctx}: kv {:.3} GiB, state/slot {:.3} GiB, scratch(4096) {:.3} GiB, engine_reserve {:.3} GiB",
                kv_bytes as f64 / GIB_F,
                p.state_bytes_per_seq() as f64 / GIB_F,
                p.scratch_bytes() as f64 / GIB_F,
                p.engine_reserve_bytes() as f64 / GIB_F,
            );

            // the plan that the backend allocates at this context: one slot, the pages of `ctx` tokens, the MTP drafter
            let pages = ctx.div_ceil(block as usize);
            let params = AllocParams { slots: 1, kv_blocks: pages, prefill_rows: 4096, mtp: true, embed_in_place: true };
            let plan = AllocPlan::new(&c, &params);
            let total = plan.total(&params);
            let per_page: u64 = plan.per_page.iter().map(|i| i.bytes).sum();
            assert_eq!(per_page, 8 * block * 1152, "the page item is the eight MLA caches of a page");
            // the post-plan items that scale with the pages too (a flat pack's RoPE tables per pool token, the block table)
            let post_sum =
                |pages: usize| -> u64 { AllocPlan::post_alloc_items(&c, 1, pages, true, true).iter().map(|i| i.bytes).sum() };
            if let Some((pp, pt)) = prev_total {
                let grown = total - pt;
                let expected = per_page * (pages as u64 - pp) + (post_sum(pages) - post_sum(pp as usize));
                assert_eq!(grown, expected, "the plan grows by the pages added, priced per page");
            }
            prev_total = Some((pages as u64, total));
        }
        // the 262,144-token KV is 2 GiB exactly at 8,064 bytes a token (no MTP), and the MTP drafter adds one cache layer
        let no_mtp =
            memory_profile(&c, &engine_options(&MemoryOptions { max_context: 262_144, ..MemoryOptions::serving_defaults() }))
                .unwrap();
        assert_eq!(no_mtp.kv_bytes_per_token(), 7 * 1152);
        assert_eq!(no_mtp.kv_bytes_per_token() * 262_144, 2_113_929_216);
    }

    /// The vision reserve the profile holds back for an image request: the encoder scratch of one encode at the largest image and
    /// the feature buffers of the images a request may carry. Text-only serving reserves none of it.
    #[test]
    fn the_vl_vision_reserve_is_the_towers_and_text_serving_holds_none_back() {
        let c = air();
        let with = memory_profile(&c, &engine_options(&MemoryOptions { prefill_rows: 128, ..MemoryOptions::serving_defaults() }))
            .unwrap();
        let text_only = memory_profile(
            &c,
            &engine_options(&MemoryOptions { vision: None, prefill_rows: 128, ..MemoryOptions::serving_defaults() }),
        )
        .unwrap();
        let v = MemoryModel::vision(&BailingMemory { cfg: &c, opts: MemoryOptions::serving_defaults() })
            .expect("the VL tower is reported");
        assert_eq!(v.weight_bytes, Some(868_497_888), "the 333 bf16 tensors, exactly");
        assert_eq!(v.feature_bytes_per_image, 4096 * 2560 * 2, "4,096 tokens of 2,560 bf16 features");
        assert!(v.encoder_scratch_bytes > 0);
        // the device tower's own copy of the weights is priced with the scratch
        let vc = c.vision.as_ref().expect("a VL config");
        assert!(v.encoder_scratch_bytes >= super::vision::device_weight_bytes(vc, c.hidden));
        // The planner charges the tower: the profile with vision reserves the tower's device bytes plus one feature buffer per
        // image that can be in flight, and the text-only profile reserves none. A `>=` here would hold when both are zero.
        let images = MemoryOptions::serving_defaults().vision.expect("the server's image limits").concurrent_images(1);
        // one encoder in flight (encodes are serialised under the encoder's lock), every image a slot may hold
        let with_v = with.vision_reserve_bytes(crate::memory::ENCODERS_IN_FLIGHT, images).expect("the VL reserve");
        let text_v = text_only.vision_reserve_bytes(crate::memory::ENCODERS_IN_FLIGHT, images).expect("the text-only reserve");
        assert_eq!(text_v, 0, "a text-only profile holds nothing back for a tower");
        assert_eq!(
            with_v,
            v.encoder_scratch_bytes + v.feature_bytes_per_image * images,
            "the reserve is the tower's device bytes plus one feature buffer per image in flight"
        );
        assert!(with_v > v.weight_bytes.expect("the tower's bytes"), "the reserve is more than the tower's weights alone");
        // a text checkpoint has no tower at all
        let f = BailingConfig::from_json(&serde_json::from_str::<Value>(REAL).unwrap()).unwrap();
        assert!(MemoryModel::vision(&BailingMemory { cfg: &f, opts: MemoryOptions::serving_defaults() }).is_none());
    }

    /// The AllocPlan items that depend on the pack (`lm_head` bits, the MoE K chunks at H = 2560, the direct-q workspace) and the
    /// VL pack's per-call RoPE rows (chunk-sized scratch): the ones that change between the two checkpoints.
    #[test]
    fn the_ling32_alloc_items_follow_the_pack_not_the_31_constants() {
        let c = air().with_lm_head_bits(8);
        assert_eq!(alloc::moe_kc(c.hidden), 5, "2560 / 128 = 20 blocks: five chunks of four blocks (8 does not divide 20)");
        assert_eq!(alloc::moe_kc(4096), 8, "the Ling-3.1 chunking is unchanged");
        let p = AllocParams { slots: 1, kv_blocks: 129, prefill_rows: 512, mtp: true, embed_in_place: true };
        let items = AllocPlan::post_alloc_items(&c, 1, 129, true, true);
        let get = |n: &str| items.iter().find(|i| i.name == n).map(|i| i.bytes);
        assert_eq!(
            get("rope_tables"),
            Some(0),
            "a VL pack builds no position tables: its rows are per call (scratch `rope_rows`)"
        );
        assert_eq!(
            AllocPlan::scratch_items(&c, p.prefill_rows).iter().find(|i| i.name == "rope_rows").unwrap().bytes,
            512 * 32 * 4 * 2,
            "the VL M-RoPE rows of one prefill chunk"
        );
        // the MTP sub-head is priced at the pack's 8-bit head: its trellis, its two vectors and its workspace
        let strips: u64 = alloc::draft_head_strips(&c).iter().map(|&(lo, hi)| (hi - lo) as u64).sum();
        let (h, cols) = (c.hidden as u64, strips * 128);
        let head8 = (h / 16) * strips * 64 * 8 * 4 + h * 2 + cols * 2;
        let ws8 = linear_workspace_bytes(1, c.hidden, cols as usize, 8) as u64;
        assert_eq!(get("mtp_draft_head"), Some(head8 + cols * 2 + ws8));
        // the plan is consistent with itself
        assert_eq!(AllocPlan::new(&c, &p).total(&p), AllocPlan::new(&c, &p).totals(&p).iter().map(|t| t.1).sum::<u64>());
        // a text pack has position tables and no per-call rope rows
        let flat = BailingConfig::from_json(&serde_json::from_str::<Value>(REAL).unwrap()).unwrap();
        let fitems = AllocPlan::post_alloc_items(&flat, 1, 129, true, true);
        assert_eq!(fitems.iter().find(|i| i.name == "rope_tables").unwrap().bytes, 129 * BLOCK_TOKENS as u64 * 32 * 4 * 2);
        assert_eq!(AllocPlan::scratch_items(&flat, 512).iter().find(|i| i.name == "rope_rows").unwrap().bytes, 0);
    }
}
