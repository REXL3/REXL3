//! The DeepSeek-V4.1 memory model: what a token costs in the paged cache.
//!
//! Every trunk layer caches one shared MLA latent of `kv_heads * head_dim` values (512). A layer with a non-zero
//! `compress_ratio` additionally caches one compressed entry — `head_dim` wide — per `ratio` tokens; the four layers in
//! `kv_source_layer_ids` are the ones that write those entries, and the other layers with a ratio read the nearest source
//! layer's. The four layers that own an indexer key projection cache that key, `index_head_dim` wide, per token.
//!
//! ## The cache's format
//!
//! Every row is priced at the format the serve runs ([`KvQuant`], from `--kv-dtype` / `REXL3_DSV41_KV`): `q4` — the default —
//! holds the 448 nope dims of a latent at 4 bits with an E8M0 scale a group of 32 and keeps the 64 RoPE dims fp16 (368 B a
//! 512-wide entry, 80 B a 128-wide index key), `fp16` is 2 B a value everywhere (1,024 and 256 B). The rows are the device's
//! own ([`gb_cuda::dsv4_kvq4::KvFmt::row_bytes`]), so this price and [`super::plan::attn_planes_bytes`] cannot disagree about
//! what a value costs. A profile priced at `fp16` would overstate a `q4` boot by 2.8x, which is the whole point of the format.
//!
//! The family has no recurrent state: every layer is attention, so a slot costs its block-table row and nothing else, and a
//! speculative window keeps no per-row history. The activation scratch is a **placeholder** until the forward exists: the
//! kernels that will price it row by row are not written, so this model states a flat per-row allowance and says so.

use super::alloc::KvQuant;
use super::config::DeepseekV41Config;
use crate::family::MemorySource;
use crate::kvtables::BLOCK_TOKENS;
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape};

/// The blanket held back for everything the plan does not model row by row: the same 5 GiB the Qwen and GLM engines hold.
pub const ACTIVATION_RESERVE: u64 = 5 << 30;

/// Activation bytes per scratch row, until the forward's own allocations can be priced (a placeholder, not a measurement).
pub const SCRATCH_BYTES_PER_ROW: u64 = 1 << 20;

/// Bytes of one row of `dims` values at `kv`'s format, from the device's own row size ([`KvQuant::fmt`]'s
/// [`gb_cuda::dsv4_kvq4::KvFmt::row_bytes`]): a q4 row keeps its trailing `rope_dims` fp16, so a 512-wide entry is 368 B and a
/// 128-wide index key (no RoPE tail) is 80 B, against 1,024 and 256 B at fp16.
fn row_bytes(kv: KvQuant, dims: usize, rope_dims: usize) -> u64 {
    kv.fmt().row_bytes(dims, rope_dims) as u64
}

/// The memory model of a DeepSeek-V4.1 pack, ready to be evaluated at any serving settings.
pub struct DeepseekV41MemorySource {
    pub cfg: DeepseekV41Config,
    /// The cache's format. `q4`: the family's own default (`--kv-dtype q4`, [`super::engine::build_engine`]'s boot), so a
    /// profile built without a format prices what a default serve allocates.
    pub kv: KvQuant,
}

impl DeepseekV41MemorySource {
    /// The profile at the family's default cache format, `q4`.
    pub fn new(cfg: DeepseekV41Config) -> Self {
        Self { cfg, kv: KvQuant::Q4 }
    }

    /// The profile at an explicit cache format (an `--kv-dtype fp16` boot prices itself 2.8x higher).
    pub fn with_kv(cfg: DeepseekV41Config, kv: KvQuant) -> Self {
        Self { cfg, kv }
    }
}

impl MemorySource for DeepseekV41MemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        memory_profile(&self.cfg, self.kv, opts)
    }
}

/// The validated profile of `cfg` at `kv` and `opts`.
pub fn memory_profile(cfg: &DeepseekV41Config, kv: KvQuant, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    if opts.mtp && cfg.nextn == 0 {
        return Err(MemoryError::Inconsistent(
            "deepseek_v41: speculation with the pack's NextN layers was asked for but the pack has none".into(),
        ));
    }
    let shape = StepShape {
        page_tokens: BLOCK_TOKENS as u64,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(opts.window_rows as u64),
    };
    MemoryProfile::new(&DeepseekV41Memory { cfg, kv, opts: *opts }, shape)
}

/// The DeepSeek-V4.1 memory model.
pub struct DeepseekV41Memory<'a> {
    pub cfg: &'a DeepseekV41Config,
    /// The dtype the cache's planes hold a value in ([`KvQuant`]).
    pub kv: KvQuant,
    pub opts: MemoryOptions,
}

impl MemoryModel for DeepseekV41Memory<'_> {
    fn family(&self) -> &str {
        "deepseek_v41"
    }

    /// The latent of every trunk layer, the compressed entries of every layer with a ratio, the indexer key of every layer
    /// that owns one — and, when the NextN layers draft, their own latents. Every plane is one byte a row here and its
    /// extent *is* the row's bytes at [`KvQuant`], so the exact (non-even) q4 row is priced without rounding.
    fn kv_layout(&self) -> KvLayout {
        let rope = gb_cuda::dsv4_kvq4::ROPE_DIMS.min(self.cfg.head_dim).min(self.cfg.kv_heads * self.cfg.head_dim);
        let latent = KvPlane::per_token("mla_latent", row_bytes(self.kv, self.cfg.kv_heads * self.cfg.head_dim, rope), 1);
        let index_key = KvPlane::per_token("indexer_key", row_bytes(self.kv, self.cfg.indexer.head_dim, 0), 1);
        let mut layout = KvLayout::new().with(KvLayerClass {
            name: "mla_latent",
            layers: self.cfg.layers as u64 + if self.opts.mtp { self.cfg.nextn as u64 } else { 0 },
            planes: vec![latent],
        });
        // one class per distinct compressed-entry rate: a pool must not straddle a page, so a ratio that does not divide the
        // page is refused rather than priced approximately (the config parser accepts `SUPPORTED_COMPRESS_RATIOS` only)
        for ratio in [1u64, 2] {
            let layers = (0..self.cfg.layers).filter(|&l| self.cfg.compress.ratio(l) as u64 == ratio).count() as u64;
            if layers > 0 {
                layout = layout.with(KvLayerClass {
                    name: if ratio == 1 { "compressed_kv_1" } else { "compressed_kv_2" },
                    layers,
                    planes: vec![KvPlane::pooled("compressed_kv", row_bytes(self.kv, self.cfg.head_dim, rope), ratio, 1)],
                });
            }
        }
        if !self.cfg.compress.source_layer_ids.is_empty() {
            layout = layout.with(KvLayerClass {
                name: "indexer_key",
                layers: self.cfg.compress.source_layer_ids.len() as u64,
                planes: vec![index_key],
            });
        }
        layout
    }

    /// No layer carries a recurrence: every one is attention over the paged cache.
    fn recurrent_layers(&self) -> u64 {
        0
    }

    fn state_bytes_per_seq(&self) -> u64 {
        0
    }

    fn window_record_bytes_per_row(&self) -> u64 {
        0
    }

    /// A placeholder until the forward's buffers exist (see the module comment).
    fn scratch_bytes(&self, rows: u64) -> u64 {
        rows.max(1) * SCRATCH_BYTES_PER_ROW
    }

    fn activation_reserve(&self) -> u64 {
        ACTIVATION_RESERVE
    }

    fn drafter_state_bytes_per_slot(&self) -> u64 {
        0
    }

    /// Vision feature memory when vision is enabled on a pack that carries a vision tower (`None` for `--no-vision` or text-only).
    /// Each encoded image is `cap x OUT_HIDDEN x 4` bytes of host f32 aligner rows; the tower weights are part of `Placement::Resident`.
    fn vision(&self) -> Option<gb_sched::VisionMemory> {
        let v = self.opts.vision?;
        let vc = self.cfg.vision.as_ref()?;
        let cap = v.max_image_tokens.min(vc.max_image_tokens).min(super::vision::MAX_IMAGE_TOKENS);
        Some(gb_sched::VisionMemory {
            weight_bytes: None,
            encoder_scratch_bytes: super::vision::scratch_bytes_for(cap),
            feature_bytes_per_image: (cap as u64).saturating_mul(super::vision::OUT_HIDDEN as u64).saturating_mul(4),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const CONFIG: &str = include_str!("../../../../../testdata/deepseek_v41/config.json");

    fn real() -> DeepseekV41Config {
        DeepseekV41Config::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap()
    }

    fn opts() -> MemoryOptions {
        MemoryOptions::serving_defaults()
    }

    #[test]
    fn a_token_costs_the_latent_the_compressed_entries_and_the_indexer_key() {
        let c = real();
        // fp16 is the opt-in format (`--kv-dtype fp16`), and the arithmetic every golden was made with
        let p = memory_profile(&c, KvQuant::F16, &opts()).unwrap();
        // 40 latents of 512 fp16 = 40,960 B a token; 18 layers cache one 512-value fp16 entry per 2 tokens (512 B a
        // token) and 20 cache one per token (1,024 B); 4 indexer keys of 128 fp16 (256 B)
        let expected = 40 * 1024 + 18 * 512 + 20 * 1024 + 4 * 256;
        assert_eq!(p.kv_bytes_per_token(), expected);
        assert_eq!(p.kv_bytes_per_token(), 71_680);
        assert_eq!(p.recurrent_layers(), 0);
        assert_eq!(p.state_bytes_per_seq(), 0);
        assert_eq!(p.window_record_bytes_per_row(), 0);
        assert_eq!(p.drafter_state_bytes_per_slot(), 0);
        // a page is 256 tokens, exactly
        assert_eq!(p.kv_page_bytes(), p.kv_bytes_per_token() * 256);
    }

    /// **q4 is the format a serve runs, and it is 2.8x smaller a token.** The compressed entry is 368 B (the 448 nope dims at
    /// 4 bits with an E8M0 scale a group of 32, the 64 RoPE dims fp16) and the index key 80 B — the device's own row sizes
    /// ([`gb_cuda::dsv4_kvq4::kvq4_row_bytes`], [`gb_cuda::dsv4_kvq4::kvq4_index_row_bytes`]), not an estimate.
    #[test]
    fn a_q4_token_is_priced_from_the_devices_own_row_bytes() {
        let c = real();
        let q4 = memory_profile(&c, KvQuant::Q4, &opts()).unwrap();
        let f16 = memory_profile(&c, KvQuant::F16, &opts()).unwrap();
        let (entry, key) =
            (gb_cuda::dsv4_kvq4::kvq4_row_bytes(c.head_dim), gb_cuda::dsv4_kvq4::kvq4_index_row_bytes(c.indexer.head_dim));
        assert_eq!((entry, key), (368, 80), "a 512-wide q4 entry and a 128-wide q4 index key");
        // 40 latents of 368 B; 18 ratio-2 layers at 368/2; 20 ratio-1 layers at 368; 4 index keys of 80 B
        let expected = 40 * entry + 18 * (entry / 2) + 20 * entry + 4 * key;
        assert_eq!(q4.kv_bytes_per_token(), expected as u64);
        assert_eq!(q4.kv_bytes_per_token(), 25_712);
        // and a q4 page is exactly 256 tokens of it (no rounding: every plane divides the page)
        assert_eq!(q4.kv_page_bytes(), q4.kv_bytes_per_token() * 256);
        // the format is the whole difference: the same 2.787x a token and a page
        let ratio = f16.kv_bytes_per_token() as f64 / q4.kv_bytes_per_token() as f64;
        assert!((2.7..2.9).contains(&ratio), "{ratio}");
        assert_eq!(
            q4.kv_page_bytes() * f16.kv_bytes_per_token(),
            f16.kv_page_bytes() * q4.kv_bytes_per_token(),
            "a page is priced at the same ratio as a token"
        );
    }

    #[test]
    fn the_nextn_layers_are_charged_only_when_they_draft() {
        let c = real();
        for (kv, row) in [(KvQuant::F16, 1_024), (KvQuant::Q4, 368)] {
            let off = memory_profile(&c, kv, &opts()).unwrap();
            let on = memory_profile(&c, kv, &MemoryOptions { mtp: true, ..opts() }).unwrap();
            assert_eq!(on.kv_bytes_per_token() - off.kv_bytes_per_token(), 3 * row, "{kv:?}");
        }
    }

    /// The [`MemorySource`] a probe registers prices the family's default format, and states the fp16 figure only when asked.
    #[test]
    fn the_source_prices_q4_by_default_and_fp16_on_request() {
        let c = real();
        let dflt = DeepseekV41MemorySource::new(c.clone()).profile(&opts()).unwrap();
        assert_eq!(dflt.kv_bytes_per_token(), 25_712, "q4 is the family's default cache format");
        let fp16 = DeepseekV41MemorySource::with_kv(c, KvQuant::F16).profile(&opts()).unwrap();
        assert_eq!(fp16.kv_bytes_per_token(), 71_680);
    }

    #[test]
    fn a_profile_with_no_layer_to_cache_a_context_is_refused() {
        let mut c = real();
        c.layers = 0;
        c.compress.ratios.clear();
        c.compress.source_layer_ids.clear();
        for kv in [KvQuant::Q4, KvQuant::F16] {
            assert!(matches!(memory_profile(&c, kv, &opts()), Err(MemoryError::Zero(_))), "{kv:?}");
        }
    }

    #[test]
    fn mtp_speculation_needs_a_nextn_layer() {
        let mut v: Value = serde_json::from_str(CONFIG).unwrap();
        v["text_config"]["num_nextn_predict_layers"] = serde_json::json!(0);
        v["text_config"]["compress_ratios"] = serde_json::json!(vec![2u32; 40]);
        v["text_config"]["dspark_target_layer_ids"] = serde_json::json!([]);
        let c = DeepseekV41Config::from_json(&v).unwrap();
        assert!(memory_profile(&c, KvQuant::Q4, &opts()).is_ok());
        let e = memory_profile(&c, KvQuant::Q4, &MemoryOptions { mtp: true, ..opts() }).unwrap_err();
        assert!(matches!(e, MemoryError::Inconsistent(ref m) if m.contains("NextN layers")), "{e}");
    }

    #[test]
    fn vision_memory_is_priced_when_enabled_and_none_when_disabled() {
        let c = real();
        let off = memory_profile(&c, KvQuant::Q4, &MemoryOptions { vision: None, ..opts() }).unwrap();
        assert!(off.vision().is_none());
        let vo = crate::memory::VisionOptions { max_image_tokens: 1024, max_images_per_request: 16 };
        let on = memory_profile(&c, KvQuant::Q4, &MemoryOptions { vision: Some(vo), ..opts() }).unwrap();
        let vm = on.vision().expect("vision memory priced when enabled");
        let cap = 1024usize.min(c.vision.as_ref().unwrap().max_image_tokens).min(super::super::vision::MAX_IMAGE_TOKENS);
        assert_eq!(vm.feature_bytes_per_image, cap as u64 * super::super::vision::OUT_HIDDEN as u64 * 4);
        assert_eq!(vm.encoder_scratch_bytes, super::super::vision::scratch_bytes_for(cap));
    }
}
