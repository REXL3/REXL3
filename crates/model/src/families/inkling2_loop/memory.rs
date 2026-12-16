//! The Inkling-2-Mini memory model: what a token, a sequence slot, a window row and a step's rows cost at the serving settings.
//! Integers throughout, so the planner's page arithmetic and admission agree.
//!
//! * **KV per token**, over the eight full-attention passes (`L05`, `L11` x3, `L17` x3, `L23`; each pass its own cache): K and V of
//!   `8 kv heads x 128` values a pass. BF16: 32,768 B a token (8 GiB at 262,144 tokens). Q8 ([`KvDtype::Q8`]): 16,512 B. Q4
//!   ([`KvDtype::Q4`]): 8,704 B.
//! * **Sliding-window rings** (the other 40 passes, `w = 1024`): BF16 K and V of `SWA_RING_TOKENS` (5,120: the window plus a 4,096-row piece) a pass, 20,971,520 B; 838,860,800 B a slot.
//!   The rings stay BF16 whatever the paged dtype is (the DSV4 convention: its window is kept at fp16).
//! * **Short-convolution state** (all 48 passes, FP32): 4-tap histories of the attention and MLP inputs (`2304` each) and of K and V
//!   (`1024` each), `3` rows x 4 B: 3,833,856 B a slot.
//! * **DSpark drafter** (`mtp_config`, loaded when `opts.mtp`): one full-attention layer whose K and V sit in the paged pool beside the
//!   target's (4,096 B a token in BF16), and two sliding-window rings of `SWA_RING_TOKENS` (41,943,040 B a slot).
//! * **Window records** (the rollback history one verify window keeps, one set): per row, the BF16 K and V each sliding-window pass
//!   overwrites (163,840 B) and the FP32 short-convolution inputs of all 48 passes (1,277,952 B): 1,441,792 B a row. This is the
//!   design the forward is to keep; the engine's allocation test replaces it with the real list.
//! * **Scratch** (ALLOWANCE, not measured): an allowance per row and the window's logits at the padded head width, until the engine's
//!   allocation test replaces it.
//! * **Vision** (when served): the tower's weights exactly ([`super::inventory::vision_pack_bytes`]), one encoder scratch set (an
//!   allowance per patch, ALLOWANCE), and the feature rows of one image (`tokens x hidden x 2`, exact).

use super::alloc::SWA_RING_TOKENS;
use super::config::{padded_vocab, Inkling2Config};
use super::inventory::vision_pack_bytes;
use super::plan::{passes, Attention};
use crate::family::MemorySource;
use crate::kvtables::BLOCK_TOKENS;
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape, VisionMemory};

/// Tokens of a KV page (the paged cache every family shares).
pub const PAGE_TOKENS: u64 = BLOCK_TOKENS as u64;
/// What the engine holds back for workspaces allocated after the plan: the same blanket every family holds (the Qwen engine's 5 GiB).
pub const ACTIVATION_RESERVE: u64 = 5 << 30;
/// `REXL3_INKLING2_ACTIVATION_RESERVE_GIB`: unset (the default) keeps [`ACTIVATION_RESERVE`] exactly as before. Set to a number of GiB
/// (0.25 to 5), the reserve is that figure, for a card whose after-plan allocations (the CUDA context, library workspaces, captured
/// graphs, the drafter's own buffers) were measured at its own window and chunk. Memory only, never a bit (the SM86 lane's
/// `REXL3_INKLING2_PREFIX_MARGIN_GIB` is the precedent).
pub const ACTIVATION_RESERVE_ENV: &str = "REXL3_INKLING2_ACTIVATION_RESERVE_GIB";

/// The activation reserve in bytes: [`ACTIVATION_RESERVE`], or the figure [`ACTIVATION_RESERVE_ENV`] names (0.25 to 5 GiB; anything else
/// is refused by name, so a typo cannot become "no reserve").
pub fn activation_reserve_from(get: impl Fn(&str) -> Option<String>) -> Result<u64, String> {
    let Some(v) = get(ACTIVATION_RESERVE_ENV) else { return Ok(ACTIVATION_RESERVE) };
    match v.trim().parse::<f64>() {
        Ok(g) if g.is_finite() && (0.25..=5.0).contains(&g) => Ok((g * (1u64 << 30) as f64) as u64),
        _ => Err(format!("{ACTIVATION_RESERVE_ENV}={v:?}: expected a reserve in GiB from 0.25 to 5 (unset: the 5 GiB blanket)")),
    }
}

/// Bytes a sliding-window ring value takes (BF16, whatever the paged dtype).
pub const RING_BYTES_PER_VALUE: u64 = 2;
/// Bytes a short-convolution history value takes (FP32).
pub const SCONV_BYTES_PER_VALUE: u64 = 4;
/// Token id the chat template places once per image (`<|content_image|><|unused_200054|><|end_message|>`).
pub const IMAGE_TOKEN_ID: u32 = 200054;

/// The element type of the paged K and V cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    /// 2 bytes a value.
    Bf16,
    /// 1 byte a value and one exponent byte a token and KV head (the int8 layout the Nemotron cache ships, `--kv-dtype int8`).
    Q8,
    /// 4 bits a value and one E8M0 scale byte a group of 32 values (the DSV4 4-bit layout, `crates/cuda/src/dsv4_kvq4.rs`).
    Q4,
}

impl KvDtype {
    pub fn name(self) -> &'static str {
        match self {
            KvDtype::Bf16 => "bf16",
            KvDtype::Q8 => "q8",
            KvDtype::Q4 => "q4",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "bf16" => Ok(KvDtype::Bf16),
            "q8" => Ok(KvDtype::Q8),
            "q4" => Ok(KvDtype::Q4),
            other => Err(format!("kv dtype `{other}`: only bf16, q8 and q4 exist for inkling2_loop")),
        }
    }

    /// One plane (K or V) of `heads x head_dim` values for one token, as `(elements, bytes per element)`. The plane's bytes a token are
    /// `elements x bytes per element`, exact in integers.
    pub fn plane(self, heads: usize, head_dim: usize) -> (u64, u64) {
        let (h, d) = (heads as u64, head_dim as u64);
        match self {
            KvDtype::Bf16 => (h * d, 2),
            KvDtype::Q8 => (h * (d + 1), 1),
            KvDtype::Q4 => (h * (d.div_ceil(2) + d.div_ceil(32)), 1),
        }
    }

    /// Bytes one plane costs a token.
    pub fn plane_bytes(self, heads: usize, head_dim: usize) -> u64 {
        let (e, b) = self.plane(heads, head_dim);
        e * b
    }
}

/// The full-attention passes of the loop (8).
pub fn full_passes(cfg: &Inkling2Config) -> u64 {
    passes(cfg).iter().filter(|p| p.attention == Attention::Full).count() as u64
}

/// The sliding-window passes of the loop (40).
pub fn swa_passes(cfg: &Inkling2Config) -> u64 {
    passes(cfg).iter().filter(|p| p.attention == Attention::SlidingWindow).count() as u64
}

/// The drafter's full-attention layers (1: `mtp` layer 1).
pub fn drafter_full_layers(cfg: &Inkling2Config) -> u64 {
    (cfg.mtp.layers - cfg.mtp.local_layer_ids.len()) as u64
}

/// KV bytes one token costs over the full-attention passes, and the drafter's full layer when `drafter` is loaded.
pub fn kv_bytes_per_token(cfg: &Inkling2Config, kv: KvDtype, drafter: bool) -> u64 {
    let target = full_passes(cfg) * 2 * kv.plane_bytes(cfg.kv_heads, cfg.head_dim);
    let draft = if drafter { drafter_full_layers(cfg) * 2 * kv.plane_bytes(cfg.mtp.kv_heads, cfg.mtp.head_dim) } else { 0 };
    target + draft
}

/// One sliding-window pass's ring: K and V of the `SWA_RING_TOKENS` positions the allocation holds (the window plus a piece of slack),
/// BF16. This is what `State::alloc` allocates, so admission prices the same bytes the device holds.
pub fn swa_ring_bytes_per_pass(cfg: &Inkling2Config) -> u64 {
    SWA_RING_TOKENS as u64 * 2 * (cfg.swa_kv_heads * cfg.swa_head_dim) as u64 * RING_BYTES_PER_VALUE
}

/// Every sliding-window ring of a slot: 40 passes.
pub fn swa_ring_bytes_per_slot(cfg: &Inkling2Config) -> u64 {
    swa_passes(cfg) * swa_ring_bytes_per_pass(cfg)
}

/// The short-convolution state of a slot, over all 48 passes: `(2 hidden + 2 kv_dim) x (kernel - 1) x 4 B` a pass.
pub fn sconv_bytes_per_slot(cfg: &Inkling2Config) -> u64 {
    let channels = (2 * cfg.hidden + 2 * cfg.kv_dim()) as u64;
    cfg.logical_passes() as u64 * channels * (cfg.sconv_kernel_size as u64 - 1) * SCONV_BYTES_PER_VALUE
}

/// The drafter's sliding-window rings of a slot: its sliding-window layers (2), K and V, BF16, each `SWA_RING_TOKENS` positions (the
/// same ring the drafter's allocation holds, see `DsparkState::alloc`).
pub fn drafter_ring_bytes_per_slot(cfg: &Inkling2Config) -> u64 {
    let m = &cfg.mtp;
    m.local_layer_ids.len() as u64 * SWA_RING_TOKENS as u64 * 2 * (m.kv_heads * m.head_dim) as u64 * RING_BYTES_PER_VALUE
}

/// The window records one verify window keeps per row: K and V a sliding-window pass overwrites (BF16) and the short-convolution
/// inputs of every pass (FP32).
pub fn window_record_bytes_per_row(cfg: &Inkling2Config) -> u64 {
    let ring_rows = swa_passes(cfg) * 2 * cfg.swa_kv_heads as u64 * cfg.swa_head_dim as u64 * RING_BYTES_PER_VALUE;
    let sconv_inputs = cfg.logical_passes() as u64 * (2 * cfg.hidden + 2 * cfg.kv_dim()) as u64 * SCONV_BYTES_PER_VALUE;
    ring_rows + sconv_inputs
}

/// ALLOWANCE: activation bytes one row of a step holds, one set reused by every pass. Counts the residual stream (fp32), the normed
/// input, the query, key, value and attention output, the o-projection, the router logits (fp32), the top-k picks, the routed gate and
/// up activations (bf16) and the routed down outputs (fp32). Replaced by the engine's allocation list when the forward is built.
pub fn scratch_bytes_per_row(cfg: &Inkling2Config) -> u64 {
    let h = cfg.hidden as u64;
    let q = (cfg.heads * cfg.head_dim) as u64;
    let kv = cfg.kv_dim() as u64;
    let (k1, i, e) = (cfg.experts_per_tok as u64, cfg.intermediate as u64, cfg.experts as u64);
    h * 4 + h * 2 + q * 2 + 2 * kv * 2 + q * 2 + h * 2 + e * 4 + k1 * (4 + 4) + k1 * 2 * i * 2 + k1 * h * 4
}

/// ALLOWANCE: fixed buffers of a step: the window's logits at the padded head width (bf16).
pub fn fixed_scratch_bytes(cfg: &Inkling2Config, window_rows: usize) -> u64 {
    window_rows as u64 * padded_vocab(cfg.vocab) as u64 * 2
}

/// ALLOWANCE: one encoder's scratch for `max_tokens` language-model tokens: `4 x max_tokens` patches (the 2 x 2 merge), each holding
/// the tower's per-patch working set (the residual, the normed input, q, k, v, the attention output, the MLP activations).
pub fn vision_scratch_bytes(cfg: &Inkling2Config, max_tokens: usize) -> u64 {
    let v = &cfg.vision;
    let merge = (v.adapter_merge_size * v.adapter_merge_size) as u64;
    let patches = max_tokens as u64 * merge;
    let per_patch = v.hidden as u64 * (2 + 2 + 6 + 2 + 2) + v.intermediate() as u64 * 2;
    patches * per_patch
}

/// Feature rows of one image at `max_tokens` tokens: `tokens x hidden x 2` (BF16), exact.
pub fn vision_feature_bytes(cfg: &Inkling2Config, max_tokens: usize) -> u64 {
    max_tokens as u64 * cfg.hidden as u64 * 2
}

/// The memory model of one family at a KV dtype and serving settings.
pub struct Inkling2Memory<'a> {
    cfg: &'a Inkling2Config,
    kv: KvDtype,
    opts: MemoryOptions,
    /// The activation reserve this profile plans with: [`ACTIVATION_RESERVE`] or the figure [`ACTIVATION_RESERVE_ENV`] names.
    reserve: u64,
}

impl MemoryModel for Inkling2Memory<'_> {
    fn family(&self) -> &str {
        "inkling2_loop"
    }

    fn kv_layout(&self) -> KvLayout {
        let c = self.cfg;
        let (eh, eb) = self.kv.plane(c.kv_heads, c.head_dim);
        let mut layout = KvLayout::new().with(KvLayerClass {
            name: "full_attention_kv",
            layers: full_passes(c),
            planes: vec![KvPlane::per_token("k", eh, eb), KvPlane::per_token("v", eh, eb)],
        });
        if self.opts.mtp {
            let (dh, db) = self.kv.plane(c.mtp.kv_heads, c.mtp.head_dim);
            layout = layout.with(KvLayerClass {
                name: "dspark_full_kv",
                layers: drafter_full_layers(c),
                planes: vec![KvPlane::per_token("k", dh, db), KvPlane::per_token("v", dh, db)],
            });
        }
        layout
    }

    fn recurrent_layers(&self) -> u64 {
        self.cfg.logical_passes() as u64
    }

    fn state_bytes_per_seq(&self) -> u64 {
        swa_ring_bytes_per_slot(self.cfg) + sconv_bytes_per_slot(self.cfg)
    }

    fn window_record_bytes_per_row(&self) -> u64 {
        window_record_bytes_per_row(self.cfg)
    }

    fn scratch_bytes(&self, rows: u64) -> u64 {
        rows.saturating_mul(scratch_bytes_per_row(self.cfg)).saturating_add(fixed_scratch_bytes(self.cfg, self.opts.window_rows))
    }

    fn activation_reserve(&self) -> u64 {
        self.reserve
    }

    fn drafter_state_bytes_per_slot(&self) -> u64 {
        if self.opts.mtp {
            drafter_ring_bytes_per_slot(self.cfg)
        } else {
            0
        }
    }

    fn vision(&self) -> Option<VisionMemory> {
        let v = self.opts.vision?;
        Some(VisionMemory {
            weight_bytes: Some(vision_pack_bytes(self.cfg)),
            encoder_scratch_bytes: vision_scratch_bytes(self.cfg, v.max_image_tokens),
            feature_bytes_per_image: vision_feature_bytes(self.cfg, v.max_image_tokens),
        })
    }
}

/// The validated profile of `cfg` at `kv` and `opts`. `opts.trees` is refused: this family builds no tree windows. `opts.mtp` adds the
/// DSpark drafter, so callers set it only when the pack's `mtp.safetensors` is present.
pub fn memory_profile(cfg: &Inkling2Config, kv: KvDtype, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    let reserve = activation_reserve_from(|k| std::env::var(k).ok()).map_err(MemoryError::Inconsistent)?;
    memory_profile_with(cfg, kv, opts, reserve)
}

/// [`memory_profile`] with the activation reserve given (what [`activation_reserve_from`] returns), so the engine and the tests plan
/// with one named figure instead of reading the environment twice.
pub fn memory_profile_with(
    cfg: &Inkling2Config,
    kv: KvDtype,
    opts: &MemoryOptions,
    reserve: u64,
) -> Result<MemoryProfile, MemoryError> {
    if opts.trees {
        return Err(MemoryError::Inconsistent(
            "inkling2_loop: tree windows (--spec-tree) are not built for this family; its verify windows are linear".into(),
        ));
    }
    let shape = StepShape {
        page_tokens: PAGE_TOKENS,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(opts.window_rows as u64),
    };
    MemoryProfile::new(&Inkling2Memory { cfg, kv, opts: *opts, reserve }, shape)
}

/// The family's [`MemorySource`]: the profile at the KV dtype it was given (BF16 by default, the largest and so the safe upper bound).
pub struct Inkling2MemorySource {
    pub cfg: Inkling2Config,
    pub kv: KvDtype,
}

impl Inkling2MemorySource {
    pub fn new(cfg: Inkling2Config) -> Self {
        Self { cfg, kv: KvDtype::Bf16 }
    }
}

impl MemorySource for Inkling2MemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        memory_profile(&self.cfg, self.kv, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::*;
    use crate::memory::VisionOptions;

    const GIB: u64 = 1 << 30;

    fn opts() -> MemoryOptions {
        MemoryOptions::serving_defaults()
    }

    #[test]
    fn the_passes_are_eight_full_and_forty_sliding_window() {
        let c = real();
        assert_eq!(full_passes(&c), 8);
        assert_eq!(swa_passes(&c), 40);
        assert_eq!(c.logical_passes(), 48);
        assert_eq!(drafter_full_layers(&c), 1);
    }

    #[test]
    fn the_kv_bytes_per_token_are_exact_in_every_dtype() {
        let c = real();
        // BF16: 8 passes x 2 (K, V) x 8 heads x 128 x 2 B
        assert_eq!(kv_bytes_per_token(&c, KvDtype::Bf16, false), 32_768);
        assert_eq!(kv_bytes_per_token(&c, KvDtype::Bf16, false) * 262_144, 8 * GIB, "8 GiB at the 262,144-token context");
        // Q8: 8 x 2 x 8 x (128 + 1) = 16,512
        assert_eq!(kv_bytes_per_token(&c, KvDtype::Q8, false), 16_512);
        // Q4: 8 x 2 x 8 x (64 + 4) = 8,704
        assert_eq!(kv_bytes_per_token(&c, KvDtype::Q4, false), 8_704);
        assert_eq!(KvDtype::Q4.plane(8, 128), (544, 1));
        assert_eq!(KvDtype::Q8.plane(8, 128), (1032, 1));
        assert_eq!(KvDtype::Bf16.plane(8, 128), (1024, 2));
    }

    #[test]
    fn the_drafter_adds_its_full_layer_in_the_pages() {
        let c = real();
        assert_eq!(
            kv_bytes_per_token(&c, KvDtype::Bf16, true) - kv_bytes_per_token(&c, KvDtype::Bf16, false),
            4_096,
            "1 layer x 2 x 8 x 128 x 2 B"
        );
    }

    #[test]
    fn the_sliding_window_rings_are_the_stated_bytes() {
        let c = real();
        assert_eq!(swa_ring_bytes_per_pass(&c), 20_971_520, "5120 x 8 x 128 x 2 x 2 B");
        assert_eq!(swa_ring_bytes_per_slot(&c), 838_860_800, "40 passes");
        assert_eq!(drafter_ring_bytes_per_slot(&c), 41_943_040, "2 drafter rings of 5120 tokens");
    }

    #[test]
    fn the_sconv_state_is_the_fp32_histories_of_all_48_passes() {
        let c = real();
        // 48 x (2304 + 2304 + 1024 + 1024) x 3 x 4 B
        assert_eq!(sconv_bytes_per_slot(&c), 3_833_856);
        assert_eq!(sconv_bytes_per_slot(&c), 48 * (2304 + 2304 + 1024 + 1024) * 3 * 4);
    }

    #[test]
    fn the_window_records_per_row_are_the_rollback_set() {
        let c = real();
        // rings: 40 x 2 x 1024 x 2 B = 163,840; sconv inputs: 48 x 6656 x 4 B = 1,277,952
        assert_eq!(window_record_bytes_per_row(&c), 163_840 + 1_277_952);
        assert_eq!(window_record_bytes_per_row(&c), 1_441_792);
    }

    #[test]
    fn the_profile_at_the_serving_defaults_is_the_bf16_model() {
        let c = real();
        let p = memory_profile(&c, KvDtype::Bf16, &opts()).unwrap();
        assert_eq!(p.family(), "inkling2_loop");
        assert_eq!(p.kv_bytes_per_token(), 32_768);
        assert_eq!(p.kv_page_bytes(), 256 * 32_768);
        assert_eq!(p.recurrent_layers(), 48);
        assert_eq!(p.state_bytes_per_seq(), 838_860_800 + 3_833_856);
        assert_eq!(p.state_bytes_per_slot(), 842_694_656, "no drafter");
        assert_eq!(p.window_record_bytes_per_row(), 1_441_792);
        assert_eq!(p.window_record_bytes(), 64 * 1_441_792);
        assert_eq!(p.drafter_state_bytes_per_slot(), 0);
        // the real config's vision tower is EXL3 at 6 bits
        let v = p.vision().expect("the tower is served");
        assert_eq!(v.weight_bytes, Some(242_863_152));
        assert_eq!(v.feature_bytes_per_image, 4096 * 2304 * 2);
        assert!(v.encoder_scratch_bytes > 0);
    }

    #[test]
    fn the_drafter_profile_adds_its_layer_and_its_two_rings_per_slot() {
        let c = real();
        let text = MemoryOptions { mtp: true, ..opts() };
        let p = memory_profile(&c, KvDtype::Bf16, &text).unwrap();
        assert_eq!(p.kv_bytes_per_token(), 32_768 + 4_096);
        assert_eq!(p.drafter_state_bytes_per_slot(), 41_943_040);
        assert_eq!(p.state_bytes_per_slot(), 842_694_656 + 41_943_040);
    }

    #[test]
    fn the_q8_and_q4_profiles_change_only_the_pages() {
        let c = real();
        let bf = memory_profile(&c, KvDtype::Bf16, &opts()).unwrap();
        let q8 = memory_profile(&c, KvDtype::Q8, &opts()).unwrap();
        let q4 = memory_profile(&c, KvDtype::Q4, &opts()).unwrap();
        assert_eq!((bf.kv_bytes_per_token(), q8.kv_bytes_per_token(), q4.kv_bytes_per_token()), (32_768, 16_512, 8_704));
        assert_eq!(bf.state_bytes_per_seq(), q8.state_bytes_per_seq(), "the rings stay BF16");
        assert_eq!(bf.state_bytes_per_seq(), q4.state_bytes_per_seq());
        assert_eq!(q4.kv_bytes_per_token() * 262_144, 2_281_701_376);
    }

    #[test]
    fn the_scratch_is_the_allowance_per_row_plus_the_padded_logits() {
        let c = real();
        assert_eq!(scratch_bytes_per_row(&c), 145_984);
        assert_eq!(fixed_scratch_bytes(&c, 64), 64 * 201_088 * 2, "the logits at the padded head width");
        let p = memory_profile(&c, KvDtype::Bf16, &MemoryOptions { prefill_rows: 4096, ..opts() }).unwrap();
        assert_eq!(p.scratch_bytes(), 4096 * 145_984 + 64 * 201_088 * 2);
    }

    #[test]
    fn the_engine_reserve_is_the_blanket_while_the_modelled_buffers_fit_under_it() {
        let c = real();
        let p = memory_profile_with(&c, KvDtype::Bf16, &opts(), ACTIVATION_RESERVE).unwrap();
        assert_eq!(p.activation_floor(), ACTIVATION_RESERVE);
        assert_eq!(p.engine_reserve_bytes(), ACTIVATION_RESERVE);
    }

    #[test]
    fn the_activation_reserve_is_the_blanket_unless_a_measured_one_is_named() {
        // unset: bit for bit the blanket; a named figure from 0.25 to 5 GiB: that figure; anything else refused by name
        assert_eq!(activation_reserve_from(|_| None).unwrap(), ACTIVATION_RESERVE);
        let named = |v: &'static str| move |k: &str| (k == ACTIVATION_RESERVE_ENV).then(|| v.to_string());
        assert_eq!(activation_reserve_from(named("1.5")).unwrap(), 3 << 29);
        assert_eq!(activation_reserve_from(named(" 0.25 ")).unwrap(), 1 << 28);
        assert_eq!(activation_reserve_from(named("5")).unwrap(), ACTIVATION_RESERVE);
        for bad in ["0", "5.5", "abc", "", "nan", "inf"] {
            let e = activation_reserve_from(named(bad)).unwrap_err();
            assert!(e.contains(ACTIVATION_RESERVE_ENV) && e.contains("0.25 to 5"), "{bad:?}: {e}");
        }
        // the profile plans with the named figure: admission's floor and the engine reserve are both the measured value
        let c = real();
        let p = memory_profile_with(&c, KvDtype::Bf16, &opts(), 3 << 29).unwrap();
        assert_eq!((p.activation_floor(), p.engine_reserve_bytes()), (3 << 29, 3 << 29));
    }

    #[test]
    fn the_vision_scratch_and_features_follow_the_token_cap() {
        let c = real();
        // 4 x 4096 patches x (1024 x 14 + 4096 x 2) bytes
        assert_eq!(vision_scratch_bytes(&c, 4096), 16_384 * (1024 * 14 + 4096 * 2));
        assert_eq!(vision_feature_bytes(&c, 256), 256 * 2304 * 2);
        let with_vision =
            MemoryOptions { vision: Some(VisionOptions { max_image_tokens: 256, max_images_per_request: 4 }), ..opts() };
        let p = memory_profile(&c, KvDtype::Bf16, &with_vision).unwrap();
        let v = p.vision().unwrap();
        assert_eq!(v.encoder_scratch_bytes, vision_scratch_bytes(&c, 256));
        assert_eq!(p.vision_reserve_bytes(1, 4).unwrap(), v.encoder_scratch_bytes + 4 * vision_feature_bytes(&c, 256));
        let text = MemoryOptions { vision: None, ..opts() };
        assert!(memory_profile(&c, KvDtype::Bf16, &text).unwrap().vision().is_none());
    }

    #[test]
    fn tree_windows_are_refused_by_name() {
        let e = memory_profile(&real(), KvDtype::Bf16, &MemoryOptions { trees: true, ..opts() }).unwrap_err();
        assert!(matches!(e, MemoryError::Inconsistent(_)) && e.to_string().contains("tree windows"), "{e}");
    }

    #[test]
    fn the_kv_dtype_names_parse_and_others_are_refused() {
        for d in [KvDtype::Bf16, KvDtype::Q8, KvDtype::Q4] {
            assert_eq!(KvDtype::parse(d.name()).unwrap(), d);
        }
        assert!(KvDtype::parse("fp8").unwrap_err().contains("only bf16, q8 and q4"));
    }

    #[test]
    fn the_memory_source_is_bf16_by_default() {
        let src = Inkling2MemorySource::new(real());
        assert_eq!(src.kv, KvDtype::Bf16);
        assert_eq!(src.profile(&opts()).unwrap().kv_bytes_per_token(), 32_768);
    }
}
