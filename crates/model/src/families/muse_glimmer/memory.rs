//! The Muse-Glimmer-1.5-30B memory model: what a token, a sequence slot, a window row and a step's rows cost at the serving
//! settings. Integers throughout, so the planner's page arithmetic and admission agree.
//!
//! * **KV per token**, over the 13 global NoPE attention layers (`L % 4 == 3`): K and V of `2 kv heads x 128` values a layer.
//!   BF16 ([`KvDtype::Bf16`]): `13 * 2 * 512 = 13,312 B` a token (3.25 GiB at 262,144 tokens). Q4 ([`KvDtype::Q4`]):
//!   `13 * 2 * 136 = 3,536 B` a token (**0.86 GiB at 262,144 tokens**, the 24 GB RTX 4090 `262K` working point).
//! * **Sliding-window rings** (the other 39 layers, `w = 2048`): BF16 K and V of `SWA_RING_TOKENS` (`3,072`: the window plus
//!   a full 1,024-row attention slice) a layer, `3,145,728 B`; `122,683,392 B` (117 MiB) a slot. The rings stay BF16 whatever
//!   the paged dtype is, and are the family's recurrent state (39 layers).
//! * **Window records** (the rollback history one verify window keeps): per row, the BF16 K and V each sliding-window layer
//!   overwrites: `39 * 2 * 2 * 128 * 2 = 39,936 B` a row.
//! * **Scratch**: the exact per-row activation buffers of `alloc::Scratch` (`alloc::scratch_bytes_per_row`) plus the EXL3
//!   workspace, priced at [`MAX_ROWS`](super::alloc::MAX_ROWS) rows.
//! * **Drafter** (when a DFlash-2 draft is attached, `opts.mtp`): a fixed `50 MiB` a slot allowance for its context ring and
//!   weights metadata ([`DRAFTER_STATE_BYTES_PER_SLOT`]).
//! * **Prefix-cache snapshots** ([`prefix_snapshot_bytes`]): the global KV pages of the prefix, the whole SWA rings and, with a
//!   drafter, its context ring.
//!
//! The component-based memory arithmetic of the CUDA kernels is in `alloc`; this module answers `gb_sched::MemoryModel` and
//! `crate::family::MemorySource`.

pub use super::alloc::scratch_bytes_per_row;
use super::alloc::{scratch_fixed_bytes, scratch_planned_bytes, MAX_ROWS, SWA_RING_TOKENS};
use super::config::MuseGlimmerConfig;
use crate::family::MemorySource;
use crate::kvtables::BLOCK_TOKENS;
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape, VisionMemory};

/// Tokens of a KV page (the paged cache every family shares).
pub const PAGE_TOKENS: u64 = BLOCK_TOKENS as u64;
/// What the engine holds back for workspaces allocated after the plan: the same blanket every family holds (5 GiB).
pub const ACTIVATION_RESERVE: u64 = 5 << 30;
/// Bytes a sliding-window ring value takes (BF16, whatever the paged dtype).
pub const RING_BYTES_PER_VALUE: u64 = 2;
/// Per-slot allowance for the DFlash-2 drafter's context ring and weights metadata (50 MiB).
pub const DRAFTER_STATE_BYTES_PER_SLOT: u64 = 50 << 20;
/// Longest prefix a snapshot may hold, in tokens (the model's whole context, 1,048,576).
pub const PREFIX_SNAPSHOT_CAP_TOKENS: usize = 1_048_576;
/// Layers of the companion DFlash-2 draft.
pub const DRAFT_LAYERS: usize = 5;
/// Key/value heads of the DFlash-2 draft.
pub const DRAFT_KV_HEADS: usize = 8;
/// Context window (positions) of the DFlash-2 draft.
pub const DRAFT_WINDOW: usize = 2048;

/// The element type of the paged K and V cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    /// 2 bytes a value (`--kv-dtype bf16`, the large-memory default).
    Bf16,
    /// 4 bits a value and 4 E8M0 group scales a token and KV head (`--kv-dtype q4`, 68 B a record).
    Q4,
}

impl KvDtype {
    pub fn name(self) -> &'static str {
        match self {
            KvDtype::Bf16 => "bf16",
            KvDtype::Q4 => "q4",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "bf16" => Ok(KvDtype::Bf16),
            "q4" => Ok(KvDtype::Q4),
            other => Err(format!("kv dtype `{other}`: only bf16 and q4 exist for muse_glimmer")),
        }
    }

    /// One plane (K or V) of `heads x head_dim` values for one token, as `(elements, bytes per element)`. The plane's bytes a
    /// token are `elements x bytes per element`, exact in integers.
    pub fn plane(self, heads: usize, head_dim: usize) -> (u64, u64) {
        let (h, d) = (heads as u64, head_dim as u64);
        match self {
            KvDtype::Bf16 => (h * d, 2),
            KvDtype::Q4 => (h * (d.div_ceil(2) + d.div_ceil(32)), 1),
        }
    }

    /// Bytes one plane costs a token.
    pub fn plane_bytes(self, heads: usize, head_dim: usize) -> u64 {
        let (e, b) = self.plane(heads, head_dim);
        e * b
    }
}

/// The global NoPE attention layers (13).
pub fn global_passes(cfg: &MuseGlimmerConfig) -> u64 {
    cfg.global_nope_layers().len() as u64
}

/// The sliding-window attention layers (39).
pub fn swa_passes(cfg: &MuseGlimmerConfig) -> u64 {
    cfg.sliding_window_layers().len() as u64
}

/// KV bytes one token costs over the 13 global NoPE layers, in `kv`.
pub fn kv_bytes_per_token(cfg: &MuseGlimmerConfig, kv: KvDtype) -> u64 {
    global_passes(cfg) * 2 * kv.plane_bytes(cfg.kv_heads, cfg.head_dim)
}

/// One sliding-window layer's BF16 ring of K and V: `SWA_RING_TOKENS` positions.
pub fn swa_ring_bytes_per_pass(cfg: &MuseGlimmerConfig) -> u64 {
    SWA_RING_TOKENS as u64 * 2 * (cfg.kv_heads * cfg.head_dim) as u64 * RING_BYTES_PER_VALUE
}

/// Every sliding-window ring of a slot: 39 layers.
pub fn swa_ring_bytes_per_slot(cfg: &MuseGlimmerConfig) -> u64 {
    swa_passes(cfg) * swa_ring_bytes_per_pass(cfg)
}

/// The window records one verify window keeps per row: the BF16 K and V every sliding-window layer overwrites.
pub fn window_record_bytes_per_row(cfg: &MuseGlimmerConfig) -> u64 {
    swa_passes(cfg) * 2 * cfg.kv_heads as u64 * cfg.head_dim as u64 * RING_BYTES_PER_VALUE
}

/// The DFlash-2 draft's context ring (K and V of `DRAFT_WINDOW` positions over 5 layers of `DRAFT_KV_HEADS` heads of 128).
pub fn draft_ring_bytes() -> u64 {
    DRAFT_LAYERS as u64 * 2 * DRAFT_WINDOW as u64 * (DRAFT_KV_HEADS * super::config::HEAD_DIM) as u64 * RING_BYTES_PER_VALUE
}

/// Exact bytes of `alloc::Scratch` at `rows` rows (clamped at [`MAX_ROWS`]).
pub fn fixed_scratch_bytes(cfg: &MuseGlimmerConfig, rows: usize) -> u64 {
    scratch_fixed_bytes(cfg, rows.min(MAX_ROWS))
}

/// Bytes of one prefix-cache snapshot slot for a prefix of up to `cap_tokens`: the global KV pages of the prefix, the whole
/// SWA ring of every sliding layer, and (with a drafter) the DFlash-2 context ring.
pub fn prefix_snapshot_bytes(cfg: &MuseGlimmerConfig, kv: KvDtype, cap_tokens: usize, with_draft: bool) -> u64 {
    let cap_pages = (cap_tokens as u64).div_ceil(PAGE_TOKENS);
    let page = PAGE_TOKENS * kv.plane_bytes(cfg.kv_heads, cfg.head_dim);
    let global = global_passes(cfg) * 2 * cap_pages * page;
    let swa = swa_ring_bytes_per_slot(cfg);
    let draft = if with_draft { draft_ring_bytes() } else { 0 };
    global + swa + draft
}

/// The memory model of the family at a KV dtype and serving settings.
pub struct MuseGlimmerMemory<'a> {
    cfg: &'a MuseGlimmerConfig,
    kv: KvDtype,
    opts: MemoryOptions,
    /// The activation reserve this profile plans with ([`ACTIVATION_RESERVE`]).
    reserve: u64,
    /// Whether the pack actually carries the vision tower's tensors (`--no-vision` or a text-only pack prices nothing).
    has_vision: bool,
}

impl MemoryModel for MuseGlimmerMemory<'_> {
    fn family(&self) -> &str {
        "muse_glimmer"
    }

    fn kv_layout(&self) -> KvLayout {
        let c = self.cfg;
        let (eh, eb) = self.kv.plane(c.kv_heads, c.head_dim);
        KvLayout::new().with(KvLayerClass {
            name: "global_nope_kv",
            layers: global_passes(c),
            planes: vec![KvPlane::per_token("k", eh, eb), KvPlane::per_token("v", eh, eb)],
        })
    }

    fn recurrent_layers(&self) -> u64 {
        swa_passes(self.cfg)
    }

    fn state_bytes_per_seq(&self) -> u64 {
        swa_ring_bytes_per_slot(self.cfg)
    }

    fn window_record_bytes_per_row(&self) -> u64 {
        window_record_bytes_per_row(self.cfg)
    }

    fn scratch_bytes(&self, rows: u64) -> u64 {
        // the scratch is sized by MAX_ROWS (`alloc::Scratch`), whatever wider row count the caller names
        scratch_planned_bytes(self.cfg, (rows as usize).min(MAX_ROWS))
    }

    fn activation_reserve(&self) -> u64 {
        self.reserve
    }

    fn drafter_state_bytes_per_slot(&self) -> u64 {
        if self.opts.mtp {
            DRAFTER_STATE_BYTES_PER_SLOT
        } else {
            0
        }
    }

    fn vision(&self) -> Option<VisionMemory> {
        let v = self.cfg.vision.as_ref()?;
        let o = self.opts.vision?;
        if !self.has_vision {
            return None;
        }
        let tokens = super::vision::image_token_cap(self.cfg, o.max_image_tokens);
        let _ = v;
        Some(VisionMemory {
            weight_bytes: Some(super::vision::weight_bytes()),
            encoder_scratch_bytes: super::vision::scratch_bytes(tokens * super::vision::PATCHES_PER_TOKEN),
            feature_bytes_per_image: super::vision::feature_bytes(tokens),
        })
    }
}

/// The validated profile of `cfg` at `kv` and `opts`. `opts.trees` is refused: this family builds no tree windows.
pub fn memory_profile(cfg: &MuseGlimmerConfig, kv: KvDtype, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    memory_profile_with(cfg, kv, opts, ACTIVATION_RESERVE)
}

/// [`memory_profile`] with the activation reserve given, so the engine and the tests plan with one named figure.
pub fn memory_profile_with(
    cfg: &MuseGlimmerConfig,
    kv: KvDtype,
    opts: &MemoryOptions,
    reserve: u64,
) -> Result<MemoryProfile, MemoryError> {
    memory_profile_for_pack(cfg, kv, opts, reserve, cfg.vision.is_some())
}

/// [`memory_profile_with`] with whether the pack actually holds the vision tower's tensors: a text-only pack (or a `--no-vision`
/// boot, where `opts.vision` is `None`) prices no vision bytes.
pub fn memory_profile_for_pack(
    cfg: &MuseGlimmerConfig,
    kv: KvDtype,
    opts: &MemoryOptions,
    reserve: u64,
    has_vision: bool,
) -> Result<MemoryProfile, MemoryError> {
    if opts.trees {
        return Err(MemoryError::Inconsistent(
            "muse_glimmer: tree windows (--spec-tree) are not built for this family; its verify windows are linear".into(),
        ));
    }
    let shape = StepShape {
        page_tokens: PAGE_TOKENS,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(opts.window_rows as u64),
    };
    MemoryProfile::new(&MuseGlimmerMemory { cfg, kv, opts: *opts, reserve, has_vision }, shape)
}

/// The family's [`MemorySource`]: the profile at the KV dtype it was given (BF16 by default, the largest and so the safe upper
/// bound; `--kv-dtype q4` sets [`KvDtype::Q4`]).
pub struct MuseGlimmerMemorySource {
    pub cfg: MuseGlimmerConfig,
    pub kv: KvDtype,
    /// Whether the pack carries the vision tower's tensors (from its safetensors headers, not just `config.json`).
    pub has_vision: bool,
}

impl MuseGlimmerMemorySource {
    pub fn new(cfg: MuseGlimmerConfig) -> Self {
        Self { has_vision: cfg.vision.is_some(), cfg, kv: KvDtype::Bf16 }
    }

    /// The same source at `kv` (`--kv-dtype`).
    pub fn with_kv(cfg: MuseGlimmerConfig, kv: KvDtype) -> Self {
        Self { has_vision: cfg.vision.is_some(), cfg, kv }
    }

    /// The source for a pack whose safetensors headers say whether the vision tower is present.
    pub fn for_pack(cfg: MuseGlimmerConfig, has_vision: bool) -> Self {
        Self { has_vision: has_vision && cfg.vision.is_some(), cfg, kv: KvDtype::Bf16 }
    }
}

impl MemorySource for MuseGlimmerMemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        memory_profile_for_pack(&self.cfg, self.kv, opts, ACTIVATION_RESERVE, self.has_vision)
    }
}

#[cfg(test)]
mod tests {
    use super::super::alloc::{Scratch, MAX_ROWS, SWA_RING_PAGES};
    use super::super::config::tests::real;
    use super::*;

    const GIB: u64 = 1 << 30;

    fn opts() -> MemoryOptions {
        MemoryOptions::serving_defaults()
    }

    #[test]
    fn the_layers_are_thirteen_global_and_thirty_nine_sliding_window() {
        let c = real();
        assert_eq!(global_passes(&c), 13);
        assert_eq!(swa_passes(&c), 39);
        assert_eq!(global_passes(&c) + swa_passes(&c), 52);
        assert_eq!(SWA_RING_PAGES, 12);
        assert_eq!(SWA_RING_TOKENS, 3072);
    }

    #[test]
    fn the_kv_bytes_per_token_are_exact_in_both_dtypes() {
        let c = real();
        // BF16: 13 layers x 2 (K, V) x 2 heads x 128 x 2 B
        assert_eq!(kv_bytes_per_token(&c, KvDtype::Bf16), 13_312);
        assert_eq!(kv_bytes_per_token(&c, KvDtype::Bf16) * 262_144, 3_489_660_928);
        // Q4: 13 x 2 x 2 x 68 = 3,536 B a token, 0.86 GiB at the 262,144-token context
        assert_eq!(kv_bytes_per_token(&c, KvDtype::Q4), 3_536);
        assert_eq!(kv_bytes_per_token(&c, KvDtype::Q4) * 262_144, 926_941_184);
        assert_eq!(kv_bytes_per_token(&c, KvDtype::Q4) * 262_144 * 100 / GIB, 86);
        assert_eq!(KvDtype::Q4.plane(2, 128), (136, 1));
        assert_eq!(KvDtype::Bf16.plane(2, 128), (256, 2));
        assert_eq!(KvDtype::Q4.plane_bytes(2, 128), 136);
        assert_eq!(KvDtype::Bf16.plane_bytes(2, 128), 512);
    }

    #[test]
    fn the_sliding_window_rings_are_the_stated_bytes() {
        let c = real();
        // per pass: 3,072 tokens x 2 (K, V) x 2 heads x 128 x 2 B = 3,145,728 B
        assert_eq!(swa_ring_bytes_per_pass(&c), 3_145_728);
        assert_eq!(swa_ring_bytes_per_pass(&c), SWA_RING_PAGES as u64 * 131_072 * 2);
        // a slot: 39 passes x 2 planes x 12 pages x 131,072 B = 122,683,392 B (117 MiB)
        assert_eq!(swa_ring_bytes_per_slot(&c), 122_683_392);
        assert_eq!(swa_ring_bytes_per_slot(&c), 39 * 2 * 12 * 131_072);
        assert_eq!(swa_ring_bytes_per_slot(&c) / (1 << 20), 117);
    }

    #[test]
    fn the_window_records_per_row_are_the_rollback_set() {
        let c = real();
        // 39 sliding layers x 2 planes x 2 kv heads x 128 x 2 B
        assert_eq!(window_record_bytes_per_row(&c), 39_936);
        assert_eq!(window_record_bytes_per_row(&c), 39 * 2 * 2 * 128 * 2);
    }

    #[test]
    fn the_drafter_ring_and_prefix_snapshots_are_priced() {
        assert_eq!(draft_ring_bytes(), 41_943_040, "5 layers x 2 planes x 2048 positions x 8 heads x 128 x 2 B");
        let c = real();
        let cap = 4096usize;
        let pages = cap.div_ceil(256) as u64;
        let global = 13 * 2 * pages * 131_072;
        assert_eq!(prefix_snapshot_bytes(&c, KvDtype::Bf16, cap, false), global + 122_683_392);
        assert_eq!(prefix_snapshot_bytes(&c, KvDtype::Bf16, cap, true), global + 122_683_392 + 41_943_040);
        // Q4 shrinks only the global pages of the snapshot
        let global_q4 = 13 * 2 * pages * 34_816;
        assert_eq!(prefix_snapshot_bytes(&c, KvDtype::Q4, cap, false), global_q4 + 122_683_392);
        assert_eq!(PREFIX_SNAPSHOT_CAP_TOKENS, 1 << 20);
    }

    #[test]
    fn the_profile_at_the_serving_defaults_is_the_bf16_model() {
        let c = real();
        let p = memory_profile(&c, KvDtype::Bf16, &opts()).unwrap();
        assert_eq!(p.family(), "muse_glimmer");
        assert_eq!(p.kv_bytes_per_token(), 13_312);
        assert_eq!(p.kv_page_bytes(), 256 * 13_312);
        assert_eq!(p.recurrent_layers(), 39);
        assert_eq!(p.state_bytes_per_seq(), 122_683_392);
        assert_eq!(p.state_bytes_per_slot(), 122_683_392, "no drafter");
        assert_eq!(p.window_record_bytes_per_row(), 39_936);
        assert_eq!(p.window_record_bytes(), 64 * 39_936);
        assert_eq!(p.scratch_bytes(), Scratch::planned_bytes(&c, MAX_ROWS));
        assert_eq!(p.drafter_state_bytes_per_slot(), 0);
        assert_eq!(p.activation_floor(), ACTIVATION_RESERVE);
        assert_eq!(p.engine_reserve_bytes(), ACTIVATION_RESERVE);
        assert!(p.vision().is_some(), "serving defaults include the vision tower");
    }

    #[test]
    fn the_drafter_profile_adds_fifty_mebibytes_a_slot() {
        let c = real();
        let text = MemoryOptions { mtp: true, ..opts() };
        let p = memory_profile(&c, KvDtype::Bf16, &text).unwrap();
        assert_eq!(p.drafter_state_bytes_per_slot(), DRAFTER_STATE_BYTES_PER_SLOT);
        assert_eq!(DRAFTER_STATE_BYTES_PER_SLOT, 50 << 20);
        assert_eq!(p.state_bytes_per_slot(), 122_683_392 + 52_428_800);
        assert_eq!(p.kv_bytes_per_token(), 13_312, "the draft's own ring is charged per slot, not per paged token");
    }

    #[test]
    fn the_q4_profile_changes_only_the_pages() {
        let c = real();
        let bf = memory_profile(&c, KvDtype::Bf16, &opts()).unwrap();
        let q4 = memory_profile(&c, KvDtype::Q4, &opts()).unwrap();
        assert_eq!((bf.kv_bytes_per_token(), q4.kv_bytes_per_token()), (13_312, 3_536));
        assert_eq!(bf.state_bytes_per_seq(), q4.state_bytes_per_seq(), "the rings stay BF16");
        assert_eq!(q4.kv_bytes_per_token() * 262_144, 926_941_184);
        assert_eq!((bf.scratch_bytes(), q4.scratch_bytes()), (qp(&c), qp(&c)));
        fn qp(c: &MuseGlimmerConfig) -> u64 {
            Scratch::planned_bytes(c, MAX_ROWS)
        }
    }

    #[test]
    fn the_memory_source_is_bf16_by_default_and_takes_q4() {
        let src = MuseGlimmerMemorySource::new(real());
        assert_eq!(src.kv, KvDtype::Bf16);
        assert_eq!(src.profile(&opts()).unwrap().kv_bytes_per_token(), 13_312);
        let q = MuseGlimmerMemorySource::with_kv(real(), KvDtype::Q4);
        assert_eq!(q.profile(&opts()).unwrap().kv_bytes_per_token(), 3_536);
    }

    #[test]
    fn tree_windows_are_refused_by_name() {
        let e = memory_profile(&real(), KvDtype::Bf16, &MemoryOptions { trees: true, ..opts() }).unwrap_err();
        assert!(matches!(e, MemoryError::Inconsistent(_)) && e.to_string().contains("tree windows"), "{e}");
    }

    #[test]
    fn the_kv_dtype_names_parse_and_others_are_refused() {
        for d in [KvDtype::Bf16, KvDtype::Q4] {
            assert_eq!(KvDtype::parse(d.name()).unwrap(), d);
        }
        assert!(KvDtype::parse("q8").unwrap_err().contains("only bf16 and q4"));
        assert!(KvDtype::parse("fp8").unwrap_err().contains("only bf16 and q4"));
    }

    #[test]
    fn the_scratch_allowance_is_the_exact_alloc_plan() {
        let c = real();
        let p = memory_profile(&c, KvDtype::Bf16, &MemoryOptions { prefill_rows: 4096, ..opts() }).unwrap();
        assert_eq!(p.scratch_bytes(), scratch_planned_bytes(&c, MAX_ROWS));
        assert_eq!(p.scratch_bytes(), MAX_ROWS as u64 * scratch_bytes_per_row(&c) + scratch_fixed_bytes(&c, MAX_ROWS));
    }
}
