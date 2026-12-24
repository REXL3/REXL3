//! The LFM3-1.7B / LFM3-VL-2B memory model: what a token, a sequence slot, a
//! window row and a step's rows cost at the serving settings. Integers
//! throughout, so the planner's page arithmetic and admission agree.
//!
//! * **KV per token** over the 6 full-attention text layers (`2, 6, 10, 14, 18,
//!   22`), BF16: `6 x 2 (K, V) x 4 KV heads x 128 dims x 2 B = 12,288 B/token`
//!   (`3 GiB` at a 262,144-token context).
//! * **Per-slot constant state**:
//!   - 5 sliding-window rings (`4, 8, 12, 16, 20`), each 2 pages of [`PAGE_TOKENS`]
//!     = 512 tokens (the 256-token window plus a 256-token rollback margin), K
//!     and V BF16: `5 x 512 x 2 x 4 x 128 x 2 = 5,242,880 B`;
//!   - 13 short-convolution layers (`conv_L_cache - 1 = 6` previous inputs per
//!     channel), BF16: `13 x 6 x 2048 x 2 = 319,488 B`.
//!   The slot's state is `5,562,368 B`, independent of context length.
//! * **Drafter context ring** (when a DFlash2 draft is loaded): 5 layers x 2 (K,
//!   V) x 33,280 ring positions x 4 KV heads x 128 dims x 2 B = `340,787,200 B`
//!   per slot (`gb_cuda::dflash2::DraftCtxLayout::with_window` at
//!   `DraftGeom::LFM3_1_7B.ctx_cap()`: the draft's 32,768-token trained context
//!   plus its 512-position rollback margin).
//! * **Tree-verify buffers**: the always-allocated parent and path tables
//!   (`MAX_NODES` i32 entries and `MAX_NODES x PATH_STRIDE` i32 entries), plus -
//!   when trees are enabled (`MemoryOptions::trees`) - the window of
//!   [`super::model::TreeBufs`]: `min(MAX_NODES, logit_rows)` rows of the 13 conv
//!   layers' `bcx` (`[cap, 3 x hidden]`), the 11 attention layers' node K and V
//!   (`[cap, kv_dim]`) and the 5-tap row window (`[cap, TAPS x hidden]`).
//! * **Scratch**: the per-row buffers of one step (including the DFlash2 5-tap
//!   row `[5 x 2048]` BF16), a logits buffer of at most
//!   [`LOGIT_ROWS`] rows (never scaled by `prefill_rows` over the `(hidden,
//!   vocab)` head), and the tree-verify tables.
//! * **Vision** (VL only): the tower and projector weights exactly
//!   (`378,760,704 B`), one encoder scratch allowance (`Scratch::bytes`, 29,696 B
//!   a patch row) and the BF16 feature rows of one image.
//!
//! Every figure is exposed both here and through [`super::alloc::State`] /
//! [`super::alloc::Scratch`] via the `*_planned_bytes` functions and
//! [`state_allocations`] / [`scratch_allocations`], so the plan and the device
//! allocation agree byte-for-byte.

use super::config::Lfm3Config;
use super::inventory::{pack_payload_bytes, vision_pack_bytes};
use crate::family::MemorySource;
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, MemoryError, MemoryModel, MemoryProfile, StepShape, VisionMemory};

/// Tokens of a KV page (the paged cache every family shares).
pub const PAGE_TOKENS: u64 = crate::kvtables::BLOCK_TOKENS as u64;
/// Physical BF16 pages per slot for each sliding-window attention layer: the 256-token window plus a 256-token rollback margin.
pub const SWA_RING_PAGES: usize = 2;
/// Tokens one sliding-window ring holds: `SWA_RING_PAGES * PAGE_TOKENS` = 512.
pub const SWA_RING_TOKENS: usize = SWA_RING_PAGES * PAGE_TOKENS as usize;
/// DFlash2 target taps (`target_layer_ids` `[2, 6, 10, 18, 22]`).
pub const TAPS: usize = 5;
/// DFlash2 draft layers.
pub const DRAFT_LAYERS: usize = 5;
/// Positions of the DFlash2 draft context ring for the LFM3 geometry: `DraftGeom::LFM3_1_7B.ctx_cap()` = the draft's
/// full 32,768-token trained context plus its 512-position rollback margin = 33,280.
pub const DRAFT_CTX_CAP: usize = crate::draft::DraftGeom::LFM3_1_7B.ctx_cap();
/// Rows of the logits buffer: the widest decode/verify window, never the prefill chunk, so a prefill step does not price a
/// `(hidden, vocab)` head multiply (`rexl3-new-model-family` pitfall).
pub const LOGIT_ROWS: usize = crate::forward::WINDOW_ROWS;
/// What the engine holds back for workspaces allocated after the plan: the EXL3 prefill/decode scratch, the attention partials,
/// the CUDA library workspaces and the CUDA context. The same 5 GiB blanket every Qwen-family engine holds.
pub const ACTIVATION_RESERVE: u64 = 5 << 30;

// ------------------------------------------------------------------------------------------------------- the arithmetic

/// Bytes of one page of one K (or V) plane of the full-attention cache: `PAGE_TOKENS x kv_heads x head_dim x 2 B`.
pub fn kv_plane_page_bytes(cfg: &Lfm3Config) -> u64 {
    PAGE_TOKENS * (cfg.kv_heads * cfg.head_dim) as u64 * 2
}

/// Bytes one token costs in the BF16 full-attention KV cache: `6 layers x 2 x 4 x 128 x 2 = 12,288`.
pub fn kv_bytes_per_token(cfg: &Lfm3Config) -> u64 {
    cfg.full_attn_count() as u64 * 2 * (cfg.kv_heads * cfg.head_dim) as u64 * 2
}

/// Bytes of one KV page across every full-attention layer: `PAGE_TOKENS x 12,288 = 3,145,728`.
pub fn kv_page_bytes(cfg: &Lfm3Config) -> u64 {
    PAGE_TOKENS * kv_bytes_per_token(cfg)
}

/// Bytes of one sliding-window layer's ring (K and V, BF16, [`SWA_RING_TOKENS`] positions): 1,048,576.
pub fn swa_ring_bytes_per_layer(cfg: &Lfm3Config) -> u64 {
    SWA_RING_TOKENS as u64 * 2 * (cfg.kv_heads * cfg.head_dim) as u64 * 2
}

/// Bytes of every sliding-window ring of one slot: `5 x 1,048,576 = 5,242,880`.
pub fn swa_ring_bytes_per_slot(cfg: &Lfm3Config) -> u64 {
    cfg.swa_count() as u64 * swa_ring_bytes_per_layer(cfg)
}

/// Bytes of one short-convolution layer's decode state: `(conv_L_cache - 1) x hidden x 2` = 24,576.
pub fn conv_state_bytes_per_layer(cfg: &Lfm3Config) -> u64 {
    (cfg.conv_l_cache.saturating_sub(1)) as u64 * cfg.hidden as u64 * 2
}

/// Bytes of every short-convolution state of one slot: `13 x 24,576 = 319,488`.
pub fn conv_state_bytes_per_slot(cfg: &Lfm3Config) -> u64 {
    cfg.conv_count() as u64 * conv_state_bytes_per_layer(cfg)
}

/// The target's constant state of one sequence slot: the 5 SWA rings + the 13 conv states = 5,562,368 B.
pub fn state_bytes_per_seq(cfg: &Lfm3Config) -> u64 {
    swa_ring_bytes_per_slot(cfg) + conv_state_bytes_per_slot(cfg)
}

/// Bytes of one DFlash2 draft layer's context ring (K and V) for one slot: `33,280 x 2 x 4 x 128 x 2 = 68,157,440`.
pub fn drafter_ring_bytes_per_layer(cfg: &Lfm3Config) -> u64 {
    DRAFT_CTX_CAP as u64 * 2 * (cfg.kv_heads * cfg.head_dim) as u64 * 2
}

/// Bytes of the 5-layer DFlash2 draft context ring for one slot: `340,787,200`.
pub fn drafter_ring_bytes_per_slot(cfg: &Lfm3Config) -> u64 {
    DRAFT_LAYERS as u64 * drafter_ring_bytes_per_layer(cfg)
}

/// Bytes of the DFlash2 5-tap row for one step row: `5 x hidden x 2 = 20,480`.
pub fn taps_bytes_per_row(cfg: &Lfm3Config) -> u64 {
    TAPS as u64 * cfg.hidden as u64 * 2
}

/// Bytes of the always-allocated tree-verify tables: i32 parent `[MAX_NODES]` and i32 path `[MAX_NODES, PATH_STRIDE]`.
/// The node K/V and depth/plan buffers of the older `gb_cuda::tree` layout are not allocated by LFM3: its tree window
/// lives in [`super::model::TreeBufs`] and its nodes' K/V are written there directly (`qk_rope_kv_write` mode 2).
pub fn tree_table_bytes() -> u64 {
    let nodes = gb_cuda::tree::MAX_NODES as u64;
    nodes * 4 + nodes * gb_cuda::tree::PATH_STRIDE as u64 * 4
}

/// Rows a tree-verify window holds at a step of at most `max_rows` rows: `min(MAX_NODES, logit_rows(max_rows))`.
pub fn tree_window_rows(max_rows: usize) -> usize {
    logit_rows(max_rows).min(gb_cuda::tree::MAX_NODES)
}

/// Bytes of the tree-verify window (`model::TreeBufs`) when trees are enabled at a step of at most `max_rows` rows:
/// per conv layer (13) `bcx` rows `[cap, 3 x hidden]`, per attention layer (11) node K and V rows `[cap, kv_dim]`, and
/// the tap window `[cap, TAPS x hidden]`, all BF16.
pub fn tree_window_bytes(cfg: &Lfm3Config, max_rows: usize) -> u64 {
    let cap = tree_window_rows(max_rows) as u64;
    let bcx = cfg.conv_count() as u64 * cap * 3 * cfg.hidden as u64 * 2;
    let node_kv = cfg.attention_layers().len() as u64 * 2 * cap * cfg.kv_dim() as u64 * 2;
    let taps = cap * taps_bytes_per_row(cfg);
    bcx + node_kv + taps
}

/// Bytes of every tree-verify buffer at a step of at most `max_rows` rows: the always-allocated tables plus the window
/// (`MemoryOptions::trees` decides whether the window is allocated; see [`scratch_fixed_bytes`]).
pub fn tree_verify_bytes(cfg: &Lfm3Config, max_rows: usize) -> u64 {
    tree_table_bytes() + tree_window_bytes(cfg, max_rows)
}

/// Per-row rollback record of a verify window: one K and V row of every sliding layer plus one pre-conv input row of every conv
/// layer (63,488 B/row). The 2-page SWA rings and conv rings already carry the rollback margin.
pub fn window_record_bytes_per_row(cfg: &Lfm3Config) -> u64 {
    cfg.swa_count() as u64 * 2 * cfg.kv_dim() as u64 * 2 + cfg.conv_count() as u64 * cfg.hidden as u64 * 2
}

/// Per-row activation buffers of one step, in the order `alloc::Scratch` allocates them:
/// `token_ids`, `positions`, `slot_ids` (i32); the f32 residual `h_f32`; three BF16 hidden buffers; the conv projections;
/// q/q_rope, k/k_rope, v, attn_out, gate, o_out; the MLP gate/up/act/out; and the DFlash2 5-tap row.
pub fn scratch_per_row_bytes(cfg: &Lfm3Config) -> u64 {
    let h = cfg.hidden as u64;
    let q = cfg.q_dim() as u64;
    let kv = cfg.kv_dim() as u64;
    let inter = cfg.intermediate as u64;
    let heads = cfg.heads as u64;
    let conv = cfg.conv_channels() as u64;
    3 * 4 // token_ids, positions, slot_ids
        + h * 4 // h_f32 (fp32 residual)
        + 3 * h * 2 // h_bf16_a, h_bf16_b, h_bf16_c
        + conv * 2 + h * 2 // conv_bcx (B|C|x) and conv_out
        + 2 * q * 2 // q and q_rope
        + 3 * kv * 2 // k, k_rope and v
        + q * 2 // attn_out
        + heads * 2 // gate
        + h * 2 // o_out
        + 3 * inter * 2 // mlp_gate, mlp_up, mlp_act
        + h * 2 // mlp_out
        + taps_bytes_per_row(cfg)
}

/// Rows of the logits buffer for a step of at most `max_rows` rows: `min(max_rows, LOGIT_ROWS)`.
pub fn logit_rows(max_rows: usize) -> usize {
    max_rows.min(LOGIT_ROWS)
}

/// Fixed scratch buffers of a step of at most `max_rows` rows: the logits (BF16, `logit_rows x vocab`), the tree-verify
/// tables, and (when `trees` is set) the tree-verify window.
pub fn scratch_fixed_bytes(cfg: &Lfm3Config, max_rows: usize, trees: bool) -> u64 {
    let logits = logit_rows(max_rows) as u64 * cfg.vocab as u64 * 2;
    let window = if trees { tree_window_bytes(cfg, max_rows) } else { 0 };
    logits + tree_table_bytes() + window
}

/// Activation scratch bytes of a step of at most `max_rows` rows: the per-row buffers plus the fixed buffers. Never prices a
/// `prefill_rows x vocab` logits matrix: the head runs through decode-sized rows.
pub fn scratch_planned_bytes(cfg: &Lfm3Config, max_rows: usize, trees: bool) -> u64 {
    max_rows as u64 * scratch_per_row_bytes(cfg) + scratch_fixed_bytes(cfg, max_rows, trees)
}

// ------------------------------------------------------------------------------------------------------- the allocations

/// How an allocation scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocKind {
    /// Per sequence slot, whatever its length.
    PerSlot,
    /// Per KV page of [`PAGE_TOKENS`] tokens.
    PerPage,
    /// Per row of a step.
    PerRow,
    /// Fixed for the process.
    Fixed,
}

/// One named allocation (or group of equal ones): bytes per unit of its kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocItem {
    pub name: &'static str,
    pub kind: AllocKind,
    pub bytes: u64,
}

/// What the device state allocates (`alloc::State`): the paged full-attention KV per page, the SWA rings and conv states per
/// slot, and the DFlash2 context ring per slot when `draft` is loaded.
pub fn state_allocations(cfg: &Lfm3Config, draft: bool) -> Vec<AllocItem> {
    let mut v = vec![
        AllocItem { name: "kv_full", kind: AllocKind::PerPage, bytes: kv_page_bytes(cfg) },
        AllocItem { name: "swa_rings", kind: AllocKind::PerSlot, bytes: swa_ring_bytes_per_slot(cfg) },
        AllocItem { name: "conv_states", kind: AllocKind::PerSlot, bytes: conv_state_bytes_per_slot(cfg) },
    ];
    if draft {
        v.push(AllocItem { name: "draft_ctx_ring", kind: AllocKind::PerSlot, bytes: drafter_ring_bytes_per_slot(cfg) });
    }
    v
}

/// What `alloc::Scratch` allocates for a step of at most `max_rows` rows (with the tree-verify window when `trees` is set).
pub fn scratch_allocations(cfg: &Lfm3Config, max_rows: usize, trees: bool) -> Vec<AllocItem> {
    let mut v = vec![
        AllocItem { name: "scratch_rows", kind: AllocKind::PerRow, bytes: scratch_per_row_bytes(cfg) },
        AllocItem { name: "logits", kind: AllocKind::Fixed, bytes: logit_rows(max_rows) as u64 * cfg.vocab as u64 * 2 },
        AllocItem { name: "tree_tables", kind: AllocKind::Fixed, bytes: tree_table_bytes() },
    ];
    if trees {
        v.push(AllocItem { name: "tree_window", kind: AllocKind::Fixed, bytes: tree_window_bytes(cfg, max_rows) });
    }
    v
}

/// Sum of the items of one kind.
pub fn sum_of(items: &[AllocItem], kind: AllocKind) -> u64 {
    items.iter().filter(|i| i.kind == kind).map(|i| i.bytes).sum()
}

// --------------------------------------------------------------------------------------------------------- vision

/// Exact target pack weight bytes at K=8 (from the recipe formula; the same figure the safetensors headers sum to):
/// 2,256,111,676 B for LFM3-1.7B and 2,634,872,380 B for LFM3-VL-2B (text trunk + vision tower + projector).
pub fn weight_bytes(cfg: &Lfm3Config) -> u64 {
    pack_payload_bytes(cfg, 8)
}

/// Bytes of the plain BF16 vision-tower and projector weights (0 for a text-only config): 378,760,704 B for LFM3-VL-2B.
pub fn vision_weight_bytes(cfg: &Lfm3Config) -> u64 {
    vision_pack_bytes(cfg)
}

/// Bytes of the tower's per-patch-row scratch (`vision::Scratch::bytes` at one row): the 11 working buffers of one
/// layer pass over `rows` patch rows - residual `x`, normed `xn`, operator output `op`, the shared `wide` buffer
/// (`max(q_dim, 3 x hidden)`), `k`, `v`, `q_rot`, `k_rot`, `inter_a`, `inter_b` and `out` - all BF16. 29,696 B for
/// LFM3-VL-2B, exact (the same figure `vision::Scratch::bytes` computes).
pub fn vision_scratch_bytes_per_patch(v: &super::config::Lfm3VisionConfig) -> u64 {
    let q = (v.heads * v.head_dim) as u64;
    let kv = (v.kv_heads * v.head_dim) as u64;
    let h = v.hidden as u64;
    let wide = q.max(3 * h);
    2 * (3 * h + wide + 2 * kv + q + kv + 2 * v.intermediate as u64 + h)
}

/// ALLOWANCE: one encoder's scratch for `max_tokens` language-model tokens: `max_tokens x merge^2` patch rows at
/// [`vision_scratch_bytes_per_patch`] (`486,539,264 B` for 4,096 tokens; `vision::Scratch::bytes` is the same figure).
pub fn vision_scratch_bytes(cfg: &Lfm3Config, max_tokens: usize) -> u64 {
    let Some(v) = &cfg.vision else { return 0 };
    let merge = (v.spatial_merge_size * v.spatial_merge_size) as u64;
    let patches = max_tokens as u64 * merge;
    patches * vision_scratch_bytes_per_patch(v)
}

/// Feature rows of one image at `max_tokens` language-model tokens: `tokens x hidden x 2` (BF16), exact.
pub fn vision_feature_bytes(cfg: &Lfm3Config, max_tokens: usize) -> u64 {
    max_tokens as u64 * cfg.hidden as u64 * 2
}

// ----------------------------------------------------------------------------------------------------------- the model

/// The LFM3 memory model: the target, and the DFlash2 draft context ring when a draft is loaded.
pub struct Lfm3Memory<'a> {
    pub cfg: &'a Lfm3Config,
    pub opts: MemoryOptions,
    pub draft: bool,
}

impl MemoryModel for Lfm3Memory<'_> {
    fn family(&self) -> &str {
        "lfm3"
    }

    fn kv_layout(&self) -> KvLayout {
        let c = self.cfg;
        KvLayout::new().with(KvLayerClass::gqa(c.full_attn_count() as u64, c.kv_heads as u64, c.head_dim as u64, 2))
    }

    /// The 13 conv layers and the 5 sliding-window rings carry per-sequence state.
    fn recurrent_layers(&self) -> u64 {
        (self.cfg.conv_count() + self.cfg.swa_count()) as u64
    }

    fn state_bytes_per_seq(&self) -> u64 {
        state_bytes_per_seq(self.cfg)
    }

    fn window_record_bytes_per_row(&self) -> u64 {
        window_record_bytes_per_row(self.cfg)
    }

    fn scratch_bytes(&self, rows: u64) -> u64 {
        scratch_planned_bytes(self.cfg, rows as usize, self.opts.trees)
    }

    fn activation_reserve(&self) -> u64 {
        ACTIVATION_RESERVE
    }

    fn drafter_state_bytes_per_slot(&self) -> u64 {
        if self.draft {
            drafter_ring_bytes_per_slot(self.cfg)
        } else {
            0
        }
    }

    fn vision(&self) -> Option<VisionMemory> {
        let v = self.opts.vision?;
        if !self.cfg.is_vl() {
            return None;
        }
        Some(VisionMemory {
            weight_bytes: Some(vision_pack_bytes(self.cfg)),
            encoder_scratch_bytes: vision_scratch_bytes(self.cfg, v.max_image_tokens),
            feature_bytes_per_image: vision_feature_bytes(self.cfg, v.max_image_tokens),
        })
    }
}

/// The validated profile of `cfg` at `opts`, with `draft` (a DFlash2 draft pack loaded) adding its per-slot context ring.
pub fn memory_profile_with_draft(cfg: &Lfm3Config, opts: &MemoryOptions, draft: bool) -> Result<MemoryProfile, MemoryError> {
    let shape = StepShape {
        page_tokens: PAGE_TOKENS,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(opts.window_rows as u64),
    };
    MemoryProfile::new(&Lfm3Memory { cfg, opts: *opts, draft }, shape)
}

/// The validated profile of `cfg` at `opts`. `opts.mtp` selects the DFlash2 draft context ring (this family has no pack MTP
/// head; the drafter is the shared DFlash2 engine draft, priced per slot here).
pub fn memory_profile(cfg: &Lfm3Config, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    memory_profile_with_draft(cfg, opts, opts.mtp)
}

/// The family's [`MemorySource`]: the profile at the serving settings, with the DFlash2 draft context ring when `draft` is set
/// (`opts.mtp` also turns it on).
pub struct Lfm3MemorySource {
    pub cfg: Lfm3Config,
    /// `true` when a DFlash2 draft pack is loaded beside the target.
    pub draft: bool,
}

impl Lfm3MemorySource {
    pub fn new(cfg: Lfm3Config) -> Self {
        Self { cfg, draft: false }
    }
    pub fn with_draft(cfg: Lfm3Config, draft: bool) -> Self {
        Self { cfg, draft }
    }
}

impl MemorySource for Lfm3MemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        memory_profile_with_draft(&self.cfg, opts, self.draft || opts.mtp)
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{real, real_vl};
    use super::*;
    use crate::memory::VisionOptions;
    use crate::plan::plan_memory;

    const GIB: u64 = 1 << 30;

    fn opts() -> MemoryOptions {
        MemoryOptions::serving_defaults()
    }

    #[test]
    fn the_kv_bytes_per_token_are_exact_bf16() {
        let c = real();
        assert_eq!(kv_bytes_per_token(&c), 12_288);
        assert_eq!(kv_bytes_per_token(&c), 6 * 2 * 4 * 128 * 2);
        assert_eq!(kv_plane_page_bytes(&c), 256 * 4 * 128 * 2);
        assert_eq!(kv_page_bytes(&c), 3_145_728);
        assert_eq!(kv_page_bytes(&c), 256 * 12_288);
        assert_eq!(kv_bytes_per_token(&c) * 262_144, 3 * GIB, "3 GiB at the 262,144-token context");
        assert_eq!(kv_bytes_per_token(&real_vl()), 12_288, "the VL text trunk is the same geometry");
    }

    #[test]
    fn the_slot_state_is_the_five_rings_and_thirteen_conv_states() {
        let c = real();
        assert_eq!(swa_ring_bytes_per_layer(&c), 1_048_576, "512 x 2 x 4 x 128 x 2");
        assert_eq!(swa_ring_bytes_per_slot(&c), 5_242_880, "5 x 512 x 2 x 4 x 128 x 2");
        assert_eq!(conv_state_bytes_per_layer(&c), 24_576, "6 x 2048 x 2");
        assert_eq!(conv_state_bytes_per_slot(&c), 319_488, "13 x 6 x 2048 x 2");
        assert_eq!(state_bytes_per_seq(&c), 5_562_368);
        assert_eq!(state_bytes_per_seq(&c), 5_242_880 + 319_488);
        assert_eq!(SWA_RING_PAGES * PAGE_TOKENS as usize, SWA_RING_TOKENS);
        assert_eq!(SWA_RING_TOKENS, 512);
        // 256 tokens of window plus the same margin for rollback
        assert_eq!(SWA_RING_TOKENS, c.sliding_window + 256);
        assert_eq!(drafter_ring_bytes_per_slot(&c), 340_787_200);
        assert_eq!(drafter_ring_bytes_per_slot(&c), 5 * 2 * 33_280 * 4 * 128 * 2);
        assert_eq!(drafter_ring_bytes_per_slot(&c), 5 * 2 * crate::draft::DraftGeom::LFM3_1_7B.ctx_cap() as u64 * 4 * 128 * 2);
        assert_eq!(DRAFT_CTX_CAP, 33_280, "the draft's 32,768-token context plus its 512-position margin");
        assert_eq!(DRAFT_CTX_CAP, crate::draft::DraftGeom::LFM3_1_7B.ctx_cap());
        assert_eq!(drafter_ring_bytes_per_layer(&c), 68_157_440);
        assert_eq!(taps_bytes_per_row(&c), 20_480);
        assert_eq!(taps_bytes_per_row(&c), 5 * 2048 * 2);
    }

    #[test]
    fn the_scratch_is_the_named_row_buffers_and_a_window_sized_logits_buffer() {
        let c = real();
        assert_eq!(scratch_per_row_bytes(&c), 127_020);
        // by hand: 12 index bytes + 8192 fp32 residual + 3 x 4096 hidden + 16384 conv (B|C|x and out) + 8192 q pair + 3072 kv
        // triple + 4096 attn_out + 32 gate + 4096 o_out + 46080 mlp + 4096 mlp_out + 20480 taps
        let hand = 12 + 8_192 + 3 * 4_096 + 16_384 + 8_192 + 3_072 + 4_096 + 32 + 4_096 + 46_080 + 4_096 + 20_480;
        assert_eq!(hand, 127_020);
        // tree-verify tables: parent i32 [128] and path i32 [128, 128]; no node K/V, depth or plan buffers
        assert_eq!(tree_table_bytes(), 128 * 4 + 128 * 128 * 4);
        assert_eq!(tree_table_bytes(), 66_048);
        assert_eq!(tree_window_rows(64), 64);
        assert_eq!(tree_window_rows(4096), 64, "never wider than the logits buffer");
        assert_eq!(tree_window_rows(16), 16);
        // the window: 13 conv bcx rows [64, 3 x 2048] + 11 attention layers x 2 node K/V [64, 512] + taps [64, 5 x 2048]
        assert_eq!(tree_window_bytes(&c, 4096), 13 * 64 * 3 * 2048 * 2 + 11 * 2 * 64 * 512 * 2 + 64 * 5 * 2048 * 2);
        assert_eq!(tree_window_bytes(&c, 4096), 12_976_128);
        assert_eq!(tree_verify_bytes(&c, 4096), 66_048 + 12_976_128);
        assert_eq!(tree_verify_bytes(&c, 4096), 13_042_176);
        assert_eq!(logit_rows(64), 64);
        assert_eq!(logit_rows(4096), 64, "prefill rows never scale the logits buffer");
        assert_eq!(scratch_fixed_bytes(&c, 4096, false), 64 * 128_000 * 2 + 66_048);
        assert_eq!(scratch_fixed_bytes(&c, 4096, true), 64 * 128_000 * 2 + 13_042_176);
        assert_eq!(scratch_planned_bytes(&c, 4096, false), 4096 * 127_020 + 16_384_000 + 66_048);
        assert_eq!(scratch_planned_bytes(&c, 4096, false), 536_723_968);
        assert_eq!(scratch_planned_bytes(&c, 4096, true), 536_723_968 + 12_976_128);
        // the logits buffer is the same 64 rows at a 64-row window: its bytes never follow prefill_rows
        assert_eq!(
            scratch_planned_bytes(&c, 4096, false) - scratch_planned_bytes(&c, 64, false),
            (4096 - 64) * scratch_per_row_bytes(&c)
        );
    }

    #[test]
    fn the_profile_at_the_serving_defaults_is_the_bf16_model() {
        let c = real();
        let p = memory_profile(&c, &opts()).unwrap();
        assert_eq!(p.family(), "lfm3");
        assert_eq!(p.kv_bytes_per_token(), 12_288);
        assert_eq!(p.kv_page_bytes(), 3_145_728);
        assert_eq!(p.recurrent_layers(), 18);
        assert_eq!(p.state_bytes_per_seq(), 5_562_368);
        assert_eq!(p.state_bytes_per_slot(), 5_562_368, "no draft");
        assert_eq!(p.window_record_bytes_per_row(), 63_488);
        assert_eq!(p.window_record_bytes(), 64 * 63_488);
        assert_eq!(p.scratch_bytes(), 536_723_968);
        assert_eq!(p.scratch_bytes(), scratch_planned_bytes(&c, 4096, false));
        // with trees on the profile prices the tree window (64 rows of bcx, node K/V and taps)
        let with_trees = memory_profile(&c, &MemoryOptions { trees: true, ..opts() }).unwrap();
        assert_eq!(with_trees.scratch_bytes(), 536_723_968 + 12_976_128);
        assert_eq!(with_trees.engine_reserve_bytes(), ACTIVATION_RESERVE);
        assert_eq!(p.drafter_state_bytes_per_slot(), 0);
        assert_eq!(p.activation_floor(), ACTIVATION_RESERVE);
        assert_eq!(p.engine_reserve_bytes(), ACTIVATION_RESERVE);
        assert!(p.vision().is_none(), "a text-only pack serves no images even with vision options on");
    }

    #[test]
    fn the_vl_profile_prices_the_tower_and_projector() {
        let c = real_vl();
        let p = memory_profile(&c, &opts()).unwrap();
        let v = p.vision().expect("the VL pack serves the tower");
        assert_eq!(v.weight_bytes, Some(378_760_704));
        assert_eq!(v.weight_bytes, Some(328_412_672 + 50_348_032));
        assert_eq!(v.feature_bytes_per_image, 4096 * 2048 * 2);
        assert_eq!(v.encoder_scratch_bytes, 4096 * 4 * 29_696, "16,384 patch rows x 29,696 B (vision::Scratch::bytes)");
        assert_eq!(v.encoder_scratch_bytes, 486_539_264);
        assert_eq!(vision_scratch_bytes_per_patch(c.vision.as_ref().unwrap()), 29_696);
        assert_eq!(p.vision_reserve_bytes(1, 4).unwrap(), v.encoder_scratch_bytes + 4 * v.feature_bytes_per_image);
        let text = MemoryOptions { vision: None, ..opts() };
        assert!(memory_profile(&c, &text).unwrap().vision().is_none());
        // a text pack never gets vision memory
        assert!(memory_profile(&real(), &opts()).unwrap().vision().is_none());
    }

    #[test]
    fn the_drafter_profile_adds_its_context_ring_per_slot() {
        let c = real();
        let text = memory_profile_with_draft(&c, &opts(), false).unwrap();
        let draft = memory_profile_with_draft(&c, &opts(), true).unwrap();
        assert_eq!(draft.drafter_state_bytes_per_slot(), 340_787_200);
        assert_eq!(draft.state_bytes_per_seq(), text.state_bytes_per_seq(), "the ring is a slot add-on");
        assert_eq!(draft.state_bytes_per_slot(), text.state_bytes_per_slot() + 340_787_200);
        assert_eq!(draft.kv_bytes_per_token(), text.kv_bytes_per_token());
        // opts.mtp turns the draft context ring on through the plain entry point and the source
        let via_mtp = memory_profile(&c, &MemoryOptions { mtp: true, ..opts() }).unwrap();
        assert_eq!(via_mtp.state_bytes_per_slot(), draft.state_bytes_per_slot());
        let src = Lfm3MemorySource::with_draft(c.clone(), true);
        assert_eq!(src.profile(&opts()).unwrap().state_bytes_per_slot(), draft.state_bytes_per_slot());
        let plain = Lfm3MemorySource::new(c.clone());
        assert_eq!(plain.profile(&opts()).unwrap().state_bytes_per_slot(), text.state_bytes_per_slot());
    }

    #[test]
    fn the_state_and_scratch_allocations_equal_the_profile_byte_for_byte() {
        let c = real();
        for draft in [false, true] {
            let p = memory_profile_with_draft(&c, &opts(), draft).unwrap();
            let st = state_allocations(&c, draft);
            let per_slot = sum_of(&st, AllocKind::PerSlot);
            let per_page = sum_of(&st, AllocKind::PerPage);
            assert_eq!(per_slot, p.state_bytes_per_slot(), "draft {draft}");
            assert_eq!(per_page, p.kv_page_bytes(), "draft {draft}");
            assert_eq!(p.state_bytes_per_seq(), state_bytes_per_seq(&c));
            assert_eq!(per_page, PAGE_TOKENS * kv_bytes_per_token(&c));
            let rows = opts().prefill_rows.max(opts().window_rows);
            for trees in [false, true] {
                let pt = memory_profile_with_draft(&c, &MemoryOptions { trees, ..opts() }, draft).unwrap();
                let sc = scratch_allocations(&c, rows, trees);
                let per_row = sum_of(&sc, AllocKind::PerRow);
                let fixed = sum_of(&sc, AllocKind::Fixed);
                assert_eq!(per_row, scratch_per_row_bytes(&c), "draft {draft} trees {trees}");
                assert_eq!(per_row * rows as u64 + fixed, pt.scratch_bytes(), "draft {draft} trees {trees}");
                assert_eq!(pt.scratch_bytes(), scratch_planned_bytes(&c, rows, trees));
            }
        }
    }

    #[test]
    fn the_planner_commits_exactly_the_state_page_and_scratch_it_priced() {
        let c = real();
        let p = memory_profile(&c, &opts()).unwrap();
        let st = state_allocations(&c, false);
        let (per_slot, per_page) = (sum_of(&st, AllocKind::PerSlot), sum_of(&st, AllocKind::PerPage));
        for slots in 1..=8usize {
            let free = 40 * GIB;
            let floor = 4 * GIB;
            let plan = plan_memory(&p, free, floor, slots, 262_144, 0).unwrap();
            assert_eq!(plan.block_bytes, per_page);
            assert_eq!(plan.state_bytes_per_slot, per_slot);
            assert_eq!(plan.kv_tokens, 262_144);
            assert_eq!(plan.admit_bytes, 262_144 * p.kv_bytes_per_token() + slots as u64 * per_slot);
            let allocated = slots as u64 * per_slot + plan.kv_blocks as u64 * per_page;
            assert_eq!(plan.planned_bytes(slots), allocated + plan.engine_reserve_bytes);
            assert!(plan.planned_bytes(slots) <= free - floor, "{slots} slots");
            assert_eq!(plan.kv_blocks, 262_144 / 256 + slots);
        }
    }

    #[test]
    fn the_modelled_workspaces_stay_inside_the_activation_reserve() {
        let c = real();
        let o = MemoryOptions { prefill_rows: 8192, window_rows: 64, max_context: 262_144, ..opts() };
        let p = memory_profile(&c, &o).unwrap();
        let modelled = p.scratch_bytes() + p.window_record_bytes();
        assert!(
            modelled < p.engine_reserve_bytes(),
            "{} MiB modelled against {} MiB",
            modelled >> 20,
            p.engine_reserve_bytes() >> 20
        );
        assert_eq!(p.engine_reserve_bytes(), ACTIVATION_RESERVE);
    }

    #[test]
    fn a_2048_row_prefill_chunk_fits_the_activation_reserve() {
        // Wave 2.5 raised PIECE_ROWS 256 -> 2,048; the chunk's scratch plus the pinned prefill workspace (the
        // widest trunk linear, w1/w3) stay far inside the 5 GiB activation reserve.
        let c = real();
        let scratch = scratch_planned_bytes(&c, 2048, true);
        assert_eq!(scratch, 289_563_136);
        let align256 = |n: u64| n.div_ceil(256) * 256;
        let (rows, h, inter) = (2048u64, c.hidden as u64, c.intermediate as u64);
        let pinned = align256(rows * h * 2) + align256(h * inter * 2) + align256(rows * inter * 4);
        assert_eq!(pinned, 102_760_448, "2048 x 7680 w1/w3 pinned prefill scratch");
        assert!(scratch + pinned < ACTIVATION_RESERVE, "{} bytes of 5 GiB", scratch + pinned);
    }

    #[test]
    fn a_4096_row_prefill_piece_fits_the_activation_reserve() {
        // Wave 3 unlocks PIECE_ROWS = 4,096 with the FlashAttention-2 prefill attention (`gqa_attn_prefill_mma`,
        // workspace-free) and SWA `[ring || chunk]` + `swa_ring_commit_tail`: a full 4,096-row piece's scratch
        // (`Scratch::alloc(cfg, 4096, true)`) plus the widest trunk linear's pinned prefill workspace (w1/w3,
        // 2048 x 7680) still stays well inside the 5 GiB activation reserve.
        let c = real();
        let scratch = scratch_planned_bytes(&c, 4096, true);
        assert_eq!(scratch, 549_700_096);
        let align256 = |n: u64| n.div_ceil(256) * 256;
        let (rows, h, inter) = (4096u64, c.hidden as u64, c.intermediate as u64);
        let pinned = align256(rows * h * 2) + align256(h * inter * 2) + align256(rows * inter * 4);
        assert_eq!(pinned, 174_063_616, "4096 x 7680 w1/w3 pinned prefill scratch");
        assert!(scratch + pinned < ACTIVATION_RESERVE, "{} bytes of 5 GiB", scratch + pinned);
    }

    #[test]
    fn vision_scratch_and_feature_bytes_follow_the_token_cap() {
        let c = real_vl();
        assert_eq!(vision_feature_bytes(&c, 256), 256 * 2048 * 2);
        assert_eq!(vision_scratch_bytes(&c, 4096), 16_384 * 29_696);
        assert_eq!(vision_scratch_bytes(&c, 4096), 486_539_264);
        assert_eq!(vision_scratch_bytes(&c, 4096), 4096 * 4 * vision_scratch_bytes_per_patch(c.vision.as_ref().unwrap()));
        let with_vision =
            MemoryOptions { vision: Some(VisionOptions { max_image_tokens: 256, max_images_per_request: 4 }), ..opts() };
        let p = memory_profile(&c, &with_vision).unwrap();
        let v = p.vision().unwrap();
        assert_eq!(v.encoder_scratch_bytes, vision_scratch_bytes(&c, 256));
        assert_eq!(p.vision_reserve_bytes(1, 4).unwrap(), v.encoder_scratch_bytes + 4 * vision_feature_bytes(&c, 256));
        assert_eq!(vision_scratch_bytes(&real(), 4096), 0, "a text config has no tower");
    }
}
