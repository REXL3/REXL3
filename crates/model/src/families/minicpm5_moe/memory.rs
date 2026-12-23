//! The MiniCPM5-15B-A2.5B memory model: what a token, a sequence slot and a step cost, evaluated at the serving
//! settings.
//!
//! The arithmetic (all integers, so the planner's page math and admission can never disagree):
//! * KV lives on all 28 layers: 28 x 2 (K and V) x 2 KV heads x 128 x 2 bytes (bf16) = 28,672 B
//!   a token. A full 262,144-token verified sequence is 7.0 GiB of KV (7,516,192,768 B).
//! * No recurrent state anywhere (a pure-attention model: nothing like GDN or KDA to snapshot).
//! * Weights are priced by the loader, not here.
//! * Model-owned scratch is the exact allocator mirror in `alloc.rs` (RoPE, attention partials, EXL3 and MoE
//!   workspaces, activations, logits and top-k), not a hand count.

use super::alloc;
use super::config::MiniCpm5MoeConfig;
use super::dspark::DSparkConfig;
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape};

/// Tokens of a KV page (the paged cache every family shares).
pub const PAGE_TOKENS: u64 = 256;
/// Rows of the widest verify window the engine allocates for.
pub const WINDOW_ROWS: u64 = 64;
/// The blanket held back for workspaces allocated after the plan. The exact model-owned allocation is below this floor
/// at the serving shapes; the floor remains the planner's protection for driver/cuBLAS allocations outside the Rust
/// objects (and the allocation test separately proves the modelled objects fit inside it).
pub const ACTIVATION_RESERVE: u64 = 4 << 30;

/// Exact bytes of the model-owned runtime at `rows` prefill rows and this context, as [`alloc::modelled_scratch_bytes`].
pub fn scratch_bytes(cfg: &MiniCpm5MoeConfig, rows: usize, max_context: usize) -> u64 {
    alloc::modelled_scratch_bytes(cfg, rows, max_context)
}

// ------------------------------------------------------------------------------------------------------- the allocations

/// How an allocation scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocKind {
    /// Per sequence slot, whatever its length.
    PerSlot,
    /// Per KV page of [`PAGE_TOKENS`] tokens.
    PerPage,
    /// Per row of the verify window.
    PerWindowRow,
    /// Per prefix-cache snapshot slot: host bookkeeping only (the one-byte accounting sentinel of `prefix::SNAPSHOT_BYTES`;
    /// the KV of a cached prefix is shared pages of the pool, priced by `kv_target` and `kv_draft`).
    PerSnapshot,
}

/// One named allocation (or group of equal ones): bytes per unit of its kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocItem {
    pub name: &'static str,
    pub kind: AllocKind,
    pub bytes: u64,
}

/// What the engine allocates, as arithmetic from the shapes (not from the memory model's methods): the list the
/// model-level test compares item by item with the backend's real buffers, and the draft pool comparison
/// (`dspark::compare_with_plan`) reads.
pub fn allocations(c: &MiniCpm5MoeConfig, draft: Option<&DSparkConfig>) -> Vec<AllocItem> {
    let kv_page = |layers: usize, kv_heads: usize, head_dim: usize| PAGE_TOKENS * (layers * kv_heads * head_dim * 2 * 2) as u64;
    let mut v = vec![
        AllocItem { name: "kv_target", kind: AllocKind::PerPage, bytes: kv_page(c.layers, c.kv_heads, c.head_dim) },
        AllocItem { name: "prefix_snapshot", kind: AllocKind::PerSnapshot, bytes: super::prefix::SNAPSHOT_BYTES },
    ];
    if let Some(d) = draft {
        v.push(AllocItem { name: "kv_draft", kind: AllocKind::PerPage, bytes: kv_page(d.layers, d.kv_heads, d.head_dim) });
        // one private page a slot, after the pool's pages (draft page id `kv_pages + slot`): the draft's block writes K/V at the 7
        // positions past a stream's committed length whether or not the target's pool holds a page for them, and a draft that took
        // pages from that pool could starve another request (`spec.rs`)
        v.push(AllocItem {
            name: "kv_draft_overflow",
            kind: AllocKind::PerSlot,
            bytes: kv_page(d.layers, d.kv_heads, d.head_dim),
        });
    }
    v
}

/// Bytes the draft adds to one page of the pool (its K and V planes of 256 tokens): what the prefix cache's budget page holds beyond
/// the target's.
pub fn draft_page_bytes(d: &DSparkConfig) -> u64 {
    PAGE_TOKENS * d.kv_bytes_per_token()
}

/// Bytes of the draft's K/V pool for `pages` target pages and `slots` slots: the page of each plus each slot's overflow page.
pub fn draft_pool_bytes(c: &MiniCpm5MoeConfig, d: &DSparkConfig, pages: usize, slots: usize) -> u64 {
    let items = allocations(c, Some(d));
    let page = items.iter().find(|i| i.name == "kv_draft").map_or(0, |i| i.bytes);
    let overflow = items.iter().find(|i| i.name == "kv_draft_overflow").map_or(0, |i| i.bytes);
    page * pages as u64 + overflow * slots as u64
}

/// Sum of the items of one kind.
pub fn sum_of(items: &[AllocItem], kind: AllocKind) -> u64 {
    items.iter().filter(|i| i.kind == kind).map(|i| i.bytes).sum()
}

pub struct MiniCpm5MoeMemory<'a> {
    pub cfg: &'a MiniCpm5MoeConfig,
    /// The DSpark draft when the serving run loads one (a `--draft` directory, never a property of the target pack).
    pub draft: Option<&'a DSparkConfig>,
    pub opts: MemoryOptions,
}

impl MemoryModel for MiniCpm5MoeMemory<'_> {
    fn family(&self) -> &str {
        "minicpm5_moe"
    }

    /// bf16 K and V of 2 heads x 128 on every layer; with a draft its five layers cache their own K and V in the same pages.
    fn kv_layout(&self) -> KvLayout {
        let c = self.cfg;
        let mut layout = KvLayout::new().with(KvLayerClass::gqa(c.layers as u64, c.kv_heads as u64, c.head_dim as u64, 2));
        if let Some(d) = self.draft {
            let kv = (d.kv_heads * d.head_dim) as u64;
            layout = layout.with(KvLayerClass {
                name: "dspark_gqa",
                layers: d.layers as u64,
                planes: vec![KvPlane::per_token("k", kv, 2), KvPlane::per_token("v", kv, 2)],
            });
        }
        layout
    }

    fn recurrent_layers(&self) -> u64 {
        0
    }

    fn state_bytes_per_seq(&self) -> u64 {
        0
    }

    /// No recurrent layers: a speculative window has no history to keep for replay; the paged KV holds its rows.
    fn window_record_bytes_per_row(&self) -> u64 {
        0
    }

    fn scratch_bytes(&self, rows: u64) -> u64 {
        scratch_bytes(self.cfg, rows as usize, self.opts.max_context)
    }

    fn activation_reserve(&self) -> u64 {
        ACTIVATION_RESERVE
    }

    /// The draft keeps its context K and V in planes of the shared pages, and one private overflow page a slot for the block's rows
    /// that fall past the target's last page (see `allocations`).
    fn drafter_state_bytes_per_slot(&self) -> u64 {
        self.draft.map_or(0, |d| PAGE_TOKENS * d.kv_bytes_per_token())
    }

    fn vision(&self) -> Option<gb_sched::VisionMemory> {
        None
    }
}

/// The validated profile of `cfg` at `opts`, with the DSpark draft's cache when `draft` is given. The pairing is checked here
/// (before the planner or admission exist), never after pages are sized.
pub fn memory_profile_with_draft(
    cfg: &MiniCpm5MoeConfig,
    draft: Option<&DSparkConfig>,
    opts: &MemoryOptions,
) -> Result<MemoryProfile, MemoryError> {
    let max_supported = cfg.max_supported_context();
    if opts.max_context == 0 || opts.max_context > max_supported {
        return Err(MemoryError::Inconsistent(format!(
            "max_context {} outside MiniCPM5-MoE's verified 1..={max_supported} context cap",
            opts.max_context
        )));
    }
    if let Some(d) = draft {
        super::dspark::check_pairing(d, cfg).map_err(MemoryError::Inconsistent)?;
    }
    let shape = StepShape {
        page_tokens: PAGE_TOKENS,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(WINDOW_ROWS),
    };
    MemoryProfile::new(&MiniCpm5MoeMemory { cfg, draft, opts: *opts }, shape)
}

/// The validated profile of `cfg` at `opts` with no draft (the probe's; the boot uses [`memory_profile_with_draft`]).
pub fn memory_profile(cfg: &MiniCpm5MoeConfig, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    memory_profile_with_draft(cfg, None, opts)
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::*;

    fn opts() -> MemoryOptions {
        MemoryOptions::serving_defaults()
    }

    #[test]
    fn the_cache_by_hand_and_at_the_full_window() {
        let c = real();
        let p = memory_profile(&c, &opts()).unwrap();
        assert_eq!(p.family(), "minicpm5_moe");
        // per layer and token: K and V 2 x 2 x 128 x 2 B = 1,024; 28 layers
        assert_eq!(p.kv_bytes_per_token(), 28 * 1024);
        assert_eq!(p.kv_bytes_per_token(), 28_672);
        assert_eq!(p.recurrent_layers(), 0);
        assert_eq!(p.state_bytes_per_seq(), 0);
        assert_eq!(p.window_record_bytes_per_row(), 0);
        assert_eq!(p.drafter_state_bytes_per_slot(), 0);
        // 262,144 tokens of KV (the verified runtime context cap)
        let want = 28_672u64 * 262_144;
        let full = memory_profile(&c, &MemoryOptions { max_context: 262_144, ..opts() }).unwrap();
        assert_eq!(full.kv_bytes_per_token(), 28_672);
        assert_eq!(full.kv_bytes_per_token() * 262_144, want);
        assert_eq!(want, 7_516_192_768);
        assert!(want < 8 * (1 << 30), "{} bytes", want);

        // Context lengths outside 1..=262_144 are refused even though config.json has max_position_embeddings = 524_288.
        for bad in [0usize, 262_145, 524_288] {
            let e = memory_profile(&c, &MemoryOptions { max_context: bad, ..opts() }).unwrap_err().to_string();
            assert!(e.contains("262144") && e.contains("context cap"), "bad={bad}: {e}");
        }
    }

    #[test]
    fn the_scratch_is_the_allocator_mirror_inside_the_reserve() {
        let c = real();
        let o = MemoryOptions { vision: None, ..opts() };
        let p = memory_profile(&c, &o).unwrap();
        let exact = scratch_bytes(&c, o.prefill_rows, o.max_context);
        assert_eq!(p.scratch_bytes(), exact);
        assert!(exact > 2 * (1 << 30), "{exact}");
        assert!(exact < p.activation_floor(), "{exact}");
        assert_eq!(p.activation_floor(), ACTIVATION_RESERVE);
        assert!(p.vision().is_none());
    }
}
