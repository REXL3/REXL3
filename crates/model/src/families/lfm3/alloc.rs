//! Device allocations for LFM3-1.7B / LFM3-VL-2B: per-slot KV, sliding-window rings, short-convolution state and DFlash2 draft
//! context rings, plus the per-forward scratch and tree-verify buffers.
//!
//! Full-attention layers (`6`: `2, 6, 10, 14, 18, 22`) own a paged BF16 K/V pool (`PAGE_TOKENS = 256`). Sliding-window layers
//! (`5`: `4, 8, 12, 16, 20`, `window = 256`) stay BF16 and map every logical page `pi` through a 2-page ring
//! (`slot * SWA_RING_PAGES + (pi % SWA_RING_PAGES)`): `SWA_RING_TOKENS = 512`, the 256-token window plus a 256-token rollback
//! margin. The 13 short-convolution layers keep the 6 previous BF16 input rows per channel. When a DFlash2 draft is loaded the
//! state also holds its 5-layer context ring per slot.
//!
//! Every prefill-reachable scratch and IO buffer is a [`DevBuf::zeroed_view`], never a standalone [`DevBuf::zeroed`]: the EXL3
//! prefill path calls `subview` on its own workspace buffers, which panics on a standalone allocation.
//!
//! Every planner figure in [`super::memory`] is delegated to from here (`planned_bytes` calls the same arithmetic functions), so
//! the plan and the allocation cannot drift apart byte-for-byte.

use super::config::Lfm3Config;
use super::memory::{
    drafter_ring_bytes_per_slot, kv_page_bytes, kv_plane_page_bytes, logit_rows, scratch_planned_bytes, state_bytes_per_seq,
    tree_table_bytes, tree_window_bytes,
};
use super::pool::{PagePool, GUARD_PAGES};
use gb_cuda::rt::{CudaError, DevBuf, Stream};

pub use super::memory::{PAGE_TOKENS, SWA_RING_PAGES, SWA_RING_TOKENS, TAPS};
/// Rows of one tree-verify window (`gb_cuda::tree::MAX_NODES`).
pub const MAX_NODES: usize = gb_cuda::tree::MAX_NODES;
/// i32 entries of one row's path table.
pub const PATH_STRIDE: usize = gb_cuda::tree::PATH_STRIDE;

// ----------------------------------------------------------------------------------------------------------- tree verify

/// Tree-verify tables: the i32 parent and path tables a tree window stages before its pass. The window itself (the
/// conv `bcx` rows, the attention node K/V and the taps) is [`super::model::TreeBufs`], allocated by
/// `Lfm3Model::enable_trees` when trees are enabled; the older node K/V / depth / plan buffers of `gb_cuda::tree` are
/// not allocated here.
pub struct TreeVerify {
    pub max_nodes: usize,
    /// i32 `[MAX_NODES]`: each node's local parent (`-1` for the root).
    pub parent: DevBuf,
    /// i32 `[MAX_NODES, PATH_STRIDE]`: each row's root-to-row nodes, padded with -1.
    pub path: DevBuf,
    pub total_bytes: u64,
}

impl TreeVerify {
    /// Bytes [`TreeVerify::alloc`] holds: the i32 parent and path tables.
    pub fn planned_bytes() -> u64 {
        tree_table_bytes()
    }

    pub fn alloc() -> Result<Self, CudaError> {
        let parent = DevBuf::zeroed_view(MAX_NODES * 4)?;
        let path = DevBuf::zeroed_view(MAX_NODES * PATH_STRIDE * 4)?;
        let total_bytes = parent.bytes() as u64 + path.bytes() as u64;
        debug_assert_eq!(total_bytes, Self::planned_bytes(), "TreeVerify allocation differs from planned bytes");
        Ok(Self { max_nodes: MAX_NODES, parent, path, total_bytes })
    }

    /// i32 entries of the path table for `max_nodes` nodes.
    pub fn path_entries(max_nodes: usize) -> usize {
        max_nodes * PATH_STRIDE
    }
}

// ----------------------------------------------------------------------------------------------------------- per-slot state

/// Per-slot device state shared by prefill, decode and speculation.
pub struct State {
    pub slots: usize,
    pub max_ctx: usize,
    pub max_pages: usize,
    /// Full-attention K/V pools (6 layers each, BF16, `max_pages` pages a slot; of a shared pool [`PagePool::pages`] and the guard page).
    pub full_k: Vec<DevBuf>,
    pub full_v: Vec<DevBuf>,
    /// Block table for the full-attention layers, i32 `[slots, max_pages]`.
    pub full_block_table: DevBuf,
    /// Who holds which page of a pool the slots and the prefix cache share (`--prefix-cache pool`, [`super::pool`]); `None`: every slot owns
    /// `max_pages` pages and the table never changes.
    pub pool: Option<PagePool>,
    /// Sliding-window K/V rings (5 layers each, BF16, 2 ring pages a slot).
    pub swa_k: Vec<DevBuf>,
    pub swa_v: Vec<DevBuf>,
    /// Block table for the sliding-window rings, i32 `[slots, max_pages]` (modulo-[`SWA_RING_PAGES`] per slot).
    pub swa_block_table: DevBuf,
    /// Short-convolution decode histories (13 layers), each BF16 `[slots, conv_L_cache - 1, hidden]`.
    pub conv_state: Vec<DevBuf>,
    /// Current committed sequence length per slot.
    pub seq_lens: Vec<usize>,
    /// Pending uncommitted rows from the last step per slot (rollback on rejected drafts).
    pub pending_rows: Vec<usize>,
    /// Per slot, how far the DFlash2 context ring holds the slot's committed positions; cleared with the slot.
    pub dflash_absorbed: Vec<usize>,
    pub total_bytes: u64,
}

impl State {
    /// Pages the full-attention pool holds for `max_ctx` tokens (at least one).
    pub fn pages_for(max_ctx: usize) -> usize {
        max_ctx.div_ceil(PAGE_TOKENS as usize).max(1)
    }

    /// Bytes of the two i32 block tables (`[slots, max_pages]` each).
    pub fn block_table_bytes(slots: usize, max_ctx: usize) -> u64 {
        let max_pages = Self::pages_for(max_ctx) as u64;
        2 * slots as u64 * max_pages * 4
    }

    /// The modelled state bytes the memory profile and planner price for `slots` at `max_ctx`: the full-attention KV pages,
    /// the SWA rings, the conv states and (with `with_draft`) the DFlash2 context rings the loaded `Draft` owns per slot.
    /// Excludes the tiny block tables (`block_table_bytes`).
    pub fn modelled_bytes(cfg: &Lfm3Config, slots: usize, max_ctx: usize, with_draft: bool) -> u64 {
        let max_pages = Self::pages_for(max_ctx) as u64;
        let full = slots as u64 * max_pages * kv_page_bytes(cfg);
        let per_slot = state_bytes_per_seq(cfg) + if with_draft { drafter_ring_bytes_per_slot(cfg) } else { 0 };
        full + slots as u64 * per_slot
    }

    /// Exact byte size of everything [`State::alloc`] holds, block tables included. The DFlash2 draft context ring is
    /// not part of it: the loaded [`super::dflash2::Lfm3Dflash`] / [`crate::draft::Draft`] owns its rings.
    pub fn planned_bytes(cfg: &Lfm3Config, slots: usize, max_ctx: usize) -> u64 {
        Self::modelled_bytes(cfg, slots, max_ctx, false) + Self::block_table_bytes(slots, max_ctx)
    }

    /// Bytes [`State::alloc_pooled`] holds beyond [`State::planned_bytes`]: the pool's pages past the slots' windows
    /// ([`PagePool::pages`]) and its guard page.
    pub fn pool_extra_bytes(cfg: &Lfm3Config, slots: usize, max_ctx: usize) -> u64 {
        let max_pages = Self::pages_for(max_ctx);
        (PagePool::pages(slots, max_pages) - slots * max_pages + GUARD_PAGES) as u64 * kv_page_bytes(cfg)
    }

    /// Every slot owns its window's pages.
    pub fn alloc(cfg: &Lfm3Config, slots: usize, max_ctx: usize) -> Result<Self, CudaError> {
        Self::alloc_with(cfg, slots, max_ctx, false)
    }

    /// The slots' windows are one pool the prefix cache's entries share ([`super::pool`]).
    pub fn alloc_pooled(cfg: &Lfm3Config, slots: usize, max_ctx: usize) -> Result<Self, CudaError> {
        Self::alloc_with(cfg, slots, max_ctx, true)
    }

    fn alloc_with(cfg: &Lfm3Config, slots: usize, max_ctx: usize, pooled: bool) -> Result<Self, CudaError> {
        let max_pages = Self::pages_for(max_ctx);
        let plane_page = kv_plane_page_bytes(cfg) as usize;
        let pages = if pooled { PagePool::pages(slots, max_pages) + GUARD_PAGES } else { slots * max_pages };
        let full_layer_bytes = pages * plane_page;
        let mut full_k = Vec::with_capacity(cfg.full_attn_count());
        let mut full_v = Vec::with_capacity(cfg.full_attn_count());
        for _ in 0..cfg.full_attn_count() {
            full_k.push(DevBuf::zeroed_view(full_layer_bytes)?);
            full_v.push(DevBuf::zeroed_view(full_layer_bytes)?);
        }
        let swa_layer_bytes = slots * SWA_RING_PAGES * plane_page;
        let mut swa_k = Vec::with_capacity(cfg.swa_count());
        let mut swa_v = Vec::with_capacity(cfg.swa_count());
        for _ in 0..cfg.swa_count() {
            swa_k.push(DevBuf::zeroed_view(swa_layer_bytes)?);
            swa_v.push(DevBuf::zeroed_view(swa_layer_bytes)?);
        }

        let mut full_bt = vec![0i32; slots * max_pages];
        let mut swa_bt = vec![0i32; slots * max_pages];
        for s in 0..slots {
            for p in 0..max_pages {
                full_bt[s * max_pages + p] = (s * max_pages + p) as i32;
                swa_bt[s * max_pages + p] = (s * SWA_RING_PAGES + (p % SWA_RING_PAGES)) as i32;
            }
        }
        if pooled {
            full_bt = PagePool::empty_table(slots, max_pages);
        }
        let full_block_table = DevBuf::from_slice(&full_bt)?;
        let swa_block_table = DevBuf::from_slice(&swa_bt)?;

        let conv_layer_bytes = slots * cfg.conv_l_cache.saturating_sub(1) * cfg.hidden * 2;
        let mut conv_state = Vec::with_capacity(cfg.conv_count());
        for _ in 0..cfg.conv_count() {
            conv_state.push(DevBuf::zeroed_view(conv_layer_bytes)?);
        }

        let islands = |v: &[DevBuf]| -> u64 { v.iter().map(|b| b.bytes() as u64).sum() };
        let total_bytes = islands(&full_k)
            + islands(&full_v)
            + islands(&swa_k)
            + islands(&swa_v)
            + islands(&conv_state)
            + full_block_table.bytes() as u64
            + swa_block_table.bytes() as u64;
        debug_assert_eq!(
            total_bytes,
            Self::planned_bytes(cfg, slots, max_ctx) + if pooled { Self::pool_extra_bytes(cfg, slots, max_ctx) } else { 0 },
            "State allocation differs from planned bytes"
        );
        Ok(Self {
            slots,
            max_ctx,
            max_pages,
            full_k,
            full_v,
            full_block_table,
            pool: pooled.then(|| PagePool::new(slots, max_pages)),
            swa_k,
            swa_v,
            swa_block_table,
            conv_state,
            seq_lens: vec![0; slots],
            pending_rows: vec![0; slots],
            dflash_absorbed: vec![0; slots],
            total_bytes,
        })
    }

    /// Clear `slot`'s short-convolution histories, DFlash2 context ring and sequence counters (called on new prompt / release), and give
    /// back its pages of a shared pool.
    pub fn clear_slot(&mut self, slot: usize, cfg: &Lfm3Config, st: &Stream) -> Result<(), CudaError> {
        if slot >= self.slots {
            return Err(CudaError(1));
        }
        self.seq_lens[slot] = 0;
        self.pending_rows[slot] = 0;
        self.dflash_absorbed[slot] = 0;
        if let Some(p) = self.pool.as_mut() {
            p.free_slot(slot);
        }
        let conv_stride = cfg.conv_l_cache.saturating_sub(1) * cfg.hidden * 2;
        let z_conv = vec![0u8; conv_stride];
        for b in &self.conv_state {
            unsafe {
                st.memcpy_h2d_async(b.ptr_at(slot * conv_stride), z_conv.as_ptr(), conv_stride)?;
            }
        }
        st.sync()
    }
}

// ----------------------------------------------------------------------------------------------------------- forward scratch

/// Reusable per-forward activation scratch buffers (`rows <= max_rows`). Every buffer is a [`DevBuf::zeroed_view`] so the EXL3
/// prefill path can subview it at wide chunks.
pub struct Scratch {
    pub max_rows: usize,
    /// Token IDs on device, i32 `[max_rows]`.
    pub token_ids: DevBuf,
    /// Absolute positions on device, i32 `[max_rows]`.
    pub positions: DevBuf,
    /// Slot indices on device, i32 `[max_rows]`.
    pub slot_ids: DevBuf,
    /// Residual stream, f32 `[max_rows, hidden]`.
    pub h_f32: DevBuf,
    /// BF16 hidden working buffers `[max_rows, hidden]`.
    pub h_bf16_a: DevBuf,
    pub h_bf16_b: DevBuf,
    pub h_bf16_c: DevBuf,
    /// Short-conv `in_proj` output `B|C|x` `[max_rows, 3 * hidden]` and its output `[max_rows, hidden]`, BF16.
    pub conv_bcx: DevBuf,
    pub conv_out: DevBuf,
    /// Attention projections and outputs, BF16.
    pub q: DevBuf,
    pub q_rope: DevBuf,
    pub k: DevBuf,
    pub k_rope: DevBuf,
    pub v: DevBuf,
    pub attn_out: DevBuf,
    /// Per-head sigmoid gate logits `[max_rows, heads]`, BF16.
    pub gate: DevBuf,
    pub o_out: DevBuf,
    /// MLP activations, BF16.
    pub mlp_gate: DevBuf,
    pub mlp_up: DevBuf,
    pub mlp_act: DevBuf,
    pub mlp_out: DevBuf,
    /// DFlash2 5-tap row `[max_rows, TAPS * hidden]` BF16 (inputs of the tapped layers, side by side).
    pub taps: DevBuf,
    /// Logits, BF16 `[logit_rows, vocab]` (at most [`LOGIT_ROWS`] rows).
    pub logits: DevBuf,
    /// Tree-verify index tables (parent and path), always allocated.
    pub tree: TreeVerify,
    /// Tree-verify window ([`super::model::TreeBufs`]) bytes, allocated when `trees` is set (`0` otherwise). The window
    /// itself is owned by the model (`Lfm3Model::enable_trees`), so this accounts for it without allocating it here.
    pub tree_window_bytes: u64,
    pub total_bytes: u64,
}

impl Scratch {
    /// The bytes [`Scratch::alloc`] holds for `max_rows` (and the tree window when `trees` is set): delegated to
    /// [`super::memory::scratch_planned_bytes`] so the plan and the allocation agree byte-for-byte.
    pub fn planned_bytes(cfg: &Lfm3Config, max_rows: usize, trees: bool) -> u64 {
        scratch_planned_bytes(cfg, max_rows, trees)
    }

    pub fn alloc(cfg: &Lfm3Config, max_rows: usize, trees: bool) -> Result<Self, CudaError> {
        let h = cfg.hidden;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate;
        let lr = logit_rows(max_rows);
        let z = DevBuf::zeroed_view;

        let token_ids = z(max_rows * 4)?;
        let positions = z(max_rows * 4)?;
        let slot_ids = z(max_rows * 4)?;
        let h_f32 = z(max_rows * h * 4)?;
        let h_bf16_a = z(max_rows * h * 2)?;
        let h_bf16_b = z(max_rows * h * 2)?;
        let h_bf16_c = z(max_rows * h * 2)?;
        let conv_bcx = z(max_rows * cfg.conv_channels() * 2)?;
        let conv_out = z(max_rows * h * 2)?;
        let q = z(max_rows * q_dim * 2)?;
        let q_rope = z(max_rows * q_dim * 2)?;
        let k = z(max_rows * kv_dim * 2)?;
        let k_rope = z(max_rows * kv_dim * 2)?;
        let v = z(max_rows * kv_dim * 2)?;
        let attn_out = z(max_rows * q_dim * 2)?;
        let gate = z(max_rows * cfg.heads * 2)?;
        let o_out = z(max_rows * h * 2)?;
        let mlp_gate = z(max_rows * inter * 2)?;
        let mlp_up = z(max_rows * inter * 2)?;
        let mlp_act = z(max_rows * inter * 2)?;
        let mlp_out = z(max_rows * h * 2)?;
        let taps = z(max_rows * TAPS * h * 2)?;
        let logits = z(lr * cfg.vocab * 2)?;
        let tree = TreeVerify::alloc()?;
        let tree_window_bytes = if trees { tree_window_bytes(cfg, max_rows) } else { 0 };

        let total_bytes = [
            &token_ids, &positions, &slot_ids, &h_f32, &h_bf16_a, &h_bf16_b, &h_bf16_c, &conv_bcx, &conv_out, &q, &q_rope, &k,
            &k_rope, &v, &attn_out, &gate, &o_out, &mlp_gate, &mlp_up, &mlp_act, &mlp_out, &taps, &logits,
        ]
        .iter()
        .map(|b| b.bytes() as u64)
        .sum::<u64>()
            + tree.total_bytes
            + tree_window_bytes;
        debug_assert_eq!(total_bytes, Self::planned_bytes(cfg, max_rows, trees), "Scratch allocation differs from planned bytes");
        Ok(Self {
            max_rows,
            token_ids,
            positions,
            slot_ids,
            h_f32,
            h_bf16_a,
            h_bf16_b,
            h_bf16_c,
            conv_bcx,
            conv_out,
            q,
            q_rope,
            k,
            k_rope,
            v,
            attn_out,
            gate,
            o_out,
            mlp_gate,
            mlp_up,
            mlp_act,
            mlp_out,
            taps,
            logits,
            tree,
            tree_window_bytes,
            total_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{real, real_vl};
    use super::super::memory::{
        conv_state_bytes_per_slot, drafter_ring_bytes_per_layer, scratch_allocations, state_allocations, swa_ring_bytes_per_slot,
        tree_verify_bytes, AllocKind, DRAFT_CTX_CAP, DRAFT_LAYERS, LOGIT_ROWS as MEM_LOGIT_ROWS, PAGE_TOKENS as MEM_PAGE_TOKENS,
        SWA_RING_PAGES as MEM_SWA_PAGES, SWA_RING_TOKENS as MEM_SWA_TOKENS,
    };
    use super::*;

    #[test]
    fn the_layout_constants_are_the_pinned_geometry() {
        assert_eq!(PAGE_TOKENS, 256);
        assert_eq!(MEM_PAGE_TOKENS, PAGE_TOKENS);
        assert_eq!(SWA_RING_PAGES, 2);
        assert_eq!(SWA_RING_TOKENS, 512);
        assert_eq!(MEM_SWA_PAGES, SWA_RING_PAGES);
        assert_eq!(MEM_SWA_TOKENS, SWA_RING_TOKENS);
        assert_eq!(MAX_NODES, 128);
        assert_eq!(PATH_STRIDE, 128);
        assert_eq!(TAPS, 5);
        assert_eq!(DRAFT_LAYERS, 5);
        assert_eq!(DRAFT_CTX_CAP, 33_280, "DraftGeom::LFM3_1_7B.ctx_cap(): 32,768 + 512");
        assert_eq!(MEM_LOGIT_ROWS, 64);
    }

    #[test]
    fn the_tree_verify_tables_are_the_parent_and_path_index_tables() {
        let planned = TreeVerify::planned_bytes();
        assert_eq!(planned, tree_table_bytes());
        assert_eq!(planned, 66_048);
        // parent i32 [128] + path i32 [128, 128]; the window (bcx, node K/V, taps) is TreeBufs, priced separately
        assert_eq!(planned, (MAX_NODES * 4 + TreeVerify::path_entries(MAX_NODES) * 4) as u64);
        assert_eq!(TreeVerify::path_entries(MAX_NODES), 128 * 128);
        let c = real();
        assert_eq!(tree_verify_bytes(&c, 4096), planned + tree_window_bytes(&c, 4096));
        assert_eq!(tree_verify_bytes(&c, 4096), 66_048 + 12_976_128);
    }

    #[test]
    fn the_state_plan_is_the_kv_pages_the_slot_state_and_the_block_tables() {
        for cfg in [real(), real_vl()] {
            for with_draft in [false, true] {
                for max_ctx in [4096usize, 262_144] {
                    let max_pages = State::pages_for(max_ctx);
                    assert_eq!(max_pages, max_ctx.div_ceil(256));
                    let per_page = kv_page_bytes(&cfg);
                    let items = state_allocations(&cfg, with_draft);
                    let per_slot: u64 = items.iter().filter(|i| i.kind == AllocKind::PerSlot).map(|i| i.bytes).sum();
                    let page_item: u64 = items.iter().filter(|i| i.kind == AllocKind::PerPage).map(|i| i.bytes).sum();
                    assert_eq!(page_item, per_page);
                    for slots in 1..=4usize {
                        let modelled = State::modelled_bytes(&cfg, slots, max_ctx, with_draft);
                        assert_eq!(modelled, slots as u64 * max_pages as u64 * per_page + slots as u64 * per_slot);
                        let tables = State::block_table_bytes(slots, max_ctx);
                        assert_eq!(tables, 2 * slots as u64 * max_pages as u64 * 4);
                        // what State::alloc holds is the target's own state: the draft ring belongs to the Draft, and
                        // the profile's per-slot figure adds it
                        let own = State::modelled_bytes(&cfg, slots, max_ctx, false);
                        assert_eq!(State::planned_bytes(&cfg, slots, max_ctx), own + tables);
                        if with_draft {
                            assert_eq!(modelled - own, slots as u64 * drafter_ring_bytes_per_slot(&cfg));
                        } else {
                            assert_eq!(modelled, own);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_slot_costs_the_rings_the_conv_states_and_the_optional_draft_ring() {
        let c = real();
        let no_draft = State::planned_bytes(&c, 1, 4096);
        assert_eq!(no_draft, 16 * 3_145_728 + 5_562_368 + 2 * 16 * 4);
        assert_eq!(State::modelled_bytes(&c, 1, 4096, true) - State::modelled_bytes(&c, 1, 4096, false), 340_787_200);
        // per slot: 5 SWA rings (5,242,880) + 13 conv states (319,488)
        assert_eq!(state_bytes_per_seq(&c), 5_562_368);
        assert_eq!(State::modelled_bytes(&c, 1, 4096, false), 16 * 3_145_728 + 5_562_368);
        assert_eq!(swa_ring_bytes_per_slot(&c), 5_242_880);
        assert_eq!(conv_state_bytes_per_slot(&c), 319_488);
        assert_eq!(drafter_ring_bytes_per_slot(&c), 340_787_200);
        assert_eq!(drafter_ring_bytes_per_layer(&c), 68_157_440);
    }

    #[test]
    fn the_scratch_plan_equals_the_memory_model_at_every_step_width() {
        for cfg in [real(), real_vl()] {
            for rows in [64usize, 128, 512, 4096, 8192] {
                for trees in [false, true] {
                    let sc = scratch_allocations(&cfg, rows, trees);
                    let per_row: u64 = sc.iter().filter(|i| i.kind == AllocKind::PerRow).map(|i| i.bytes).sum();
                    let fixed: u64 = sc.iter().filter(|i| i.kind == AllocKind::Fixed).map(|i| i.bytes).sum();
                    assert_eq!(Scratch::planned_bytes(&cfg, rows, trees), per_row * rows as u64 + fixed);
                    assert_eq!(Scratch::planned_bytes(&cfg, rows, trees), scratch_planned_bytes(&cfg, rows, trees));
                    // the logits buffer is capped at LOGIT_ROWS whatever the prefill width
                    let logits = sc.iter().find(|i| i.name == "logits").unwrap();
                    assert_eq!(logits.bytes, logit_rows(rows) as u64 * cfg.vocab as u64 * 2);
                    let table = sc.iter().find(|i| i.name == "tree_tables").unwrap();
                    assert_eq!(table.bytes, TreeVerify::planned_bytes());
                    let window = sc.iter().find(|i| i.name == "tree_window");
                    assert_eq!(window.map(|i| i.bytes), trees.then(|| tree_window_bytes(&cfg, rows)));
                }
            }
        }
    }

    #[test]
    fn the_default_scratch_fits_the_activation_reserve() {
        let c = real();
        let s = Scratch::planned_bytes(&c, 4096, false);
        assert_eq!(s, 536_723_968);
        assert!(s < super::super::memory::ACTIVATION_RESERVE);
        let w = Scratch::planned_bytes(&c, 4096, true);
        assert_eq!(w, 536_723_968 + 12_976_128);
        assert!(w < super::super::memory::ACTIVATION_RESERVE);
    }
}
