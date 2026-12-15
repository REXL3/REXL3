//! Device allocations for Inkling-2-Mini: per-slot KV / sliding-window / short-conv / DSpark state and per-forward scratch.
//!
//! Full-attention passes (`8`: `L05`, `L11` x3, `L17` x3, `L23`) own a paged K/V pool in [`KvMode`] (`Bf16` or `Q4`, 256 tokens a
//! page). Sliding-window passes (`40`, `w = 1024`) stay BF16 and map every logical page `pi` through a `SWA_RING_PAGES`-page ring
//! (`slot * SWA_RING_PAGES + (pi % SWA_RING_PAGES)`), so `SWA_RING_PAGES` consecutive pages (`SWA_RING_TOKENS` = `5,120` tokens >=
//! `1,024 + 4,095`, the window plus a full 4,096-row piece) never collide at any context length while keeping O(1) memory per slot.

use super::config::Inkling2Config;
use super::memory::{full_passes, swa_passes, KvDtype};
use super::plan::{passes, Attention};
use gb_cuda::exl3_linear::{self, linear_workspace_bytes};
use gb_cuda::inkling2_loop::{KvFmt, D_REL, HEAD_DIM, PAGE_TOKENS, SCONV_W, TOPK};
use gb_cuda::rt::{CudaError, DevBuf, Stream};

/// Most rows one prefill or verify forward takes.
pub const MAX_ROWS: usize = 4096;
/// Physical BF16 pages per slot for each sliding-window pass. `20 x 256 = 5,120 = 1,024 + 4,096`: a 1,024-token window plus a full
/// 4,096-row piece (`PIECE_ROWS`) fits without any key being overwritten before the piece's last row reads it. Each extra page costs
/// 1 MiB per slot over the 40 sliding passes (K and V, BF16, 8 x 128 per token).
pub const SWA_RING_PAGES: usize = 20;
/// Tokens one sliding-window ring holds: `SWA_RING_PAGES * PAGE_TOKENS`. Positions address it as `pos % SWA_RING_TOKENS`.
pub const SWA_RING_TOKENS: usize = SWA_RING_PAGES * PAGE_TOKENS;
/// Maximum number of `attn_res` block states stored across the 48-pass loop (8 blocks + margin).
pub const MAX_ATTN_RES_BLOCKS: usize = 16;

/// Paged KV record format supported by the CUDA kernels (`gb_cuda::inkling2_loop::KvFmt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    Bf16,
    Q4,
}

impl KvMode {
    pub fn to_kv_fmt(self) -> KvFmt {
        match self {
            KvMode::Bf16 => KvFmt::Bf16,
            KvMode::Q4 => KvFmt::Q4,
        }
    }

    pub fn to_kv_dtype(self) -> KvDtype {
        match self {
            KvMode::Bf16 => KvDtype::Bf16,
            KvMode::Q4 => KvDtype::Q4,
        }
    }

    pub fn page_bytes(self, kv_heads: usize) -> usize {
        self.to_kv_fmt().page_bytes(kv_heads)
    }
}

/// Per-slot DSpark drafter state (3 dense layers: 2 SWA + 1 Full, plus the Markov RNN hidden state and cached taps).
pub struct DsparkState {
    pub k_caches: Vec<DevBuf>,
    pub v_caches: Vec<DevBuf>,
    /// Per-slot Markov RNN hidden state, bf16 `[slots, markov_rank]`.
    pub rnn_state: DevBuf,
    /// Last committed target tap hidden states for each slot, bf16 `[slots, 4, hidden]`.
    pub last_taps: DevBuf,
    /// Context length currently absorbed into the drafter's KV caches per slot.
    pub absorbed_len: Vec<usize>,
}

/// Per-slot device state shared by prefill, decode and speculation.
pub struct State {
    pub slots: usize,
    pub max_ctx: usize,
    pub max_pages: usize,
    pub kv_mode: KvMode,
    /// Map from logical pass index (0..48) -> `(is_full, pool_index)`.
    pub pass_pool: Vec<(bool, usize)>,
    /// Full-attention KV pools (`8` entries, one per full pass).
    pub full_k: Vec<DevBuf>,
    pub full_v: Vec<DevBuf>,
    /// Block table for full passes, i32 `[slots, max_pages]`.
    pub full_block_table: DevBuf,
    /// Sliding-window KV pools (`40` entries, one per SWA pass, always BF16, `SWA_RING_PAGES` ring pages/slot).
    pub swa_k: Vec<DevBuf>,
    pub swa_v: Vec<DevBuf>,
    /// Block table for SWA passes, i32 `[slots, max_pages]` (modulo-`SWA_RING_PAGES` ring per slot). The DSpark drafter's sliding
    /// layers use it too, so every sliding ring, target or drafter, maps a position the same way.
    pub swa_block_table: DevBuf,
    /// Short-conv histories per logical pass (`48` passes), each bf16 `[slots, 3, channels]`:
    /// `attn_sconv` (`hidden`), `mlp_sconv` (`hidden`), `k_sconv` (`kv_dim`), `v_sconv` (`kv_dim`).
    pub sconv_attn: Vec<DevBuf>,
    pub sconv_mlp: Vec<DevBuf>,
    pub sconv_k: Vec<DevBuf>,
    pub sconv_v: Vec<DevBuf>,
    /// Current committed sequence length per slot.
    pub seq_lens: Vec<usize>,
    /// Pending un-committed rows from the last step per slot (for rollback on rejected drafts).
    pub pending_rows: Vec<usize>,
    /// Optional DSpark drafter state.
    pub dspark: Option<DsparkState>,
    /// Per slot, how far the DFlash2 draft's context ring holds the slot's committed positions (`[0, len)`, written by the passes in
    /// order; a pass past it leaves it where it was). Unused without a DFlash2 draft (`super::dflash2`); cleared with the slot.
    pub dflash_absorbed: Vec<usize>,
    pub total_bytes: u64,
}

impl State {
    /// Exact byte size of the allocated full KV pools, SWA rings, block tables and sconv states.
    pub fn planned_bytes(cfg: &Inkling2Config, slots: usize, max_ctx: usize, kv_mode: KvMode, with_dspark: bool) -> u64 {
        let max_pages = max_ctx.div_ceil(PAGE_TOKENS).max(1);
        let full_n = full_passes(cfg);
        let swa_n = swa_passes(cfg);
        let full_pool = full_n * 2 * (slots * max_pages) as u64 * kv_mode.page_bytes(cfg.kv_heads) as u64;
        let swa_pool = swa_n * 2 * (slots * SWA_RING_PAGES) as u64 * KvFmt::Bf16.page_bytes(cfg.swa_kv_heads) as u64;
        let tables = 2 * (slots * max_pages * 4) as u64;
        let sconv_channels = (2 * cfg.hidden + 2 * cfg.kv_dim()) as u64;
        let sconv = cfg.logical_passes() as u64 * (slots * (SCONV_W - 1)) as u64 * sconv_channels * 2;
        let dspark = if with_dspark {
            let m = &cfg.mtp;
            let full_d = (m.layers - m.local_layer_ids.len()) as u64;
            let swa_d = m.local_layer_ids.len() as u64;
            let dk_full = full_d * 2 * (slots * max_pages) as u64 * KvFmt::Bf16.page_bytes(m.kv_heads) as u64;
            let dk_swa = swa_d * 2 * (slots * SWA_RING_PAGES) as u64 * KvFmt::Bf16.page_bytes(m.kv_heads) as u64;
            let rnn = (slots * m.markov_rank * 2) as u64;
            let taps = (slots * m.target_layer_ids.len() * cfg.hidden * 2) as u64;
            dk_full + dk_swa + rnn + taps
        } else {
            0
        };
        full_pool + swa_pool + tables + sconv + dspark
    }

    pub fn alloc(
        cfg: &Inkling2Config,
        slots: usize,
        max_ctx: usize,
        kv_mode: KvMode,
        with_dspark: bool,
    ) -> Result<Self, CudaError> {
        let max_pages = max_ctx.div_ceil(PAGE_TOKENS).max(1);
        let schedule = passes(cfg);
        let mut pass_pool = Vec::with_capacity(schedule.len());
        let mut n_full = 0usize;
        let mut n_swa = 0usize;
        for p in &schedule {
            if p.attention == Attention::Full {
                pass_pool.push((true, n_full));
                n_full += 1;
            } else {
                pass_pool.push((false, n_swa));
                n_swa += 1;
            }
        }

        let full_bytes = slots * max_pages * kv_mode.page_bytes(cfg.kv_heads);
        let swa_bytes = slots * SWA_RING_PAGES * KvFmt::Bf16.page_bytes(cfg.swa_kv_heads);
        let mut full_k = Vec::with_capacity(n_full);
        let mut full_v = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            full_k.push(DevBuf::zeroed(full_bytes)?);
            full_v.push(DevBuf::zeroed(full_bytes)?);
        }
        let mut swa_k = Vec::with_capacity(n_swa);
        let mut swa_v = Vec::with_capacity(n_swa);
        for _ in 0..n_swa {
            swa_k.push(DevBuf::zeroed(swa_bytes)?);
            swa_v.push(DevBuf::zeroed(swa_bytes)?);
        }

        let mut full_bt = vec![0i32; slots * max_pages];
        let mut swa_bt = vec![0i32; slots * max_pages];
        for s in 0..slots {
            for p in 0..max_pages {
                full_bt[s * max_pages + p] = (s * max_pages + p) as i32;
                swa_bt[s * max_pages + p] = (s * SWA_RING_PAGES + (p % SWA_RING_PAGES)) as i32;
            }
        }
        let full_block_table = DevBuf::from_slice(&full_bt)?;
        let swa_block_table = DevBuf::from_slice(&swa_bt)?;

        let n_passes = schedule.len();
        let h_state_bytes = slots * (SCONV_W - 1) * cfg.hidden * 2;
        let kv_state_bytes = slots * (SCONV_W - 1) * cfg.kv_dim() * 2;
        let mut sconv_attn = Vec::with_capacity(n_passes);
        let mut sconv_mlp = Vec::with_capacity(n_passes);
        let mut sconv_k = Vec::with_capacity(n_passes);
        let mut sconv_v = Vec::with_capacity(n_passes);
        for _ in 0..n_passes {
            sconv_attn.push(DevBuf::zeroed_view(h_state_bytes)?);
            sconv_mlp.push(DevBuf::zeroed_view(h_state_bytes)?);
            sconv_k.push(DevBuf::zeroed_view(kv_state_bytes)?);
            sconv_v.push(DevBuf::zeroed_view(kv_state_bytes)?);
        }

        let dspark = if with_dspark {
            let m = &cfg.mtp;
            let mut k_caches = Vec::with_capacity(m.layers);
            let mut v_caches = Vec::with_capacity(m.layers);
            for l in 0..m.layers {
                let bytes = if m.local_layer_ids.contains(&l) {
                    slots * SWA_RING_PAGES * KvFmt::Bf16.page_bytes(m.kv_heads)
                } else {
                    slots * max_pages * KvFmt::Bf16.page_bytes(m.kv_heads)
                };
                k_caches.push(DevBuf::zeroed(bytes)?);
                v_caches.push(DevBuf::zeroed(bytes)?);
            }
            let rnn_state = DevBuf::zeroed_view(slots * m.markov_rank * 2)?;
            let last_taps = DevBuf::zeroed_view(slots * m.target_layer_ids.len() * cfg.hidden * 2)?;
            Some(DsparkState { k_caches, v_caches, rnn_state, last_taps, absorbed_len: vec![0; slots] })
        } else {
            None
        };

        let total_bytes = Self::planned_bytes(cfg, slots, max_ctx, kv_mode, with_dspark);
        Ok(Self {
            slots,
            max_ctx,
            max_pages,
            kv_mode,
            pass_pool,
            full_k,
            full_v,
            full_block_table,
            swa_k,
            swa_v,
            swa_block_table,
            sconv_attn,
            sconv_mlp,
            sconv_k,
            sconv_v,
            seq_lens: vec![0; slots],
            pending_rows: vec![0; slots],
            dspark,
            dflash_absorbed: vec![0; slots],
            total_bytes,
        })
    }

    /// Clear `slot`'s recurrent/short-conv state and sequence counters (called on new prompt / release).
    pub fn clear_slot(&mut self, slot: usize, cfg: &Inkling2Config, st: &Stream) -> Result<(), CudaError> {
        if slot >= self.slots {
            return Err(CudaError(1));
        }
        self.seq_lens[slot] = 0;
        self.pending_rows[slot] = 0;
        self.dflash_absorbed[slot] = 0;
        let h_stride = (SCONV_W - 1) * cfg.hidden * 2;
        let kv_stride = (SCONV_W - 1) * cfg.kv_dim() * 2;
        let z_h = vec![0u8; h_stride];
        let z_kv = vec![0u8; kv_stride];
        for p in 0..self.sconv_attn.len() {
            unsafe {
                st.memcpy_h2d_async(self.sconv_attn[p].ptr_at(slot * h_stride), z_h.as_ptr(), h_stride)?;
                st.memcpy_h2d_async(self.sconv_mlp[p].ptr_at(slot * h_stride), z_h.as_ptr(), h_stride)?;
                st.memcpy_h2d_async(self.sconv_k[p].ptr_at(slot * kv_stride), z_kv.as_ptr(), kv_stride)?;
                st.memcpy_h2d_async(self.sconv_v[p].ptr_at(slot * kv_stride), z_kv.as_ptr(), kv_stride)?;
            }
        }
        if let Some(ds) = self.dspark.as_mut() {
            ds.absorbed_len[slot] = 0;
            let r_bytes = cfg.mtp.markov_rank * 2;
            let z_r = vec![0u8; r_bytes];
            unsafe {
                st.memcpy_h2d_async(ds.rnn_state.ptr_at(slot * r_bytes), z_r.as_ptr(), r_bytes)?;
            }
        }
        st.sync()
    }
}

/// Passes of at most this many rows compute every core layer's message mix at the loop pass start ([`Scratch::msg_mix_pass`]); the
/// decode-sized `block_attn_res` launch (`gb_inkling2_block_attn_res_multi`) covers them.
pub const MSG_PASS_ROWS: usize = 8;

/// Reusable per-forward activation scratch buffers (`rows <= max_rows`).
pub struct Scratch {
    pub max_rows: usize,
    /// Token IDs on device, i32 `[max_rows]`.
    pub token_ids: DevBuf,
    /// Absolute positions on device, i32 `[max_rows]`.
    pub positions: DevBuf,
    /// Slot indices on device, i32 `[max_rows]`.
    pub slot_ids: DevBuf,
    /// Primary residual stream (`partial_block`), f32 `[max_rows, hidden]`.
    pub partial: DevBuf,
    /// Saved `pre_loop` partial residual for core restarts, f32 `[max_rows, hidden]`.
    pub pre_loop_partial: DevBuf,
    /// Completed `attn_res` block states, bf16 `[max_rows, MAX_ATTN_RES_BLOCKS, hidden]`.
    pub block_states: DevBuf,
    /// Previous loop pass block states (for core passes 1 and 2), bf16 `[max_rows, MAX_ATTN_RES_BLOCKS, hidden]`.
    pub prev_block_states: DevBuf,
    /// Output of `block_attn_res` (up to 3 queries for full attention q/k/v), f32 `[max_rows, 3, hidden]`.
    pub attn_res_out: DevBuf,
    /// Output of loop `block_attn_res` message mix (4 queries: q/k/v/mlp), f32 `[4, max_rows, hidden]` (query-major).
    pub msg_mix_out: DevBuf,
    /// The message mixes of every core layer of a loop pass, computed at the pass start in one launch for passes of at most
    /// [`MSG_PASS_ROWS`] rows: f32 `[n_core, 4, rows, hidden]` (layer j's `[4, rows, hidden]` slab as `msg_mix_out` holds it).
    pub msg_mix_pass: DevBuf,
    /// The previous pass's final residual state (the reference's `prev_h`), f32 `[max_rows, hidden]`.
    pub prev_partial: DevBuf,
    /// Output of `message_gate`, f32 `[max_rows, hidden]`.
    pub msg_gated: DevBuf,
    /// BF16 hidden working buffers `[max_rows, hidden]`.
    pub h_bf16_a: DevBuf,
    pub h_bf16_b: DevBuf,
    pub h_bf16_c: DevBuf,
    pub h_bf16_d: DevBuf,
    /// Attention projections & outputs, bf16.
    pub q: DevBuf,
    pub q_clip: DevBuf,
    pub k: DevBuf,
    pub k_conv: DevBuf,
    pub k_clip: DevBuf,
    pub v: DevBuf,
    pub v_conv: DevBuf,
    pub v_norm: DevBuf,
    pub rel: DevBuf,
    pub rel_clip: DevBuf,
    pub sink: DevBuf,
    pub gate_attn: DevBuf,
    pub dyn_sconv_w: DevBuf,
    pub attn_out: DevBuf,
    pub o_out: DevBuf,
    /// MoE router & expert scratch.
    pub router_idx: DevBuf,
    pub router_w: DevBuf,
    pub expert_gate: DevBuf,
    pub expert_up: DevBuf,
    pub expert_act: DevBuf,
    pub expert_down: DevBuf,
    pub moe_acc: DevBuf,
    /// LM head output logits, f32 `[max_rows, padded_vocab]`.
    pub logits: DevBuf,
    /// Top-k candidate buffers (`<= 64` per row).
    pub topk_ids: DevBuf,
    pub topk_vals: DevBuf,
    /// DSpark target tap hidden states for the active step, bf16 `[max_rows, 4, hidden]`.
    pub tap_hiddens: DevBuf,
    /// EXL3 linear workspace shared across all EXL3 calls.
    pub exl3_ws: DevBuf,
    pub total_bytes: u64,
}

impl Scratch {
    /// The bytes [`Scratch::alloc`] holds for `max_rows`, from the same sizes and nothing else: what a plan prices before a boot
    /// allocates. Pinned to the allocation by `the_planned_scratch_is_the_allocated_scratch`.
    pub fn planned_bytes(cfg: &Inkling2Config, max_rows: usize) -> u64 {
        let h = cfg.hidden as u64;
        let q_dim = (cfg.heads * HEAD_DIM) as u64;
        let kv_dim = cfg.kv_dim() as u64;
        let rel_dim = (cfg.heads * D_REL) as u64;
        let inter = cfg.intermediate.max(cfg.mtp.intermediate) as u64;
        let padded_v = cfg.lm_head_width() as u64;
        let n_core = cfg.loop_config.core_end.saturating_sub(cfg.loop_config.core_start);
        let r = max_rows as u64;
        let exl3_ws_bytes = linear_workspace_bytes(max_rows, cfg.hidden, cfg.lm_head_width(), 8)
            .max(linear_workspace_bytes(max_rows, cfg.intermediate.max(cfg.mtp.intermediate), cfg.hidden, 8))
            .max(exl3_linear::prefill_scratch_bytes(max_rows, cfg.hidden, cfg.lm_head_width()))
            .max(1 << 20) as u64;
        let per_row = 4 // token_ids
            + 4 // positions
            + 4 // slot_ids
            + h * 4 // partial
            + h * 4 // pre_loop_partial
            + 2 * MAX_ATTN_RES_BLOCKS as u64 * h * 2 // block_states, prev_block_states
            + 3 * h * 4 // attn_res_out
            + 4 * h * 4 // msg_mix_out
            + h * 4 // prev_partial
            + h * 4 // msg_gated
            + 4 * h * 2 // h_bf16_a .. h_bf16_d
            + 2 * q_dim * 2 // q, q_clip
            + 6 * kv_dim * 2 // k, k_conv, k_clip, v, v_conv, v_norm
            + 2 * rel_dim * 2 // rel, rel_clip
            + cfg.heads as u64 * 2 // sink
            + q_dim * 2 // gate_attn
            + cfg.kv_heads as u64 * SCONV_W as u64 * 2 // dyn_sconv_w
            + q_dim * 2 // attn_out
            + h * 2 // o_out
            + 2 * TOPK as u64 * 4 // router_idx, router_w
            + 3 * inter * 2 // expert_gate, expert_up, expert_act
            + h * 2 // expert_down
            + h * 4 // moe_acc
            + padded_v * 4 // logits
            + 2 * 64 * 4 // topk_ids, topk_vals
            + cfg.mtp.target_layer_ids.len() as u64 * h * 2; // tap_hiddens
        r * per_row + n_core.max(1) as u64 * 4 * (max_rows.min(MSG_PASS_ROWS) as u64) * h * 4 + exl3_ws_bytes
    }

    pub fn alloc(cfg: &Inkling2Config, max_rows: usize) -> Result<Self, CudaError> {
        let h = cfg.hidden;
        let q_dim = cfg.heads * HEAD_DIM;
        let kv_dim = cfg.kv_dim();
        let rel_dim = cfg.heads * D_REL;
        let inter = cfg.intermediate.max(cfg.mtp.intermediate);
        let padded_v = cfg.lm_head_width();
        let exl3_ws_bytes = linear_workspace_bytes(max_rows, h, padded_v, 8)
            .max(linear_workspace_bytes(max_rows, inter, h, 8))
            .max(exl3_linear::prefill_scratch_bytes(max_rows, h, padded_v))
            .max(1 << 20);

        let token_ids = DevBuf::zeroed(max_rows * 4)?;
        let positions = DevBuf::zeroed_view(max_rows * 4)?; // a view: the DFlash2 absorb takes a window of it
        let slot_ids = DevBuf::zeroed_view(max_rows * 4)?; // a view: the DFlash2 absorb takes a window of it
        let partial = DevBuf::zeroed_view(max_rows * h * 4)?;
        let pre_loop_partial = DevBuf::zeroed_view(max_rows * h * 4)?;
        let block_states = DevBuf::zeroed_view(max_rows * MAX_ATTN_RES_BLOCKS * h * 2)?;
        let prev_block_states = DevBuf::zeroed_view(max_rows * MAX_ATTN_RES_BLOCKS * h * 2)?;
        let attn_res_out = DevBuf::zeroed_view(max_rows * 3 * h * 4)?;
        let msg_mix_out = DevBuf::zeroed_view(max_rows * 4 * h * 4)?;
        let n_core = cfg.loop_config.core_end.saturating_sub(cfg.loop_config.core_start);
        let msg_mix_pass = DevBuf::zeroed_view(n_core.max(1) * 4 * max_rows.min(MSG_PASS_ROWS) * h * 4)?;
        let prev_partial = DevBuf::zeroed_view(max_rows * h * 4)?;
        let msg_gated = DevBuf::zeroed_view(max_rows * h * 4)?;
        let h_bf16_a = DevBuf::zeroed_view(max_rows * h * 2)?;
        let h_bf16_b = DevBuf::zeroed_view(max_rows * h * 2)?;
        let h_bf16_c = DevBuf::zeroed_view(max_rows * h * 2)?;
        let h_bf16_d = DevBuf::zeroed_view(max_rows * h * 2)?;
        let q = DevBuf::zeroed_view(max_rows * q_dim * 2)?;
        let q_clip = DevBuf::zeroed_view(max_rows * q_dim * 2)?;
        let k = DevBuf::zeroed_view(max_rows * kv_dim * 2)?;
        let k_conv = DevBuf::zeroed_view(max_rows * kv_dim * 2)?;
        let k_clip = DevBuf::zeroed_view(max_rows * kv_dim * 2)?;
        let v = DevBuf::zeroed_view(max_rows * kv_dim * 2)?;
        let v_conv = DevBuf::zeroed_view(max_rows * kv_dim * 2)?;
        let v_norm = DevBuf::zeroed_view(max_rows * kv_dim * 2)?;
        let rel = DevBuf::zeroed_view(max_rows * rel_dim * 2)?;
        let rel_clip = DevBuf::zeroed_view(max_rows * rel_dim * 2)?;
        let sink = DevBuf::zeroed_view(max_rows * cfg.heads * 2)?;
        let gate_attn = DevBuf::zeroed_view(max_rows * q_dim * 2)?;
        let dyn_sconv_w = DevBuf::zeroed_view(max_rows * cfg.kv_heads * SCONV_W * 2)?;
        let attn_out = DevBuf::zeroed_view(max_rows * q_dim * 2)?;
        let o_out = DevBuf::zeroed_view(max_rows * h * 2)?;
        let router_idx = DevBuf::zeroed(max_rows * TOPK * 4)?;
        let router_w = DevBuf::zeroed(max_rows * TOPK * 4)?;
        let expert_gate = DevBuf::zeroed_view(max_rows * inter * 2)?;
        let expert_up = DevBuf::zeroed_view(max_rows * inter * 2)?;
        let expert_act = DevBuf::zeroed_view(max_rows * inter * 2)?;
        let expert_down = DevBuf::zeroed_view(max_rows * h * 2)?;
        let moe_acc = DevBuf::zeroed_view(max_rows * h * 4)?;
        let logits = DevBuf::zeroed_view(max_rows * padded_v * 4)?;
        let topk_ids = DevBuf::zeroed(max_rows * 64 * 4)?;
        let topk_vals = DevBuf::zeroed(max_rows * 64 * 4)?;
        let tap_hiddens = DevBuf::zeroed_view(max_rows * cfg.mtp.target_layer_ids.len() * h * 2)?;
        let exl3_ws = DevBuf::zeroed(exl3_ws_bytes)?;

        let total_bytes = [
            &token_ids,
            &positions,
            &slot_ids,
            &partial,
            &pre_loop_partial,
            &block_states,
            &prev_block_states,
            &attn_res_out,
            &msg_mix_out,
            &msg_mix_pass,
            &prev_partial,
            &msg_gated,
            &h_bf16_a,
            &h_bf16_b,
            &h_bf16_c,
            &h_bf16_d,
            &q,
            &q_clip,
            &k,
            &k_conv,
            &k_clip,
            &v,
            &v_conv,
            &v_norm,
            &rel,
            &rel_clip,
            &sink,
            &gate_attn,
            &dyn_sconv_w,
            &attn_out,
            &o_out,
            &router_idx,
            &router_w,
            &expert_gate,
            &expert_up,
            &expert_act,
            &expert_down,
            &moe_acc,
            &logits,
            &topk_ids,
            &topk_vals,
            &tap_hiddens,
            &exl3_ws,
        ]
        .iter()
        .map(|b| b.bytes() as u64)
        .sum();

        Ok(Self {
            max_rows,
            token_ids,
            positions,
            slot_ids,
            partial,
            pre_loop_partial,
            block_states,
            prev_block_states,
            attn_res_out,
            msg_mix_out,
            msg_mix_pass,
            prev_partial,
            msg_gated,
            h_bf16_a,
            h_bf16_b,
            h_bf16_c,
            h_bf16_d,
            q,
            q_clip,
            k,
            k_conv,
            k_clip,
            v,
            v_conv,
            v_norm,
            rel,
            rel_clip,
            sink,
            gate_attn,
            dyn_sconv_w,
            attn_out,
            o_out,
            router_idx,
            router_w,
            expert_gate,
            expert_up,
            expert_act,
            expert_down,
            moe_acc,
            logits,
            topk_ids,
            topk_vals,
            tap_hiddens,
            exl3_ws,
            total_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::*;

    #[test]
    fn kv_mode_maps_to_kernel_format_and_memory_dtype() {
        assert_eq!(KvMode::Bf16.to_kv_fmt(), KvFmt::Bf16);
        assert_eq!(KvMode::Q4.to_kv_fmt(), KvFmt::Q4);
        assert_eq!(KvMode::Bf16.to_kv_dtype(), KvDtype::Bf16);
        assert_eq!(KvMode::Q4.to_kv_dtype(), KvDtype::Q4);
        assert_eq!(KvMode::Bf16.page_bytes(8), 256 * 8 * 256);
        assert_eq!(KvMode::Q4.page_bytes(8), 256 * 8 * 68);
    }

    #[test]
    fn planned_state_bytes_are_exact_and_shrink_under_q4() {
        let cfg = real();
        let bf16 = State::planned_bytes(&cfg, 1, 262_144, KvMode::Bf16, true);
        let q4 = State::planned_bytes(&cfg, 1, 262_144, KvMode::Q4, true);
        let no_ds = State::planned_bytes(&cfg, 1, 262_144, KvMode::Q4, false);
        assert!(q4 < bf16, "Q4 full KV must shrink state: {q4} vs {bf16}");
        assert!(no_ds < q4, "omitting DSpark must shrink state: {no_ds} vs {q4}");
        // Full KV drop for 8 passes x 262,144 tokens x 2 planes x (2048 - 544) B = 6,308,233,216 B
        let expected_drop = 8u64 * 262_144 * 2 * (8 * (256 - 68));
        assert_eq!(bf16 - q4, expected_drop);
    }

    #[test]
    fn the_drafter_sliding_rings_are_swa_ring_pages_and_its_full_layer_is_paged() {
        let cfg = real();
        let m = &cfg.mtp;
        let max_ctx: usize = 4096;
        let page = KvFmt::Bf16.page_bytes(m.kv_heads) as u64;
        let max_pages = max_ctx.div_ceil(PAGE_TOKENS) as u64;
        let with = State::planned_bytes(&cfg, 1, max_ctx, KvMode::Bf16, true);
        let without = State::planned_bytes(&cfg, 1, max_ctx, KvMode::Bf16, false);
        let full_d = (m.layers - m.local_layer_ids.len()) as u64;
        let swa_d = m.local_layer_ids.len() as u64;
        // the full drafter layer pages `max_pages`; each sliding layer rings `SWA_RING_PAGES` pages (K and V each)
        let drafter_kv = full_d * 2 * max_pages * page + swa_d * 2 * SWA_RING_PAGES as u64 * page;
        let rnn = (m.markov_rank * 2) as u64;
        let taps = (m.target_layer_ids.len() * cfg.hidden * 2) as u64;
        assert_eq!(with - without, drafter_kv + rnn + taps);
        assert_eq!(SWA_RING_PAGES * PAGE_TOKENS, SWA_RING_TOKENS, "the ring is whole pages");
    }
}
