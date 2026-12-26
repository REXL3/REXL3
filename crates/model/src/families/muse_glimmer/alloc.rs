//! Device allocations for Muse-Glimmer-1.5-30B: per-slot hybrid KV state and per-forward activation scratch.
//!
//! The 52 layers split 13 global NoPE / 39 sliding-window (3:1, every layer `L % 4 == 3` is global):
//!
//! * **Global attention** (`13` layers) owns a paged K/V pool in [`KvMode`] (`Bf16` or `Q4`, [`PAGE_TOKENS`] = 256 tokens a
//!   page), `slots * max_pages` pages per plane per layer. At the 262,144-token context that is `13 * 2 * 1024` pages:
//!   3.25 GiB in BF16, **0.86 GiB in Q4** (`3,536 B/token`).
//! * **Sliding-window attention** (`39` layers) stays BF16 and maps every logical page `pi` through a [`SWA_RING_PAGES`]-page
//!   ring (`slot * SWA_RING_PAGES + (pi % SWA_RING_PAGES)`), so the ring holds `3,072` tokens (`>= SLIDING_WINDOW + SWA_SLICE_ROWS
//!   = 3,072`) per slot and never collides at any context length while keeping O(1) memory per slot:
//!   `39 * 2 * 12 * 131,072 = 122,683,392 B` (117 MiB) a slot.
//!
//! Every buffer of [`State`] and [`Scratch`] is a [`DevBuf::zeroed_view`] (never a plain `zeroed` allocation): a prefill chunk
//! cuts them into row slabs with [`DevBuf::subview`], and a `zeroed` buffer has no owning block to subview from. [`AllocPlan`]
//! prices every one of them byte for byte, from the same expressions the allocations use.

use super::config::{MuseGlimmerConfig, DFLASH2_TAP_LAYERS, SLIDING_WINDOW};
use super::memory::KvDtype;
use gb_cuda::exl3_linear::{
    linear_workspace_bytes, linear_workspace_bytes_planned, prefill_fp8_pipe_scratch_bytes, prefill_fp8_scratch_bytes,
    prefill_scratch_bytes,
};
use gb_cuda::muse_glimmer::{attn_split_scratch_bytes, KvFmt, PAGE_TOKENS};
use gb_cuda::rt::{CudaError, DevBuf, Stream};

/// Most rows one verify or decode forward takes (and one `all_rows` scoring pass emits).
pub const MAX_ROWS: usize = 128;
/// Most rows one prefill chunk takes: `2 x 2304 = 2 x Mia's prompt chunk`, `= 18 x ATTN_SLICE_ROWS`, `= 96 x 48 SMs`
/// (row-per-CTA grids), `= 36 x 128` (nvjet M-tiles). 8,690 uncached tokens = 2 chunks, no tail. The `[4608, 2304, 2048,
/// 512, 128]` ladder ([`crate::families::muse_glimmer::engine::prefill_chunk_ladder`]) halves the number of WDDM/launch
/// passes of a long prompt while attention still slices each chunk into [`ATTN_SLICE_ROWS`] pieces on the ring-bounded
/// sliding layers.
pub const PREFILL_CHUNK_CAP: usize = 4608;
/// Physical BF16 pages per slot for each sliding-window layer: `12 x 256 = 3,072 = 2,048 + 1,024` — the upstream
/// 2,048-token window plus one full 1,024-row attention slice (`SWA_SLICE_ROWS`). Wave 5A: 4x fewer SWA attention
/// launches and a 1,024-row slice lets the single-pass FA2 kernel fill all 48 SMs (was 9 pages / 256-row slices).
pub const SWA_RING_PAGES: usize = 12;
/// Tokens one sliding-window ring holds: `SWA_RING_PAGES * PAGE_TOKENS` (3,072).
pub const SWA_RING_TOKENS: usize = SWA_RING_PAGES * PAGE_TOKENS;
/// Most rows a sliding-window attention slice writes+attends: `SWA_RING_TOKENS - SLIDING_WINDOW` (1,024), so a
/// 4,608-row prefill chunk runs its sliding layers' attention in five slices and the ring never overwrites a key the
/// slice's last row still attends (the 1,024-row margin equals the slice width).
pub const SWA_SLICE_ROWS: usize = SWA_RING_TOKENS - SLIDING_WINDOW;
/// Most rows a global-attention split needs the fp32 partial plane for: `256` (the `attn_part` scratch width; the FA2
/// single-pass prefill path does not use it).
pub const ATTN_SLICE_ROWS: usize = 256;
/// The measured `(sk, wk)` decode plan of the `K=6,656, N=256` k/v projections (`kt = 6,656 / 16 = 416 = 4 x (26 x 4)`,
/// 52 CTAs on the 48-SM GB10): `(26, 4)` measured `16.3 us` vs `20.4 us` for `plan_for`'s `(8, 4)` at `m = 15`, run through
/// `exl3_split::forward_batch_plan` for the paired projections and `Exl3Weights::forward_planned` unpaired.
pub const KV_DECODE_PLAN: (usize, usize) = (26, 4);
/// The measured `(sk, wk)` decode plan of `q_proj` / `attn.gate_proj` (`K=6,656, N=4,096`): `(4, 4)` (`13` tiles a warp,
/// `128` CTAs; `-204 MB` of `Z` partials a round vs `plan_for`'s `(8, 4)`), run through `exl3_split::forward_batch_plan`.
/// `(2, 4)` was A/B'd (half the partials, 52 tiles a warp) and rejected: changing the K-split regrouping moves the
/// trunk's bf16 bits (`prompt_logprobs:10` max |Δ| 0.0 -> 0.59/1.33 vs `fedf876e`) and the controlled throughput A/B
/// was mixed (C1 36.56 -> 35.32, C4 93.70 -> 94.97 agg_wall tok/s), so it does not clear the bit-exactness gate.
pub const Q_DECODE_PLAN: (usize, usize) = (4, 4);
/// The measured `(sk, wk)` decode plans of `down_proj` (`K=19,968, N=6,656`): 5-bit `(2, 4)` (`104` CTAs, one wave,
/// `-83 MB` `Z` partials, `391.4 -> 369.7 us`) and 4-bit `(4, 4)`, run through `muse_glimmer::swiglu_rot_in` +
/// `exl3_split::forward_pre`.
pub const DOWN_DECODE_PLAN_5B: (usize, usize) = (2, 4);
pub const DOWN_DECODE_PLAN_4B: (usize, usize) = (4, 4);
/// SM count at which the decode plans switch from the 48-SM GB10 set to the wide-GPU (`sm_89` RTX 4090 `128` SMs and up) set.
pub const WIDE_SM_COUNT: usize = 96;
/// The 48-SM GB10 `mlp.gate_proj` + `mlp.up_proj` decode plan: `sk == 1` dispatches `exl3_split::forward_batch_plan`'s
/// single grouped `gb_exl3_linear_grouped_plan_pre(..., sk = 1, wk = 8, ZM = 0)` launch, finishing every layer's output
/// in-kernel (zero `Z` partials and zero `rotate_out_sk_n` launch; `-1.1 to -1.4 ms/round`, 100% bit-exact).
pub const GATE_UP_DECODE_PLAN_GB10: (usize, usize) = (1, 8);
/// Wide-GPU (`sm_89`, `128`-SM RTX 4090; also RTX 5090 `170` and RTX PRO 6000 `188`) decode plans, every number measured
/// live through `sm89_mg_sweep`: `gate+up` `(1, 4)` — `sk == 1` dispatches `exl3_split::forward_batch_plan`'s single
/// grouped `gb_exl3_linear_grouped_plan_pre(..., sk = 1, wk = 4, ZM = 0)` launch (one `312`-CTA grouped kernel on 128 SMs,
/// finishing every layer's output in-kernel: zero `Z` partials and zero `rotate_out_sk_n` launch), `down_proj` 5-bit
/// `(6, 4)` (`153.7 -> 104.6 us`), `o_proj` 4-bit `(8, 4)` (`20.3 -> 18.4 us`), `k+v` `(52, 4)` (`11.3 -> 10.2 us`);
/// `q+gate` drops its plan and runs `forward_batch(..., grouped = true)` (`38.0 -> 32.0 us` 4-bit, `48.3 -> 32.8 us` 5-bit).
pub const GATE_UP_DECODE_PLAN_WIDE: (usize, usize) = (1, 4);
pub const DOWN_DECODE_PLAN_5B_WIDE: (usize, usize) = (6, 4);
pub const O_PROJ_DECODE_PLAN_4B_WIDE: (usize, usize) = (8, 4);
pub const KV_DECODE_PLAN_WIDE: (usize, usize) = (52, 4);

/// The decode/verify `(sk, wk)` plans for one GPU's SM count: the measured 48-SM GB10 plans below [`WIDE_SM_COUNT`] (also
/// the CPU stub's `0`), and the measured wide-GPU plans from [`WIDE_SM_COUNT`] up. The plan for a shape is fixed, so a layer
/// keeps the same plan at every row count; `(0, 0)` means `plan_for` (or, for paired projections, grouped `forward_batch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodePlans {
    /// Paired `mlp.gate_proj` + `mlp.up_proj` (`6,656 -> 19,968`) plan through `forward_batch_plan`; `None` runs
    /// `forward_batch(..., grouped = true)` at each layer's own `plan_for` plan.
    pub gate_up_plan: Option<(usize, usize)>,
    /// `down_proj` (`19,968 -> 6,656`) 4-bit plan through `forward_pre`.
    pub down_4b: (usize, usize),
    /// `down_proj` 5-bit plan through `forward_pre`.
    pub down_5b: (usize, usize),
    /// Paired `q_proj` + `attn.gate_proj` (`6,656 -> 4,096`) plan through `forward_batch_plan`; `None` runs `forward_batch`.
    pub q_gate_plan: Option<(usize, usize)>,
    /// `o_proj` (`6,656 -> 6,656`) 4-bit plan through `forward_planned`; `(0, 0)` keeps `forward_any`.
    pub o_proj_4b: (usize, usize),
    /// `o_proj` 5-bit plan; `(0, 0)` keeps `forward_any`.
    pub o_proj_5b: (usize, usize),
    /// Paired `k_proj` + `attn.v_proj` (`6,656 -> 256`) plan through `forward_batch_plan`.
    pub kv_plan: (usize, usize),
}

impl DecodePlans {
    /// `down_proj`'s plan for `bits`: 4-bit [`Self::down_4b`], 5-bit [`Self::down_5b`], else `(0, 0)` (`plan_for`).
    pub fn down_plan(&self, bits: usize) -> (usize, usize) {
        match bits {
            4 => self.down_4b,
            5 => self.down_5b,
            _ => (0, 0),
        }
    }

    /// `o_proj`'s plan for `bits`: 4-bit [`Self::o_proj_4b`], 5-bit [`Self::o_proj_5b`], else `(0, 0)` (`forward_any`).
    pub fn o_proj_plan(&self, bits: usize) -> (usize, usize) {
        match bits {
            4 => self.o_proj_4b,
            5 => self.o_proj_5b,
            _ => (0, 0),
        }
    }
}

/// Test hook for the down_proj decode-plan A/B: `REXL3_MUSE_DOWN_PLAN_4B` / `_5B` as `"sk,wk"` replaces the GB10
/// default when it parses to a usable plan (`1 <= sk <= 64`, `wk` 4 or 8); unset or malformed keeps `default`.
fn plan_override(var: &str, default: (usize, usize)) -> (usize, usize) {
    let Some(v) = std::env::var(var).ok() else { return default };
    let mut it = v.split(',');
    let (Some(sk), Some(wk), None) = (it.next(), it.next(), it.next()) else { return default };
    match (sk.trim().parse::<usize>(), wk.trim().parse::<usize>()) {
        (Ok(sk), Ok(wk)) if (1..=64).contains(&sk) && (wk == 4 || wk == 8) => (sk, wk),
        _ => default,
    }
}

/// The decode plans for a GPU with `sm_count` multiprocessors: below [`WIDE_SM_COUNT`] (GB10 `48`, CPU stub `0`) the
/// GB10 plans (now with `gate_up_plan = Some((1, 8))` for the in-kernel `ZM = 0` finish), and from [`WIDE_SM_COUNT`] up the
/// wide-GPU plans.
pub fn decode_plans_for_sm(sm_count: usize) -> DecodePlans {
    if sm_count < WIDE_SM_COUNT {
        DecodePlans {
            gate_up_plan: Some(GATE_UP_DECODE_PLAN_GB10),
            down_4b: plan_override("REXL3_MUSE_DOWN_PLAN_4B", DOWN_DECODE_PLAN_4B),
            down_5b: plan_override("REXL3_MUSE_DOWN_PLAN_5B", DOWN_DECODE_PLAN_5B),
            q_gate_plan: Some(Q_DECODE_PLAN),
            o_proj_4b: (0, 0),
            o_proj_5b: (0, 0),
            kv_plan: KV_DECODE_PLAN,
        }
    } else {
        DecodePlans {
            gate_up_plan: Some(GATE_UP_DECODE_PLAN_WIDE),
            down_4b: DOWN_DECODE_PLAN_4B,
            down_5b: DOWN_DECODE_PLAN_5B_WIDE,
            q_gate_plan: None,
            o_proj_4b: O_PROJ_DECODE_PLAN_4B_WIDE,
            o_proj_5b: (0, 0),
            kv_plan: KV_DECODE_PLAN_WIDE,
        }
    }
}

/// DFlash-2 taps captured per row (`config::DFLASH2_TAP_LAYERS.len()`).
pub const TAPS: usize = DFLASH2_TAP_LAYERS.len();
/// Candidates the sampler keeps per row.
pub const MAX_CANDIDATES: usize = 64;

// A full attention slice fits the ring: the window plus one slice never wrap onto a live key.
const _: () = assert!(SWA_RING_TOKENS >= SLIDING_WINDOW + ATTN_SLICE_ROWS);
const _: () = assert!(PREFILL_CHUNK_CAP <= 18 * ATTN_SLICE_ROWS);
const _: () = assert!(PREFILL_CHUNK_CAP % ATTN_SLICE_ROWS == 0);
const _: () = assert!(PREFILL_CHUNK_CAP % 128 == 0);

/// Paged KV record format supported by the CUDA kernels (`gb_cuda::muse_glimmer::KvFmt`).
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

    /// Bytes of one page (`PAGE_TOKENS` tokens, `kv_heads` K or V records each).
    pub fn page_bytes(self, kv_heads: usize) -> usize {
        self.to_kv_fmt().page_bytes(kv_heads)
    }
}

/// Per-slot device state shared by prefill, decode and speculation.
pub struct State {
    pub slots: usize,
    pub max_ctx: usize,
    pub max_pages: usize,
    pub kv_mode: KvMode,
    /// The global NoPE layer ids (13), in order.
    pub global_layers: Vec<usize>,
    /// The sliding-window layer ids (39), in order.
    pub swa_layers: Vec<usize>,
    /// Paged K/V of every global NoPE layer (`13` entries each): `slots * max_pages` pages of [`KvMode`] records.
    pub global_k: Vec<DevBuf>,
    pub global_v: Vec<DevBuf>,
    /// BF16 sliding-window rings of every sliding layer (`39` entries each): `slots * SWA_RING_PAGES` pages.
    pub swa_k: Vec<DevBuf>,
    pub swa_v: Vec<DevBuf>,
    /// Block table of the global layers: i32 `[slots, max_pages]` (page `s * max_pages + p`).
    pub global_block_table: DevBuf,
    /// Block table of the sliding-window layers: i32 `[slots, max_pages]` (page `s * SWA_RING_PAGES + p % SWA_RING_PAGES`).
    pub swa_block_table: DevBuf,
    /// Current committed sequence length per slot.
    pub seq_lens: Vec<usize>,
    /// Pending un-committed rows from the last step per slot (for rollback on rejected drafts).
    pub pending_rows: Vec<usize>,
    /// Per slot, how far the DFlash2 draft's context ring holds the slot's committed positions ([`super::dflash2`]).
    pub dflash_absorbed: Vec<usize>,
    pub total_bytes: u64,
}

impl State {
    /// Exact byte size of the allocated global KV pools, SWA rings and block tables.
    pub fn planned_bytes(cfg: &MuseGlimmerConfig, slots: usize, max_ctx: usize, kv_mode: KvMode) -> u64 {
        let max_pages = max_ctx.div_ceil(PAGE_TOKENS).max(1);
        let global = cfg.global_nope_layers().len() as u64;
        let swa = cfg.sliding_window_layers().len() as u64;
        let global_pool = global * 2 * (slots * max_pages) as u64 * kv_mode.page_bytes(cfg.kv_heads) as u64;
        let swa_pool = swa * 2 * (slots * SWA_RING_PAGES) as u64 * KvFmt::Bf16.page_bytes(cfg.kv_heads) as u64;
        let tables = 2 * (slots * max_pages * 4) as u64;
        global_pool + swa_pool + tables
    }

    pub fn alloc(cfg: &MuseGlimmerConfig, slots: usize, max_ctx: usize, kv_mode: KvMode) -> Result<Self, CudaError> {
        let max_pages = max_ctx.div_ceil(PAGE_TOKENS).max(1);
        let global_layers = cfg.global_nope_layers();
        let swa_layers = cfg.sliding_window_layers();

        let global_bytes = slots * max_pages * kv_mode.page_bytes(cfg.kv_heads);
        let mut global_k = Vec::with_capacity(global_layers.len());
        let mut global_v = Vec::with_capacity(global_layers.len());
        for _ in 0..global_layers.len() {
            global_k.push(DevBuf::zeroed_view(global_bytes)?);
            global_v.push(DevBuf::zeroed_view(global_bytes)?);
        }
        let swa_bytes = slots * SWA_RING_PAGES * KvFmt::Bf16.page_bytes(cfg.kv_heads);
        let mut swa_k = Vec::with_capacity(swa_layers.len());
        let mut swa_v = Vec::with_capacity(swa_layers.len());
        for _ in 0..swa_layers.len() {
            swa_k.push(DevBuf::zeroed_view(swa_bytes)?);
            swa_v.push(DevBuf::zeroed_view(swa_bytes)?);
        }

        let mut global_bt = vec![0i32; slots * max_pages];
        let mut swa_bt = vec![0i32; slots * max_pages];
        for s in 0..slots {
            for p in 0..max_pages {
                global_bt[s * max_pages + p] = (s * max_pages + p) as i32;
                swa_bt[s * max_pages + p] = (s * SWA_RING_PAGES + (p % SWA_RING_PAGES)) as i32;
            }
        }
        let mut global_block_table = DevBuf::zeroed_view(global_bt.len() * 4)?;
        let mut swa_block_table = DevBuf::zeroed_view(swa_bt.len() * 4)?;
        global_block_table.upload(&global_bt)?;
        swa_block_table.upload(&swa_bt)?;

        let total_bytes = Self::planned_bytes(cfg, slots, max_ctx, kv_mode);
        Ok(Self {
            slots,
            max_ctx,
            max_pages,
            kv_mode,
            global_layers,
            swa_layers,
            global_k,
            global_v,
            swa_k,
            swa_v,
            global_block_table,
            swa_block_table,
            seq_lens: vec![0; slots],
            pending_rows: vec![0; slots],
            dflash_absorbed: vec![0; slots],
            total_bytes,
        })
    }

    /// Clear `slot`'s sequence counters (called on new prompt / release). The paged KV and the rings need no clear: a later
    /// forward writes every position before it reads it.
    pub fn clear_slot(&mut self, slot: usize, _cfg: &MuseGlimmerConfig, st: &Stream) -> Result<(), CudaError> {
        if slot >= self.slots {
            return Err(CudaError(1));
        }
        self.seq_lens[slot] = 0;
        self.pending_rows[slot] = 0;
        self.dflash_absorbed[slot] = 0;
        st.sync()
    }
}

/// Rows a prefill chunk of the embed/backbone forward is cut into; the scratch is sized by [`MAX_ROWS`].
pub const SCRATCH_ROWS: usize = MAX_ROWS;

/// Reusable per-forward activation scratch buffers (`rows <= max_rows`). Every buffer is a [`DevBuf::zeroed_view`].
pub struct Scratch {
    pub max_rows: usize,
    /// Token IDs on device, i32 `[max_rows]`.
    pub token_ids: DevBuf,
    /// Absolute positions on device, i32 `[max_rows]`.
    pub positions: DevBuf,
    /// Slot indices on device, i32 `[max_rows]`.
    pub slot_ids: DevBuf,
    /// Primary residual stream, f32 `[max_rows, hidden]`.
    pub partial: DevBuf,
    /// Sandwich-normed input of the current sublayer, bf16 `[max_rows, hidden]`.
    pub normed: DevBuf,
    /// The residual stream in bf16 `[max_rows, hidden]` (what `glue::add_rmsnorm` and the GEMMs read).
    pub residual_bf16: DevBuf,
    /// Query projection, bf16 `[max_rows, heads * 128]` (after QK-norm/RoPE).
    pub q: DevBuf,
    /// Key projection, bf16 `[max_rows, kv_heads * 128]`.
    pub k: DevBuf,
    /// Value projection, bf16 `[max_rows, kv_heads * 128]`.
    pub v: DevBuf,
    /// Attention output gate projection, bf16 `[max_rows, heads * 128]`.
    pub gate: DevBuf,
    /// Gated attention output (`attn * sigmoid(gate)`), bf16 `[max_rows, heads * 128]`.
    pub attn_out: DevBuf,
    /// Attention split/reduce scratch (`gb_cuda::muse_glimmer::attn_split_scratch_bytes(max_rows, heads)`).
    pub attn_part: DevBuf,
    /// `o_proj` output, bf16 `[max_rows, hidden]`.
    pub o_out: DevBuf,
    /// MLP input after `pre_feedforward_layernorm`, bf16 `[max_rows, hidden]`.
    pub mlp_in: DevBuf,
    /// `mlp.gate_proj` output, bf16 `[max_rows, intermediate]`.
    pub mlp_gate: DevBuf,
    /// `mlp.up_proj` output, bf16 `[max_rows, intermediate]`.
    pub mlp_up: DevBuf,
    /// `silu(gate) * up`, bf16 `[max_rows, intermediate]`.
    pub mlp_act: DevBuf,
    /// `mlp.down_proj` output, bf16 `[max_rows, hidden]`.
    pub mlp_down: DevBuf,
    /// LM-head logits, f32 `[max_rows, lm_head_width]` (softcap is applied in place).
    pub logits: DevBuf,
    /// Top-k candidate ids, i32 `[max_rows, 64]`.
    pub topk_ids: DevBuf,
    /// Top-k candidate values, f32 `[max_rows, 64]`.
    pub topk_vals: DevBuf,
    /// DFlash-2 target taps for the active step, bf16 `[max_rows, 5, hidden]`.
    pub tap_hiddens: DevBuf,
    /// EXL3 linear workspace shared across all EXL3 calls.
    pub exl3_ws: DevBuf,
    pub total_bytes: u64,
}

/// Bytes per row of the `Scratch` fields that scale with `rows` (every buffer except the EXL3 workspace).
pub fn scratch_bytes_per_row(cfg: &MuseGlimmerConfig) -> u64 {
    let h = cfg.hidden as u64;
    let q = cfg.q_dim() as u64;
    let kv = cfg.kv_dim() as u64;
    let i = cfg.intermediate as u64;
    let v = cfg.lm_head_width() as u64;
    3 * 4 // token_ids, positions, slot_ids
        + h * 4 // partial
        + h * 2 // normed
        + h * 2 // residual_bf16
        + q * 2 // q
        + kv * 2 // k
        + kv * 2 // v
        + q * 2 // gate
        + q * 2 // attn_out
        + attn_split_scratch_bytes(1, cfg.heads) as u64 // attn_part
        + h * 2 // o_out
        + h * 2 // mlp_in
        + i * 2 // mlp_gate
        + i * 2 // mlp_up
        + i * 2 // mlp_act
        + h * 2 // mlp_down
        + v * 4 // logits
        + MAX_CANDIDATES as u64 * 4 // topk_ids
        + MAX_CANDIDATES as u64 * 4 // topk_vals
        + TAPS as u64 * h * 2 // tap_hiddens
}

/// Bytes of the EXL3 workspace for a 2-layer `forward_batch` group at `rows`: the same layout
/// `gb_cuda::exl3_split::batch_workspace_bytes` takes — each layer's slot holds its rotated input (16-row padded,
/// 256-byte aligned) plus `rows * n * 4` fp32 partials (the grouped/pre-rotated decode path always writes `z` for
/// `rotate_out_sk_n`, even at `sk == 1`) — the larger of that and the layer's decode workspace, each slot 256-byte aligned.
fn batch_pair_workspace_bytes(rows: usize, k: usize, n: usize, bits: usize) -> u64 {
    let xf = ((rows + 15) / 16 * 16 * k * 2).div_ceil(256) * 256;
    let z = rows * n * 4;
    let one = linear_workspace_bytes(rows, k, n, bits).max(xf + z).div_ceil(256) * 256;
    2 * one as u64
}

/// Bytes of the EXL3 workspace for a 2-layer `forward_batch_plan` group at `rows` with plan `sk`: each layer's slot holds its
/// rotated input (16-row padded, 256-byte aligned) plus `max(its decode workspace, sk * rows * n * 4)` fp32 partials — the
/// same layout `gb_cuda::exl3_split::batch_workspace_bytes_planned` prices.
fn batch_pair_workspace_bytes_planned(rows: usize, k: usize, n: usize, bits: usize, sk: usize) -> u64 {
    let xf = ((rows + 15) / 16 * 16 * k * 2).div_ceil(256) * 256;
    let one = linear_workspace_bytes(rows, k, n, bits)
        .max(linear_workspace_bytes_planned(rows, k, n, sk))
        .max(xf + sk * rows * n * 4)
        .div_ceil(256)
        * 256;
    2 * one as u64
}

/// Bytes of the EXL3 workspace for `plans`: the widest linear shape at `rows` (prefill scratch and the decode workspace),
/// the 2-layer `forward_batch` groups (`mlp.gate_proj` + `mlp.up_proj` at `(hidden, intermediate)`, `q_proj` +
/// `attn.gate_proj` at `(hidden, q_dim)` and `k_proj` + `v_proj` at `(hidden, kv_dim)`) at up to `BATCH_MAX_ROWS` rows —
/// both the grouped `forward_batch` size and every planned override of `plans` — and at least 1 MiB.
pub fn exl3_workspace_bytes_for(cfg: &MuseGlimmerConfig, rows: usize, plans: &DecodePlans) -> u64 {
    let h = cfg.hidden;
    let i = cfg.intermediate;
    let v = cfg.lm_head_width();
    let (q, kv) = (cfg.q_dim(), cfg.kv_dim());
    let batch_rows = gb_cuda::exl3_split::BATCH_MAX_ROWS.min(rows.max(1));
    let down_4b = plans.down_4b.0;
    let down_5b = plans.down_5b.0;
    let o4 = plans.o_proj_4b.0;
    let o5 = plans.o_proj_5b.0;
    let base = linear_workspace_bytes(rows, h, v, 8)
        .max(linear_workspace_bytes(rows, h, i, 8))
        .max(linear_workspace_bytes(rows, i, h, 8))
        .max(linear_workspace_bytes_planned(rows, i, h, down_4b))
        .max(linear_workspace_bytes_planned(rows, i, h, down_5b))
        .max(linear_workspace_bytes(rows, h, q, 8))
        .max(linear_workspace_bytes(rows, q, h, 8))
        .max(if o4 > 0 { linear_workspace_bytes_planned(rows, q, h, o4) } else { 0 })
        .max(if o5 > 0 { linear_workspace_bytes_planned(rows, q, h, o5) } else { 0 })
        .max(linear_workspace_bytes(rows, h, kv, 8))
        .max(linear_workspace_bytes_planned(rows, h, kv, plans.kv_plan.0))
        .max(prefill_scratch_bytes(rows, h, i))
        .max(prefill_scratch_bytes(rows, i, h))
        .max(1 << 20) as u64;
    let b = base
        .max(batch_pair_workspace_bytes(batch_rows, h, i, 8))
        .max(batch_pair_workspace_bytes(batch_rows, h, q, 8))
        .max(batch_pair_workspace_bytes_planned(batch_rows, h, kv, 8, plans.kv_plan.0));
    let b = match plans.gate_up_plan {
        Some((sk, _)) => b.max(batch_pair_workspace_bytes_planned(batch_rows, h, i, 8, sk)),
        None => b,
    };
    match plans.q_gate_plan {
        Some((sk, _)) => b.max(batch_pair_workspace_bytes_planned(batch_rows, h, q, 8, sk)),
        None => b,
    }
}

/// Bytes of the EXL3 workspace on this device (its [`DecodePlans`] from [`gb_cuda::rt::sm_count`]).
pub fn exl3_workspace_bytes(cfg: &MuseGlimmerConfig, rows: usize) -> u64 {
    exl3_workspace_bytes_for(cfg, rows, &decode_plans_for_sm(gb_cuda::rt::sm_count()))
}

/// Bytes of the EXL3 workspace with a prefill chunk: the decode workspace at `decode_rows` plus, when the chunk runs past
/// [`MAX_ROWS`], the pinned prefill scratch of every trunk layer shape at the widest row count each arm actually serves
/// (never `lm_head`, which always runs through the decode `forward_any` path over `<= decode_rows` emitted rows):
///
/// * On an FP8-capable device (`prefill_fp8_ok()`, `sm_89` / `sm_120` / `sm_121`) chunks `>= prefill_fp8_min_rows()` run
///   the E4M3 arm `forward_prefill_pinned_fp8` and NEVER the FP16 pinned arm, so the workspace reserves
///   `prefill_fp8_scratch_bytes(prefill_rows)` for a wide chunk plus `prefill_scratch_bytes(prefill_fp8_min_rows() - 1)`
///   for the narrower pinned rows a prefix-cache cut can produce (`MAX_ROWS < rows < prefill_fp8_min_rows()`). It does not
///   over-reserve the FP16 scratch at `prefill_rows` (which would grow with the chunk).
/// * On a device without the FP8 arm (`prefill_fp8_ok()` false), only the FP16 pinned scratch at `prefill_rows` is needed.
pub fn exl3_workspace_bytes_with_prefill(cfg: &MuseGlimmerConfig, decode_rows: usize, prefill_rows: usize) -> u64 {
    let h = cfg.hidden;
    let i = cfg.intermediate;
    let (q, kv) = (cfg.q_dim(), cfg.kv_dim());
    let mut b = exl3_workspace_bytes(cfg, decode_rows);
    if prefill_rows > MAX_ROWS {
        let fp8_ok = gb_cuda::exl3_linear::prefill_fp8_ok();
        let fp8_min = gb_cuda::exl3_linear::prefill_fp8_min_rows();
        for &(k, n) in &[(h, i), (i, h), (h, q), (q, h), (h, kv)] {
            let fp8_shape =
                fp8_ok && prefill_rows >= fp8_min && k % 128 == 0 && n % 128 == 0 && k <= gb_cuda::exl3_linear::MAX_FP8_K;
            if fp8_shape {
                b = b.max(prefill_fp8_scratch_bytes(prefill_rows, k, n) as u64);
                b = b.max(gb_cuda::exl3_linear::prefill_fp8_pair_scratch_bytes(prefill_rows, k, n) as u64);
            }
            // The FP16 pinned arm only serves the rows below the FP8 threshold (or the whole chunk without FP8).
            let fp16_rows = if fp8_shape { fp8_min.min(prefill_rows).saturating_sub(1) } else { prefill_rows };
            if fp16_rows > MAX_ROWS {
                b = b.max(prefill_scratch_bytes(fp16_rows, k, n) as u64);
            }
        }
        // Cross-projection FP8 pipeline (two W_q8 planes sized by the largest projection plus shared activation planes).
        if fp8_ok && prefill_rows >= fp8_min {
            let shapes = [(h, i), (i, h), (h, q), (q, h), (h, kv)];
            let mut ok = true;
            let (mut kmax, mut nmax, mut plane) = (0usize, 0usize, 0usize);
            for &(k, n) in &shapes {
                if k % 128 != 0 || n % 128 != 0 || k > gb_cuda::exl3_linear::MAX_FP8_K || k > 24320 {
                    ok = false;
                    break;
                }
                kmax = kmax.max(k);
                nmax = nmax.max(n);
                plane = plane.max(k * n);
            }
            if ok {
                let k_multi = if h % 128 == 0 && h <= 24320 && i % 128 == 0 && i <= 24320 { h } else { 0 };
                b = b.max(prefill_fp8_pipe_scratch_bytes(prefill_rows, kmax, nmax, plane, k_multi) as u64);
            }
        }
    }
    b.max(1 << 20)
}

/// Bytes of the `Scratch` fixed part (the EXL3 workspace) for `rows`.
pub fn scratch_fixed_bytes(cfg: &MuseGlimmerConfig, rows: usize) -> u64 {
    exl3_workspace_bytes(cfg, rows)
}

/// Exact byte size of [`Scratch`] for `rows` rows: `rows x scratch_bytes_per_row + exl3 workspace`.
pub fn scratch_planned_bytes(cfg: &MuseGlimmerConfig, rows: usize) -> u64 {
    rows as u64 * scratch_bytes_per_row(cfg) + scratch_fixed_bytes(cfg, rows)
}

/// Per-row bytes of the activation buffers that scale with the chunk's row cap (everything except the logits/top-k rows and
/// the attention split part, which are sized by their own row counts).
fn scratch_row_common_bytes(cfg: &MuseGlimmerConfig) -> u64 {
    scratch_bytes_per_row(cfg) - logits_row_bytes(cfg) - attn_part_row_bytes(cfg)
}

/// Bytes of the logits + top-k buffers of one emitted row.
fn logits_row_bytes(cfg: &MuseGlimmerConfig) -> u64 {
    cfg.lm_head_width() as u64 * 4 + 2 * MAX_CANDIDATES as u64 * 4
}

/// Bytes of the attention split scratch of one row.
fn attn_part_row_bytes(cfg: &MuseGlimmerConfig) -> u64 {
    attn_split_scratch_bytes(1, cfg.heads) as u64
}

/// Exact byte size of [`Scratch::alloc_with_prefill`]: activation rows at `row_cap`, logits/top-k at `decode_rows`, the
/// attention split scratch at the attention slice and the EXL3 workspace priced by [`exl3_workspace_bytes_with_prefill`].
pub fn scratch_planned_bytes_with_prefill(cfg: &MuseGlimmerConfig, decode_rows: usize, prefill_chunk: usize) -> u64 {
    let (row_cap, logit_rows, attn_rows, ws) = prefill_layout(cfg, decode_rows, prefill_chunk);
    row_cap as u64 * scratch_row_common_bytes(cfg)
        + logit_rows as u64 * logits_row_bytes(cfg)
        + attn_split_scratch_bytes(attn_rows, cfg.heads) as u64
        + ws
}

/// `(row_cap, logit_rows, attn_rows, exl3_workspace_bytes)` of a prefill-capable scratch.
fn prefill_layout(cfg: &MuseGlimmerConfig, decode_rows: usize, prefill_chunk: usize) -> (usize, usize, usize, u64) {
    let decode = decode_rows.max(1);
    let row_cap = decode.max(prefill_chunk.min(PREFILL_CHUNK_CAP));
    let logit_rows = decode.min(MAX_ROWS);
    let attn_rows = row_cap.min(ATTN_SLICE_ROWS).max(decode);
    let ws = exl3_workspace_bytes_with_prefill(cfg, decode, row_cap);
    (row_cap, logit_rows, attn_rows, ws)
}

impl Scratch {
    /// Bytes [`Scratch::alloc`] holds for `max_rows`, from the same sizes and nothing else: what a plan prices before a boot
    /// allocates.
    pub fn planned_bytes(cfg: &MuseGlimmerConfig, max_rows: usize) -> u64 {
        scratch_planned_bytes(cfg, max_rows)
    }

    /// Bytes [`Scratch::alloc_with_prefill`] holds for `decode_rows` decode/verify rows and a prefill chunk of `prefill_chunk`.
    pub fn planned_bytes_with_prefill(cfg: &MuseGlimmerConfig, decode_rows: usize, prefill_chunk: usize) -> u64 {
        scratch_planned_bytes_with_prefill(cfg, decode_rows, prefill_chunk)
    }

    pub fn alloc(cfg: &MuseGlimmerConfig, max_rows: usize) -> Result<Self, CudaError> {
        let ws_bytes = exl3_workspace_bytes(cfg, max_rows) as usize;
        Self::alloc_layout(cfg, max_rows, max_rows, max_rows, ws_bytes)
    }

    /// Allocate the scratch for decode/verify passes of up to `decode_rows` rows and prefill chunks of up to
    /// `prefill_chunk` rows (`<= PREFILL_CHUNK_CAP`): the activation buffers are `max(decode_rows, prefill_chunk)` rows,
    /// the logits and top-k stay at the emitted-row cap and the EXL3 workspace covers both the decode and prefill arms.
    pub fn alloc_with_prefill(cfg: &MuseGlimmerConfig, decode_rows: usize, prefill_chunk: usize) -> Result<Self, CudaError> {
        let (row_cap, logit_rows, attn_rows, ws) = prefill_layout(cfg, decode_rows, prefill_chunk);
        Self::alloc_layout(cfg, row_cap, logit_rows, attn_rows, ws as usize)
    }

    fn alloc_layout(
        cfg: &MuseGlimmerConfig,
        row_cap: usize,
        logit_rows: usize,
        attn_rows: usize,
        ws_bytes: usize,
    ) -> Result<Self, CudaError> {
        let h = cfg.hidden;
        let q = cfg.q_dim();
        let kv = cfg.kv_dim();
        let i = cfg.intermediate;
        let v = cfg.lm_head_width();
        let r = row_cap;
        let lr = logit_rows;

        let token_ids = DevBuf::zeroed_view(r * 4)?;
        let positions = DevBuf::zeroed_view(r * 4)?;
        let slot_ids = DevBuf::zeroed_view(r * 4)?;
        let partial = DevBuf::zeroed_view(r * h * 4)?;
        let normed = DevBuf::zeroed_view(r * h * 2)?;
        let residual_bf16 = DevBuf::zeroed_view(r * h * 2)?;
        let q_buf = DevBuf::zeroed_view(r * q * 2)?;
        let k = DevBuf::zeroed_view(r * kv * 2)?;
        let v_buf = DevBuf::zeroed_view(r * kv * 2)?;
        let gate = DevBuf::zeroed_view(r * q * 2)?;
        let attn_out = DevBuf::zeroed_view(r * q * 2)?;
        let attn_part = DevBuf::zeroed_view(attn_split_scratch_bytes(attn_rows, cfg.heads))?;
        let o_out = DevBuf::zeroed_view(r * h * 2)?;
        let mlp_in = DevBuf::zeroed_view(r * h * 2)?;
        let mlp_gate = DevBuf::zeroed_view(r * i * 2)?;
        let mlp_up = DevBuf::zeroed_view(r * i * 2)?;
        let mlp_act = DevBuf::zeroed_view(r * i * 2)?;
        let mlp_down = DevBuf::zeroed_view(r * h * 2)?;
        let logits = DevBuf::zeroed_view(lr * v * 4)?;
        let topk_ids = DevBuf::zeroed_view(lr * MAX_CANDIDATES * 4)?;
        let topk_vals = DevBuf::zeroed_view(lr * MAX_CANDIDATES * 4)?;
        let tap_hiddens = DevBuf::zeroed_view(r * TAPS * h * 2)?;
        let exl3_ws = DevBuf::zeroed_view(ws_bytes)?;

        let total_bytes = [
            &token_ids,
            &positions,
            &slot_ids,
            &partial,
            &normed,
            &residual_bf16,
            &q_buf,
            &k,
            &v_buf,
            &gate,
            &attn_out,
            &attn_part,
            &o_out,
            &mlp_in,
            &mlp_gate,
            &mlp_up,
            &mlp_act,
            &mlp_down,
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
            max_rows: row_cap,
            token_ids,
            positions,
            slot_ids,
            partial,
            normed,
            residual_bf16,
            q: q_buf,
            k,
            v: v_buf,
            gate,
            attn_out,
            attn_part,
            o_out,
            mlp_in,
            mlp_gate,
            mlp_up,
            mlp_act,
            mlp_down,
            logits,
            topk_ids,
            topk_vals,
            tap_hiddens,
            exl3_ws,
            total_bytes,
        })
    }
}

/// Everything a boot allocates, priced before it allocates: the target state of `slots` at `max_ctx` tokens and the scratch of
/// `max_rows` rows. Every field is the exact size of the buffers [`State::alloc`] and [`Scratch::alloc`] create.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocPlan {
    pub slots: usize,
    pub max_ctx: usize,
    pub max_pages: usize,
    pub max_rows: usize,
    pub kv_mode: KvMode,
    /// Bytes of the 13 global layers' paged K and V (`2` planes each).
    pub global_kv_bytes: u64,
    /// Bytes of the 39 sliding-window layers' BF16 rings (`2` planes each).
    pub swa_ring_bytes: u64,
    /// Bytes of the two block tables (`global_block_table`, `swa_block_table`).
    pub block_table_bytes: u64,
    /// [`State::total_bytes`].
    pub state_bytes: u64,
    /// [`Scratch::total_bytes`].
    pub scratch_bytes: u64,
    pub total_bytes: u64,
}

impl AllocPlan {
    pub fn new(cfg: &MuseGlimmerConfig, slots: usize, max_ctx: usize, kv_mode: KvMode, max_rows: usize) -> Self {
        let max_pages = max_ctx.div_ceil(PAGE_TOKENS).max(1);
        let global = cfg.global_nope_layers().len() as u64;
        let swa = cfg.sliding_window_layers().len() as u64;
        let global_kv_bytes = global * 2 * (slots * max_pages) as u64 * kv_mode.page_bytes(cfg.kv_heads) as u64;
        let swa_ring_bytes = swa * 2 * (slots * SWA_RING_PAGES) as u64 * KvFmt::Bf16.page_bytes(cfg.kv_heads) as u64;
        let block_table_bytes = 2 * (slots * max_pages * 4) as u64;
        let state_bytes = global_kv_bytes + swa_ring_bytes + block_table_bytes;
        let scratch_bytes = Scratch::planned_bytes(cfg, max_rows);
        Self {
            slots,
            max_ctx,
            max_pages,
            max_rows,
            kv_mode,
            global_kv_bytes,
            swa_ring_bytes,
            block_table_bytes,
            state_bytes,
            scratch_bytes,
            total_bytes: state_bytes + scratch_bytes,
        }
    }
}

/// The [`AllocPlan`] of `cfg` at `slots`, `max_ctx`, `kv_mode` and `max_rows`.
pub fn alloc_plan(cfg: &MuseGlimmerConfig, slots: usize, max_ctx: usize, kv_mode: KvMode, max_rows: usize) -> AllocPlan {
    AllocPlan::new(cfg, slots, max_ctx, kv_mode, max_rows)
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
        // one page: 256 tokens, 2 kv heads, 128 values (bf16) or 68-byte q4 records
        assert_eq!(KvMode::Bf16.page_bytes(2), 256 * 2 * 256);
        assert_eq!(KvMode::Q4.page_bytes(2), 256 * 2 * 68);
        assert_eq!(KvMode::Bf16.page_bytes(2), 131_072);
        assert_eq!(KvMode::Q4.page_bytes(2), 34_816);
    }

    #[test]
    fn the_swa_ring_is_twelve_pages_of_three_thousand_seventy_two_tokens() {
        assert_eq!(SWA_RING_PAGES, 12);
        assert_eq!(SWA_RING_TOKENS, 3072);
        assert!(SWA_RING_TOKENS >= super::super::config::SLIDING_WINDOW + MAX_ROWS);
        assert_eq!(MAX_ROWS, 128);
    }

    #[test]
    fn planned_state_bytes_are_exact_and_shrink_under_q4() {
        let cfg = real();
        let bf16 = State::planned_bytes(&cfg, 1, 262_144, KvMode::Bf16);
        let q4 = State::planned_bytes(&cfg, 1, 262_144, KvMode::Q4);
        assert_eq!(cfg.global_nope_layers().len(), 13);
        assert_eq!(cfg.sliding_window_layers().len(), 39);
        let max_pages = (262_144usize.div_ceil(256)) as u64;
        let swa_ring = 39u64 * 2 * 12 * 131_072;
        let tables = 2 * max_pages * 4;
        assert_eq!(swa_ring, 122_683_392, "117 MiB a slot");
        assert_eq!(bf16, 13 * 2 * max_pages * 131_072 + swa_ring + tables);
        assert_eq!(q4, 13 * 2 * max_pages * 34_816 + swa_ring + tables);
        assert_eq!(bf16 - q4, 13 * max_pages * 2 * (131_072 - 34_816));
        assert_eq!(State::planned_bytes(&cfg, 2, 4096, KvMode::Q4), 2 * State::planned_bytes(&cfg, 1, 4096, KvMode::Q4));
    }

    #[test]
    fn the_scratch_plan_is_the_sum_of_its_fields() {
        let cfg = real();
        let r = MAX_ROWS;
        let per_row = scratch_bytes_per_row(&cfg);
        let ws = exl3_workspace_bytes(&cfg, r);
        let plan = Scratch::planned_bytes(&cfg, r);
        assert!(ws >= 1 << 20);
        assert_eq!(plan, r as u64 * per_row + ws);
        // recompute the per-row allowance from the fields the allocator holds
        let h = cfg.hidden as u64;
        let q = cfg.q_dim() as u64;
        let kv = cfg.kv_dim() as u64;
        let i = cfg.intermediate as u64;
        let v = cfg.lm_head_width() as u64;
        let attn_part = attn_split_scratch_bytes(1, cfg.heads) as u64;
        let want = 12
            + 4 * h
            + 2 * h
            + 2 * h
            + 2 * q
            + 2 * kv
            + 2 * kv
            + 2 * q
            + 2 * q
            + attn_part
            + 2 * h
            + 2 * h
            + 2 * i
            + 2 * i
            + 2 * i
            + 2 * h
            + 4 * v
            + 2 * 64 * 4
            + 5 * h * 2;
        assert_eq!(per_row, want);
        assert_eq!(attn_part, (32 * 64 * 130 * 4) as u64);
    }

    #[test]
    fn the_alloc_plan_prices_state_and_scratch_together() {
        let cfg = real();
        let p = alloc_plan(&cfg, 1, 262_144, KvMode::Q4, MAX_ROWS);
        assert_eq!(p.max_pages, 1024);
        assert_eq!(p.swa_ring_bytes, 39 * 2 * 12 * 131_072);
        assert_eq!(p.swa_ring_bytes, 122_683_392);
        assert_eq!(p.global_kv_bytes, 13 * 2 * 1024 * 34_816);
        assert_eq!(p.block_table_bytes, 2 * 1024 * 4);
        assert_eq!(p.state_bytes, State::planned_bytes(&cfg, 1, 262_144, KvMode::Q4));
        assert_eq!(p.scratch_bytes, Scratch::planned_bytes(&cfg, MAX_ROWS));
        assert_eq!(p.total_bytes, p.state_bytes + p.scratch_bytes);
        // Q4 262K global KV is 0.86 GiB (926,941,184 B)
        assert_eq!(p.global_kv_bytes, 926_941_184);
        assert_eq!(p.global_kv_bytes * 100 / (1 << 30), 86);
    }

    #[test]
    fn the_exl3_workspace_covers_the_two_layer_batch_groups() {
        let cfg = real();
        let ws = exl3_workspace_bytes(&cfg, MAX_ROWS) as usize;
        let rows = gb_cuda::exl3_split::BATCH_MAX_ROWS;
        assert!(rows <= MAX_ROWS);
        for &(k, n) in &[(cfg.hidden, cfg.intermediate), (cfg.hidden, cfg.q_dim()), (cfg.hidden, cfg.kv_dim())] {
            let one = linear_workspace_bytes(rows, k, n, 8).div_ceil(256) * 256;
            assert!(ws >= 2 * one, "batch group ({k}, {n}) at {rows} rows needs {} bytes, workspace is {ws}", 2 * one);
            // the grouped/pre-rotated decode path writes `z` partials even at sk == 1, matching exl3_split::batch_workspace_bytes
            let xf = ((rows + 15) / 16 * 16 * k * 2).div_ceil(256) * 256;
            let z = rows * n * 4;
            let slot = linear_workspace_bytes(rows, k, n, 8).max(xf + z).div_ceil(256) * 256;
            assert!(
                ws >= 2 * slot,
                "batch group ({k}, {n}) at {rows} rows needs {} bytes (xf {xf} + z {z}), workspace is {ws}",
                2 * slot
            );
        }
    }

    #[test]
    fn the_prefill_chunk_cap_and_attention_slice_fit_the_swa_ring() {
        assert_eq!(PREFILL_CHUNK_CAP, 4608);
        assert_eq!(ATTN_SLICE_ROWS, 256);
        assert_eq!(SWA_RING_TOKENS, 3072);
        assert!(SWA_RING_TOKENS >= super::super::config::SLIDING_WINDOW + ATTN_SLICE_ROWS);
        assert!(PREFILL_CHUNK_CAP <= 18 * ATTN_SLICE_ROWS);
        assert_eq!(PREFILL_CHUNK_CAP % ATTN_SLICE_ROWS, 0);
        assert_eq!(PREFILL_CHUNK_CAP % 128, 0);
        // the k/v decode plan measured at m = 15 on the 48-SM GB10: kt = 6656 / 16 = 416 = 4 tiles x (26 splits x 4 warps),
        // 26 x 2 = 52 CTAs (a 4-CTA second wave, still faster than plan_for's (8, 4) = 16 CTAs)
        assert_eq!(KV_DECODE_PLAN, (26, 4));
        let (sk, wk) = KV_DECODE_PLAN;
        let kt = 6656 / 16;
        assert_eq!(kt % (sk * wk), 0);
        assert_eq!(kt / (sk * wk), 4);
        assert_eq!(sk * 2, 52);
    }

    #[test]
    fn the_decode_plans_are_the_gb10_set_below_96_sms_and_the_wide_set_from_96_up() {
        let gb10 = decode_plans_for_sm(48);
        let stub = decode_plans_for_sm(0);
        assert_eq!(gb10, stub, "the CPU stub keeps the GB10 plans");
        assert_eq!(gb10.gate_up_plan, Some((1, 8)));
        assert_eq!(gb10.down_4b, (4, 4));
        assert_eq!(gb10.down_5b, (2, 4));
        assert_eq!(gb10.q_gate_plan, Some((4, 4)));
        assert_eq!(gb10.o_proj_4b, (0, 0));
        assert_eq!(gb10.o_proj_5b, (0, 0));
        assert_eq!(gb10.kv_plan, (26, 4));
        assert_eq!(gb10.down_plan(4), (4, 4));
        assert_eq!(gb10.down_plan(5), (2, 4));
        assert_eq!(gb10.down_plan(6), (0, 0));
        assert_eq!(gb10.o_proj_plan(4), (0, 0));
        assert_eq!(gb10.o_proj_plan(5), (0, 0));

        let wide = decode_plans_for_sm(128);
        assert_eq!(wide.gate_up_plan, Some((1, 4)));
        assert_eq!(wide.down_4b, (4, 4));
        assert_eq!(wide.down_5b, (6, 4));
        assert_eq!(wide.q_gate_plan, None);
        assert_eq!(wide.o_proj_4b, (8, 4));
        assert_eq!(wide.o_proj_5b, (0, 0));
        assert_eq!(wide.kv_plan, (52, 4));
        assert_eq!(wide.down_plan(4), (4, 4));
        assert_eq!(wide.down_plan(5), (6, 4));
        assert_eq!(wide.o_proj_plan(4), (8, 4));
        assert_eq!(wide.o_proj_plan(5), (0, 0));
        for sm in [96usize, 128, 170, 188] {
            assert_eq!(decode_plans_for_sm(sm), wide, "sm {sm}");
        }
        for sm in [1usize, 47, 48, 95] {
            assert_eq!(decode_plans_for_sm(sm), gb10, "sm {sm}");
        }
        // every nonzero plan divides its layer's K tile count: 6,656 / 16 = 416 for the attention/MLP-in
        // projections and 19,968 / 16 = 1,248 for down_proj
        for (sk, wk) in [
            wide.gate_up_plan.unwrap(),
            wide.o_proj_4b,
            wide.kv_plan,
            gb10.gate_up_plan.unwrap(),
            gb10.q_gate_plan.unwrap(),
            gb10.kv_plan,
        ] {
            assert_eq!((6656 / 16) % (sk * wk), 0, "plan ({sk}, {wk}) on 416 tiles");
        }
        for (sk, wk) in [wide.down_4b, wide.down_5b, gb10.down_4b, gb10.down_5b] {
            assert_eq!((19968 / 16) % (sk * wk), 0, "down plan ({sk}, {wk}) on 1248 tiles");
        }
    }

    #[test]
    fn the_prefill_scratch_plan_is_the_decode_plan_at_a_128_row_chunk_and_grows_to_the_cap() {
        let cfg = real();
        // a chunk no wider than MAX_ROWS prices exactly the decode scratch
        assert_eq!(Scratch::planned_bytes_with_prefill(&cfg, MAX_ROWS, MAX_ROWS), Scratch::planned_bytes(&cfg, MAX_ROWS));
        let decode = Scratch::planned_bytes(&cfg, MAX_ROWS);
        let prefill = Scratch::planned_bytes_with_prefill(&cfg, MAX_ROWS, PREFILL_CHUNK_CAP);
        assert!(prefill > decode, "a 4608-row activation scratch is bigger than the 128-row one");
        assert!(prefill > Scratch::planned_bytes_with_prefill(&cfg, MAX_ROWS, 1024), "4608 > 1024 rows");
        // the exact formula: common rows at 2048, logits at 128, attention part at 256 slices, one workspace
        let common = scratch_bytes_per_row(&cfg) - logits_row_bytes(&cfg) - attn_part_row_bytes(&cfg);
        let ws = exl3_workspace_bytes_with_prefill(&cfg, MAX_ROWS, PREFILL_CHUNK_CAP);
        let want = PREFILL_CHUNK_CAP as u64 * common
            + MAX_ROWS as u64 * logits_row_bytes(&cfg)
            + attn_split_scratch_bytes(ATTN_SLICE_ROWS, cfg.heads) as u64
            + ws;
        assert_eq!(prefill, want);
        // prefill scratch covers the decode workspace; the FP8 scratch at 2048 rows (when the arm is on) or the FP16 scratch
        // at 2048 rows otherwise (both are 0 under the CPU stub, where the assertion is the >= 1 MiB floor)
        assert!(ws >= exl3_workspace_bytes(&cfg, MAX_ROWS));
        let fp8_ok = gb_cuda::exl3_linear::prefill_fp8_ok();
        for &(k, n) in &[(cfg.hidden, cfg.intermediate), (cfg.intermediate, cfg.hidden), (cfg.hidden, cfg.kv_dim())] {
            if fp8_ok {
                assert!(ws >= prefill_fp8_scratch_bytes(PREFILL_CHUNK_CAP, k, n) as u64);
                assert!(ws >= prefill_scratch_bytes(gb_cuda::exl3_linear::prefill_fp8_min_rows() - 1, k, n) as u64);
            } else {
                assert!(ws >= prefill_scratch_bytes(PREFILL_CHUNK_CAP, k, n) as u64);
            }
        }
        // the wide-GPU plans are priced too (never smaller than the GB10 plans)
        let wide = decode_plans_for_sm(128);
        assert!(
            exl3_workspace_bytes_for(&cfg, MAX_ROWS, &wide) >= exl3_workspace_bytes_for(&cfg, MAX_ROWS, &decode_plans_for_sm(48))
        );
    }
}
