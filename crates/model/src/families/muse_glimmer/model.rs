//! Muse-Glimmer-1.5-30B text trunk (`MuseGlimmerModel`): the 52-layer dense forward, the DFlash-2 taps and its context ring, the
//! LM head and the host-side score readout.
//!
//! **Forward, equation for equation** (bf16 activations, fp32 norms):
//!
//! 1. `glue::embed` -> the trunk's weightless input-embedding RMSNorm (`glue::rmsnorm` with
//!    [`MuseGlimmerWeights::ones_hidden`] at `rms_norm_eps`), kept in `scratch.residual_bf16` as the residual stream `x`.
//!    (The DFlash-2 draft reads the raw `embed` rows instead: upstream DFlash-2 takes `get_input_embeddings()` un-normalized.)
//! 2. For each layer `L in 0..52`:
//!    * `x -> normed = rmsnorm(x, input_layernorm, rms_norm_eps)`, then the four attention projections (`q_proj`, `k_proj`,
//!      `v_proj`, `gate_proj`) by [`Exl3Weights`];
//!    * `glue::attn_prep` with the weightless per-head QK-norm gamma [`MuseGlimmerWeights::ones_head`] and RoPE on the sliding-window
//!      layers only (`rotary_dim = 128`, theta 500,000; the global NoPE layers use `rotary_dim = 0`);
//!    * the KV write into the layer's paged pool (global layers: [`KvMode`] records, `ring_pages = 0`; sliding-window layers: BF16
//!      records in the 9-page ring, `ring_pages = 9`);
//!    * `gb_cuda::muse_glimmer::attn_decode` (`attn_decode_bounded` with `max_pos = max_ctx - 1` on the global layers) with
//!      the attention gate (`gate_proj`), `scale = cfg.attn_scale()`,
//!      `window = SLIDING_WINDOW` on the sliding layers (the 2,048-token window the 2,304-token ring is built for; `0` = full
//!      causal on the global NoPE layers), `ring_pages = 9` on the sliding layers;
//!    * `o_proj` -> `post_attention_layernorm` + residual add + `pre_feedforward_layernorm` (one fused
//!      [`muse_glimmer::postnorm_add_prenorm`](gb_cuda::muse_glimmer::postnorm_add_prenorm));
//!    * `mlp.gate_proj`, `mlp.up_proj` -> `swiglu` (+ the EXL3 rotate-in, fused through
//!      [`muse_glimmer::swiglu_rot_in`](gb_cuda::muse_glimmer::swiglu_rot_in) on the decode/verify path) -> `mlp.down_proj`
//!      -> `post_feedforward_layernorm` + residual add + next norm (one fused `postnorm_add_prenorm`);
//!    * with a DFlash-2 draft attached, the completed residual `x` of the five tap layers (`1, 13, 25, 37, 49`) is copied into
//!      `scratch.tap_hiddens` (row-major `[row, tap, hidden]` via a strided `glue::copy_rows`).
//! 3. The final norm (the raw gamma [`MuseGlimmerWeights::final_norm`], no `+ 1`, at `rms_norm_eps`) over the emitted rows.
//! 4. The LM head (`lm_head` EXL3, BF16 -> F32 over the padded width 202,112) and `gb_cuda::muse_glimmer::scale_softcap`
//!    (`stride = 202,112`, `valid = 202,048`, `scale = output_multiplier`, `cap = final_logit_softcapping`).
//! 5. The top-`k` candidates of the emitted rows (`nemotron_glue::topk_f32`) and, with a draft, the absorb of the last
//!    `rows.min(ABSORB_ROWS)` tap rows at their absolute `(slot, pos)` into the draft's context ring.
//!
//! **Row batches.** A pass takes `rows` `(slot, pos, token)` triples: one sequence's prompt chunk, a verify window, or several
//! sequences' rows side by side. `kv_write`, `attn_decode` and the projections read each row's own `slot` and `pos`, and every
//! kernel is row invariant, so a row's bits are the same whatever else sits beside it, how a prompt is chunked, or whether a
//! prefix came from the cache.
//!
//! **Stream.** The model's stream is a blocking [`Stream::new`]; every scratch and state allocation (`DevBuf::zeroed_view`,
//! legacy-stream `cudaMemset`) is settled with one `device_sync()` in [`MuseGlimmerModel::new`] before the first kernel runs, and
//! the per-step inputs are queued on the stream from [`HostStage`]-owned bytes.

use super::alloc::{
    decode_plans_for_sm, DecodePlans, Scratch, State, ATTN_SLICE_ROWS, DOWN_DECODE_PLAN_4B, DOWN_DECODE_PLAN_5B, KV_DECODE_PLAN,
    MAX_CANDIDATES, MAX_ROWS, PREFILL_CHUNK_CAP, Q_DECODE_PLAN, SWA_RING_PAGES,
};
use super::config::{self, MuseGlimmerConfig, DFLASH2_TAP_LAYERS, SLIDING_WINDOW};
use super::dflash2::{self, MuseGlimmerDflash};
use super::weights::MuseGlimmerWeights;
use crate::draft::Picked;
use crate::error::ModelError;
use crate::full_row::{HostRows, RowDtype, RowLayout};
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::glue;
use gb_cuda::graph::{CaptureError, Graph};
use gb_cuda::muse_glimmer::{self as mg, KvFmt, PAGE_TOKENS};
use gb_cuda::rt::{Block, CudaError, DevBuf, HostStage, Stream};
use gb_engine::RowOutput;
use std::collections::HashMap;

// A pass absorbs at most the last `ABSORB_ROWS` rows of a chunk; a chunk cap wider than one absorb would silently leave
// the draft's context ring short of the rows `chunk_needs_draft_absorb` assumes were absorbed.
const _: () = assert!(PREFILL_CHUNK_CAP <= dflash2::ABSORB_ROWS);

/// DFlash-2 taps captured per row (`DFLASH2_TAP_LAYERS.len()`).
pub const TAPS: usize = DFLASH2_TAP_LAYERS.len();
/// Slots one row batch may carry (`MAX_ROWS`): a verify or combined decode pass reads at most the scratch's rows.
pub const BATCH_MAX_SLOTS: usize = MAX_ROWS;
// `forward_pre` runs one-pass NT=1 over 16-row slices (re-reading the weights above 16 rows), so the pre-rotated arms
// stay at <= 16 rows; rows > 16 take `linear_bf16`'s NT=2..4 single-weight-read path.
const PRE_ROT_MAX_ROWS: usize = 16;
/// Most captured decode/verify graphs kept resident before the least recently used is evicted (after the stream drains).
/// The live `nsys` trace of concurrent `C=2`/`C=4` rounds showed a `32`-entry cache thrashing (`33.3%` eager decode at
/// `C=2`, `46.8%` at `C=4`) as the active streams' total verify rows ranged across shapes; `128` entries hold every
/// `C=1..4` row shape x candidate-count variant (and the prefill chunk shapes) without LRU eviction.
const MG_GRAPH_LIMIT: usize = 128;

/// Everything host-side that a captured trunk pass bakes into its launch arguments: the row count, whether every row
/// emits, the sampler's candidate count, whether a DFlash-2 draft absorbs inside the region and how many rows it takes.
/// For decode/verify shapes (`rows <= MAX_ROWS`) with a draft attached, an absorbed pass always takes every row, so
/// `absorb_n == rows` there (it adds no shape beyond `rows`); keeping `absorb_n` in the key distinguishes a prefill chunk
/// that absorbs its last `min(rows, ABSORB_ROWS)` rows from one that skips the absorb, and a decode/verify pass from a
/// same-row prefill pass that skips it. `token_ids`, `positions`, `slot_ids` and the block tables are device buffers
/// written before the replay, so the same graph serves every slot, position and token id of its shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MgGraphKey {
    rows: usize,
    all_rows: bool,
    k_cand: usize,
    has_dflash: bool,
    absorb_n: usize,
}

/// One shape's place in the trunk graph cache: a warm-up sighting, a shape that runs eagerly, or a captured graph.
enum MgGraphSlot {
    Seen,
    Eager,
    Ready(Graph),
}

/// What one pass does with the trunk graph cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MgAction {
    Warmup,
    Eager,
    Capture,
    Replay,
}

/// A pass whose launches are queued on the stream: `out_rows` rows of `k_cand` candidates each are pending, with the top-k
/// readback either queued into the pinned host block (`pinned`, waited for by the caller's single stream sync) or left for
/// [`MuseGlimmerModel::finish_pass`] to download after that sync when the model has no pinned block.
struct PendingPass {
    out_rows: usize,
    k_cand: usize,
    pinned: bool,
}

// The sliding-window ring must hold one full `MAX_ROWS` piece of keys for every window position (the rollback margin).
const _: () = assert!(SWA_RING_PAGES * PAGE_TOKENS >= SLIDING_WINDOW + MAX_ROWS);

/// How the head's rows sit in `scratch.logits`: f32 at the padded head width, the first `vocab` columns the vocabulary.
pub fn head_layout(cfg: &MuseGlimmerConfig) -> RowLayout {
    RowLayout { dtype: RowDtype::F32, stride: cfg.lm_head_width(), valid: cfg.vocab }
}

/// The attention window a layer's attention kernel takes: [`SLIDING_WINDOW`] (2,048, the upstream window the 2,304-token ring
/// holds) on the sliding layers, `0` (full causal) on the global NoPE layers.
pub fn attn_window(cfg: &MuseGlimmerConfig, layer: usize) -> usize {
    if cfg.is_sliding(layer) {
        SLIDING_WINDOW
    } else {
        0
    }
}

/// RoPE dims of a layer's `glue::attn_prep`: all 128 head dims on the sliding layers, `0` (NoPE) on the global layers.
pub fn rotary_dim(cfg: &MuseGlimmerConfig, layer: usize) -> usize {
    if cfg.is_sliding(layer) {
        cfg.head_dim
    } else {
        0
    }
}

/// RoPE theta of a layer's `glue::attn_prep` in fp32 (`0.0` on the global NoPE layers).
pub fn rope_theta(cfg: &MuseGlimmerConfig, layer: usize) -> f32 {
    if cfg.is_sliding(layer) {
        cfg.rope_theta(layer) as f32
    } else {
        0.0
    }
}

/// The ring pages (`SWA_RING_PAGES` = 9) of a layer's KV write and attention: `0` paged global layers, `9` sliding rings.
pub fn ring_pages(cfg: &MuseGlimmerConfig, layer: usize) -> usize {
    if cfg.is_sliding(layer) {
        SWA_RING_PAGES
    } else {
        0
    }
}

/// The KV record format of a layer's cache: always BF16 on the sliding rings, the paged [`super::alloc::KvMode`] on the global
/// NoPE layers.
pub fn kv_fmt_for_layer(cfg: &MuseGlimmerConfig, layer: usize, kv_mode: super::alloc::KvMode) -> KvFmt {
    if cfg.is_sliding(layer) {
        KvFmt::Bf16
    } else {
        kv_mode.to_kv_fmt()
    }
}

/// One host row of the score readout: `(lse, chosen logit, top ids, top logits)` of `row` (the `valid` logits of the row) with
/// `chosen` the next prompt token (`-1`: none). The same f64 log-sum-exp and `(value desc, id asc)` order as
/// [`gb_engine::score::RowRecords::from_rows`].
pub fn row_record(row: &[f32], chosen: i32, k: usize) -> (f32, f32, Vec<u32>, Vec<f32>) {
    let peak = row.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v as f64));
    let lse = if peak.is_finite() { peak + row.iter().map(|&v| (v as f64 - peak).exp()).sum::<f64>().ln() } else { peak } as f32;
    let chosen_logit =
        if chosen >= 0 { row.get(chosen as usize).copied().unwrap_or(f32::NEG_INFINITY) } else { f32::NEG_INFINITY };
    let take = k.min(row.len());
    let mut order: Vec<u32> = (0..row.len() as u32).collect();
    order.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
    order.truncate(take);
    let top_logits: Vec<f32> = order.iter().map(|&t| row[t as usize]).collect();
    (lse, chosen_logit, order, top_logits)
}

/// The `(stride, valid)` of `scratch.logits`: f32 rows `lm_head_width` wide, the first `vocab` columns the vocabulary.
pub fn logits_row_stride(cfg: &MuseGlimmerConfig) -> (usize, usize) {
    (cfg.lm_head_width(), cfg.vocab)
}

/// One stream asking [`MuseGlimmerModel::propose_dflash_batch`] for DFlash-2 drafts: its slot, the anchor token (the last
/// committed token, not yet fed) and the drafts wanted, with the sequence's sampler. The draft position is the slot's
/// committed `state.seq_lens[slot]`.
pub struct DflashAsk<'a> {
    pub slot: usize,
    pub anchor: u32,
    pub want: usize,
    pub sampling: &'a gb_sampling::Sampling,
}

/// GPU-resident Muse-Glimmer-1.5-30B text model owning the weights, per-slot state, activation scratch and CUDA stream.
pub struct MuseGlimmerModel {
    pub cfg: MuseGlimmerConfig,
    /// The measured decode `(sk, wk)` plans of this device (from `gb_cuda::rt::sm_count()`).
    pub plans: DecodePlans,
    pub weights: MuseGlimmerWeights,
    pub state: State,
    pub scratch: Scratch,
    /// The DFlash-2 draft (`--draft DIR`, [`super::dflash2`]) joined by [`MuseGlimmerModel::enable_dflash`].
    pub dflash: Option<MuseGlimmerDflash>,
    pub stream: Stream,
    /// Host bytes of the per-step inputs queued on `stream`.
    stage: HostStage,
    /// Logits rows kept on the host for watched slots (`Backend::watch_full_rows`): `(slot, 0)` is the finished prompt's last
    /// row, `(slot, 1 + r)` row `r` of the slot's request in the last step.
    pub host_rows: HostRows,
    /// Batched passes run, by slot count (index `n` = `n` slots in one pass).
    pub batched_passes: [u64; BATCH_MAX_SLOTS + 1],
    /// The capture stream the decode/verify graphs are recorded on (`Stream::new_nonblocking`); `None` when the device
    /// refused to create it, which keeps every pass eager.
    graph_cap: Option<Stream>,
    /// Whether decode/verify passes may capture/replay (on unless `REXL3_GRAPHS=0` and the capture stream exists).
    graphs_on: bool,
    /// Captured trunk graphs and per-shape warm-up/eager markers, keyed by [`MgGraphKey`].
    graphs: HashMap<MgGraphKey, MgGraphSlot>,
    /// Recency order of the resident graphs (oldest first), for bounded eviction at [`MG_GRAPH_LIMIT`].
    graph_lru: Vec<MgGraphKey>,
    /// What the graph cache has done (the engine's `/metrics` reads these through `Backend::graph_counters`).
    graph_counters: gb_engine::GraphCounters,
    /// Pinned host staging block for coalesced async D2H readback of `topk_ids | topk_vals` in one stream sync.
    readback: Option<Block>,
}

/// Whether decode/verify graphs are enabled (`REXL3_GRAPHS=0` turns them off; unset is on).
fn graphs_enabled() -> bool {
    std::env::var("REXL3_GRAPHS").map(|v| v != "0").unwrap_or(true)
}

impl MuseGlimmerModel {
    /// Wrap the loaded target. Settles every allocation made on the legacy default stream (`zeroed_view`) before the first
    /// kernel on the model's blocking stream.
    pub fn new(cfg: MuseGlimmerConfig, weights: MuseGlimmerWeights, state: State, scratch: Scratch) -> Result<Self, CudaError> {
        let stream = Stream::new()?;
        gb_cuda::rt::device_sync()?;
        let host_rows = HostRows::new(state.slots, head_layout(&cfg));
        let graph_cap = Stream::new_nonblocking().ok();
        let graphs_on = graphs_enabled() && graph_cap.is_some();
        let readback_rows = scratch.max_rows.min(MAX_ROWS).max(1);
        let readback = Block::alloc_mapped_host(2 * readback_rows * MAX_CANDIDATES * 4).ok();
        let plans = decode_plans_for_sm(gb_cuda::rt::sm_count());
        Ok(Self {
            cfg,
            plans,
            weights,
            state,
            scratch,
            dflash: None,
            stream,
            stage: HostStage::new(),
            host_rows,
            batched_passes: [0; BATCH_MAX_SLOTS + 1],
            graph_cap,
            graphs_on,
            graphs: HashMap::new(),
            graph_lru: Vec::new(),
            graph_counters: gb_engine::GraphCounters::default(),
            readback,
        })
    }

    /// Whether the trunk graph cache is on for this model.
    pub fn graphs_on(&self) -> bool {
        self.graphs_on
    }

    /// The graph cache's counters as the engine's telemetry (replays, captures, eager windows, failures, evictions, ms).
    pub fn graph_telemetry(&self) -> gb_engine::GraphTelemetry {
        gb_engine::GraphTelemetry::Counted(self.graph_counters)
    }

    /// Join a DFlash-2 draft to the model (`--draft DIR`): the draft embeds its block rows (`[anchor, mask x 15]`) from the
    /// target's own embedding table inside each round's captured graph (raw `embed`, upstream DFlash-2 reads
    /// `get_input_embeddings()` un-normalized), so nothing is precomputed here.
    pub fn enable_dflash(&mut self, draft: crate::draft::Draft) -> Result<(), ModelError> {
        if draft.slots < self.state.slots || draft.max_ctx_rows() < dflash2::ABSORB_ROWS.min(self.piece_cap()) {
            return Err(ModelError::Config(format!(
                "muse_glimmer: the DFlash2 draft has {} slots and absorbs {} rows a call; the model needs {} and {}",
                draft.slots,
                draft.max_ctx_rows(),
                self.state.slots,
                dflash2::ABSORB_ROWS.min(self.piece_cap())
            )));
        }
        self.dflash = Some(MuseGlimmerDflash::new(draft));
        Ok(())
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Restrict the attached DFlash-2 draft's vocabulary head to `ranges` (with optional adaptive fallback).
    pub fn restrict_dflash_vocab(&mut self, ranges: &[(usize, usize)], adaptive_min: Option<f32>) -> Result<usize, ModelError> {
        let Some(d) = self.dflash.as_mut() else {
            return Err(ModelError::Config("muse_glimmer: no DFlash2 draft is attached".into()));
        };
        d.restrict_vocab(&self.weights.lm_head, ranges, adaptive_min)
    }

    /// Rows one device pass runs at most: the scratch's row count (up to [`PREFILL_CHUNK_CAP`], 2048).
    pub fn piece_cap(&self) -> usize {
        self.scratch.max_rows.min(PREFILL_CHUNK_CAP)
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    /// Keep the emitted head rows just computed (row `logits_row` of `scratch.logits`) as entry `1 + req_row` of `slot` for
    /// watched slots.
    pub fn keep_step_rows(&mut self, rows: &[(usize, usize, usize)]) -> Result<(), CudaError> {
        for &(slot, req_row, logits_row) in rows {
            self.host_rows.keep(slot, 1 + req_row, &self.scratch.logits, logits_row, &self.stream)?;
        }
        Ok(())
    }

    /// Keep the last pass's logits row 0 (a prompt's last row) as `slot`'s finished prompt row, when `slot` is watched.
    pub fn keep_prompt_row(&mut self, slot: usize) -> Result<(), CudaError> {
        self.host_rows.keep(slot, 0, &self.scratch.logits, 0, &self.stream)?;
        Ok(())
    }

    /// Drop `slot`'s kept rows (its sequence ended or restarted).
    pub fn forget_rows(&mut self, slot: usize) {
        self.host_rows.forget(slot);
    }

    /// Run one forward pass over `rows` `(slot, pos, token)` triples (at most [`Self::piece_cap`] rows). Every row's KV is
    /// written and, with a draft, every row's tap is absorbed; `all_rows` emits (`candidates` for) every row, otherwise only the
    /// last one. A row's bits depend only on its own `(slot, pos, token)` and its slot's state.
    pub fn forward_rows(
        &mut self,
        rows: &[(usize, usize, u32)],
        candidates: usize,
        all_rows: bool,
    ) -> Result<Vec<RowOutput>, CudaError> {
        self.forward_rows_absorb(rows, candidates, all_rows, true)
    }

    /// [`Self::forward_rows`] with an explicit `absorb_draft` flag: a DFlash-2 prefill chunk that cannot affect the
    /// draft's context window (`absorb_draft == false`) skips the draft absorb entirely (same trunk bits; the caller
    /// guarantees no snapshot or tail row depends on this chunk's tokens).
    pub fn forward_rows_absorb(
        &mut self,
        rows: &[(usize, usize, u32)],
        candidates: usize,
        all_rows: bool,
        absorb_draft: bool,
    ) -> Result<Vec<RowOutput>, CudaError> {
        let n = rows.len();
        if n == 0 || n > self.piece_cap() {
            return Err(CudaError(1));
        }
        for &(slot, pos, _) in rows {
            if slot >= self.state.slots || pos >= self.state.max_ctx || pos >= self.state.max_pages * PAGE_TOKENS {
                return Err(CudaError(1));
            }
        }
        let k_cand = candidates.clamp(1, MAX_CANDIDATES);
        let tok_i32: Vec<i32> = rows.iter().map(|r| r.2 as i32).collect();
        let pos_i32: Vec<i32> = rows.iter().map(|r| r.1 as i32).collect();
        let slot_i32: Vec<i32> = rows.iter().map(|r| r.0 as i32).collect();
        {
            let Self { stage, scratch, stream, .. } = self;
            stage.upload(&mut scratch.token_ids, &tok_i32, stream)?;
            stage.upload(&mut scratch.positions, &pos_i32, stream)?;
            stage.upload(&mut scratch.slot_ids, &slot_i32, stream)?;
        }
        let all_rows = all_rows && n > 1;
        let pending = self.run_pass(n, all_rows, k_cand, absorb_draft);
        // One stream wait covers both the pass and the staged host bytes: `run_pass` only queues the top-k readback (into the
        // pinned block, or nothing when there is none), so `stage.sync` draining the stream makes the bytes readable and frees
        // the stage in the same synchronisation (also on error, so the next call starts clean).
        let synced = self.stage.sync(&self.stream);
        let outputs = pending.and_then(|p| self.finish_pass(p))?;
        synced?;
        // the pass's rows wrote the draft's context: record how far each slot's context ring is valid (only when the absorb
        // actually ran; a skipped early chunk leaves the ring as it was, and a later absorbed chunk jumps the ring forward)
        if self.dflash.is_some() && absorb_draft {
            for &(slot, pos, _) in rows {
                let abs = &mut self.state.dflash_absorbed[slot];
                *abs = (*abs).max(pos + 1);
            }
        }
        // how many rows each slot of this batch ran (for the commit bookkeeping of a restarted sequence)
        self.state.pending_rows.iter_mut().for_each(|p| *p = 0);
        for &(slot, _, _) in rows {
            self.state.pending_rows[slot] += 1;
        }
        Ok(outputs)
    }

    /// Steps 1-5 of one device pass over `rows` rows (the uploaded token ids, positions and slots): the trunk, the head and the
    /// draft absorb. Decode/verify shapes (`rows <= MAX_ROWS`), the power-of-two prefill chunks (`512`, `1024`, `2048`) up to
    /// `piece_cap()` and a full fixed-size prefill chunk (`rows == piece_cap()`) run through the trunk graph cache (first
    /// sighting warm-up, second capture and launch, later replays; a refused capture marks the shape eager); other prefill
    /// chunks run eagerly.
    /// Queues the top-k host readback (into the pinned block when there is one) but does not wait for the stream: the caller
    /// synchronises once and calls [`Self::finish_pass`] for the output rows.
    fn run_pass(&mut self, rows: usize, all_rows: bool, k_cand: usize, absorb_draft: bool) -> Result<PendingPass, CudaError> {
        let has_dflash = self.dflash.is_some();
        let absorb_n = if has_dflash && absorb_draft { rows.min(dflash2::ABSORB_ROWS) } else { 0 };
        let key = MgGraphKey { rows, all_rows, k_cand, has_dflash, absorb_n };
        // Prefill graph slots for every power-of-two FP8 chunk (`512`, `1024`, `2048`) up to `piece_cap()`, plus the full
        // fixed-size prefill chunk (`rows == piece_cap()`, e.g. 2048), in addition to decode/verify shapes: on WSL2/WDDM
        // graphing the chunks the prefill decomposition emits removes per-launch overhead across every prompt length.
        let graphed_prefill = !all_rows
            && ((rows <= self.piece_cap() && matches!(rows, 512 | 1024 | 2048)) || (rows == self.piece_cap() && rows > MAX_ROWS));
        let eligible = self.graphs_on && (rows <= MAX_ROWS || graphed_prefill) && self.graph_cap.is_some();
        let ran = if !eligible {
            self.graph_counters.eager_windows += 1;
            self.run_region(rows, all_rows, k_cand, absorb_draft)
        } else {
            let action = match self.graphs.get(&key) {
                Some(MgGraphSlot::Ready(_)) => MgAction::Replay,
                Some(MgGraphSlot::Eager) => MgAction::Eager,
                Some(MgGraphSlot::Seen) => MgAction::Capture,
                None => MgAction::Warmup,
            };
            match action {
                MgAction::Warmup => {
                    self.graphs.insert(key, MgGraphSlot::Seen);
                    self.graph_counters.eager_windows += 1;
                    self.run_region(rows, all_rows, k_cand, absorb_draft)
                }
                MgAction::Eager => {
                    self.graph_counters.eager_windows += 1;
                    self.run_region(rows, all_rows, k_cand, absorb_draft)
                }
                MgAction::Replay => {
                    self.graph_counters.replays += 1;
                    if let Some(pos) = self.graph_lru.iter().position(|k| *k == key) {
                        let k = self.graph_lru.remove(pos);
                        self.graph_lru.push(k);
                    }
                    let Self { graphs, stream, .. } = self;
                    match graphs.get(&key) {
                        Some(MgGraphSlot::Ready(g)) => g.launch(stream),
                        _ => Err(CudaError(1)),
                    }
                }
                MgAction::Capture => self.capture_one(key, rows, all_rows, k_cand, absorb_draft),
            }
        };
        ran?;
        if let Some(d) = self.dflash.as_mut() {
            d.absorbed += absorb_n as u64;
        }
        let out_rows = if all_rows { rows } else { 1 };
        // One stream synchronisation per pass: both top-k planes are queued as async D2H copies into pinned host memory and
        // the caller's `HostStage::sync` waits for them (its stage copies are on the same stream). Without a pinned block the
        // copies are made after that sync in `finish_pass` (synchronous `download_range`).
        if let Some(rb) = self.readback.as_ref() {
            let nd = out_rows * k_cand;
            let b = nd * 4;
            unsafe {
                self.stream.memcpy_d2h_async(rb.host_ptr_at(0), self.scratch.topk_ids.ptr().cast_const(), b)?;
                self.stream.memcpy_d2h_async(rb.host_ptr_at(b), self.scratch.topk_vals.ptr().cast_const(), b)?;
            }
        }
        Ok(PendingPass { out_rows, k_cand, pinned: self.readback.is_some() })
    }

    /// Build one pass's output rows from its top-k buffers (queued by [`Self::run_pass`]); the stream has already drained.
    fn finish_pass(&self, p: PendingPass) -> Result<Vec<RowOutput>, CudaError> {
        let nd = p.out_rows * p.k_cand;
        let mut ids_host = vec![0i32; nd];
        let mut vals_host = vec![0f32; nd];
        if p.pinned {
            let rb = self.readback.as_ref().ok_or(CudaError(1))?;
            let b = nd * 4;
            unsafe {
                std::ptr::copy_nonoverlapping(rb.host_ptr_at(0) as *const i32, ids_host.as_mut_ptr(), nd);
                std::ptr::copy_nonoverlapping(rb.host_ptr_at(b) as *const f32, vals_host.as_mut_ptr(), nd);
            }
        } else {
            self.scratch.topk_ids.download_range(0, &mut ids_host)?;
            self.scratch.topk_vals.download_range(0, &mut vals_host)?;
        }

        let mut outputs = Vec::with_capacity(p.out_rows);
        for r in 0..p.out_rows {
            let ids = ids_host[r * p.k_cand..(r + 1) * p.k_cand]
                .iter()
                .map(|&id| {
                    // the padded head's tail is `-inf` (scale_softcap): never a candidate; guard a degenerate all-NaN row
                    if id < 0 || id as usize >= self.cfg.vocab {
                        0
                    } else {
                        id as u32
                    }
                })
                .collect();
            let values = vals_host[r * p.k_cand..(r + 1) * p.k_cand].to_vec();
            outputs.push(RowOutput { ids, values });
        }
        Ok(outputs)
    }

    /// Capture a shape's launches on the capture stream, then launch the graph on the model's stream. A sticky device
    /// fault (or a fatal launch while capturing) is returned; any other refusal marks the shape eager, logs it and runs the
    /// same region eagerly on the model's stream.
    fn capture_one(
        &mut self,
        key: MgGraphKey,
        rows: usize,
        all_rows: bool,
        k_cand: usize,
        absorb_draft: bool,
    ) -> Result<(), CudaError> {
        self.make_graph_room()?;
        let t = std::time::Instant::now();
        match self.capture_region(rows, all_rows, k_cand, absorb_draft) {
            Ok(g) => {
                self.graph_counters.captures += 1;
                self.graph_counters.capture_ms += t.elapsed().as_secs_f64() * 1e3;
                g.launch(&self.stream)?;
                self.graphs.insert(key, MgGraphSlot::Ready(g));
                self.graph_lru.push(key);
                Ok(())
            }
            Err(e) => {
                let fatal = match &e {
                    CaptureError::Refused(_) => e.fatal().cloned(),
                    CaptureError::Closure(c) => {
                        if c.is_fatal() {
                            Some(c.clone())
                        } else {
                            None
                        }
                    }
                };
                if let Some(f) = fatal {
                    return Err(f);
                }
                eprintln!(
                    "rexl3 level=warn event=muse_glimmer_graph_capture_failed rows={rows} all_rows={all_rows} k_cand={k_cand} dflash={} {e} (this shape runs eagerly)",
                    key.has_dflash
                );
                self.graph_counters.capture_failures += 1;
                self.graphs.insert(key, MgGraphSlot::Eager);
                self.graph_counters.eager_windows += 1;
                self.run_region(rows, all_rows, k_cand, absorb_draft)
            }
        }
    }

    /// Record the region on the capture stream (the executor's `stream` and the capture stream trade places, as in the Qwen
    /// window graphs); on `Err` nothing was captured and the streams are restored.
    fn capture_region(
        &mut self,
        rows: usize,
        all_rows: bool,
        k_cand: usize,
        absorb_draft: bool,
    ) -> Result<Graph, CaptureError<CudaError>> {
        let Some(mut cap) = self.graph_cap.take() else {
            return Err(CaptureError::Refused(CudaError(-1)));
        };
        std::mem::swap(&mut self.stream, &mut cap);
        let out = match Graph::begin(&self.stream) {
            Ok(c) => {
                let ran = self.run_region(rows, all_rows, k_cand, absorb_draft);
                c.finish(ran)
            }
            Err(e) => Err(CaptureError::Refused(e)),
        };
        std::mem::swap(&mut self.stream, &mut cap);
        self.graph_cap = Some(cap);
        out
    }

    /// Keep the resident graph count under [`MG_GRAPH_LIMIT`]: drop the least recently used (after the stream drains, so a
    /// graph still executing is never destroyed).
    fn make_graph_room(&mut self) -> Result<(), CudaError> {
        let ready = self.graphs.values().filter(|s| matches!(s, MgGraphSlot::Ready(_))).count();
        if ready < MG_GRAPH_LIMIT {
            return Ok(());
        }
        self.stream.sync()?;
        while let Some(key) = self.graph_lru.first().copied() {
            self.graph_lru.remove(0);
            if matches!(self.graphs.get(&key), Some(MgGraphSlot::Ready(_))) {
                self.graphs.remove(&key);
                self.graph_counters.evictions += 1;
                break;
            }
        }
        Ok(())
    }

    /// Steps 1-5 of one device pass: every launch only (no host sync, no allocation), so the same body runs eagerly or is
    /// recorded into a CUDA graph. The readback happens in [`Self::run_pass`].
    fn run_region(&mut self, rows: usize, all_rows: bool, k_cand: usize, absorb_draft: bool) -> Result<(), CudaError> {
        let Self { cfg, plans, weights, state, scratch: s, dflash, stream: st, .. } = self;
        let h = cfg.hidden;
        let eps = cfg.rms_norm_eps as f32;
        let post_eps = cfg.post_norm_eps as f32;
        let has_dflash = dflash.is_some();
        let (q_dim, kv_dim) = (cfg.q_dim(), cfg.kv_dim());

        // 1. Embedding lookup + weightless embed_norm, in place in the residual stream.
        unsafe {
            glue::embed(weights.embed.ptr(), s.token_ids.ptr(), s.residual_bf16.ptr(), rows, h, cfg.vocab, st)?;
            glue::rmsnorm(s.residual_bf16.ptr(), weights.ones_hidden.ptr(), s.residual_bf16.ptr(), rows, h, eps, st)?;
        }

        // 2. The 52 dense layers (13 global NoPE, 39 sliding-window, `L % 4 == 3` is global). The sandwich norms are fused:
        // each layer's post-norm, its residual add and the next norm (the next layer's `input_layernorm`, or `final_norm`
        // after the last layer) are one `mg::postnorm_add_prenorm` per sublayer, so `normed` is ready at the top of every
        // layer past layer 0.
        let (mut gi, mut si) = (0usize, 0usize);
        // Sliding-window layers write+attend in slices of at most ATTN_SLICE_ROWS (256) so the 9-page ring never overwrites a
        // key still inside a row's 2,048-token window. Global layers have no ring and no ordering hazard; they run all rows
        // in one call when the attention split scratch holds them (it is sized for `min(row_cap, ATTN_SLICE_ROWS)`, so a
        // 2,048-row chunk still slices them at 256 — unslicing would need +3 x 260 MiB of VRAM on a 24 GB card).
        let swa_slice_rows = rows.min(ATTN_SLICE_ROWS).max(1);
        let attn_part_rows = (s.attn_part.bytes() / mg::attn_split_scratch_bytes(1, cfg.heads).max(1)).max(1);
        let global_max_pos = state.max_ctx.saturating_sub(1);
        for layer in 0..cfg.layers {
            let lw = &weights.layers[layer];
            let is_swa = cfg.is_sliding(layer);
            let (win, ring, fmt) = (attn_window(cfg, layer), ring_pages(cfg, layer), kv_fmt_for_layer(cfg, layer, state.kv_mode));
            let rotary = rotary_dim(cfg, layer);
            let theta = rope_theta(cfg, layer);
            let is_last = layer + 1 == cfg.layers;

            // 2a. input_layernorm (layer 0; later layers' normed comes from the previous layer's fused add_rmsnorm) -> q, k,
            // v, gate projections.
            if layer == 0 {
                unsafe {
                    glue::rmsnorm(s.residual_bf16.ptr(), lw.input_layernorm.ptr(), s.normed.ptr(), rows, h, eps, st)?;
                }
            }
            linear_pair_bf16(
                &lw.attn.q_proj,
                &lw.attn.gate_proj,
                &s.normed,
                &mut s.q,
                &mut s.gate,
                rows,
                plans.q_gate_plan,
                &mut s.exl3_ws,
                st,
            )?;
            linear_pair_bf16(
                &lw.attn.k_proj,
                &lw.attn.v_proj,
                &s.normed,
                &mut s.k,
                &mut s.v,
                rows,
                Some(plans.kv_plan),
                &mut s.exl3_ws,
                st,
            )?;

            // 2b. Weightless per-head QK-norm + RoPE (sliding layers only; global layers NoPE). q_out -> attn_out, k_out -> a
            // view of `partial` (unused by this family) so the kernel's in/out buffers never alias.
            let k_out = s.partial.subview(0, rows * kv_dim * 2);
            let prep = glue::AttnPrepCfg {
                heads: cfg.heads,
                kv_heads: cfg.kv_heads,
                head_dim: cfg.head_dim,
                rotary_dim: rotary,
                has_gate: false,
                eps,
                theta,
            };
            unsafe {
                glue::attn_prep(
                    &prep,
                    s.q.ptr(),
                    s.k.ptr(),
                    s.positions.ptr(),
                    weights.ones_head.ptr(),
                    weights.ones_head.ptr(),
                    s.attn_out.ptr(),
                    core::ptr::null_mut(),
                    k_out.ptr(),
                    rows,
                    st,
                )?;
            }

            // 2c. KV write into the layer's cache (global paged pool or the 9-page SWA ring), then attention. A sliding-window
            // layer writes+attends in slices of at most ATTN_SLICE_ROWS (256): a 2,048-row prefill chunk takes eight slices
            // and never overwrites a ring key inside a row's sliding window. A global layer writes every row once (no ring)
            // and attends in one call when the split scratch holds all rows, else in `attn_part_rows` slices, with `max_pos`
            // bounded by the slot's `max_ctx - 1` (constant, so graph-safe) to trim idle slices off the split grid.
            // Decode/verify o_proj on a pre-rotated input: attention writes the fp16 rotate-in of its gated output
            // straight into the EXL3 workspace's first bytes (`attn_decode_rot_in` = the split pass + the fused
            // `attn_reduce_rot_in` kernel), and `forward_pre` runs `o_proj` on that workspace with the plan
            // `linear_bf16_planned` would use, so no bf16 attention output and no separate rotate-in launch.
            let o_proj = &lw.attn.o_proj;
            let o_plan = plans.o_proj_plan(o_proj.bits);
            let o_pre = if rows <= PRE_ROT_MAX_ROWS
                && o_proj.k2() % 2 == 0
                && o_proj.k == q_dim
                && o_proj.suh().bytes() >= cfg.heads * cfg.head_dim * 2
            {
                let sk = if (o_plan.0, o_plan.1) == (0, 0) { o_proj.plan().map_or(0, |p| p.0) } else { o_plan.0 };
                let need =
                    if sk > 0 { gb_cuda::exl3_split::forward_pre_workspace_bytes(rows, o_proj.k, o_proj.n, sk) } else { 0 };
                if need > 0 && need <= s.exl3_ws.bytes() {
                    Some(o_plan)
                } else {
                    None
                }
            } else {
                None
            };
            let idx = if is_swa {
                let x = si;
                si += 1;
                x
            } else {
                let x = gi;
                gi += 1;
                x
            };
            if is_swa {
                for r0 in (0..rows).step_by(swa_slice_rows) {
                    let n = swa_slice_rows.min(rows - r0);
                    let k_s = s.partial.subview(r0 * kv_dim * 2, n * kv_dim * 2);
                    let v_s = s.v.subview(r0 * kv_dim * 2, n * kv_dim * 2);
                    let slots_s = s.slot_ids.subview(r0 * 4, n * 4);
                    let pos_s = s.positions.subview(r0 * 4, n * 4);
                    let q_in_s = s.attn_out.subview(r0 * q_dim * 2, n * q_dim * 2);
                    let gate_s = s.gate.subview(r0 * q_dim * 2, n * q_dim * 2);
                    mg::kv_write(
                        &k_s,
                        &v_s,
                        &slots_s,
                        &pos_s,
                        &state.swa_block_table,
                        &mut state.swa_k[idx],
                        &mut state.swa_v[idx],
                        n,
                        cfg.kv_heads,
                        state.max_pages,
                        fmt,
                        ring,
                        st,
                    )?;
                    if o_pre.is_some() {
                        let mut xh_s = s.exl3_ws.subview(r0 * q_dim * 2, n * q_dim * 2);
                        mg::attn_decode_rot_in(
                            &q_in_s,
                            Some(&gate_s),
                            o_proj.suh(),
                            &slots_s,
                            &pos_s,
                            &state.swa_block_table,
                            &state.swa_k[idx],
                            &state.swa_v[idx],
                            &mut s.attn_part,
                            &mut xh_s,
                            n,
                            cfg.heads,
                            cfg.kv_heads,
                            win,
                            ring,
                            fmt,
                            state.max_pages,
                            cfg.attn_scale(),
                            st,
                        )?;
                    } else {
                        let mut q_out_s = s.q.subview(r0 * q_dim * 2, n * q_dim * 2);
                        mg::attn_decode(
                            &q_in_s,
                            Some(&gate_s),
                            &slots_s,
                            &pos_s,
                            &state.swa_block_table,
                            &state.swa_k[idx],
                            &state.swa_v[idx],
                            &mut s.attn_part,
                            &mut q_out_s,
                            n,
                            cfg.heads,
                            cfg.kv_heads,
                            win,
                            ring,
                            fmt,
                            state.max_pages,
                            cfg.attn_scale(),
                            st,
                        )?;
                    }
                }
            } else {
                {
                    let k_s = s.partial.subview(0, rows * kv_dim * 2);
                    let v_s = s.v.subview(0, rows * kv_dim * 2);
                    mg::kv_write(
                        &k_s,
                        &v_s,
                        &s.slot_ids,
                        &s.positions,
                        &state.global_block_table,
                        &mut state.global_k[idx],
                        &mut state.global_v[idx],
                        rows,
                        cfg.kv_heads,
                        state.max_pages,
                        fmt,
                        ring,
                        st,
                    )?;
                }
                let global_slice_rows = rows.min(attn_part_rows).max(1);
                for r0 in (0..rows).step_by(global_slice_rows) {
                    let n = global_slice_rows.min(rows - r0);
                    let slots_s = s.slot_ids.subview(r0 * 4, n * 4);
                    let pos_s = s.positions.subview(r0 * 4, n * 4);
                    let q_in_s = s.attn_out.subview(r0 * q_dim * 2, n * q_dim * 2);
                    let gate_s = s.gate.subview(r0 * q_dim * 2, n * q_dim * 2);
                    if o_pre.is_some() {
                        let mut xh_s = s.exl3_ws.subview(r0 * q_dim * 2, n * q_dim * 2);
                        mg::attn_decode_rot_in(
                            &q_in_s,
                            Some(&gate_s),
                            o_proj.suh(),
                            &slots_s,
                            &pos_s,
                            &state.global_block_table,
                            &state.global_k[idx],
                            &state.global_v[idx],
                            &mut s.attn_part,
                            &mut xh_s,
                            n,
                            cfg.heads,
                            cfg.kv_heads,
                            win,
                            ring,
                            fmt,
                            state.max_pages,
                            cfg.attn_scale(),
                            st,
                        )?;
                    } else {
                        let mut q_out_s = s.q.subview(r0 * q_dim * 2, n * q_dim * 2);
                        mg::attn_decode_bounded(
                            &q_in_s,
                            Some(&gate_s),
                            &slots_s,
                            &pos_s,
                            &state.global_block_table,
                            &state.global_k[idx],
                            &state.global_v[idx],
                            &mut s.attn_part,
                            &mut q_out_s,
                            n,
                            cfg.heads,
                            cfg.kv_heads,
                            win,
                            ring,
                            fmt,
                            state.max_pages,
                            cfg.attn_scale(),
                            global_max_pos,
                            st,
                        )?;
                    }
                }
            }

            // 2d. o_proj -> fused post_attention_layernorm + residual add + pre_feedforward_layernorm. The decode/verify
            // path consumes the pre-rotated fp16 `xh` attention wrote into the workspace (`forward_pre`, same plan).
            if let Some((osk, owk)) = o_pre {
                gb_cuda::exl3_split::forward_pre(&lw.attn.o_proj, &mut s.o_out, rows, Dtype::BF16, osk, owk, &s.exl3_ws, st)?;
            } else {
                linear_bf16_planned(&lw.attn.o_proj, &s.q, &mut s.o_out, rows, Some(o_plan), &mut s.exl3_ws, st)?;
            }
            unsafe {
                mg::postnorm_add_prenorm(
                    &s.o_out,
                    &lw.post_attention_layernorm,
                    &mut s.residual_bf16,
                    &lw.pre_feedforward_layernorm,
                    &mut s.normed,
                    rows,
                    h,
                    post_eps,
                    eps,
                    st,
                )?;
            }

            // 2e. SwiGLU MLP -> post_feedforward_layernorm -> fused residual add + next norm. On the decode/verify path
            // the SwiGLU output is rotated straight into the EXL3 workspace (`swiglu_rot_in`) and `down_proj` finishes on
            // that pre-rotated input (`forward_pre`), so the bf16 activation intermediate never hits DRAM.
            linear_pair_bf16(
                &lw.mlp.gate_proj,
                &lw.mlp.up_proj,
                &s.normed,
                &mut s.mlp_gate,
                &mut s.mlp_up,
                rows,
                plans.gate_up_plan,
                &mut s.exl3_ws,
                st,
            )?;
            let down = &lw.mlp.down_proj;
            let pre_plan = if rows <= PRE_ROT_MAX_ROWS && down.k2() % 2 == 0 && down.k % 128 == 0 && cfg.intermediate == down.k {
                match plans.down_plan(down.bits) {
                    (0, 0) => down.plan().ok(),
                    p => Some(p),
                }
                .filter(|&(sk, _)| {
                    gb_cuda::exl3_split::forward_pre_workspace_bytes(rows, down.k, down.n, sk) <= s.exl3_ws.bytes()
                })
            } else {
                None
            };
            if let Some((dsk, dwk)) = pre_plan {
                unsafe {
                    mg::swiglu_rot_in(&s.mlp_gate, &s.mlp_up, down.suh(), &mut s.exl3_ws, rows, cfg.intermediate, st)?;
                }
                gb_cuda::exl3_split::forward_pre(down, &mut s.mlp_down, rows, Dtype::BF16, dsk, dwk, &s.exl3_ws, st)?;
            } else if gb_cuda::exl3_linear::prefill_fp8_ok()
                && rows >= gb_cuda::exl3_linear::prefill_fp8_min_rows()
                && down.k2() % 2 == 0
                && down.k % 128 == 0
                && down.n % 128 == 0
                && down.k <= gb_cuda::exl3_linear::MAX_FP8_K
                && cfg.intermediate == down.k
            {
                // E4M3 prefill: the SwiGLU, the EXL3 input rotation and the E4M3 row quantization fold into one kernel,
                // so neither the `[rows, intermediate]` bf16 activation nor the rotated fp16 input hits DRAM.
                down.forward_prefill_pinned_fp8_swiglu(
                    &s.mlp_gate,
                    &s.mlp_up,
                    &mut s.mlp_down,
                    rows,
                    Dtype::BF16,
                    &mut s.exl3_ws,
                    st,
                )?;
            } else {
                unsafe {
                    glue::swiglu(s.mlp_gate.ptr(), s.mlp_up.ptr(), s.mlp_act.ptr(), rows * cfg.intermediate, st)?;
                }
                linear_bf16(down, &s.mlp_act, &mut s.mlp_down, rows, &mut s.exl3_ws, st)?;
            }
            if !is_last {
                unsafe {
                    mg::postnorm_add_prenorm(
                        &s.mlp_down,
                        &lw.post_feedforward_layernorm,
                        &mut s.residual_bf16,
                        &weights.layers[layer + 1].input_layernorm,
                        &mut s.normed,
                        rows,
                        h,
                        post_eps,
                        eps,
                        st,
                    )?;
                }
            } else if all_rows || rows == 1 {
                // Fuses the last layer's residual add with `final_norm` over every emitted row.
                unsafe {
                    mg::postnorm_add_prenorm(
                        &s.mlp_down,
                        &lw.post_feedforward_layernorm,
                        &mut s.residual_bf16,
                        &weights.final_norm,
                        &mut s.normed,
                        rows,
                        h,
                        post_eps,
                        eps,
                        st,
                    )?;
                }
            } else {
                // A prefill emitting only the last row: finish the residual over all rows, then `final_norm` on that row.
                unsafe {
                    glue::rmsnorm(
                        s.mlp_down.ptr(),
                        lw.post_feedforward_layernorm.ptr(),
                        s.mlp_down.ptr(),
                        rows,
                        h,
                        post_eps,
                        st,
                    )?;
                    glue::add(s.residual_bf16.ptr(), s.mlp_down.ptr(), s.residual_bf16.ptr(), rows * h, st)?;
                    let last = (rows - 1) * h * 2;
                    glue::rmsnorm(s.residual_bf16.ptr_at(last), weights.final_norm.ptr(), s.normed.ptr(), 1, h, eps, st)?;
                }
            }

            // 2f. DFlash-2 tap: the completed layer's residual stream, strided into `[row, tap, hidden]`.
            if has_dflash {
                if let Some(tap) = dflash2::tap_of(layer) {
                    unsafe {
                        glue::copy_rows(s.residual_bf16.ptr(), h, s.tap_hiddens.ptr_at(tap * h * 2), TAPS * h, rows, h, st)?;
                    }
                }
            }
        }
        debug_assert_eq!((gi, si), (cfg.full_attention_layers().len(), cfg.sliding_window_layers().len()));

        // 3-4. `normed` already holds the final-norm output of the emitted rows (fused into the last layer's residual add);
        // run the LM head over them and the softcap.
        let out_rows = if all_rows { rows } else { 1 };
        let final_out = s.normed.subview(0, out_rows * h * 2);
        weights.lm_head.forward_any(&final_out, &mut s.logits, out_rows, Dtype::BF16, Dtype::F32, &mut s.exl3_ws, st)?;
        let padded_v = cfg.lm_head_width();
        mg::scale_softcap(&mut s.logits, out_rows, padded_v, cfg.vocab, cfg.output_multiplier_f32(), cfg.softcap_f32(), st)?;

        // 5. Top-k of the emitted rows (the EXL3 workspace doubles as the top-k workspace; it is ≥ 1 MiB and the top-k needs
        // at most 512 KiB at 128 rows).
        let ws_need = gb_cuda::nemotron_glue::topk_workspace_bytes(out_rows, padded_v, k_cand);
        if s.exl3_ws.bytes() < ws_need {
            return Err(CudaError(1));
        }
        gb_cuda::nemotron_glue::topk_f32(
            &s.logits,
            out_rows,
            padded_v,
            k_cand,
            &mut s.exl3_ws,
            &mut s.topk_ids,
            &mut s.topk_vals,
            st,
        )?;

        // The draft's context K/V of this pass's last rows (their taps are all in `tap_hiddens` now). A prefill chunk that
        // cannot lie in the draft's 2,048-token window (and ends at no snapshot point) skips the absorb: `absorb_draft ==
        // false`, so the same trunk bits with none of the draft's fc/k/v cost.
        if absorb_draft {
            if let Some(d) = dflash.as_mut() {
                let n = rows.min(dflash2::ABSORB_ROWS);
                let r0 = rows - n;
                let tap_row = TAPS * h * 2;
                let taps = s.tap_hiddens.subview(r0 * tap_row, n * tap_row);
                let pos = s.positions.subview(r0 * 4, n * 4);
                let slots = s.slot_ids.subview(r0 * 4, n * 4);
                d.draft.absorb_device(&taps, &pos, &slots, n, st).map_err(|e| {
                    eprintln!("muse_glimmer: DFlash2 absorb of {n} rows: {e}");
                    CudaError(1)
                })?;
            }
        }
        Ok(())
    }

    /// The `prompt_logprobs` records of the rows of the pass that just ran with every row emitting: the softcapped logits are
    /// still in `scratch.logits`. Each row is reduced on the host to its log-sum-exp, the logit of `chosen[r]` and its top `k`
    /// ([`row_record`]); returns the last row's logits (the `vocab` valid columns) when `last`.
    pub fn pass_row_records(
        &mut self,
        chosen: &[i32],
        out: &mut gb_engine::score::RowRecords,
        last: bool,
    ) -> Result<Option<Vec<f32>>, CudaError> {
        let rows = chosen.len();
        let k = out.k;
        let (stride, valid) = logits_row_stride(&self.cfg);
        if rows == 0 || rows > self.scratch.max_rows || k == 0 || k > valid {
            return Err(CudaError(1));
        }
        self.stream.sync()?;
        let mut last_row = None;
        let mut buf = vec![0f32; stride];
        for (r, &pick) in chosen.iter().enumerate() {
            self.scratch.logits.download_range(r * stride * 4, &mut buf)?;
            let (lse, chosen_logit, top_ids, top_logits) = row_record(&buf[..valid], pick, k);
            out.lse.push(lse);
            out.chosen.push(chosen_logit);
            out.top_ids.extend(top_ids);
            out.top_logits.extend(top_logits);
            if last && r + 1 == rows {
                last_row = Some(buf[..valid].to_vec());
            }
        }
        Ok(last_row)
    }

    pub fn commit(&mut self, slot: usize, keep: usize) {
        if slot < self.state.slots {
            self.state.seq_lens[slot] = self.state.seq_lens[slot].saturating_add(keep);
            self.state.pending_rows[slot] = 0;
        }
    }

    pub fn release(&mut self, slot: usize) {
        if slot < self.state.slots {
            let _ = self.state.clear_slot(slot, &self.cfg, &self.stream);
        }
        self.host_rows.forget(slot);
    }

    /// Whether `slot` may draft for a stream whose context ends at `slot`'s committed length (`seq_lens[slot]`): the draft
    /// is attached, the slot is valid, and the draft ring has absorbed at least that much context (`dflash_absorbed >=
    /// seq_lens`). A stream whose ring lags its committed context is left to its own drafter.
    pub fn dflash_ready(&self, slot: usize) -> bool {
        if self.dflash.is_none() || slot >= self.state.slots {
            return false;
        }
        self.state.dflash_absorbed[slot] >= self.state.seq_lens[slot]
    }

    /// The most streams one batched DFlash-2 round drafts (`Draft::max_seqs`: `8` for the 16-row block, fewer when fewer
    /// slots are allocated). Batched callers chunk asks by this.
    pub fn dflash_max_seqs(&self) -> usize {
        self.dflash.as_ref().map_or(1, |d| d.draft.max_seqs.max(1))
    }

    /// Draft up to `max_drafts` tokens for `slot` with the DFlash-2 draft, after `last_token` at position `seq_len` (the slot's
    /// committed length). Refused (`None`) without a draft or when the draft's ring does not hold the slot's committed context.
    pub fn propose_dflash(
        &mut self,
        slot: usize,
        last_token: u32,
        max_drafts: usize,
        sampling: &gb_sampling::Sampling,
    ) -> Result<Option<Vec<u32>>, ModelError> {
        if slot >= self.state.slots || max_drafts == 0 {
            return Ok(None);
        }
        let ask = DflashAsk { slot, anchor: last_token, want: max_drafts, sampling };
        let mut out = self.propose_dflash_batch(&[ask])?;
        Ok(out.pop().flatten().map(|p| p.tokens))
    }

    /// Draft for every eligible stream of `asks` in one batched DFlash-2 round per `Draft::max_seqs` slice (one
    /// `Draft::propose_batch_scored` call for all streams in the slice, sharing every read of the draft's layers, head and
    /// selector). Returns one entry per ask in request order: `None` for an invalid slot, zero `want`, or a stream whose
    /// draft ring does not cover its committed context (`dflash_absorbed < seq_lens`); eligible streams are batched
    /// together. Each eligible stream keeps its exact `slot`, `anchor`, `p = seq_lens[slot]`, `want`, sampler and adaptive
    /// vocabulary coverage, so its picks are bit-identical to drafting it alone; a draft only decides how many rows a
    /// verify window carries.
    pub fn propose_dflash_batch(&mut self, asks: &[DflashAsk<'_>]) -> Result<Vec<Option<Picked>>, ModelError> {
        let n = asks.len();
        let mut out: Vec<Option<Picked>> = vec![None; n];
        if self.dflash.is_none() {
            return Ok(out);
        }
        let eligible: Vec<usize> = (0..n).filter(|&i| asks[i].want > 0 && self.dflash_ready(asks[i].slot)).collect();
        if eligible.is_empty() {
            return Ok(out);
        }
        let max_seqs = self.dflash_max_seqs();
        for chunk in eligible.chunks(max_seqs) {
            let reqs: Vec<dflash2::DraftAsk<'_>> = chunk
                .iter()
                .map(|&i| {
                    let a = &asks[i];
                    dflash2::DraftAsk {
                        slot: a.slot,
                        p: self.state.seq_lens[a.slot],
                        anchor: a.anchor,
                        want: a.want,
                        sampling: a.sampling,
                    }
                })
                .collect();
            let Self { cfg, weights, dflash, stream, .. } = self;
            let d = dflash.as_mut().expect("checked above");
            let picked = d.propose_batch(cfg, &weights.embed, &weights.lm_head, &reqs, stream)?;
            for (&i, p) in chunk.iter().zip(picked) {
                out[i] = Some(p);
            }
        }
        Ok(out)
    }

    pub fn quiesce(&mut self) -> Result<(), CudaError> {
        self.stage.sync(&self.stream)
    }
}

/// Decode `(sk, wk)` launch plans measured on the 48-SM GB10 at `m = 15` that beat `plan_for` on this family's shapes
/// (`(0, 0)` keeps `plan_for`): `q_proj` / `attn.gate_proj` `(6656, 4096)` -> `(4, 4)` and `k_proj` / `attn.v_proj`
/// `(6656, 256)` -> `(26, 4)`. `down_proj`'s plan depends on its width: see [`muse_decode_plan_bits`].
pub(crate) fn muse_decode_plan(k: usize, n: usize) -> (usize, usize) {
    match (k, n) {
        (6656, 4096) => Q_DECODE_PLAN,
        (6656, 256) => KV_DECODE_PLAN,
        _ => (0, 0),
    }
}

/// The width-aware decode plan: [`muse_decode_plan`]'s shapes plus `down_proj` `(19968, 6656)` (5-bit
/// [`DOWN_DECODE_PLAN_5B`] `(2, 4)`, 4-bit [`DOWN_DECODE_PLAN_4B`] `(4, 4)`, from the same GB10 `m = 15` sweep). The plan is
/// fixed per `(shape, bits)`, so a layer keeps the same bits at every row count.
pub(crate) fn muse_decode_plan_bits(k: usize, n: usize, bits: usize) -> (usize, usize) {
    match (k, n, bits) {
        (19968, 6656, 5) => DOWN_DECODE_PLAN_5B,
        (19968, 6656, 4) => DOWN_DECODE_PLAN_4B,
        _ => muse_decode_plan(k, n),
    }
}

/// One trunk linear of `rows` rows, BF16 -> BF16: the decode arm (`forward_any`, row invariant, with the family's
/// `muse_decode_plan_bits` where it has one, or the explicit `plan` override when given) for `rows <= MAX_ROWS`, and above
/// it the pinned prefill arm — the E4M3 tensor-core FP8 arm when the device takes it and the chunk is at least
/// `prefill_fp8_min_rows()` (512), else the exact fp16 pinned arm.
#[allow(clippy::too_many_arguments)]
fn linear_bf16_planned(
    w: &Exl3Weights,
    x: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    plan: Option<(usize, usize)>,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows <= MAX_ROWS {
        let (sk, wk) = plan.unwrap_or_else(|| muse_decode_plan_bits(w.k, w.n, w.bits));
        if (sk, wk) != (0, 0) && w.k2() % 2 == 0 {
            return w.forward_planned(x, y, rows, Dtype::BF16, Dtype::BF16, sk, wk, ws, st);
        }
        w.forward_any(x, y, rows, Dtype::BF16, Dtype::BF16, ws, st)
    } else if gb_cuda::exl3_linear::prefill_fp8_ok()
        && rows >= gb_cuda::exl3_linear::prefill_fp8_min_rows()
        && w.k % 128 == 0
        && w.n % 128 == 0
        && w.k <= gb_cuda::exl3_linear::MAX_FP8_K
    {
        w.forward_prefill_pinned_fp8(x, y, rows, Dtype::BF16, ws, st)
    } else {
        w.forward_prefill_pinned_any(x, y, rows, Dtype::BF16, ws, st)
    }
}

/// One trunk linear of `rows` rows with the family's default `muse_decode_plan_bits` plan.
fn linear_bf16(w: &Exl3Weights, x: &DevBuf, y: &mut DevBuf, rows: usize, ws: &mut DevBuf, st: &Stream) -> Result<(), CudaError> {
    linear_bf16_planned(w, x, y, rows, None, ws, st)
}

/// Two trunk linears of `rows` rows sharing one input, BF16 -> BF16 (`mlp.gate_proj` + `mlp.up_proj`, `q_proj` +
/// `attn.gate_proj`, `k_proj` + `attn.v_proj`). Decode/verify passes up to [`gb_cuda::exl3_split::BATCH_MAX_ROWS`] rows where
/// both layers share shape, bits and codebook run through `gb_cuda::exl3_split::forward_batch_plan` at `plan` when it is
/// `Some((sk, wk))` with `sk > 0` (`q+gate` `(4, 4)` and `k+v` `(26, 4)` on the GB10, `gate+up` `(1, 4)` (in-kernel finish)
/// and `k+v` `(52, 4)` on a wide GPU), else through `gb_cuda::exl3_split::forward_batch` as one grouped launch at each layer's own
/// `plan_for` plan: one rotation launch for both inputs and one finish launch, bit-exact against the single-layer decode
/// kernel at each layer's plan. Everything else (prefill, mismatched layers, wider rows, short workspace) falls back to the
/// two [`linear_bf16`] calls, which keep the family's `muse_decode_plan_bits` override where it has one.
#[allow(clippy::too_many_arguments)]
fn linear_pair_bf16(
    w0: &Exl3Weights,
    w1: &Exl3Weights,
    x: &DevBuf,
    y0: &mut DevBuf,
    y1: &mut DevBuf,
    rows: usize,
    plan: Option<(usize, usize)>,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    let eligible = rows > 0
        && rows <= gb_cuda::exl3_split::BATCH_MAX_ROWS
        && w0.k == w1.k
        && w0.n == w1.n
        && w0.bits == w1.bits
        && w0.codebook == w1.codebook
        && w0.k2() % 2 == 0
        && w1.k2() % 2 == 0;
    if eligible {
        let (sk, wk) = plan.unwrap_or((0, 0));
        if (sk, wk) != (0, 0) {
            if gb_cuda::exl3_split::batch_workspace_bytes_planned(&[w0, w1], rows, sk) <= ws.bytes() {
                let mut ys: [&mut DevBuf; 2] = [y0, y1];
                return gb_cuda::exl3_split::forward_batch_plan(
                    &[w0, w1],
                    &[x, x],
                    &mut ys,
                    rows,
                    Dtype::BF16,
                    Dtype::BF16,
                    sk,
                    wk,
                    ws,
                    st,
                );
            }
        } else if gb_cuda::exl3_split::batch_workspace_bytes(&[w0, w1], rows) <= ws.bytes() {
            let mut ys: [&mut DevBuf; 2] = [y0, y1];
            return gb_cuda::exl3_split::forward_batch(&[w0, w1], &[x, x], &mut ys, rows, Dtype::BF16, Dtype::BF16, true, ws, st);
        }
    }
    linear_bf16(w0, x, y0, rows, ws, st)?;
    linear_bf16(w1, x, y1, rows, ws, st)
}

/// Whether a layer is a global NoPE attention layer (`L % 4 == 3`).
pub fn is_global_layer(layer: usize) -> bool {
    config::LayerType::of_layer(layer) == config::LayerType::FullAttention
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::*;

    #[test]
    fn the_per_layer_kernel_arguments_follow_the_three_to_one_schedule() {
        let c = real();
        assert_eq!((c.layers, c.global_nope_layers().len(), c.sliding_window_layers().len()), (52, 13, 39));
        for layer in 0..c.layers {
            let sliding = !is_global_layer(layer);
            assert_eq!(c.is_sliding(layer), sliding, "layer {layer}");
            assert_eq!(attn_window(&c, layer), if sliding { SLIDING_WINDOW } else { 0 }, "layer {layer}");
            assert_eq!(rotary_dim(&c, layer), if sliding { 128 } else { 0 }, "layer {layer}");
            assert_eq!(ring_pages(&c, layer), if sliding { SWA_RING_PAGES } else { 0 }, "layer {layer}");
            assert_eq!(
                kv_fmt_for_layer(&c, layer, super::super::alloc::KvMode::Q4),
                if sliding { KvFmt::Bf16 } else { KvFmt::Q4 },
                "layer {layer}"
            );
            assert_eq!(rope_theta(&c, layer), if sliding { 500_000.0 } else { 0.0 }, "layer {layer}");
        }
        // the runtime window is the upstream 2,048-token window the ring holds
        assert_eq!(SLIDING_WINDOW, 2048);
        assert_eq!(attn_window(&c, 0), 2_048);
        assert_eq!(attn_window(&c, 0), c.sliding_window);
        assert!(SWA_RING_PAGES * PAGE_TOKENS >= SLIDING_WINDOW + ATTN_SLICE_ROWS);
    }

    #[test]
    fn the_head_layout_is_f32_at_the_padded_width_with_the_real_vocabulary() {
        let c = real();
        let l = head_layout(&c);
        assert_eq!(l.dtype, RowDtype::F32);
        assert_eq!((l.stride, l.valid), (202_112, 202_048));
        assert_eq!(logits_row_stride(&c), (202_112, 202_048));
        assert_eq!(l.row_bytes(), 202_112 * 4);
    }

    #[test]
    fn a_row_record_matches_the_shared_readout_reduction() {
        let row = vec![-1.0f32, 3.0, 3.0, 0.5, f32::NEG_INFINITY, -2.0];
        let (lse, chosen, ids, vals) = row_record(&row, 2, 3);
        // top 3: id 1 (3.0, lower id on the tie), id 2 (3.0), id 3 (0.5)
        assert_eq!(ids, vec![1, 2, 3]);
        assert_eq!(vals, vec![3.0, 3.0, 0.5]);
        assert_eq!(chosen, 3.0);
        // vs RowRecords::from_rows
        let out = gb_engine::score::RowRecords::from_rows(&[row.clone()], &[0, 2]);
        let _ = out.rows();
        assert!((out.lse[0] - lse).abs() <= 1e-6, "{} vs {lse}", out.lse[0]);
        assert_eq!(out.chosen[0], chosen);
        assert_eq!(out.top_ids[..3], ids[..]);
        assert_eq!(out.top_logits[..3], vals[..]);
        // chosen -1 (the prompt's last row) has no logit
        let (_, none, _, _) = row_record(&row, -1, 2);
        assert_eq!(none, f32::NEG_INFINITY);
        // k larger than the row is clamped
        let (_, _, ids, _) = row_record(&row[..2], 1, 8);
        assert_eq!(ids.len(), 2);
    }

    #[test]
    fn the_graph_cache_holds_every_concurrent_decode_shape_without_eviction() {
        assert_eq!(MG_GRAPH_LIMIT, 128);
        // A decode/verify pass over at most MAX_ROWS rows with a draft absorbs every row (absorb_n == rows is redundant
        // with rows), while a prefill chunk that skips the absorb keeps absorb_n == 0 and a different key.
        let decode = MgGraphKey { rows: 48, all_rows: true, k_cand: 16, has_dflash: true, absorb_n: 48 };
        let prefill_skipped = MgGraphKey { rows: 48, all_rows: false, k_cand: 1, has_dflash: true, absorb_n: 0 };
        assert_ne!(decode, prefill_skipped);
        // Every total-row shape a C=1..4 round can produce (1..=64 rows at k <= 15) fits alongside the graph cache's
        // other shapes well inside the limit.
        let rows: std::collections::BTreeSet<usize> = (1..=4usize).flat_map(|c| c..=c * (1 + 15)).collect();
        assert_eq!(rows.len(), 64);
        assert!(rows.len() < MG_GRAPH_LIMIT, "{} decode row shapes fit in {MG_GRAPH_LIMIT}", rows.len());
    }

    #[test]
    fn the_batch_cap_and_taps_are_the_alloc_caps() {
        assert_eq!(TAPS, 5);
        assert_eq!(BATCH_MAX_SLOTS, MAX_ROWS);
        assert_eq!(dflash2::TAP_LAYERS, DFLASH2_TAP_LAYERS);
        assert!(SWA_RING_PAGES * PAGE_TOKENS >= SLIDING_WINDOW + MAX_ROWS);
    }

    #[test]
    fn the_decode_plans_are_the_measured_gb10_m15_plans() {
        // k_proj/v_proj (6,656 -> 256): (26, 4), kt = 416 = 4 tiles x (26 x 4); 52 CTAs on the 48-SM GB10
        assert_eq!(muse_decode_plan(6656, 256), (26, 4));
        let (sk, wk) = muse_decode_plan(6656, 256);
        assert_eq!((6656 / 16) % (sk * wk), 0);
        assert_eq!((6656 / 16) / (sk * wk), 4);
        assert_eq!(sk * 2, 52);
        // q_proj/attn.gate_proj (6,656 -> 4,096): (4, 4), kt = 416 = 26 tiles x (4 x 4)
        assert_eq!(muse_decode_plan(6656, 4096), (4, 4));
        let (sk, wk) = muse_decode_plan(6656, 4096);
        assert_eq!((6656 / 16) % (sk * wk), 0);
        assert_eq!((6656 / 16) / (sk * wk), 26);
        assert_eq!((4096 / 128) * sk, 128);
        // down_proj (19,968 -> 6,656) is width-dependent: 5-bit (2, 4) (104 CTAs, one wave), 4-bit (4, 4)
        assert_eq!(muse_decode_plan_bits(19968, 6656, 5), (2, 4));
        assert_eq!(muse_decode_plan_bits(19968, 6656, 4), (4, 4));
        for bits in [4usize, 5] {
            let (sk, wk) = muse_decode_plan_bits(19968, 6656, bits);
            assert_eq!((19968 / 16) % (sk * wk), 0);
            assert!((19968 / 16) / (sk * wk) >= 8);
        }
        // 6-bit down_proj keeps plan_for
        assert_eq!(muse_decode_plan_bits(19968, 6656, 6), (0, 0));
        // the width-independent lookup covers only q/gate and k/v; down_proj is width-dependent
        assert_eq!(muse_decode_plan(19968, 6656), (0, 0));
        assert_eq!(muse_decode_plan(4096, 6656), (0, 0));
        assert_eq!(muse_decode_plan(6656, 19968), (0, 0));
        assert_eq!(muse_decode_plan(6656, 202112), (0, 0));
        assert_eq!(muse_decode_plan_bits(6656, 4096, 4), (4, 4));
        assert_eq!(muse_decode_plan_bits(6656, 256, 4), (26, 4));
    }
}
