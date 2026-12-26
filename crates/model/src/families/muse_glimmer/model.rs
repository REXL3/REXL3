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
//!      records in the 12-page ring, `ring_pages = 12`);
//!    * `gb_cuda::muse_glimmer::attn_decode` (`attn_decode_bounded` with `max_pos = max_ctx - 1` on the global layers) with
//!      the attention gate (`gate_proj`), `scale = cfg.attn_scale()`,
//!      `window = SLIDING_WINDOW` on the sliding layers (the 2,048-token window the 3,072-token ring is built for; `0` = full
//!      causal on the global NoPE layers), `ring_pages = 12` on the sliding layers;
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
    MAX_CANDIDATES, MAX_ROWS, PREFILL_CHUNK_CAP, Q_DECODE_PLAN, SWA_RING_PAGES, SWA_SLICE_ROWS,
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

// The prefill absorb takes the LAST min(rows, ABSORB_ROWS) rows of a chunk (the draft's ring is a 2,048-token window),
// so the invariant is that one absorb covers the whole sliding window, and that a chunk is a whole number of slices.
const _: () = assert!(dflash2::ABSORB_ROWS >= SLIDING_WINDOW);
const _: () = assert!(PREFILL_CHUNK_CAP % ATTN_SLICE_ROWS == 0);

/// DFlash-2 taps captured per row (`DFLASH2_TAP_LAYERS.len()`).
pub const TAPS: usize = DFLASH2_TAP_LAYERS.len();
/// Slots one row batch may carry (`MAX_ROWS`): a verify or combined decode pass reads at most the scratch's rows.
pub const BATCH_MAX_SLOTS: usize = MAX_ROWS;
// The pre-rotated arms (`forward_pre`) now run the multi-pass NT=2..4 kernel on a plain row-major rotated input
// (`linear_kernel<..., FRAG=false>`), so they decode each weight tile once up to 64 rows like the fragment-order path.
const PRE_ROT_MAX_ROWS: usize = 64;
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
    emit: bool,
    /// A draft-tree window: its round-varying metadata (paths, base, tokens, positions, slots) lives in fixed device
    /// staging buffers uploaded before the launch, so its graph is keyed by shape only like a chain verify pass.
    tree: bool,
    /// Tree windows only: the bucket of the largest logical position in the window (`0` for every non-tree pass). The
    /// tree split attention's launch grid is bounded by the round's context bucket, never the whole `max_ctx`, so a short
    /// context launches the slices it can reach instead of every slice a 262K context could hold.
    pos_bucket: usize,
}

/// Context buckets for the tree-attention split grid: the grid is sized for the largest position the window carries,
/// rounded up to the next bucket (`needed = max_pos + 1`). A row's slices never cross its own length, so a bucket that
/// covers `max_pos` launches exactly the slices any row of the window can own; every slice stays the same launch
/// argument and the same arithmetic, so a window's bits do not depend on its bucket. The `<= 2048` buckets keep the
/// sliding-window tree layers (window 2048, 128-key chunks) from launching their whole window at a 200-token context.
const TREE_POS_BUCKETS: [usize; 11] = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144];

/// Smallest [`TREE_POS_BUCKETS`] entry covering `max_pos + 1`, clamped to `max_ctx` (a position is always `< max_ctx`).
fn tree_pos_bucket(max_pos: usize, max_ctx: usize) -> usize {
    let need = max_pos.saturating_add(1).max(1);
    let mut b = *TREE_POS_BUCKETS.last().expect("buckets");
    for &cand in &TREE_POS_BUCKETS {
        if need <= cand {
            b = cand;
            break;
        }
    }
    b.min(max_ctx.max(1))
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

/// The attention window a layer's attention kernel takes: [`SLIDING_WINDOW`] (2,048, the upstream window the 3,072-token ring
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

/// The ring pages (`SWA_RING_PAGES` = 12) of a layer's KV write and attention: `0` paged global layers, `9` sliding rings.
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

/// Entries of one row's root-path table in a tree window (root at level 0, -1 past the row): the deepest tree the
/// engine plans (`TreeConfig::max_nodes <= 63`) plus the root fits here.
pub const TREE_PATH_STRIDE: usize = 64;

/// Device buffers of draft-tree windows (allocated once by [`MuseGlimmerModel::enable_trees`]): per layer the node K/V
/// records in that layer's cache format, the window's taps, the accepted path's gathered taps, and the per-row path
/// table / base position uploaded for each tree window.
struct TreeBufs {
    rows_cap: usize,
    k: Vec<DevBuf>,
    v: Vec<DevBuf>,
    taps: DevBuf,
    taps_commit: DevBuf,
    paths: DevBuf,
    base: DevBuf,
    idx: DevBuf,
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
    /// Auxiliary nonblocking stream for the pipelined FP8 prefill pair's weight unpack (`forward_prefill_pinned_fp8_pair`).
    aux: Option<Stream>,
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
    /// Draft-tree window buffers (`enable_trees`); `None` when tree windows are off.
    tree_bufs: Option<TreeBufs>,
    /// P-6 resident unpacked E4M3 weight shadow for the 52 trunk layers (25.16 GiB); `None` until
    /// [`MuseGlimmerModel::build_prefill_shadow`] runs (or when the boot has too little headroom).
    pub shadow: Option<DevBuf>,
    /// Image feature rows to overwrite the current pass's embeddings with right after `embed` + weightless `embed_norm`
    /// (set only around one multimodal prefill chunk by [`MuseGlimmerModel::forward_rows_emit_mm`]; empty for text).
    pub splices: Vec<super::vision_serve::SpliceOp>,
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
        let aux = Stream::new_nonblocking().ok();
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
            aux,
            graphs: HashMap::new(),
            graph_lru: Vec::new(),
            graph_counters: gb_engine::GraphCounters::default(),
            readback,
            tree_bufs: None,
            shadow: None,
            splices: Vec::new(),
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

    /// P-6: unpack every trunk projection's trellis once into a resident E4M3 shadow (25.16 GiB) and register each plane
    /// by its trellis pointer, so the prefill pipe never unpacks a weight again on any later chunk or request. The exact
    /// same `unpack_e4m3_kernel` / scale / layout the streaming pipe uses (bit-identical), keyed by the immutable weight
    /// pointer. Returns the shadow bytes allocated.
    pub fn build_prefill_shadow(&mut self, st: &Stream) -> Result<u64, CudaError> {
        let align = |n: usize| (n + 255) & !255;
        let mut total: u64 = 0;
        for l in &self.weights.layers {
            for w in [
                &l.attn.q_proj,
                &l.attn.gate_proj,
                &l.attn.k_proj,
                &l.attn.v_proj,
                &l.attn.o_proj,
                &l.mlp.gate_proj,
                &l.mlp.up_proj,
                &l.mlp.down_proj,
            ] {
                total += align(w.k * w.n) as u64;
            }
        }
        if total > usize::MAX as u64 {
            return Err(CudaError(1));
        }
        let mut buf = DevBuf::zeroed_view(total as usize)?;
        let mut off = 0usize;
        for l in &self.weights.layers {
            for w in [
                &l.attn.q_proj,
                &l.attn.gate_proj,
                &l.attn.k_proj,
                &l.attn.v_proj,
                &l.attn.o_proj,
                &l.mlp.gate_proj,
                &l.mlp.up_proj,
                &l.mlp.down_proj,
            ] {
                w.shadow_add(&mut buf, off, st)?;
                off += align(w.k * w.n);
            }
        }
        st.sync()?;
        self.shadow = Some(buf);
        Ok(total)
    }

    /// Wave 5B: unpack every trunk projection's trellis once into a resident NVFP4 shadow (packed E2M1 + swizzled
    /// per-16 UE4M3 block scales, 14.16 GB decimal) and register each plane by trellis pointer. Requires every trunk
    /// projection to have `k % 128 == 0`, `n % 128 == 0` and even `k2`. Returns the shadow bytes allocated.
    pub fn build_prefill_shadow_nvfp4(&mut self, st: &Stream) -> Result<u64, CudaError> {
        let align = |n: usize| (n + 255) & !255;
        let mut total: u64 = 0;
        for l in &self.weights.layers {
            for w in [
                &l.attn.q_proj,
                &l.attn.gate_proj,
                &l.attn.k_proj,
                &l.attn.v_proj,
                &l.attn.o_proj,
                &l.mlp.gate_proj,
                &l.mlp.up_proj,
                &l.mlp.down_proj,
            ] {
                if w.k % 128 != 0 || w.n % 128 != 0 || w.k2() % 2 != 0 {
                    return Err(CudaError(1));
                }
                let need = gb_cuda::exl3_linear::prefill_nvfp4_weight_bytes(w.k, w.n);
                if need != align(w.k * w.n / 2) + align((w.n / 128) * (w.k / 64) * 512) {
                    return Err(CudaError(1));
                }
                total = total.checked_add(need as u64).ok_or(CudaError(1))?;
            }
        }
        if total > usize::MAX as u64 {
            return Err(CudaError(1));
        }
        let mut buf = DevBuf::zeroed_view(total as usize)?;
        let mut off = 0usize;
        for l in &self.weights.layers {
            for w in [
                &l.attn.q_proj,
                &l.attn.gate_proj,
                &l.attn.k_proj,
                &l.attn.v_proj,
                &l.attn.o_proj,
                &l.mlp.gate_proj,
                &l.mlp.up_proj,
                &l.mlp.down_proj,
            ] {
                w.shadow_add_nvfp4(&mut buf, off, st)?;
                off += gb_cuda::exl3_linear::prefill_nvfp4_weight_bytes(w.k, w.n);
            }
        }
        st.sync()?;
        self.shadow = Some(buf);
        Ok(total)
    }

    /// Wave 5C hybrid shadow: the attention projections (`q/gate/k/v/o`) live in a resident FP8 (E4M3) plane (zero-loss;
    /// KV cache is written from self_attn, so 4-bit there corrupts keys/values) and the MLP projections
    /// (`gate/up/down`, 82.4% of prefill GEMM FLOPs) live in a resident NVFP4 plane (packed E2M1 + 128x4-swizzled UE4M3
    /// scales). Both registries are populated by trellis pointer; the pipe dispatches per projection. Returns the total
    /// shadow bytes allocated.
    /// Wave 5C hybrid shadow policy (quality experiments): `REXL3_HYBRID_FP8_LAYERS=0-3,51` keeps every projection of
    /// those layers in FP8; `REXL3_HYBRID_FP8_PROJS=down` (any of gate/up/down) keeps that MLP projection in FP8 for
    /// every layer. Unset = full hybrid (all layers, NVFP4 gate/up/down).
    fn hybrid_fp8_layer(layer: usize, n_layers: usize) -> bool {
        let Ok(v) = std::env::var("REXL3_HYBRID_FP8_LAYERS") else { return false };
        for part in v.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let mut it = p.split('-');
            let a = it.next().and_then(|x| x.trim().parse::<isize>().ok());
            let b = it.next().and_then(|x| x.trim().parse::<isize>().ok());
            if let Some(a) = a {
                let lo = if a < 0 { n_layers as isize + a } else { a };
                let hi = match (it.next(), b) {
                    (None, Some(b)) => {
                        if b < 0 {
                            n_layers as isize + b
                        } else {
                            b
                        }
                    }
                    (None, None) => lo,
                    _ => continue,
                };
                if (layer as isize) >= lo && (layer as isize) <= hi {
                    return true;
                }
            }
        }
        false
    }
    fn hybrid_fp8_projs() -> [bool; 3] {
        // Default hybrid policy (quality-safe): gate + up in NVFP4, down_proj in FP8. down_proj quantizes the SwiGLU
        // activation; 4-bit per-16 blocks on that path accumulate into the residual stream and break the tool-call /
        // needle gates over 52 layers, while gate/up NVFP4 stays inside the quality margin (TV ~0.02 vs FP8, 100 %
        // top-1 on the post-prefill probe, 4/4 sanity, 7K/16K/32K needles, both tool prompts). `REXL3_HYBRID_FP8_PROJS`
        // overrides the per-projection FP8 selection (`gate`, `up`, `down`, comma separated).
        let mut out = [false, false, true];
        if let Ok(v) = std::env::var("REXL3_HYBRID_FP8_PROJS") {
            out = [false; 3];
            let v = v.trim().to_ascii_lowercase();
            for (i, name) in ["gate", "up", "down"].iter().enumerate() {
                if v.split(',').any(|p| p.trim() == *name) {
                    out[i] = true;
                }
            }
        }
        out
    }
    fn hybrid_mlp_mixed() -> bool {
        // The fused MLP pipe supports gate/up NVFP4 + down FP8; any pattern that keeps gate or up in FP8 is mixed in a
        // way the pipe does not fuse and falls back to the per-projection path.
        let p = Self::hybrid_fp8_projs();
        (p[0] || p[1]) && !(p[0] && p[1] && p[2])
    }

    pub fn build_prefill_shadow_hybrid(&mut self, st: &Stream) -> Result<u64, CudaError> {
        let align = |n: usize| (n + 255) & !255;
        let n_layers = self.weights.layers.len();
        let pfp8 = Self::hybrid_fp8_projs();
        let mut total: u64 = 0;
        for (li, l) in self.weights.layers.iter().enumerate() {
            let lfp8 = Self::hybrid_fp8_layer(li, n_layers);
            for w in [&l.attn.q_proj, &l.attn.gate_proj, &l.attn.k_proj, &l.attn.v_proj, &l.attn.o_proj] {
                if w.k % 128 != 0 || w.n % 128 != 0 || w.k2() % 2 != 0 {
                    return Err(CudaError(1));
                }
                total = total.checked_add(align(w.k * w.n) as u64).ok_or(CudaError(1))?;
            }
            for (kind, w) in [&l.mlp.gate_proj, &l.mlp.up_proj, &l.mlp.down_proj].into_iter().enumerate() {
                if w.k % 128 != 0 || w.n % 128 != 0 || w.k2() % 2 != 0 {
                    return Err(CudaError(1));
                }
                let need = if lfp8 || pfp8[kind] {
                    align(w.k * w.n) as u64
                } else {
                    gb_cuda::exl3_linear::prefill_nvfp4_weight_bytes(w.k, w.n) as u64
                };
                total = total.checked_add(need).ok_or(CudaError(1))?;
            }
        }
        if total > usize::MAX as u64 {
            return Err(CudaError(1));
        }
        let mut buf = DevBuf::zeroed_view(total as usize)?;
        let mut off = 0usize;
        for (li, l) in self.weights.layers.iter().enumerate() {
            let lfp8 = Self::hybrid_fp8_layer(li, n_layers);
            for w in [&l.attn.q_proj, &l.attn.gate_proj, &l.attn.k_proj, &l.attn.v_proj, &l.attn.o_proj] {
                w.shadow_add(&mut buf, off, st)?;
                off += align(w.k * w.n);
            }
            for (kind, w) in [&l.mlp.gate_proj, &l.mlp.up_proj, &l.mlp.down_proj].into_iter().enumerate() {
                if lfp8 || pfp8[kind] {
                    w.shadow_add(&mut buf, off, st)?;
                    off += align(w.k * w.n);
                } else {
                    w.shadow_add_nvfp4(&mut buf, off, st)?;
                    off += gb_cuda::exl3_linear::prefill_nvfp4_weight_bytes(w.k, w.n);
                }
            }
        }
        st.sync()?;
        self.shadow = Some(buf);
        Ok(total)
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

    /// Whether draft-tree windows are enabled (`enable_trees` ran).
    pub fn trees_enabled(&self) -> bool {
        self.tree_bufs.is_some()
    }

    /// Allocate the draft-tree window buffers for windows of up to `rows_cap` rows (<= [`MAX_ROWS`]) and return their
    /// bytes. Node K/V per layer are kept in that layer's cache format (bf16 on sliding layers, the KV mode on the global
    /// layers), so the tree attention reads exactly the record a chain step would have written. Needs the 16x KV-group
    /// shape (32 query / 2 KV heads, the tensor-core attention path).
    pub fn enable_trees(&mut self, rows_cap: usize) -> Result<u64, ModelError> {
        let rows_cap = rows_cap.min(MAX_ROWS).max(1);
        if self.cfg.heads != 32 || self.cfg.kv_heads != 2 {
            return Err(ModelError::Config(format!(
                "muse_glimmer draft trees: the tree attention is the 32Q/2KV tensor-core shape, this config is {}Q/{}KV",
                self.cfg.heads, self.cfg.kv_heads
            )));
        }
        let mut k = Vec::with_capacity(self.cfg.layers);
        let mut v = Vec::with_capacity(self.cfg.layers);
        let mut bytes = 0u64;
        for layer in 0..self.cfg.layers {
            let fmt = kv_fmt_for_layer(&self.cfg, layer, self.state.kv_mode);
            let n = rows_cap * self.cfg.kv_heads * fmt.record_bytes();
            k.push(DevBuf::zeroed_view(n).map_err(ModelError::Cuda)?);
            v.push(DevBuf::zeroed_view(n).map_err(ModelError::Cuda)?);
            bytes += 2 * n as u64;
        }
        let tap_row = TAPS * self.cfg.hidden * 2;
        let taps = DevBuf::zeroed_view(rows_cap * tap_row).map_err(ModelError::Cuda)?;
        let taps_commit = DevBuf::zeroed_view(rows_cap * tap_row).map_err(ModelError::Cuda)?;
        let paths = DevBuf::zeroed_view(rows_cap * TREE_PATH_STRIDE * 4).map_err(ModelError::Cuda)?;
        let base = DevBuf::zeroed_view(rows_cap * 4).map_err(ModelError::Cuda)?;
        let idx = DevBuf::zeroed_view(rows_cap * 4).map_err(ModelError::Cuda)?;
        bytes += 2 * (rows_cap * tap_row) as u64 + (rows_cap * TREE_PATH_STRIDE * 4 + 2 * rows_cap * 4) as u64;
        gb_cuda::rt::device_sync().map_err(ModelError::Cuda)?;
        self.tree_bufs = Some(TreeBufs { rows_cap, k, v, taps, taps_commit, paths, base, idx });
        Ok(bytes)
    }

    /// Restrict the attached DFlash-2 draft's vocabulary head to `ranges` (with optional adaptive fallback).
    pub fn restrict_dflash_vocab(&mut self, ranges: &[(usize, usize)], adaptive_min: Option<f32>) -> Result<usize, ModelError> {
        let Some(d) = self.dflash.as_mut() else {
            return Err(ModelError::Config("muse_glimmer: no DFlash2 draft is attached".into()));
        };
        d.restrict_vocab(&self.weights.lm_head, ranges, adaptive_min)
    }

    /// Rows one device pass runs at most: the scratch's row count (up to [`PREFILL_CHUNK_CAP`], 4608).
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
        self.forward_rows_emit(rows, candidates, all_rows, absorb_draft, true)
    }

    /// [`Self::forward_rows_absorb`] with an explicit `emit` flag: a prefill chunk that is not the prompt's last emits no
    /// head row (the LM head, softcap and top-k are skipped; the trunk state is identical).
    /// [`MuseGlimmerModel::forward_rows_emit`] for one multimodal prefill chunk: the image rows of `splices` overwrite the
    /// embedded residual rows right after the embedding lookup + weightless `embed_norm`, before layer 0. A pass with any
    /// splice runs eagerly (never through the graph cache).
    pub fn forward_rows_emit_mm(
        &mut self,
        rows: &[(usize, usize, u32)],
        candidates: usize,
        all_rows: bool,
        absorb_draft: bool,
        emit: bool,
        splices: &[super::vision_serve::SpliceOp],
    ) -> Result<Vec<RowOutput>, CudaError> {
        self.splices.clear();
        self.splices.extend_from_slice(splices);
        let r = self.forward_rows_emit(rows, candidates, all_rows, absorb_draft, emit);
        self.splices.clear();
        r
    }

    pub fn forward_rows_emit(
        &mut self,
        rows: &[(usize, usize, u32)],
        candidates: usize,
        all_rows: bool,
        absorb_draft: bool,
        emit: bool,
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
        let pending = self.run_pass(n, all_rows, k_cand, absorb_draft, emit, false, 0);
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

    /// One draft-tree verify window: every row's tokens, logical positions (`base[r] + depth`), slot, root position
    /// `base[r]` (the slot's committed length; its keys are `0..base-1` in the cache) and root-path table `paths[r]`
    /// (global row indices of its ancestors, root first). Runs one parallel trunk pass over the rows; each row attends to
    /// the committed prefix and its own ancestors only (`attn_decode_tree`). Node K/V stay in `tree_bufs` for
    /// [`Self::commit_tree_path`]; the draft context ring is not touched here. Every row emits its candidates.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tree_rows(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        slots: &[usize],
        base: &[usize],
        paths: &[Vec<i32>],
        candidates: usize,
    ) -> Result<Vec<RowOutput>, CudaError> {
        let n = tokens.len();
        let Some(tb_cap) = self.tree_bufs.as_ref().map(|t| t.rows_cap) else { return Err(CudaError(1)) };
        if n == 0 || n > self.piece_cap() || n > tb_cap {
            return Err(CudaError(1));
        }
        if positions.len() != n || slots.len() != n || base.len() != n || paths.len() != n {
            return Err(CudaError(1));
        }
        if paths.iter().any(|p| p.len() > TREE_PATH_STRIDE || p.iter().any(|&r| r < 0 || r as usize >= n)) {
            return Err(CudaError(1));
        }
        for r in 0..n {
            if slots[r] >= self.state.slots || positions[r] >= self.state.max_ctx || base[r] > positions[r] {
                return Err(CudaError(1));
            }
        }
        let k_cand = candidates.clamp(1, MAX_CANDIDATES);
        // Bucket the window's row count to a few fixed shapes (8/16/24/32/48/64/96/128) by repeating the last row past `n`:
        // the plan's row count moves every round, and an unbucketed graph key would capture a new graph for each row count
        // (the row-invariance contract makes the padded rows bit-neutral for rows < n, which are the only ones returned and
        // committed). This keeps tree windows on captured graphs (>90% replays) instead of warming/capturing every shape.
        let mut n_rows = n;
        for &b in &[8usize, 16, 24, 32, 48, 64, 96, 128] {
            if n <= b {
                n_rows = b;
                break;
            }
        }
        let n_rows = n_rows.min(self.piece_cap()).min(tb_cap);
        let tok_i32: Vec<i32> = (0..n_rows).map(|r| tokens[r.min(n - 1)] as i32).collect();
        let pos_i32: Vec<i32> = (0..n_rows).map(|r| positions[r.min(n - 1)] as i32).collect();
        let slot_i32: Vec<i32> = (0..n_rows).map(|r| slots[r.min(n - 1)] as i32).collect();
        let base_i32: Vec<i32> = (0..n_rows).map(|r| base[r.min(n - 1)] as i32).collect();
        let mut path_tab = vec![-1i32; tb_cap * TREE_PATH_STRIDE];
        for r in 0..n_rows {
            let p = &paths[r.min(n - 1)];
            for (l, &v) in p.iter().enumerate() {
                path_tab[r * TREE_PATH_STRIDE + l] = v;
            }
        }
        let max_pos = positions.iter().copied().max().unwrap_or(0);
        // Bound the tree split grid by the window's own context bucket (`pos_bucket - 1` is the `max_pos_hint` the
        // launcher clamps its slice grid with): a 262K-context server at a 200-token prompt launches the 1..2 slices
        // those positions can reach instead of every 512/128-key slice of the whole context.
        let pos_bucket = tree_pos_bucket(max_pos, self.state.max_ctx);
        {
            let Self { stage, scratch, stream, tree_bufs, .. } = self;
            let tb = tree_bufs.as_mut().expect("tree buffers checked above");
            stage.upload(&mut scratch.token_ids, &tok_i32, stream)?;
            stage.upload(&mut scratch.positions, &pos_i32, stream)?;
            stage.upload(&mut scratch.slot_ids, &slot_i32, stream)?;
            stage.upload(&mut tb.paths, &path_tab, stream)?;
            stage.upload(&mut tb.base, &base_i32, stream)?;
        }
        let pending = self.run_pass(n_rows, true, k_cand, false, true, true, pos_bucket);
        let synced = self.stage.sync(&self.stream);
        let mut outputs = pending.and_then(|p| self.finish_pass(p))?;
        synced?;
        outputs.truncate(n);
        self.state.pending_rows.iter_mut().for_each(|p| *p = 0);
        for &slot in slots {
            self.state.pending_rows[slot] += 1;
        }
        Ok(outputs)
    }

    /// Commit an accepted tree path: `global_rows` are the window rows of the accepted path (root first, the root at
    /// `first_position`). Writes those rows' K/V records from `tree_bufs` into each layer's cache at
    /// `first_position + i`, absorbs their taps into the DFlash-2 context ring, and advances the slot's committed length
    /// by the path's length (so the state equals serial decoding of the path).
    pub fn commit_tree_path(&mut self, slot: usize, first_position: usize, global_rows: &[usize]) -> Result<(), CudaError> {
        self.commit_tree_paths(&[(slot, first_position, global_rows.to_vec())])
    }

    /// Commit several slots' accepted tree paths in one pass: one staging upload of every path's rows, one loop over
    /// the trunk layers' K/V writes and one draft absorb covering all the rows together (the draft's `fc` weights read
    /// once for the whole batch instead of once per stream). Each slot's state ends exactly as one
    /// [`Self::commit_tree_path`] call per slot leaves it. `items` are `(slot, first_position, global_rows)`.
    pub fn commit_tree_paths(&mut self, items: &[(usize, usize, Vec<usize>)]) -> Result<(), CudaError> {
        let mut idx: Vec<i32> = Vec::new();
        let mut pos: Vec<i32> = Vec::new();
        let mut slots: Vec<i32> = Vec::new();
        let mut per: Vec<(usize, usize, usize)> = Vec::with_capacity(items.len());
        for (slot, first_position, global_rows) in items {
            let p = global_rows.len();
            if p == 0 || p > self.piece_cap() || *slot >= self.state.slots {
                return Err(CudaError(1));
            }
            if global_rows.iter().any(|&r| r >= self.piece_cap()) {
                return Err(CudaError(1));
            }
            for (i, &r) in global_rows.iter().enumerate() {
                idx.push(r as i32);
                pos.push((*first_position + i) as i32);
                slots.push(*slot as i32);
            }
            per.push((*slot, *first_position, p));
        }
        let n_rows = idx.len();
        if n_rows == 0 {
            return Ok(());
        }
        let cap = self.tree_bufs.as_ref().map_or(0, |t| t.rows_cap);
        if n_rows > cap || n_rows * 4 > self.scratch.positions.bytes() || n_rows * 4 > self.scratch.slot_ids.bytes() {
            return Err(CudaError(1));
        }
        {
            let Self { stage, scratch, stream, tree_bufs, .. } = self;
            let tb = tree_bufs.as_mut().ok_or(CudaError(1))?;
            stage.upload(&mut tb.idx, &idx, stream)?;
            stage.upload(&mut scratch.positions, &pos, stream)?;
            stage.upload(&mut scratch.slot_ids, &slots, stream)?;
        }
        {
            let Self { cfg, state, scratch: s, dflash, stream: st, tree_bufs, .. } = self;
            let tb = tree_bufs.as_mut().ok_or(CudaError(1))?;
            let (mut gi, mut si) = (0usize, 0usize);
            for layer in 0..cfg.layers {
                let is_swa = cfg.is_sliding(layer);
                let ring = ring_pages(cfg, layer);
                let fmt = kv_fmt_for_layer(cfg, layer, state.kv_mode);
                let (bt, kc, vc) = if is_swa {
                    let x = si;
                    si += 1;
                    (&state.swa_block_table, &mut state.swa_k[x], &mut state.swa_v[x])
                } else {
                    let x = gi;
                    gi += 1;
                    (&state.global_block_table, &mut state.global_k[x], &mut state.global_v[x])
                };
                mg::kv_write_rows(
                    &tb.k[layer],
                    &tb.v[layer],
                    &tb.idx,
                    &s.slot_ids,
                    &s.positions,
                    bt,
                    kc,
                    vc,
                    n_rows,
                    cfg.kv_heads,
                    state.max_pages,
                    fmt,
                    ring,
                    st,
                )?;
            }
            if let Some(d) = dflash.as_mut() {
                let row_elems = TAPS * cfg.hidden;
                mg::gather_rows(&mut tb.taps_commit, &tb.taps, &tb.idx, n_rows, row_elems, st)?;
                let taps = tb.taps_commit.subview(0, n_rows * row_elems * 2);
                d.draft.absorb_device(&taps, &s.positions, &s.slot_ids, n_rows, st).map_err(|e| {
                    eprintln!("muse_glimmer: DFlash2 absorb of tree paths ({n_rows} rows): {e}");
                    CudaError(1)
                })?;
                for (slot, first_position, p) in &per {
                    state.dflash_absorbed[*slot] = *first_position + *p;
                }
            }
            for (slot, first_position, p) in &per {
                state.seq_lens[*slot] = *first_position + *p;
                state.pending_rows[*slot] = 0;
            }
        }
        self.stage.sync(&self.stream)?;
        Ok(())
    }

    /// Steps 1-5 of one device pass over `rows` rows (the uploaded token ids, positions and slots): the trunk, the head and the
    /// draft absorb. Decode/verify shapes (`rows <= MAX_ROWS`), the power-of-two prefill chunks (`512`, `1024`, `2048`) up to
    /// `piece_cap()` and a full fixed-size prefill chunk (`rows == piece_cap()`) run through the trunk graph cache (first
    /// sighting warm-up, second capture and launch, later replays; a refused capture marks the shape eager); other prefill
    /// chunks run eagerly.
    /// Queues the top-k host readback (into the pinned block when there is one) but does not wait for the stream: the caller
    /// synchronises once and calls [`Self::finish_pass`] for the output rows.
    #[allow(clippy::too_many_arguments)]
    fn run_pass(
        &mut self,
        rows: usize,
        all_rows: bool,
        k_cand: usize,
        absorb_draft: bool,
        emit: bool,
        tree: bool,
        pos_bucket: usize,
    ) -> Result<PendingPass, CudaError> {
        let has_dflash = self.dflash.is_some();
        let absorb_n = if has_dflash && absorb_draft && !tree { rows.min(dflash2::ABSORB_ROWS) } else { 0 };
        // A tree window's rows/positions/paths change every round, but they are read from fixed device buffers uploaded
        // before the launch, so its graph is keyed by (rows, k_cand, tree, pos_bucket) only. Its tree attention split
        // grid is bounded by the window's context bucket (never the round's advancing positions), so the captured
        // launch stays valid while a short context still launches only the slices its positions can reach; the bucket is
        // in the key because it is a host-side launch argument that reaches the grid.
        let (key, max_pos) = if tree {
            let b = pos_bucket.max(1);
            (MgGraphKey { rows, all_rows, k_cand, has_dflash, absorb_n, emit, tree, pos_bucket: b }, b - 1)
        } else {
            (MgGraphKey { rows, all_rows, k_cand, has_dflash, absorb_n, emit, tree, pos_bucket: 0 }, pos_bucket)
        };
        // Prefill graph slots for every power-of-two FP8 chunk (`512`, `1024`, `2048`) up to `piece_cap()`, plus the full
        // fixed-size prefill chunk (`rows == piece_cap()`, e.g. 2048), in addition to decode/verify shapes: on WSL2/WDDM
        // graphing the chunks the prefill decomposition emits removes per-launch overhead across every prompt length.
        let graphed_prefill = !tree
            && !all_rows
            && ((rows <= self.piece_cap() && matches!(rows, 512 | 1024 | 2048 | 2304 | 4096 | 4608))
                || (rows == self.piece_cap() && rows > MAX_ROWS));
        // With image splices in this pass the capture path would bake the feature pointers and offsets into the graph:
        // such a pass always runs eagerly, with the splice kernel queued after `embed` + `embed_norm`.
        let eligible =
            self.graphs_on && self.splices.is_empty() && (rows <= MAX_ROWS || graphed_prefill) && self.graph_cap.is_some();
        let ran = if !eligible {
            self.graph_counters.eager_windows += 1;
            self.run_region(rows, all_rows, k_cand, absorb_draft, emit, tree, max_pos)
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
                    self.run_region(rows, all_rows, k_cand, absorb_draft, emit, tree, max_pos)
                }
                MgAction::Eager => {
                    self.graph_counters.eager_windows += 1;
                    self.run_region(rows, all_rows, k_cand, absorb_draft, emit, tree, max_pos)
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
                MgAction::Capture => self.capture_one(key, rows, all_rows, k_cand, absorb_draft, emit, tree, max_pos),
            }
        };
        ran?;
        if let Some(d) = self.dflash.as_mut() {
            d.absorbed += absorb_n as u64;
        }
        let out_rows = if emit {
            if all_rows {
                rows
            } else {
                1
            }
        } else {
            0
        };
        // One stream synchronisation per pass: both top-k planes are queued as async D2H copies into pinned host memory and
        // the caller's `HostStage::sync` waits for them (its stage copies are on the same stream). Without a pinned block the
        // copies are made after that sync in `finish_pass` (synchronous `download_range`).
        if out_rows > 0 {
            if let Some(rb) = self.readback.as_ref() {
                let nd = out_rows * k_cand;
                let b = nd * 4;
                unsafe {
                    self.stream.memcpy_d2h_async(rb.host_ptr_at(0), self.scratch.topk_ids.ptr().cast_const(), b)?;
                    self.stream.memcpy_d2h_async(rb.host_ptr_at(b), self.scratch.topk_vals.ptr().cast_const(), b)?;
                }
            }
        }
        Ok(PendingPass { out_rows, k_cand, pinned: self.readback.is_some() && out_rows > 0 })
    }

    /// Build one pass's output rows from its top-k buffers (queued by [`Self::run_pass`]); the stream has already drained.
    fn finish_pass(&self, p: PendingPass) -> Result<Vec<RowOutput>, CudaError> {
        if p.out_rows == 0 {
            return Ok(Vec::new());
        }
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
        emit: bool,
        tree: bool,
        max_pos: usize,
    ) -> Result<(), CudaError> {
        self.make_graph_room()?;
        let t = std::time::Instant::now();
        match self.capture_region(rows, all_rows, k_cand, absorb_draft, emit, tree, max_pos) {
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
                    "rexl3 level=warn event=muse_glimmer_graph_capture_failed rows={rows} all_rows={all_rows} k_cand={k_cand} tree={tree} dflash={} {e} (this shape runs eagerly)",
                    key.has_dflash
                );
                self.graph_counters.capture_failures += 1;
                self.graphs.insert(key, MgGraphSlot::Eager);
                self.graph_counters.eager_windows += 1;
                self.run_region(rows, all_rows, k_cand, absorb_draft, emit, tree, max_pos)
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
        emit: bool,
        tree: bool,
        max_pos: usize,
    ) -> Result<Graph, CaptureError<CudaError>> {
        let Some(mut cap) = self.graph_cap.take() else {
            return Err(CaptureError::Refused(CudaError(-1)));
        };
        // The pipelined FP8 prefill pair runs its weight unpack on `aux`: drain any replay work left on it before capture
        // starts (its fork/join events then record into the graph).
        if let Some(a) = self.aux.as_ref() {
            let _ = a.sync();
        }
        std::mem::swap(&mut self.stream, &mut cap);
        let out = match Graph::begin(&self.stream) {
            Ok(c) => {
                let ran = self.run_region(rows, all_rows, k_cand, absorb_draft, emit, tree, max_pos);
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
    #[allow(clippy::too_many_arguments)]
    fn run_region(
        &mut self,
        rows: usize,
        all_rows: bool,
        k_cand: usize,
        absorb_draft: bool,
        emit_logits: bool,
        tree: bool,
        max_pos: usize,
    ) -> Result<(), CudaError> {
        let Self { cfg, plans, weights, state, scratch: s, dflash, stream: st, tree_bufs, aux, splices, .. } = self;
        let h = cfg.hidden;
        let eps = cfg.rms_norm_eps as f32;
        let post_eps = cfg.post_norm_eps as f32;
        let has_dflash = dflash.is_some();
        let (q_dim, kv_dim) = (cfg.q_dim(), cfg.kv_dim());

        // Cross-projection FP8 weight pipeline (prefill chunks): every projection's weight unpack (except the first of
        // the chunk) overlaps the previous projection's FP8 GEMM on the aux stream. Eligible only when every projection
        // of every layer takes the FP8 arm; otherwise the per-projection paths below run unchanged.
        let pipe_env_ok = std::env::var("REXL3_FP8_PIPE").map(|v| !matches!(v.trim(), "0" | "false" | "off")).unwrap_or(true);
        // P-3: single-pass FA2 is used on wide prefill passes (`rows > 1024`): its tile-ascending online softmax is
        // bit-identical to the split+reduce path while a row spans at most one split chunk (len <= 512) and within ~1e-3
        // relative L2 beyond; narrower passes keep the bit-exact split+reduce path so short prompts and the teacher
        // readout stay 0.0 max|dlogprob|. REXL3_MG_ATTN_FA2=0 disables it everywhere (parity A/B).
        let fa2_env_ok =
            std::env::var("REXL3_MG_ATTN_FA2").map(|v| !matches!(v.trim(), "0" | "false" | "off")).unwrap_or(true) && rows > 1024;
        let mut fp8_pipe = pipe_env_ok
            && aux.is_some()
            && rows > MAX_ROWS
            && rows >= gb_cuda::exl3_linear::prefill_fp8_min_rows()
            && gb_cuda::exl3_linear::prefill_fp8_ok();
        let (mut pipe_kmax, mut pipe_nmax, mut pipe_plane) = (0usize, 0usize, 0usize);
        let pipe_kmulti = if cfg.hidden > 0
            && cfg.hidden % 128 == 0
            && cfg.hidden <= 24320
            && cfg.intermediate % 128 == 0
            && cfg.intermediate <= 24320
        {
            cfg.hidden
        } else {
            0
        };
        if fp8_pipe {
            for l in &weights.layers {
                for w in [
                    &l.attn.q_proj,
                    &l.attn.gate_proj,
                    &l.attn.k_proj,
                    &l.attn.v_proj,
                    &l.attn.o_proj,
                    &l.mlp.gate_proj,
                    &l.mlp.up_proj,
                    &l.mlp.down_proj,
                ] {
                    if w.k % 128 != 0 || w.n % 128 != 0 || w.k > gb_cuda::exl3_linear::MAX_FP8_K || w.k > 24320 || w.k2() % 2 != 0
                    {
                        fp8_pipe = false;
                        break;
                    }
                    pipe_kmax = pipe_kmax.max(w.k);
                    pipe_nmax = pipe_nmax.max(w.n);
                    pipe_plane = pipe_plane.max(w.k * w.n);
                }
                if !fp8_pipe {
                    break;
                }
            }
            if fp8_pipe {
                if s.exl3_ws.bytes()
                    < gb_cuda::exl3_linear::prefill_fp8_pipe_scratch_bytes(rows, pipe_kmax, pipe_nmax, pipe_plane, pipe_kmulti)
                {
                    fp8_pipe = false;
                } else if let Err(e) = gb_cuda::exl3_linear::prefill_fp8_pipe_reset(
                    &mut s.exl3_ws,
                    rows,
                    pipe_kmax,
                    pipe_nmax,
                    pipe_plane,
                    pipe_kmulti,
                ) {
                    return Err(e);
                }
            }
        }
        // P-2 fused path inside the pipe: needs the multi-xq planes (K = hidden) and the fused MLP kernel's smem budget.
        let fused_env_ok = std::env::var("REXL3_MG_FUSED").map(|v| !matches!(v.trim(), "0" | "false" | "off")).unwrap_or(true);
        let pipe_fused = fused_env_ok
            && fp8_pipe
            && !Self::hybrid_mlp_mixed()
            && pipe_kmulti > 0
            && cfg.hidden % 128 == 0
            && cfg.hidden <= 24320
            && cfg.intermediate % 128 == 0
            && cfg.intermediate <= 24320;
        // With the resident FP8 shadow (P-6) the pipe's aux stream carries no weight-unpack work, so the gate/k/v
        // rotate+quant (P-2c) runs there while the q GEMM occupies the main stream (the aux planes are then waited before
        // the gate GEMM consumes them). Without the shadow the aux stream belongs to the unpack pipe: keep it sequential.
        let overlap_ok = pipe_fused && self.shadow.is_some() && rows > 512;

        // 1. Embedding lookup + weightless embed_norm, in place in the residual stream.
        unsafe {
            glue::embed(weights.embed.ptr(), s.token_ids.ptr(), s.residual_bf16.ptr(), rows, h, cfg.vocab, st)?;
            glue::rmsnorm(s.residual_bf16.ptr(), weights.ones_hidden.ptr(), s.residual_bf16.ptr(), rows, h, eps, st)?;
            // Multimodal prefill: project image features (BF16, after `perception_emb_norm`) overwrite the embedded rows of
            // their placeholder spans; every other row keeps its text embedding. The splice reads the features buffer as
            // it was encoded; the residual rows it writes are exactly what layer 0's input_layernorm reads next.
            for sp in splices.iter() {
                gb_cuda::muse_glimmer::vision::splice(&mut s.residual_bf16, &sp.feats.buf, sp.dst_row, sp.src_row, sp.n, h, st)?;
            }
        }

        // 2. The 52 dense layers (13 global NoPE, 39 sliding-window, `L % 4 == 3` is global). The sandwich norms are fused:
        // each layer's post-norm, its residual add and the next norm (the next layer's `input_layernorm`, or `final_norm`
        // after the last layer) are one `mg::postnorm_add_prenorm` per sublayer, so `normed` is ready at the top of every
        // layer past layer 0.
        let (mut gi, mut si) = (0usize, 0usize);
        // Sliding-window layers write+attend in slices of at most SWA_SLICE_ROWS (1024) so the 12-page ring never overwrites a
        // key still inside a row's 2,048-token window. Global layers have no ring and no ordering hazard; they run all rows
        // in one call when the attention split scratch holds them (it is sized for `min(row_cap, ATTN_SLICE_ROWS)`, so a
        // 2,048-row chunk still slices them at 256 — unslicing would need +3 x 260 MiB of VRAM on a 24 GB card).
        // Wide FA2 passes slice the ring at SWA_SLICE_ROWS (1024); narrow / FA2-disabled passes keep 256-row slices so
        // the split+reduce reference path stays inside its attn_part scratch (sized ATTN_SLICE_ROWS rows).
        let swa_slice_rows = if fa2_env_ok { rows.min(SWA_SLICE_ROWS) } else { rows.min(ATTN_SLICE_ROWS) }.max(1);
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
            if pipe_fused {
                let aux_st = aux.as_ref().expect("fp8 pipe needs the aux stream");
                if overlap_ok {
                    // P-2(c) overlap: q rotate+quant (N=1) on main, gate/k/v (N=3) on aux concurrently with the q GEMM.
                    gb_cuda::exl3_linear::prefill_fp8_pipe_rotate_overlap(
                        &s.normed,
                        Dtype::BF16,
                        lw.attn.q_proj.suh_buf(),
                        &[lw.attn.gate_proj.suh_buf(), lw.attn.k_proj.suh_buf(), lw.attn.v_proj.suh_buf()],
                        0,
                        1,
                        rows,
                        h,
                        st,
                        aux_st,
                    )?;
                    lw.attn.q_proj.forward_prefill_pinned_fp8_pipe_ex(
                        Some(&lw.attn.gate_proj),
                        Some(&s.normed),
                        None,
                        &mut s.q,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                        0,
                        0,
                    )?;
                    gb_cuda::exl3_linear::prefill_fp8_pipe_rotate_overlap_wait(st)?;
                    lw.attn.gate_proj.forward_prefill_pinned_fp8_pipe_ex(
                        Some(&lw.attn.k_proj),
                        Some(&s.normed),
                        None,
                        &mut s.gate,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                        1,
                        0,
                    )?;
                    lw.attn.k_proj.forward_prefill_pinned_fp8_pipe_ex(
                        Some(&lw.attn.v_proj),
                        Some(&s.normed),
                        None,
                        &mut s.k,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                        2,
                        0,
                    )?;
                    lw.attn.v_proj.forward_prefill_pinned_fp8_pipe_ex(
                        Some(&lw.attn.o_proj),
                        Some(&s.normed),
                        None,
                        &mut s.v,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                        3,
                        0,
                    )?;
                } else {
                    // P-2(c): one read of `normed` rotates+quantizes q/gate/k/v; each pipe call consumes its own plane.
                    gb_cuda::exl3_linear::prefill_fp8_pipe_rotate_in_multi(
                        &s.normed,
                        Dtype::BF16,
                        [
                            Some(lw.attn.q_proj.suh_buf()),
                            Some(lw.attn.gate_proj.suh_buf()),
                            Some(lw.attn.k_proj.suh_buf()),
                            Some(lw.attn.v_proj.suh_buf()),
                        ],
                        4,
                        st,
                    )?;
                    lw.attn.q_proj.forward_prefill_pinned_fp8_pipe_ex(
                        Some(&lw.attn.gate_proj),
                        Some(&s.normed),
                        None,
                        &mut s.q,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                        0,
                        0,
                    )?;
                    lw.attn.gate_proj.forward_prefill_pinned_fp8_pipe_ex(
                        Some(&lw.attn.k_proj),
                        Some(&s.normed),
                        None,
                        &mut s.gate,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                        1,
                        0,
                    )?;
                    lw.attn.k_proj.forward_prefill_pinned_fp8_pipe_ex(
                        Some(&lw.attn.v_proj),
                        Some(&s.normed),
                        None,
                        &mut s.k,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                        2,
                        0,
                    )?;
                    lw.attn.v_proj.forward_prefill_pinned_fp8_pipe_ex(
                        Some(&lw.attn.o_proj),
                        Some(&s.normed),
                        None,
                        &mut s.v,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                        3,
                        0,
                    )?;
                }
            } else if fp8_pipe {
                let aux_st = aux.as_ref().expect("fp8 pipe needs the aux stream");
                lw.attn.q_proj.forward_prefill_pinned_fp8_pipe(
                    Some(&lw.attn.gate_proj),
                    Some(&s.normed),
                    None,
                    &mut s.q,
                    rows,
                    Dtype::BF16,
                    &mut s.exl3_ws,
                    st,
                    aux_st,
                )?;
                lw.attn.gate_proj.forward_prefill_pinned_fp8_pipe(
                    Some(&lw.attn.k_proj),
                    Some(&s.normed),
                    None,
                    &mut s.gate,
                    rows,
                    Dtype::BF16,
                    &mut s.exl3_ws,
                    st,
                    aux_st,
                )?;
            } else {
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
                    aux.as_ref(),
                )?;
            }
            if pipe_fused {
                // k/v already ran above (their pre-quantized planes are 2 and 3).
            } else if fp8_pipe {
                let aux_st = aux.as_ref().expect("fp8 pipe needs the aux stream");
                lw.attn.k_proj.forward_prefill_pinned_fp8_pipe(
                    Some(&lw.attn.v_proj),
                    Some(&s.normed),
                    None,
                    &mut s.k,
                    rows,
                    Dtype::BF16,
                    &mut s.exl3_ws,
                    st,
                    aux_st,
                )?;
                lw.attn.v_proj.forward_prefill_pinned_fp8_pipe(
                    Some(&lw.attn.o_proj),
                    Some(&s.normed),
                    None,
                    &mut s.v,
                    rows,
                    Dtype::BF16,
                    &mut s.exl3_ws,
                    st,
                    aux_st,
                )?;
            } else {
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
                    aux.as_ref(),
                )?;
            }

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

            // 2c. KV write into the layer's cache (global paged pool or the 12-page SWA ring), then attention. A sliding-window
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
            if tree {
                // Draft-tree window: node K/V go to the layer's node buffers in the cache's record format (never into the
                // paged/ring cache, so siblings sharing a logical position cannot collide), and each row attends to the
                // committed prefix plus its own ancestors only.
                let tb = tree_bufs.as_mut().expect("tree buffers are enabled");
                mg::node_write(&k_out, &s.v, &mut tb.k[layer], &mut tb.v[layer], rows, cfg.kv_heads, fmt, st)?;
                let bt = if is_swa { &state.swa_block_table } else { &state.global_block_table };
                let (kc, vc) =
                    if is_swa { (&state.swa_k[idx], &state.swa_v[idx]) } else { (&state.global_k[idx], &state.global_v[idx]) };
                let mut q_out = s.q.subview(0, rows * q_dim * 2);
                if let Some((osk, owk)) = o_pre {
                    let mut xh_s = s.exl3_ws.subview(0, rows * q_dim * 2);
                    mg::attn_decode_tree_rot_in(
                        &s.attn_out,
                        Some(&s.gate),
                        o_proj.suh(),
                        &s.slot_ids,
                        &s.positions,
                        &tb.base,
                        &tb.paths,
                        TREE_PATH_STRIDE,
                        &tb.k[layer],
                        &tb.v[layer],
                        bt,
                        kc,
                        vc,
                        &mut s.attn_part,
                        &mut xh_s,
                        rows,
                        cfg.heads,
                        cfg.kv_heads,
                        win,
                        ring,
                        fmt,
                        state.max_pages,
                        cfg.attn_scale(),
                        max_pos,
                        st,
                    )?;
                    let _ = (osk, owk);
                } else {
                    mg::attn_decode_tree(
                        &s.attn_out,
                        Some(&s.gate),
                        &s.slot_ids,
                        &s.positions,
                        &tb.base,
                        &tb.paths,
                        TREE_PATH_STRIDE,
                        &tb.k[layer],
                        &tb.v[layer],
                        bt,
                        kc,
                        vc,
                        &mut s.attn_part,
                        &mut q_out,
                        rows,
                        cfg.heads,
                        cfg.kv_heads,
                        win,
                        ring,
                        fmt,
                        state.max_pages,
                        cfg.attn_scale(),
                        max_pos,
                        st,
                    )?;
                }
            } else if is_swa {
                // A prefill pass (more rows than a decode/verify window ever holds) takes the 512-key SWA split chunk;
                // decode/verify keeps the 128-key chunk that fills the SMs at short rows.
                let prefill_attn = rows > MAX_ROWS;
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
                        if prefill_attn {
                            mg::attn_decode_rot_in_prefill(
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
                        }
                    } else {
                        let mut q_out_s = s.q.subview(r0 * q_dim * 2, n * q_dim * 2);
                        if prefill_attn && fa2_env_ok {
                            mg::attn_prefill_fa2(
                                &q_in_s,
                                Some(&gate_s),
                                &slots_s,
                                &pos_s,
                                &state.swa_block_table,
                                &state.swa_k[idx],
                                &state.swa_v[idx],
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
                        } else if prefill_attn {
                            mg::attn_decode_prefill(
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
                        } else {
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
                if fa2_env_ok && rows > MAX_ROWS {
                    // P-3: single-pass FA2 over every row of the chunk (no split scratch, no reduce launch, no slicing).
                    mg::attn_prefill_fa2(
                        &s.attn_out,
                        Some(&s.gate),
                        &s.slot_ids,
                        &s.positions,
                        &state.global_block_table,
                        &state.global_k[idx],
                        &state.global_v[idx],
                        &mut s.q,
                        rows,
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
            }

            // 2d. o_proj -> fused post_attention_layernorm + residual add + pre_feedforward_layernorm. The decode/verify
            // path consumes the pre-rotated fp16 `xh` attention wrote into the workspace (`forward_pre`, same plan). When
            // its plan splits K (`sk > 1`; the o_proj plan is fixed per shape, (4, 4) on a GB10) the fp32 partials are
            // finished inside the post-norm kernel instead of by a separate rotate-out + postnorm pair: one launch and
            // no bf16 projection round trip through DRAM, bit-identical to the pair.
            let o_plan_eff = if let Some((osk, owk)) = o_pre {
                (osk, owk)
            } else if fp8_pipe {
                (0, 0)
            } else if o_plan == (0, 0) {
                lw.attn.o_proj.plan().unwrap_or((0, 0))
            } else {
                o_plan
            };
            let o_fused = if o_pre.is_some() || (!fp8_pipe && o_plan_eff != (0, 0)) {
                fused_postnorm_plan(&lw.attn.o_proj, o_plan_eff, rows, h, s.exl3_ws.bytes())
            } else {
                None
            };
            let mut o_partials: Option<(usize, usize)> = None; // (byte offset of the fp32 partials in exl3_ws, sk)
            let mut o_done = false;
            if let Some((fsk, fwk)) = o_fused {
                let off = if o_pre.is_some() {
                    gb_cuda::exl3_split::forward_pre_partials(&lw.attn.o_proj, rows, fsk, fwk, &s.exl3_ws, st)?
                } else {
                    gb_cuda::exl3_split::forward_partials(&lw.attn.o_proj, &s.q, rows, Dtype::BF16, fsk, fwk, &s.exl3_ws, st)?
                };
                o_partials = Some((off, fsk));
            } else if let Some((osk, owk)) = o_pre {
                gb_cuda::exl3_split::forward_pre(&lw.attn.o_proj, &mut s.o_out, rows, Dtype::BF16, osk, owk, &s.exl3_ws, st)?;
            } else if fp8_pipe {
                let aux_st = aux.as_ref().expect("fp8 pipe needs the aux stream");
                if pipe_fused {
                    // P-2(b): leave the bf16 GEMM plane and fold rotate-out + post-norm + pre-norm into one launch.
                    lw.attn.o_proj.forward_prefill_pinned_fp8_pipe_ex(
                        Some(&lw.mlp.gate_proj),
                        Some(&s.q),
                        None,
                        &mut s.o_out,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                        -1,
                        1,
                    )?;
                    unsafe {
                        mg::postnorm_rot_out_bf16_ptr(
                            gb_cuda::exl3_linear::prefill_fp8_pipe_last_c(),
                            lw.attn.o_proj.svh_buf().ptr(),
                            lw.attn.o_proj.bias_ptr(),
                            gb_cuda::exl3_linear::prefill_fp8_pipe_last_rs(),
                            gb_cuda::exl3_linear::prefill_fp8_pipe_last_wscale(),
                            lw.post_attention_layernorm.ptr(),
                            s.residual_bf16.ptr(),
                            lw.pre_feedforward_layernorm.ptr(),
                            s.normed.ptr(),
                            rows,
                            h,
                            post_eps,
                            eps,
                            st,
                        )?;
                    }
                    o_done = true;
                } else {
                    lw.attn.o_proj.forward_prefill_pinned_fp8_pipe(
                        Some(&lw.mlp.gate_proj),
                        Some(&s.q),
                        None,
                        &mut s.o_out,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                    )?;
                }
            } else {
                linear_bf16_planned(&lw.attn.o_proj, &s.q, &mut s.o_out, rows, Some(o_plan), &mut s.exl3_ws, st)?;
            }
            if let Some((off, sk)) = o_partials {
                gb_cuda::exl3_split::finish_partials_postnorm(
                    &lw.attn.o_proj,
                    &s.exl3_ws,
                    off,
                    sk,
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
            } else if !o_done {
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
            }

            // 2e. SwiGLU MLP -> post_feedforward_layernorm -> fused residual add + next norm. On the decode/verify path
            // the SwiGLU output is rotated straight into the EXL3 workspace (`swiglu_rot_in`) and `down_proj` finishes on
            // that pre-rotated input (`forward_pre`), so the bf16 activation intermediate never hits DRAM.
            let down = &lw.mlp.down_proj;
            let mut _mlp_done = false;
            if pipe_fused {
                let aux_st = aux.as_ref().expect("fp8 pipe needs the aux stream");
                let next_down_q = if layer + 1 < cfg.layers { Some(&weights.layers[layer + 1].attn.q_proj) } else { None };
                let down_post_pf = if !is_last {
                    Some(&weights.layers[layer + 1].input_layernorm)
                } else if all_rows || rows == 1 {
                    Some(&weights.final_norm)
                } else {
                    None
                };
                // P-2(a)+P-2(c): gate+up (shared x rotation) -> fused rotate-out + SwiGLU + down rotate-in + E4M3 quant
                // -> down; then P-2(b) fuses down's rotate-out into post-norm when there is a post-norm target.
                lw.mlp.gate_proj.forward_prefill_pinned_fp8_pipe_mlp(
                    &lw.mlp.up_proj,
                    down,
                    &s.normed,
                    &mut s.mlp_down,
                    rows,
                    Dtype::BF16,
                    next_down_q,
                    &mut s.exl3_ws,
                    st,
                    aux_st,
                    down_post_pf.is_some(),
                )?;
                if let Some(nw) = down_post_pf {
                    unsafe {
                        mg::postnorm_rot_out_bf16_ptr(
                            gb_cuda::exl3_linear::prefill_fp8_pipe_last_c(),
                            down.svh_buf().ptr(),
                            down.bias_ptr(),
                            gb_cuda::exl3_linear::prefill_fp8_pipe_last_rs(),
                            gb_cuda::exl3_linear::prefill_fp8_pipe_last_wscale(),
                            lw.post_feedforward_layernorm.ptr(),
                            s.residual_bf16.ptr(),
                            nw.ptr(),
                            s.normed.ptr(),
                            rows,
                            h,
                            post_eps,
                            eps,
                            st,
                        )?;
                    }
                    _mlp_done = true;
                } else {
                    // no fused post-norm target: finish the residual + final_norm the old way from `mlp_down`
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
                    _mlp_done = true;
                }
            }
            if !pipe_fused {
                if fp8_pipe {
                    let aux_st = aux.as_ref().expect("fp8 pipe needs the aux stream");
                    lw.mlp.gate_proj.forward_prefill_pinned_fp8_pipe(
                        Some(&lw.mlp.up_proj),
                        Some(&s.normed),
                        None,
                        &mut s.mlp_gate,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                    )?;
                    lw.mlp.up_proj.forward_prefill_pinned_fp8_pipe(
                        Some(&lw.mlp.down_proj),
                        Some(&s.normed),
                        None,
                        &mut s.mlp_up,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                    )?;
                } else {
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
                        aux.as_ref(),
                    )?;
                }

                let down = &lw.mlp.down_proj;
                let pre_plan =
                    if rows <= PRE_ROT_MAX_ROWS && down.k2() % 2 == 0 && down.k % 128 == 0 && cfg.intermediate == down.k {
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
                // The post-norm that follows `down_proj`: the next layer's input norm, or `final_norm` on the last layer
                // emitting every row / a single row (the fused postnorm below also fuses that case). A prefill emitting only
                // its last row has no fused target (`None`) and keeps the unfused path.
                let down_post = if !is_last {
                    Some(&weights.layers[layer + 1].input_layernorm)
                } else if all_rows || rows == 1 {
                    Some(&weights.final_norm)
                } else {
                    None
                };
                // A decode/verify down_proj whose plan splits K (`sk > 1`) finishes its fp32 partials inside the post-norm
                // kernel (bit-identical to rotate-out + postnorm, one launch, no bf16 projection round trip).
                let d_fused = pre_plan
                    .filter(|_| down_post.is_some())
                    .and_then(|(sk, wk)| fused_postnorm_plan(down, (sk, wk), rows, h, s.exl3_ws.bytes()));
                let mut d_partials: Option<(usize, usize)> = None;
                if let Some((dsk, dwk)) = pre_plan {
                    unsafe {
                        mg::swiglu_rot_in(&s.mlp_gate, &s.mlp_up, down.suh(), &mut s.exl3_ws, rows, cfg.intermediate, st)?;
                    }
                    if let Some((fsk, fwk)) = d_fused {
                        let off = gb_cuda::exl3_split::forward_pre_partials(down, rows, fsk, fwk, &s.exl3_ws, st)?;
                        d_partials = Some((off, fsk));
                    } else {
                        gb_cuda::exl3_split::forward_pre(down, &mut s.mlp_down, rows, Dtype::BF16, dsk, dwk, &s.exl3_ws, st)?;
                    }
                } else if fp8_pipe {
                    let aux_st = aux.as_ref().expect("fp8 pipe needs the aux stream");
                    let next_down_q = if layer + 1 < cfg.layers { Some(&weights.layers[layer + 1].attn.q_proj) } else { None };
                    down.forward_prefill_pinned_fp8_pipe(
                        next_down_q,
                        None,
                        Some((&s.mlp_gate, &s.mlp_up)),
                        &mut s.mlp_down,
                        rows,
                        Dtype::BF16,
                        &mut s.exl3_ws,
                        st,
                        aux_st,
                    )?;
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
                if let Some((off, sk)) = d_partials {
                    let next_w = down_post.expect("a fused down_proj partials pass has a post-norm target");
                    gb_cuda::exl3_split::finish_partials_postnorm(
                        down,
                        &s.exl3_ws,
                        off,
                        sk,
                        &lw.post_feedforward_layernorm,
                        &mut s.residual_bf16,
                        next_w,
                        &mut s.normed,
                        rows,
                        h,
                        post_eps,
                        eps,
                        st,
                    )?;
                } else if !is_last {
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

        // A tree window's taps for the accepted path's later DFlash-2 absorb (`commit_tree_path` gathers its rows).
        if tree && dflash.is_some() {
            if let Some(tb) = tree_bufs.as_mut() {
                let row_bytes = TAPS * h * 2;
                tb.taps.copy_from_at(0, &s.tap_hiddens, 0, rows * row_bytes, st)?;
            }
        }

        // 3-4. `normed` already holds the final-norm output of the emitted rows (fused into the last layer's residual add);
        // run the LM head over them and the softcap. A non-final prefill chunk (`emit_logits == false`) skips the head,
        // the softcap and the top-k entirely.
        if emit_logits {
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
        }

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

/// The decode/verify plan of an o_proj / down_proj pass that can finish its `sk > 1` fp32 partials inside the post-norm
/// kernel (`gb_cuda::exl3_split::finish_partials_postnorm`): integer width, `17 <= rows <= BATCH_MAX_ROWS` (the
/// partials kernels' multi-pass limit; below 17 rows the one-CTA-per-row fusion occupies fewer CTAs than the GPU has
/// SMs and is slower than the 2D rotate-out + post-norm pair it replaces), the layer's `n` equal to the hidden size the
/// post-norm kernel runs, a plan that splits K (`sk > 1`) and whose workspace fits `ws_bytes`. `None` keeps the unfused
/// path.
fn fused_postnorm_plan(
    w: &Exl3Weights,
    plan: (usize, usize),
    rows: usize,
    hidden: usize,
    ws_bytes: usize,
) -> Option<(usize, usize)> {
    if rows <= 16
        || rows > gb_cuda::exl3_split::BATCH_MAX_ROWS
        || w.k2() % 2 != 0
        || w.k % 128 != 0
        || w.n != hidden
        || hidden < 128
        || hidden % 128 != 0
        || hidden > 8192
    {
        return None;
    }
    let (sk, wk) = if plan != (0, 0) { plan } else { w.plan().ok()? };
    if sk <= 1 || !(wk == 4 || wk == 8) || (w.k / 16) % (sk * wk) != 0 {
        return None;
    }
    let need = gb_cuda::exl3_split::forward_pre_workspace_bytes(rows, w.k, w.n, sk);
    if need == 0 || need > ws_bytes {
        return None;
    }
    Some((sk, wk))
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
    aux: Option<&Stream>,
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
    // Prefill pair: when the chunk runs the FP8 arm for both linears of one shape, the pipelined pair entry unpacks
    // weight 1 on the aux stream behind weight 0's GEMM (same bits as two linear_bf16 calls).
    if let Some(aux) = aux {
        if rows > MAX_ROWS
            && gb_cuda::exl3_linear::prefill_fp8_ok()
            && rows >= gb_cuda::exl3_linear::prefill_fp8_min_rows()
            && w0.k == w1.k
            && w0.n == w1.n
            && w0.k % 128 == 0
            && w0.n % 128 == 0
            && w0.k <= gb_cuda::exl3_linear::MAX_FP8_K
            && w0.k2() % 2 == 0
            && w1.k2() % 2 == 0
            && ws.bytes() >= gb_cuda::exl3_linear::prefill_fp8_pair_scratch_bytes(rows, w0.k, w0.n)
        {
            return w0.forward_prefill_pinned_fp8_pair(w1, x, y0, y1, rows, Dtype::BF16, ws, st, aux);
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
        let decode = MgGraphKey {
            rows: 48,
            all_rows: true,
            k_cand: 16,
            has_dflash: true,
            absorb_n: 48,
            emit: true,
            tree: false,
            pos_bucket: 0,
        };
        let prefill_skipped = MgGraphKey {
            rows: 48,
            all_rows: false,
            k_cand: 1,
            has_dflash: true,
            absorb_n: 0,
            emit: true,
            tree: false,
            pos_bucket: 0,
        };
        let tree_window = MgGraphKey {
            rows: 48,
            all_rows: true,
            k_cand: 16,
            has_dflash: true,
            absorb_n: 0,
            emit: true,
            tree: true,
            pos_bucket: 256,
        };
        let tree_window_wide = MgGraphKey {
            rows: 48,
            all_rows: true,
            k_cand: 16,
            has_dflash: true,
            absorb_n: 0,
            emit: true,
            tree: true,
            pos_bucket: 8192,
        };
        assert_ne!(decode, prefill_skipped);
        assert_ne!(decode, tree_window);
        // A window's context bucket is part of the tree key: two buckets are two captured launches (their split grids differ).
        assert_ne!(tree_window, tree_window_wide);
        // Every total-row shape a C=1..4 round can produce (1..=64 rows at k <= 15) fits alongside the graph cache's
        // other shapes well inside the limit.
        let rows: std::collections::BTreeSet<usize> = (1..=4usize).flat_map(|c| c..=c * (1 + 15)).collect();
        assert_eq!(rows.len(), 64);
        assert!(rows.len() < MG_GRAPH_LIMIT, "{} decode row shapes fit in {MG_GRAPH_LIMIT}", rows.len());
    }

    #[test]
    fn tree_pos_bucket_covers_the_window_and_is_tight_at_short_context() {
        // a 200-token prompt's window (positions up to 230) lands in the smallest bucket that covers max_pos + 1
        assert_eq!(tree_pos_bucket(0, 262_144), 256);
        assert_eq!(tree_pos_bucket(230, 262_144), 256);
        assert_eq!(tree_pos_bucket(255, 262_144), 256);
        assert_eq!(tree_pos_bucket(256, 262_144), 512);
        // the sliding-window layers' 2048 window still gets sub-window buckets at short context
        assert_eq!(tree_pos_bucket(1_023, 262_144), 1024);
        assert_eq!(tree_pos_bucket(1_030, 262_144), 2048);
        assert_eq!(tree_pos_bucket(1_500, 262_144), 2048);
        assert_eq!(tree_pos_bucket(2_047, 262_144), 2048);
        assert_eq!(tree_pos_bucket(2_048, 262_144), 4096);
        // the top of the range and a smaller server max_ctx clamp
        assert_eq!(tree_pos_bucket(262_143, 262_144), 262_144);
        assert_eq!(tree_pos_bucket(100, 128), 128);
        // every bucket is at least max_pos + 1 for positions it maps, and monotone
        let mut prev = 0;
        for p in (0..262_144).step_by(97) {
            let b = tree_pos_bucket(p, 262_144);
            assert!(b > p, "bucket {b} must cover position {p}");
            assert!(b >= prev);
            prev = b;
        }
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
