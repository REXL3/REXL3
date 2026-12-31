//! LFM3-1.7B / LFM3-VL-2B GPU forward pass (`Lfm3Model`).
//!
//! One 24-layer hybrid text trunk: 13 short-convolution layers, 6 full-attention layers
//! (`2, 6, 10, 14, 18, 22`, zero-tail partial RoPE 32 pairs theta 1e6) and 5 sliding-window
//! attention layers (`4, 8, 12, 16, 20`, full NeoX RoPE 64 pairs theta 1e4, window 256 over a
//! 512-token ring), each with sandwich norms, a sigmoid per-head attention output gate and a
//! SwiGLU FFN. The final `embedding_norm` feeds the untied EXL3 `lm_head`.
//!
//! Three forward shapes:
//!
//! * **Serial** (prefill pieces, single-row decode, batched multi-slot decode, chain verify):
//!   [`Lfm3Model::forward_serial`] / [`Lfm3Model::forward_batch_decode`]. Each piece may be
//!   at most [`PIECE_ROWS`] (4,096) rows: a prefill piece's sliding-window layers keep the intact
//!   512-token ring history during the piece's attention (`qk_rope_kv_write` mode 3 +
//!   `gqa_attn_prefill_mma` ring mode over `[ring || chunk]`) and fold the piece's last
//!   `min(rows, 512)` rows into the ring afterwards (`lfm3_ops::swa_ring_commit_tail`), so the
//!   ring never wraps under the piece's own window and no extra KV bytes are allocated. Prefill
//!   messages run `lfm3_ops::conv7_prefill` (>= 32 rows) and the causal FlashAttention-2 prefill
//!   kernel; decode, chain verify, tree verify and `score_rows` keep the existing row-invariant
//!   decode/tree kernels (`conv7_forward`, `gqa_attn_tree_mma`). Chain verify rounds record the
//!   conv undo buffer (`lfm3_ops::conv7_forward`'s `undo`) for a zero-replay
//!   [`Lfm3Model::commit_round`] rewind.
//! * **Tree verify** ([`Lfm3Model::forward_tree`]): exact tree kernels
//!   (`lfm3_ops::conv7_tree`, `qk_rope_kv_write` mode 2, `gqa_attn_tree_mma` tree path table) leave the
//!   committed state untouched; the tree's `bcx` rows, node K/V rows and tap rows are kept in
//!   [`TreeBufs`] until [`Lfm3Model::commit_tree_path`] folds the accepted path into the
//!   committed state (`lfm3_ops::conv7_commit_path_all` over all 13 conv layers and
//!   `lfm3_ops::kv_commit_path_all` over all 11 attention layers: two launches, not 24) and
//!   absorbs the accepted path's taps into the DFlash2 context ring.
//! * **DFlash2 drafting**: target taps of layers `[2, 6, 10, 18, 22]` are captured after each
//!   tapped layer, absorbed into the draft's context ring on serial passes, and the draft's
//!   block rows are the target's raw `embed(id)` rows (LFM3 has no `embed_norm`).
//!
//! The model's stream is non-blocking so decode passes can be captured into CUDA graphs:
//! serial decode and chain verify share `DecodeKey` -> `Graph` (LRU of [`DECODE_GRAPH_CAP`]),
//! and tree verify windows use `TreeGraphKey` -> `Graph` (LRU of [`TREE_GRAPH_CAP`]).
//! All per-step device inputs go through a [`HostStage`] ordered on that stream; the tree
//! verify window's committed context length is read on device from `scratch.positions[0]`
//! (`lfm3_ops::gqa_attn_tree_mma` with `ctx_len = usize::MAX`), so no host scalar distinguishes
//! windows of the same shape. [`Lfm3Model::enable_taps`] clears every captured graph in both
//! caches (a graph captured without the tap copies must not replay once taps are on).

use super::alloc::{Scratch, State, MAX_NODES, PATH_STRIDE, TAPS};
use super::config::Lfm3Config;
use super::device::{DeviceWeights, LayerOp};
use super::dflash2::{Lfm3Dflash, ABSORB_ROWS};
use super::memory::kv_plane_page_bytes;
use super::vision::Lfm3ImageFeatures;
use crate::draft::DraftReq;
use crate::error::ModelError;
use crate::forward::PrefillPath;
use crate::graph_cache::GraphLru;
use crate::serve::feature_ref;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights, MAX_DECODE_ROWS};
use gb_cuda::glue;
use gb_cuda::graph::{CaptureError, Graph};
use gb_cuda::lfm3_ops::{
    self, CONV_STATE, FULL_ROTARY_PAIRS, FULL_THETA, HEADS, HEAD_DIM, KV_HEADS, RING_TOKENS, RMS_EPS, SLIDING_ROTARY_PAIRS,
    SLIDING_THETA, SLIDING_WINDOW,
};
use gb_cuda::logprob;
use gb_cuda::rt::{CudaError, DevBuf, HostStage, Stream};
use gb_engine::{GraphCounters, ImageSpan, RowOutput};
use std::collections::HashSet;

/// Rows one device pass runs at most: a full 4,096-row prefill piece. The sliding-window layers never
/// overwrite the 512-token ring during a piece: their prefill attention reads `[ring history || row-indexed
/// chunk K/V]` (`gqa_attn_prefill_mma` ring mode) and `swa_ring_commit_tail` folds the tail into the ring
/// afterwards, so no key a piece reads is clobbered by the piece's own writes.
pub const PIECE_ROWS: usize = 4096;
/// Rows the tensor-core tree-attention workspace (`attn_split_ws`) is sized for: the decode, chain-verify,
/// score-rows and tree windows (all <= 256 rows). Prefill pieces use the workspace-free
/// `gqa_attn_prefill_mma` instead, so a 4,096-row piece never allocates a 4,096-row tree workspace (~415 MB).
pub const ATTN_SPLIT_ROWS: usize = 256;
/// Largest chain-verify round whose conv windows are recorded for a zero-replay rewind.
pub const UNDO_ROWS: usize = 128;
/// Most decode graphs the cache keeps (LRU).
pub const DECODE_GRAPH_CAP: usize = 128;
/// Largest tree-verify window the tree graph cache buckets (a request above this stays unbucketed).
pub const MAX_TREE_ROWS: usize = 64;
/// Most tree-verify graphs the cache keeps (LRU).
pub const TREE_GRAPH_CAP: usize = 64;

/// Smallest tree-graph row bucket that holds `rows` (`1..=MAX_TREE_ROWS` maps to one of
/// `[8, 16, 24, 32, 48, 64]`); a wider window is returned unchanged. Bucketing collapses the exact
/// serving row counts (`15, 16, 17, ...`) onto a handful of captured tree graphs so no request pays
/// a serving-time `cudaGraphInstantiate` stall.
pub(crate) fn tree_graph_bucket(rows: usize) -> usize {
    for b in [8usize, 16, 24, 32, 48, 64] {
        if rows <= b {
            return b;
        }
    }
    rows
}
/// Largest batched decode pass (one row per slot, distinct slots).
pub const MAX_BATCH: usize = 128;

const _: () = assert!(PIECE_ROWS >= 64);
const _: () = assert!(ATTN_SPLIT_ROWS >= 128);

/// Which target layers the DFlash2 draft taps, in tap-slot order (`DraftGeom::LFM3_1_7B`).
const TAP_LAYERS: [usize; TAPS] = [2, 6, 10, 18, 22];

/// The decode-graph key: every host-side scalar that reaches a launcher (the device inputs
/// — token ids, positions, slot ids, the conv sequence arrays — are fixed device buffers
/// uploaded before every launch, so slot values never enter the key). `slot` and `undo`
/// enter the key because the per-slot conv undo window is selected on the host
/// (`undo_bufs[ci][slot]`), so a chain-verify graph records one slot's undo pointers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DecodeKey {
    rows: usize,
    batched: bool,
    all_rows: bool,
    k_cand: usize,
    taps: bool,
    slot: usize,
    undo: bool,
}

/// The tree-verify graph key: every host-side scalar that reaches a tree launcher. The
/// window's committed context length is not one: `tree_body` passes `usize::MAX` as
/// `gqa_attn_tree_mma`'s `ctx_len`, which reads the committed length from device `positions[0]`
/// (the root row sits at `first_position` because its depth is 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TreeGraphKey {
    slot: usize,
    base_row: usize,
    rows: usize,
    k_cand: usize,
    taps: bool,
}

/// The buffers of a tree verify window, sized for `cap` total rows across all requests in
/// one `step_tree` call. One tree window at a time is shared by the step.
struct TreeBufs {
    cap: usize,
    /// Per conv layer (13): `bcx` rows `[cap, 3 * hidden]` bf16, kept until the path commit.
    bcx: Vec<DevBuf>,
    /// Per attention layer (11): node K rows `[cap, kv_dim]` bf16, kept until the path commit.
    node_k: Vec<DevBuf>,
    /// Per attention layer (11): node V rows `[cap, kv_dim]` bf16, kept until the path commit.
    node_v: Vec<DevBuf>,
    /// Tap rows `[cap, TAPS * hidden]` bf16, kept for the accepted path's DFlash2 absorb.
    taps: DevBuf,
    /// `conv_count` device pointers (u64) to `bcx[0..]`: uploaded once in `enable_trees`, the
    /// batched conv commit reads every layer's `bcx` row through this array in one launch.
    conv_bcx_ptrs: DevBuf,
    /// `conv_count` device pointers (u64) to `state.conv_state[0..]`.
    conv_state_ptrs: DevBuf,
    /// `attention_layers().len()` device pointers (u64) to `node_k[0..]`.
    kv_k_row_ptrs: DevBuf,
    /// `attention_layers().len()` device pointers (u64) to `node_v[0..]`.
    kv_v_row_ptrs: DevBuf,
    /// `attention_layers().len()` device pointers (u64) to each layer's committed K cache
    /// (`state.full_k[fi]` for full attention, `state.swa_k[si]` for the sliding ring).
    kv_k_cache_ptrs: DevBuf,
    /// The matching V caches, in the same attention-layer order.
    kv_v_cache_ptrs: DevBuf,
    /// i32 per attention layer in `attention_layers()` order: 0 paged full cache, 1 sliding ring.
    kv_is_ring: DevBuf,
}

/// Device pointer of a buffer as a `u64` array entry (the batched commit kernels' pointer tables).
fn dev_ptr(buf: &DevBuf) -> u64 {
    buf.ptr() as usize as u64
}

/// The chain-verify round in flight for one slot.
#[derive(Clone, Debug)]
pub(crate) struct Round {
    pub(crate) first: usize,
    pub(crate) rows: usize,
}

/// Cache key for multi-stream batched tree-verify CUDA graphs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BatchTreeGraphKey {
    slices: Vec<(usize, usize, usize)>,
    padded: usize,
    k_cand: usize,
    taps: bool,
}

/// The tree verify window last run for one slot (where its rows sit in [`TreeBufs`]).
#[derive(Clone, Debug)]
pub(crate) struct TreeRound {
    pub(crate) first: usize,
    pub(crate) base_row: usize,
    pub(crate) rows: usize,
    /// The window's local parents (`parents[0] == -1`, `parents[i] < i`): the accepted path must follow them.
    pub(crate) parents: Vec<i32>,
}

/// The head's logits rows: bf16, unpadded.
pub fn head_layout(cfg: &Lfm3Config) -> crate::full_row::RowLayout {
    crate::full_row::RowLayout { dtype: crate::full_row::RowDtype::Bf16, stride: cfg.vocab, valid: cfg.vocab }
}

/// GPU-resident LFM3 text trunk owning weights, per-slot state, scratch and CUDA stream.
pub struct Lfm3Model {
    pub cfg: Lfm3Config,
    pub weights: DeviceWeights,
    pub state: State,
    pub scratch: Scratch,
    pub dflash: Option<Lfm3Dflash>,
    pub stream: Stream,
    stage: HostStage,
    /// Whether the device is an `sm_121` (GB10) part, whose proven decode plans apply.
    sm121: bool,
    /// Shared EXL3 decode workspace (`MAX_DECODE_ROWS` rows; larger passes run as windows).
    exl3_ws: DevBuf,
    /// Reusable pinned-prefill workspace (`forward_prefill_pinned`), sized for the widest trunk linear at
    /// `scratch.max_rows` rows (never used by decode, chain/tree verify or `score_rows`).
    exl3_prefill_ws: DevBuf,
    /// Top-k readback buffers: i32/f32 `[logit_cap, 64]` and the kernel workspace.
    topk_ids: DevBuf,
    topk_vals: DevBuf,
    topk_ws: DevBuf,
    /// Per-pass i32 device inputs for the short conv (`slots`, `row_seq_off`, `row_seq_len`).
    conv_slots: DevBuf,
    conv_row_off: DevBuf,
    conv_row_len: DevBuf,
    /// i32 `[MAX_BATCH]`, the rewind keep counts.
    seq_keep: DevBuf,
    /// i32 `[MAX_NODES]`, the accepted path's global row indices for a tree commit (a view, so `subview` works).
    commit_path: DevBuf,
    /// Per conv layer (13) and slot: bf16 `[CONV_STATE + UNDO_ROWS, hidden]` undo record of that slot's chain verify
    /// round. One buffer a slot so a verify round on slot B never overwrites slot A's recorded window.
    undo: Vec<Vec<DevBuf>>,
    /// Float partial workspace of the tensor-core shared-KV split-K tree attention (`gqa_attn_tree_mma`): `max_rows * HEADS *
    /// GQA_TREE_MMA_SPLITS * (HEAD_DIM + 4)` f32 (~6.5 MB at 64 rows), allocated once.
    attn_split_ws: DevBuf,
    /// Split-K partial keys of the two-stage greedy argmax (`argmax_bf16_ws`): `logit_cap * ARGMAX_SPLITS` u64 (~2 KB).
    argmax_ws: DevBuf,
    /// Rotated `w2` input of the fused SwiGLU + rotate-in path (`swiglu_rot_in_frag`), fp16 `[64, intermediate]`
    /// (~983 KB): dedicated so it never aliases `exl3_ws`.
    w2_xh: DevBuf,
    /// `w2`'s default EXL3 decode plan `(sk, wk)` (`decode_plan(intermediate, hidden)`), fixed once at construction;
    /// `forward_plan_prerotated` over the fused rotated input uses it so its bits equal the unfused default `forward`.
    w2_plan: (usize, usize),
    /// Rotated op-input buffers of the fused producer kernels (gate + rotate-in, tree/chain conv + rotate-in):
    /// fp16 `[64, hidden]` each, dedicated so they never alias `exl3_ws`.
    rot_xh: [DevBuf; 3],
    decode_graphs: GraphLru<DecodeKey, Graph>,
    graph_refused: HashSet<DecodeKey>,
    /// Tree-verify window graphs, keyed by shape/slot/taps (ctx_len is read on device).
    tree_graphs: GraphLru<TreeGraphKey, Graph>,
    tree_refused: HashSet<TreeGraphKey>,
    /// Multi-stream batched tree-verify graphs, keyed by bucketed stream slice layout.
    batch_tree_graphs: GraphLru<BatchTreeGraphKey, Graph>,
    batch_tree_refused: HashSet<BatchTreeGraphKey>,
    /// Reusable host-side input tables (preallocated so a round allocates no host Vecs):
    /// serial/decode token ids, positions and slots; tree depths, path table and chain scratch.
    host_tok: Vec<i32>,
    host_pos: Vec<i32>,
    host_slot: Vec<i32>,
    host_off: Vec<i32>,
    host_len: Vec<i32>,
    tree_depth: Vec<usize>,
    tree_path: Vec<i32>,
    tree_chain: Vec<i32>,
    tree_parents: Vec<i32>,
    /// Whether passes capture the target's tap rows for a drafter.
    pub taps_enabled: bool,
    /// Tree verify buffers, allocated by [`Lfm3Model::enable_trees`].
    tree: Option<TreeBufs>,
    /// Per slot: the chain-verify round in flight.
    pub(crate) rounds: Vec<Option<Round>>,
    /// Per slot: the tree verify window last run.
    pub(crate) tree_rounds: Vec<Option<TreeRound>>,
    /// Batched decode passes by row count (telemetry).
    pub batched_passes: Vec<u64>,
}

/// The trunk EXL3 linears a prefill piece runs through the pinned GEMM: every conv and attention projection
/// and every FFN linear. (`lm_head` stays on the decode path: a prefill emits at most one row.)
fn trunk_linears(weights: &DeviceWeights) -> Vec<&Exl3Weights> {
    let mut v = Vec::new();
    for l in &weights.layers {
        match &l.op {
            LayerOp::Conv(c) => v.extend([&c.in_proj, &c.out_proj]),
            LayerOp::Attn(a) => v.extend([&a.q_proj, &a.k_proj, &a.v_proj, &a.o_proj]),
        }
        v.extend([&l.ffn.w1, &l.ffn.w3, &l.ffn.w2]);
    }
    v
}

/// Pinned-prefill scratch bytes for `rows` rows: the widest trunk linear.
fn prefill_workspace_bytes(weights: &DeviceWeights, rows: usize) -> usize {
    trunk_linears(weights).into_iter().map(|w| w.prefill_scratch_bytes(rows)).max().unwrap_or(0)
}

/// E4M3 pinned-prefill scratch bytes for `rows` rows: the widest trunk linear that can take the FP8 arm
/// (`k <= MAX_FP8_K`). Priced unconditionally beside [`prefill_workspace_bytes`] so the opt-in switch can be
/// flipped for an A/B run without reallocating.
fn prefill_fp8_workspace_bytes(weights: &DeviceWeights, rows: usize) -> usize {
    trunk_linears(weights)
        .into_iter()
        .filter(|w| w.k <= gb_cuda::exl3_linear::MAX_FP8_K)
        .map(|w| gb_cuda::exl3_linear::prefill_fp8_scratch_bytes(rows, w.k, w.n))
        .max()
        .unwrap_or(0)
}

/// Whether the opt-in `REXL3_LFM3_FP8_PREFILL` switch string turns the E4M3 prefill arm on: only an explicit
/// `1`, `on` or `true` does (default off, so an unset environment runs the fp16 pinned GEMM).
fn prefill_fp8_switch_on(v: Option<&str>) -> bool {
    matches!(v.map(str::trim), Some("1") | Some("on") | Some("true"))
}

/// Whether an LFM3 Tiled prefill piece takes the E4M3 prefill arm (`Exl3Weights::forward_prefill_pinned_fp8`):
/// the opt-in switch (`REXL3_LFM3_FP8_PREFILL=1|on|true`, default off) and the device probe
/// ([`gb_cuda::exl3_linear::prefill_fp8_ok`]). A property of the process, never of a chunk, so a prompt's chunks and
/// its prefix-cache namespace agree on the arm.
pub fn lfm3_prefill_fp8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| prefill_fp8_switch_on(std::env::var("REXL3_LFM3_FP8_PREFILL").ok().as_deref()));
    on && gb_cuda::exl3_linear::prefill_fp8_ok()
}

fn decode_windows(m: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..m.div_ceil(MAX_DECODE_ROWS)).map(move |i| {
        let off = i * MAX_DECODE_ROWS;
        (off, (m - off).min(MAX_DECODE_ROWS))
    })
}

/// `y = W x` on BF16 rows through the row-invariant EXL3 decode kernel, tiled into
/// [`MAX_DECODE_ROWS`]-row windows when `rows > MAX_DECODE_ROWS`.
fn exl3_linear(w: &Exl3Weights, x: &DevBuf, y: &mut DevBuf, rows: usize, ws: &mut DevBuf, st: &Stream) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    for (off, len) in decode_windows(rows) {
        let xs = x.subview((off * w.k) * 2, (len * w.k) * 2);
        let mut ys = y.subview((off * w.n) * 2, (len * w.n) * 2);
        w.forward_any(&xs, &mut ys, len, Dtype::BF16, Dtype::BF16, ws, st)?;
    }
    Ok(())
}

/// Proven `sm_121` (GB10) decode plan `(sk, wk)` for an LFM3 linear shape, or `None` to keep the
/// default plan. `q_proj` shares `(2048, 2048)` with `o_proj` / `conv.out_proj` but stays on the
/// default `(4, 4)` plan (the grouped QKV launch's plan) for row-count invariance, so its caller
/// passes `use_plan = false`.
fn lfm3_sm121_plan(k: usize, n: usize) -> Option<(usize, usize)> {
    match (k, n) {
        (2048, 6144) => Some((1, 8)),   // conv.in_proj
        (2048, 7680) => Some((1, 4)),   // ffn w1, w3
        (2048, 2048) => Some((8, 4)),   // o_proj, conv.out_proj
        (2048, 128000) => Some((1, 4)), // lm_head
        _ => None,
    }
}

/// `y = W x` on BF16 rows, taking the proven `sm_121` plan for a planned layer shape when
/// `use_plan` is set; otherwise the row-invariant default decode path (tiled past
/// [`MAX_DECODE_ROWS`] rows). Used identically by [`Lfm3Model::serial_body`] and
/// [`Lfm3Model::tree_body`], so the same row takes the same bits in both.
#[allow(clippy::too_many_arguments)]
fn run_linear(
    sm121: bool,
    w: &Exl3Weights,
    x: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    use_plan: bool,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if m == 0 {
        return Ok(());
    }
    if use_plan && sm121 && m <= 64 && w.k2 % 2 == 0 {
        if let Some((sk, wk)) = lfm3_sm121_plan(w.k, w.n) {
            let need = w.workspace_bytes_plan(m, sk);
            if need != 0 && ws.bytes() >= need {
                return w.forward_plan(x, y, m, sk, wk, ws, st);
            }
        }
    }
    exl3_linear(w, x, y, m, ws, st)
}

/// `y = W x` on BF16 rows on a prefill piece: when `prefill_pinned` (the whole prompt is longer than
/// `MAX_DECODE_ROWS`, so every chunk of it takes the pinned path, tails included) and the layer has integer
/// width (`k2` even), run the row-invariant `cublasLt` prefill GEMM with `pws` — the E4M3 arm
/// (`forward_prefill_pinned_fp8`) when `REXL3_LFM3_FP8_PREFILL` is on and the device takes it, else the fp16
/// pinned GEMM. The arm is a property of the process, never of `m`. Otherwise the existing decode/verify path,
/// untouched. Decode, chain verify, tree verify and `score_rows` never set `prefill_pinned`.
#[allow(clippy::too_many_arguments)]
fn run_trunk_linear(
    sm121: bool,
    prefill_pinned: bool,
    w: &Exl3Weights,
    x: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    use_plan: bool,
    ws: &mut DevBuf,
    pws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if m == 0 {
        return Ok(());
    }
    if prefill_pinned && w.k2 % 2 == 0 {
        if w.k <= gb_cuda::exl3_linear::MAX_FP8_K && lfm3_prefill_fp8_enabled() {
            return w.forward_prefill_pinned_fp8(x, y, m, Dtype::BF16, pws, st);
        }
        return w.forward_prefill_pinned(x, y, m, Dtype::BF16, pws, st);
    }
    run_linear(sm121, w, x, y, m, use_plan, ws, st)
}

/// The FFN `(w1, w3)` pair on `sm_121`: at most 32 rows and matching even `k2`/codebook run one NT=2 grouped decode
/// plan `(sk = 1, wk = 4)` — a single grouped launch finishing into `gate` / `up` in-kernel (no split partials, no
/// `rot_out` launch). Otherwise each layer takes [`run_linear`]'s proven plan. A layer's bits are its own
/// `forward_plan(..., 1, 4)`'s at every row count.
#[allow(clippy::too_many_arguments)]
fn run_w1_w3(
    sm121: bool,
    w1: &Exl3Weights,
    w3: &Exl3Weights,
    x: &DevBuf,
    gate: &mut DevBuf,
    up: &mut DevBuf,
    m: usize,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if m == 0 {
        return Ok(());
    }
    if sm121
        && m <= 64
        && w1.k2 == w3.k2
        && w1.k2 % 2 == 0
        && w1.codebook == w3.codebook
        && lfm3_sm121_plan(w1.k, w1.n) == Some((1, 4))
        && lfm3_sm121_plan(w3.k, w3.n) == Some((1, 4))
        && ws.bytes() >= gb_cuda::exl3_split::batch_workspace_bytes_plan(&[w1, w3], m, 1)
    {
        return gb_cuda::exl3_split::forward_batch_plan(&[w1, w3], &[x, x], &mut [&mut *gate, &mut *up], m, 1, 4, ws, st);
    }
    run_linear(sm121, w1, x, gate, m, true, ws, st)?;
    run_linear(sm121, w3, x, up, m, true, ws, st)
}

/// FFN down projection `w2` on BF16 `gate` / `up`: for `rows <= 32` with an even `k2` and the pinned plan's
/// workspace in `ws`, fuse `glue::swiglu` + EXL3's rotate-in into one `swiglu_rot_in_frag` launch and run
/// `forward_plan_prerotated` (minus 24 swiglu launches, 24 rot_in launches and the 18 MB `mlp_act` round trip per
/// round; bit-for-bit the unfused path). Otherwise `glue::swiglu` + [`run_linear`].
#[allow(clippy::too_many_arguments)]
fn run_w2(
    sm121: bool,
    w2: &Exl3Weights,
    gate: &DevBuf,
    up: &DevBuf,
    act: &mut DevBuf,
    xh: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    inter: usize,
    hidden: usize,
    plan: (usize, usize),
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    let frag = rows > 16;
    let m_pad = rows.div_ceil(16) * 16;
    let can_fuse = rows <= 64
        && w2.k == inter
        && w2.n == hidden
        && w2.k2 % 2 == 0
        && w2.k % 128 == 0
        && w2.n % 128 == 0
        && gate.bytes() >= rows * w2.k * 2
        && up.bytes() >= rows * w2.k * 2
        && xh.bytes() >= m_pad * w2.k * 2
        && ws.bytes() >= w2.workspace_bytes_plan(rows, plan.0);
    if can_fuse {
        lfm3_ops::swiglu_rot_in_frag(gate, up, w2.suh_buf(), xh, rows, w2.k, frag, st)?;
        w2.forward_plan_prerotated(xh, out, rows, plan.0, plan.1, ws, st)?;
    } else {
        unsafe {
            glue::swiglu(gate.ptr(), up.ptr(), act.ptr(), rows * w2.k, st)?;
        }
        run_linear(sm121, w2, act, out, rows, true, ws, st)?;
    }
    Ok(())
}

/// The `(sk, wk)` plan `run_linear` takes for `w` at `rows <= 32` (with its proven plan when `use_plan`), or `None`
/// when the pre-rotated decode path cannot reproduce exactly that plan (so the caller keeps the unfused path, bit for bit).
fn fused_single_plan(
    sm121: bool,
    w: &Exl3Weights,
    rows: usize,
    hidden: usize,
    use_plan: bool,
    ws_bytes: usize,
) -> Option<(usize, usize)> {
    if rows == 0 || rows > 64 || hidden % 128 != 0 || w.k != hidden || w.k2 % 2 != 0 || w.k % 128 != 0 || w.n % 128 != 0 {
        return None;
    }
    if use_plan && sm121 && rows <= 64 {
        if let Some((sk, wk)) = lfm3_sm121_plan(w.k, w.n) {
            let need = w.workspace_bytes_plan(rows, sk);
            if need != 0 && ws_bytes >= need {
                return Some((sk, wk));
            }
        }
    }
    let (sk, wk) = gb_cuda::exl3_linear::decode_plan(w.k, w.n).ok()?;
    let need = w.workspace_bytes_plan(rows, sk);
    if need == 0 || ws_bytes < need {
        return None;
    }
    Some((sk, wk))
}

/// Queues `v` at the start of `dst` on the model's stream.
fn put<T: Copy>(stage: &mut HostStage, dst: &mut DevBuf, v: &[T], st: &Stream) -> Result<(), CudaError> {
    stage.upload(dst, v, st)
}

/// Tap slot index of layer `l`, if it is one of the five tapped layers.
fn tap_index(l: usize) -> Option<usize> {
    TAP_LAYERS.iter().position(|&x| x == l)
}

impl Lfm3Model {
    pub fn new(cfg: Lfm3Config, weights: DeviceWeights, state: State, scratch: Scratch) -> Result<Self, CudaError> {
        let stream = Stream::new_nonblocking()?;
        let slots = state.slots;
        let lr = (scratch.logits.bytes() / (cfg.vocab * 2)).max(1);
        let sm121 = gb_cuda::exl3_linear::is_sm_121();
        let mut exl3_bytes = weights.exl3_workspace_bytes(MAX_DECODE_ROWS);
        // the grouped QKV launch's workspace at its 16-row domain (three layers side by side)
        if let Some(a) = weights.layers.iter().find_map(|l| match &l.op {
            LayerOp::Attn(a) => Some(a),
            LayerOp::Conv(_) => None,
        }) {
            exl3_bytes = exl3_bytes.max(gb_cuda::exl3_split::batch_workspace_bytes(&[&a.q_proj, &a.k_proj, &a.v_proj], 16));
            // the planned NT=2..4 grouped QKV launch at its 64-row domain (three layers side by side, sk = 4)
            exl3_bytes =
                exl3_bytes.max(gb_cuda::exl3_split::batch_workspace_bytes_plan(&[&a.q_proj, &a.k_proj, &a.v_proj], 64, 4));
        }
        // the planned NT=2..4 grouped FFN (w1, w3) launch at its 64-row domain (two layers side by side, sk = 1, ZERO partials)
        if let Some(l) = weights.layers.first() {
            exl3_bytes = exl3_bytes.max(gb_cuda::exl3_split::batch_workspace_bytes_plan(&[&l.ffn.w1, &l.ffn.w3], 64, 1));
        }
        // the planned decode paths need the split-K workspace at the plan's row bound (64 rows)
        if sm121 {
            let mut plan_bytes = 0usize;
            let mut take = |w: &Exl3Weights| {
                if let Some((sk, _)) = lfm3_sm121_plan(w.k, w.n) {
                    plan_bytes = plan_bytes.max(w.workspace_bytes_plan(64, sk));
                }
            };
            take(&weights.lm_head);
            for l in &weights.layers {
                match &l.op {
                    LayerOp::Conv(c) => {
                        take(&c.in_proj);
                        take(&c.out_proj);
                    }
                    LayerOp::Attn(a) => {
                        take(&a.q_proj);
                        take(&a.k_proj);
                        take(&a.v_proj);
                        take(&a.o_proj);
                    }
                }
                take(&l.ffn.w1);
                take(&l.ffn.w3);
                take(&l.ffn.w2);
            }
            exl3_bytes = exl3_bytes.max(plan_bytes);
        }
        let exl3_bytes = exl3_bytes.max(64);
        let exl3_ws = DevBuf::zeroed(exl3_bytes)?;
        // the pinned prefill path's workspace: the widest trunk linear and fused SwiGLU FFN at a full piece, priced
        // at the max of the fp16 pinned and E4M3 prefill layouts so `REXL3_LFM3_FP8_PREFILL` can be flipped without
        // a realloc (330 MiB fp16 / 165 MiB fp8 at 4096 rows, well inside ACTIVATION_RESERVE).
        let prefill_bytes = prefill_workspace_bytes(&weights, scratch.max_rows)
            .max(prefill_fp8_workspace_bytes(&weights, scratch.max_rows))
            .max(gb_cuda::exl3_linear::prefill_ffn_scratch_bytes(scratch.max_rows, cfg.hidden, cfg.intermediate))
            .max(gb_cuda::exl3_linear::prefill_fp8_ffn_scratch_bytes(scratch.max_rows, cfg.hidden, cfg.intermediate))
            .max(gb_cuda::exl3_linear::prefill_qkv_scratch_bytes(
                scratch.max_rows,
                cfg.hidden,
                HEADS * HEAD_DIM,
                KV_HEADS * HEAD_DIM,
                KV_HEADS * HEAD_DIM,
            ))
            .max(gb_cuda::exl3_linear::prefill_fp8_qkv_scratch_bytes(
                scratch.max_rows,
                cfg.hidden,
                HEADS * HEAD_DIM,
                KV_HEADS * HEAD_DIM,
                KV_HEADS * HEAD_DIM,
            ))
            .max(1 << 20);
        let exl3_prefill_ws = DevBuf::zeroed_view(prefill_bytes)?;
        // The pinned prefill GEMM's row invariance is a cuBLAS contract: initialise the handles and check every
        // trunk shape at every row count a prefill piece can take, before any prompt runs (a cuBLAS without the
        // pinned algorithm is a boot error, never a quiet bit change).
        gb_cuda::exl3_linear::prefill_init()?;
        let mut pin_shapes: Vec<(usize, usize)> = trunk_linears(&weights).into_iter().map(|w| (w.k, w.n)).collect();
        pin_shapes.sort_unstable();
        pin_shapes.dedup();
        for (k, n) in pin_shapes {
            for m in 1..=scratch.max_rows {
                gb_cuda::exl3_linear::prefill_pin_check(m, k, n)?;
            }
        }
        let topk_ids = DevBuf::zeroed(lr * 64 * 4)?;
        let topk_vals = DevBuf::zeroed(lr * 64 * 4)?;
        let topk_ws = DevBuf::zeroed(glue::topk_workspace_bytes(lr, cfg.vocab, 64).max(1))?;
        let conv_slots = DevBuf::zeroed(MAX_BATCH * 4)?;
        let conv_row_off = DevBuf::zeroed(MAX_BATCH * 4)?;
        let conv_row_len = DevBuf::zeroed(MAX_BATCH * 4)?;
        let seq_keep = DevBuf::zeroed(MAX_BATCH * 4)?;
        let commit_path = DevBuf::zeroed_view(MAX_NODES * 4)?;
        // tensor-core shared-KV tree attention workspace: sized for the decode, chain-verify, score-rows and tree
        // windows only (<= ATTN_SPLIT_ROWS); prefill pieces run the workspace-free `gqa_attn_prefill_mma`
        let attn_split_ws = DevBuf::zeroed(lfm3_ops::gqa_attn_tree_mma_workspace_bytes(
            scratch.max_rows.min(ATTN_SPLIT_ROWS).max(1),
            HEADS,
            HEAD_DIM,
        ))?;
        // split-K partial keys of the two-stage greedy argmax (one u64 per (row, split), ~2 KB)
        let argmax_ws = DevBuf::zeroed(lfm3_ops::argmax_bf16_workspace_bytes(lr).max(1))?;
        // fused SwiGLU + rotate-in output for w2 (fp16 [64, intermediate], ~983 KB): never aliases exl3_ws
        let w2_xh = DevBuf::zeroed(64 * cfg.intermediate * 2)?;
        // rotated op inputs of the fused producer kernels (fp16 [64, hidden] each, ~768 KB total): never alias exl3_ws
        let rot_xh =
            [DevBuf::zeroed(64 * cfg.hidden * 2)?, DevBuf::zeroed(64 * cfg.hidden * 2)?, DevBuf::zeroed(64 * cfg.hidden * 2)?];
        // the decode plan run_linear takes for w2 at every row count (pinned table entry, else the device default)
        let w2_plan = (if sm121 { lfm3_sm121_plan(cfg.intermediate, cfg.hidden) } else { None })
            .unwrap_or_else(|| gb_cuda::exl3_linear::decode_plan(cfg.intermediate, cfg.hidden).unwrap_or((8, 4)));
        // per conv layer, per slot: a verify round on one slot must not clobber another slot's undo window
        let mut undo = Vec::with_capacity(cfg.conv_count());
        for _ in 0..cfg.conv_count() {
            let mut per_slot = Vec::with_capacity(slots);
            for _ in 0..slots {
                per_slot.push(DevBuf::zeroed_view((CONV_STATE + UNDO_ROWS) * cfg.hidden * 2)?);
            }
            undo.push(per_slot);
        }
        // zeroed buffers were cleared on the legacy default stream: land them before the non-blocking stream reads them
        gb_cuda::rt::device_sync()?;
        let max_rows = scratch.max_rows;
        Ok(Self {
            cfg,
            weights,
            state,
            scratch,
            dflash: None,
            stream,
            stage: HostStage::new(),
            sm121,
            exl3_ws,
            exl3_prefill_ws,
            topk_ids,
            topk_vals,
            topk_ws,
            conv_slots,
            conv_row_off,
            conv_row_len,
            seq_keep,
            commit_path,
            undo,
            attn_split_ws,
            argmax_ws,
            w2_xh,
            w2_plan,
            rot_xh,
            decode_graphs: GraphLru::new(DECODE_GRAPH_CAP),
            graph_refused: HashSet::new(),
            tree_graphs: GraphLru::new(TREE_GRAPH_CAP),
            tree_refused: HashSet::new(),
            batch_tree_graphs: GraphLru::new(64),
            batch_tree_refused: HashSet::new(),
            host_tok: vec![0; max_rows],
            host_pos: vec![0; max_rows],
            host_slot: vec![0; max_rows],
            host_off: vec![0; max_rows],
            host_len: vec![0; max_rows],
            tree_depth: vec![0; MAX_NODES],
            tree_path: vec![-1; MAX_NODES * PATH_STRIDE],
            tree_chain: Vec::with_capacity(MAX_NODES),
            tree_parents: vec![-1; MAX_NODES],
            taps_enabled: false,
            tree: None,
            rounds: vec![None; slots],
            tree_rounds: vec![None; slots],
            batched_passes: vec![0; MAX_BATCH + 1],
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    /// Rows one device pass runs at most.
    pub fn piece_cap(&self) -> usize {
        PIECE_ROWS.min(self.scratch.max_rows).max(1)
    }

    /// Rows the logits buffer can emit at once (at most 64).
    pub fn logit_cap(&self) -> usize {
        (self.scratch.logits.bytes() / (self.cfg.vocab * 2)).max(1)
    }

    /// Maximum combined rows supported by [`Lfm3Model::forward_tree_batch`].
    pub fn batch_tree_cap(&self) -> usize {
        MAX_TREE_ROWS.min(self.tree_cap()).min(self.logit_cap()).min(self.scratch.max_rows)
    }

    pub fn graph_counters(&self) -> GraphCounters {
        let d = self.decode_graphs.graph_counters();
        let t = self.tree_graphs.graph_counters();
        let b = self.batch_tree_graphs.graph_counters();
        GraphCounters {
            replays: d.replays + t.replays + b.replays,
            captures: d.captures + t.captures + b.captures,
            eager_windows: d.eager_windows + t.eager_windows + b.eager_windows,
            capture_failures: d.capture_failures + t.capture_failures + b.capture_failures,
            evictions: d.evictions + t.evictions + b.evictions,
            capture_ms: d.capture_ms + t.capture_ms + b.capture_ms,
            draft_replays: d.draft_replays + t.draft_replays + b.draft_replays,
            draft_captures: d.draft_captures + t.draft_captures + b.draft_captures,
            draft_eager: d.draft_eager + t.draft_eager + b.draft_eager,
        }
    }

    pub fn quiesce(&mut self) -> Result<(), CudaError> {
        self.stream.sync()
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn taps_enabled(&self) -> bool {
        self.taps_enabled
    }

    /// Turn on capture of the five target tap rows for a DFlash2 drafter. Clears any captured
    /// decode graphs: a graph captured without the tap copies must not replay once taps are on.
    pub fn enable_taps(&mut self) -> Result<(), ModelError> {
        if !self.taps_enabled {
            self.stream.sync()?;
            self.decode_graphs.clear();
            self.graph_refused.clear();
            self.tree_graphs.clear();
            self.tree_refused.clear();
            self.batch_tree_graphs.clear();
            self.batch_tree_refused.clear();
            self.taps_enabled = true;
        }
        Ok(())
    }

    /// Attach a validated DFlash2 [`crate::draft::Draft`] to the model. Before any decode graph
    /// is captured. Refuses a draft whose slots or absorb width cannot serve this model.
    pub fn enable_dflash(&mut self, draft: crate::draft::Draft) -> Result<(), ModelError> {
        if self.dflash.is_some() {
            return Err(ModelError::Config("lfm3: a DFlash2 draft is already attached".into()));
        }
        if draft.slots < self.state.slots || draft.max_ctx_rows() < self.piece_cap().min(ABSORB_ROWS) {
            return Err(ModelError::Config(format!(
                "lfm3: the DFlash2 draft has {} slots and absorbs {} rows a call; the model needs {} and {}",
                draft.slots,
                draft.max_ctx_rows(),
                self.state.slots,
                self.piece_cap().min(ABSORB_ROWS)
            )));
        }
        let d = Lfm3Dflash::new(draft, &self.cfg, &self.weights.embed, &self.stream)?;
        self.enable_taps()?;
        self.dflash = Some(d);
        Ok(())
    }

    /// Allocate the tree verify buffers (one window of up to the logits capacity rows) and
    /// enable lattice capture on an attached DFlash2 draft.
    pub fn enable_trees(&mut self) -> Result<(), ModelError> {
        if self.tree.is_none() {
            // the window's row cap: `tree_window_rows`, the same figure `memory::tree_window_bytes` prices
            let cap = super::memory::tree_window_rows(self.scratch.max_rows).max(1);
            let h = self.cfg.hidden;
            let kv = self.cfg.kv_dim();
            let mut bcx = Vec::with_capacity(self.cfg.conv_count());
            for _ in 0..self.cfg.conv_count() {
                bcx.push(DevBuf::zeroed_view(cap * 3 * h * 2)?);
            }
            let mut node_k = Vec::with_capacity(self.cfg.attention_layers().len());
            let mut node_v = Vec::with_capacity(self.cfg.attention_layers().len());
            for _ in 0..self.cfg.attention_layers().len() {
                node_k.push(DevBuf::zeroed_view(cap * kv * 2)?);
                node_v.push(DevBuf::zeroed_view(cap * kv * 2)?);
            }
            let taps = DevBuf::zeroed_view(cap * TAPS * h * 2)?;
            debug_assert_eq!(
                bcx.iter().chain(node_k.iter()).chain(node_v.iter()).map(|b| b.bytes() as u64).sum::<u64>() + taps.bytes() as u64,
                super::memory::tree_window_bytes(&self.cfg, self.scratch.max_rows),
                "TreeBufs allocation differs from the planned tree-window bytes"
            );
            // pointer tables for the two-launch batched commit: every layer's `bcx` / conv state, and
            // every attention layer's node K/V plus the committed cache it folds into (full paged
            // cache or sliding ring). Buffers are allocated once and never move, so the pointers hold
            // for the life of the model.
            let conv_bcx_ptrs: Vec<u64> = bcx.iter().map(dev_ptr).collect();
            let conv_state_ptrs: Vec<u64> = self.state.conv_state.iter().map(dev_ptr).collect();
            let attn_layers = self.cfg.attention_layers();
            let mut kv_k_row_ptrs = Vec::with_capacity(attn_layers.len());
            let mut kv_v_row_ptrs = Vec::with_capacity(attn_layers.len());
            let mut kv_k_cache_ptrs = Vec::with_capacity(attn_layers.len());
            let mut kv_v_cache_ptrs = Vec::with_capacity(attn_layers.len());
            let mut kv_is_ring = Vec::with_capacity(attn_layers.len());
            let (mut fi, mut si) = (0usize, 0usize);
            for (ai, &l) in attn_layers.iter().enumerate() {
                let full = self.cfg.layer_types[l] == "full_attention";
                kv_k_row_ptrs.push(dev_ptr(&node_k[ai]));
                kv_v_row_ptrs.push(dev_ptr(&node_v[ai]));
                if full {
                    kv_k_cache_ptrs.push(dev_ptr(&self.state.full_k[fi]));
                    kv_v_cache_ptrs.push(dev_ptr(&self.state.full_v[fi]));
                    kv_is_ring.push(0i32);
                    fi += 1;
                } else {
                    kv_k_cache_ptrs.push(dev_ptr(&self.state.swa_k[si]));
                    kv_v_cache_ptrs.push(dev_ptr(&self.state.swa_v[si]));
                    kv_is_ring.push(1i32);
                    si += 1;
                }
            }
            let conv_bcx_ptrs = DevBuf::from_slice(&conv_bcx_ptrs)?;
            let conv_state_ptrs = DevBuf::from_slice(&conv_state_ptrs)?;
            let kv_k_row_ptrs = DevBuf::from_slice(&kv_k_row_ptrs)?;
            let kv_v_row_ptrs = DevBuf::from_slice(&kv_v_row_ptrs)?;
            let kv_k_cache_ptrs = DevBuf::from_slice(&kv_k_cache_ptrs)?;
            let kv_v_cache_ptrs = DevBuf::from_slice(&kv_v_cache_ptrs)?;
            let kv_is_ring = DevBuf::from_slice(&kv_is_ring)?;
            gb_cuda::rt::device_sync()?;
            self.tree = Some(TreeBufs {
                cap,
                bcx,
                node_k,
                node_v,
                taps,
                conv_bcx_ptrs,
                conv_state_ptrs,
                kv_k_row_ptrs,
                kv_v_row_ptrs,
                kv_k_cache_ptrs,
                kv_v_cache_ptrs,
                kv_is_ring,
            });
        }
        if let Some(d) = self.dflash.as_mut() {
            d.draft.enable_lattice()?;
        }
        // Pre-capture every tree-verify row bucket at the greedy candidate count (`k_cand = 1`) so serving-time
        // greedy rounds replay resident graphs instead of paying a capture (the calibrate probe warms the
        // default candidate count only). Best effort: a refused capture falls back to eager execution.
        let _ = self.prewarm_tree_graphs(1);
        Ok(())
    }

    /// Pre-capture every tree-verify row bucket `{8, 16, 24, 32, 48, 64}` at candidate count `k_cand` for every slot
    /// (up to the cache cap), so a serving round at that count never pays a graph capture. Each probe runs the same
    /// `forward_tree` path serving runs (padded to its bucket; the tree kernels are read-only on committed state) over
    /// a synthetic chain at an empty context, and its probe round is dropped afterwards.
    pub fn prewarm_tree_graphs(&mut self, k_cand: usize) -> Result<(), ModelError> {
        let Some(tb) = self.tree.as_ref() else {
            return Ok(());
        };
        let max_b = MAX_TREE_ROWS.min(tb.cap).min(self.scratch.max_rows).min(self.logit_cap());
        let slots = self.state.slots.min(8);
        if slots == 0 || max_b < 8 || self.cfg.vocab == 0 {
            return Ok(());
        }
        let k_cand = k_cand.clamp(1, 64);
        let tok = 1000u32.min(self.cfg.vocab.saturating_sub(1) as u32);
        for slot in 0..slots {
            for b in [8usize, 16, 24, 32, 48, 64] {
                if b > max_b {
                    continue;
                }
                let key = TreeGraphKey { slot, base_row: 0, rows: b, k_cand, taps: self.taps_enabled };
                if self.tree_graphs.contains(&key) || self.tree_refused.contains(&key) {
                    continue;
                }
                let tokens = vec![tok; b];
                let parents: Vec<i32> = (0..b as i32).map(|i| i - 1).collect();
                let _ = self.forward_tree(slot, 0, &tokens, &parents, k_cand, 0);
                self.rounds[slot] = None;
                self.tree_rounds[slot] = None;
            }
        }
        self.stream.sync().map_err(ModelError::Cuda)?;
        Ok(())
    }

    /// Pre-warm the attached DFlash2 draft's absorb graph for one accepted path length `n`
    /// (a single-slot tree commit calls `absorb(taps, row0=0, n, slot, pos0)`).
    pub fn prewarm_draft_absorb(&mut self, n: usize) -> Result<(), ModelError> {
        let Self { dflash, scratch, stream, .. } = self;
        let Some(d) = dflash.as_mut() else { return Ok(()) };
        d.draft.absorb(&scratch.taps, 0, n, 0, 0, stream)
    }

    pub fn trees_enabled(&self) -> bool {
        self.tree.is_some()
    }

    /// Rows one tree verify window holds across all requests.
    pub fn tree_cap(&self) -> usize {
        self.tree.as_ref().map_or(0, |t| t.cap)
    }

    /// Give each `(slot, tokens)` the pages positions `0..tokens` need of a shared page pool ([`super::pool`]) and bring the device's
    /// table up to date, before a kernel of the pass that writes them is queued. Nothing to do when every slot owns its pages.
    fn reserve(&mut self, want: impl IntoIterator<Item = (usize, usize)>) -> Result<(), CudaError> {
        let Some(pool) = self.state.pool.as_mut() else { return Ok(()) };
        for (slot, tokens) in want {
            pool.take(slot, tokens).map_err(|e| {
                eprintln!("lfm3: page pool: {e}");
                CudaError(1)
            })?;
        }
        self.write_table()
    }

    fn write_table(&mut self) -> Result<(), CudaError> {
        let Self { state, stage, stream, .. } = self;
        let Some(pool) = state.pool.as_mut() else { return Ok(()) };
        if let Some(ids) = pool.table_to_write() {
            put(stage, &mut state.full_block_table, &ids, stream)?;
            pool.table_written();
        }
        Ok(())
    }

    /// Start `slot` over the full-attention pages of a prefix-cache entry of `len` tokens: the full pages by reference, a partial last page
    /// as a copy. What the slot held goes back first. After an error the slot must be cleared.
    pub fn adopt_pages(&mut self, slot: usize, pages: &[u32], len: usize) -> Result<(), String> {
        let copies = self.state.pool.as_mut().ok_or("no page pool")?.adopt(slot, pages, len)?;
        let plane = kv_plane_page_bytes(&self.cfg) as usize;
        let Self { state, stream, .. } = self;
        for &(from, to) in &copies {
            for buf in state.full_k.iter_mut().chain(state.full_v.iter_mut()) {
                buf.copy_within(to as usize * plane, from as usize * plane, plane, stream)
                    .map_err(|e| format!("page copy: {e}"))?;
            }
        }
        self.write_table().map_err(|e| format!("page table: {e}"))
    }

    /// Clear `slot`'s state, pending verify rounds and tree round.
    pub fn clear_slot(&mut self, slot: usize) -> Result<(), CudaError> {
        if slot < self.state.slots {
            self.rounds[slot] = None;
            self.tree_rounds[slot] = None;
            self.state.clear_slot(slot, &self.cfg, &self.stream)?;
        }
        Ok(())
    }

    /// Release `slot`: clear its state and pending rounds (called when the engine frees it).
    pub fn release(&mut self, slot: usize) {
        if slot < self.state.slots {
            self.rounds[slot] = None;
            self.tree_rounds[slot] = None;
            let _ = self.state.clear_slot(slot, &self.cfg, &self.stream);
        }
    }

    /// Run one serial device pass of `rows` rows (embed, 24 layers, head, top-k) on the model's
    /// stream. Inputs (`scratch.token_ids`, `positions`, `slot_ids`, and the conv sequence
    /// arrays) must already be queued on the stream. `batched` means rows are one-token rows
    /// of distinct slots (per-row slots/positions); otherwise all rows belong to `slot`.
    #[allow(clippy::too_many_arguments)]
    fn serial_body(
        &mut self,
        slot: usize,
        start_pos: usize,
        rows: usize,
        batched: bool,
        images: &[ImageSpan],
        all_rows: bool,
        undo: bool,
        k_cand: usize,
        emit_logits: bool,
        prefill_pinned: bool,
        prefill: bool,
    ) -> Result<(), CudaError> {
        let Self {
            cfg,
            weights,
            state,
            scratch,
            stream,
            stage: _,
            sm121,
            exl3_ws,
            exl3_prefill_ws,
            topk_ids,
            topk_vals,
            topk_ws,
            conv_slots,
            conv_row_off,
            conv_row_len,
            dflash,
            taps_enabled,
            undo: undo_bufs,
            attn_split_ws,
            argmax_ws,
            w2_xh,
            w2_plan,
            rot_xh,
            ..
        } = self;
        let [rot_xh0, ..] = rot_xh;
        let h = cfg.hidden;
        let eps = RMS_EPS;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let out_rows = if all_rows && rows > 1 { rows } else { 1 };
        let frag = rows > 16;
        // Prefill pieces alone take the FlashAttention-2 prefill kernels (`conv7_prefill`,
        // `gqa_attn_prefill_mma`, SWA ring tail commit). Decode, batched decode, chain verify, tree verify
        // and `score_rows` keep the existing row-invariant decode/tree kernels, bit for bit.
        let prefill_mode = prefill && !batched && !undo && !all_rows;
        let attn_split_rows = scratch.max_rows.min(ATTN_SPLIT_ROWS).max(1);

        // 1. Embedding lookup (+ optional multimodal feature splice).
        unsafe {
            glue::embed(weights.embed.ptr(), scratch.token_ids.ptr(), scratch.h_bf16_a.ptr(), rows, h, cfg.vocab, stream)?;
        }
        for span in images {
            if let Some(feats) = feature_ref::<Lfm3ImageFeatures>(span.features.as_ref()) {
                let span_end = span.start.saturating_add(span.tokens);
                let chunk_end = start_pos.saturating_add(rows);
                let lo = span.start.max(start_pos);
                let hi = span_end.min(chunk_end);
                if hi > lo {
                    let dst_row = lo - start_pos;
                    let src_row = lo - span.start;
                    let n = (hi - lo).min(feats.tokens.saturating_sub(src_row));
                    if n > 0 {
                        scratch.h_bf16_a.copy_from_at(dst_row * h * 2, &feats.buf, src_row * h * 2, n * h * 2, stream)?;
                    }
                }
            }
        }

        // 2. The 24 layers.
        // Every default row count (serial 1-row decode, chain verify, batched decode and tree verify) runs the SAME
        // tensor-core shared-KV tree kernel so a row's bits never depend on the row count or path (0-ULP serial ==
        // chain == tree). REXL3_LFM3_ATTN_MODE=legacy is an explicit A/B debug fallback to the old 8-warp kernel.
        let attn_legacy = lfm3_ops::attn_mode_legacy();
        let (mut fi, mut si, mut ci) = (0usize, 0usize, 0usize);
        for l in 0..cfg.layers {
            let lw = &weights.layers[l];
            // Every layer but the first arrives here with its operator_norm already applied to h_bf16_b by the previous
            // layer's fused rmsnorm_add_norm (which also wrote the post-layer residual into h_bf16_a).
            if l == 0 {
                lfm3_ops::rmsnorm(&scratch.h_bf16_a, &lw.operator_norm, &mut scratch.h_bf16_b, rows, h, eps, stream)?;
            }
            match &lw.op {
                LayerOp::Conv(c) => {
                    run_trunk_linear(
                        *sm121,
                        prefill_pinned,
                        &c.in_proj,
                        &scratch.h_bf16_b,
                        &mut scratch.conv_bcx,
                        rows,
                        true,
                        exl3_ws,
                        exl3_prefill_ws,
                        stream,
                    )?;
                    let bcx = scratch.conv_bcx.subview(0, rows * 3 * h * 2);
                    // the slot's own undo window: a verify round on another slot must not overwrite it
                    let undo_opt = if undo && !batched { Some(&undo_bufs[ci][slot]) } else { None };
                    let mut conv_norm_fused = false;
                    if prefill_mode && rows >= 32 {
                        // 2D parallel prefill 7-tap conv: bit-identical to `conv7_forward` (y and final state),
                        // ~8x faster on a 4,096-row piece. Decode / verify (rows < 32) keep `conv7_forward`.
                        let mut y = scratch.conv_out.subview(0, rows * h * 2);
                        lfm3_ops::conv7_prefill(
                            &bcx,
                            &c.conv,
                            &mut state.conv_state[ci],
                            &mut y,
                            slot,
                            rows,
                            h,
                            state.slots,
                            stream,
                        )?;
                        if prefill_pinned && c.out_proj.k2 % 2 == 0 {
                            // Fuse out_proj rot_out + post_operator_norm residual add + ffn_norm (0-ULP):
                            // `h_bf16_c` never touches DRAM.
                            if c.out_proj.k <= gb_cuda::exl3_linear::MAX_FP8_K && lfm3_prefill_fp8_enabled() {
                                c.out_proj.forward_prefill_pinned_fp8_rmsnorm_add_norm(
                                    &scratch.conv_out,
                                    &mut scratch.h_bf16_a,
                                    Some(&mut scratch.h_bf16_b),
                                    &lw.post_operator_norm,
                                    Some(&lw.ffn_norm),
                                    eps,
                                    rows,
                                    Dtype::BF16,
                                    exl3_prefill_ws,
                                    stream,
                                )?;
                            } else {
                                c.out_proj.forward_prefill_pinned_rmsnorm_add_norm(
                                    &scratch.conv_out,
                                    &mut scratch.h_bf16_a,
                                    Some(&mut scratch.h_bf16_b),
                                    &lw.post_operator_norm,
                                    Some(&lw.ffn_norm),
                                    eps,
                                    rows,
                                    Dtype::BF16,
                                    exl3_prefill_ws,
                                    stream,
                                )?;
                            }
                            conv_norm_fused = true;
                        } else {
                            run_trunk_linear(
                                *sm121,
                                prefill_pinned,
                                &c.out_proj,
                                &scratch.conv_out,
                                &mut scratch.h_bf16_c,
                                rows,
                                true,
                                exl3_ws,
                                exl3_prefill_ws,
                                stream,
                            )?;
                        }
                    } else {
                        let conv_out_plan = if !prefill_pinned && !batched && h % 512 == 0 {
                            fused_single_plan(*sm121, &c.out_proj, rows, h, true, exl3_ws.bytes())
                        } else {
                            None
                        };
                        if let Some((sk, wk)) = conv_out_plan {
                            let mut y_unused = scratch.conv_out.subview(0, rows * h * 2);
                            lfm3_ops::conv7_forward_rot_in(
                                &bcx,
                                &c.conv,
                                &mut state.conv_state[ci],
                                &mut y_unused,
                                undo_opt,
                                conv_slots,
                                conv_row_off,
                                conv_row_len,
                                c.out_proj.suh_buf(),
                                rot_xh0,
                                1,
                                rows,
                                h,
                                state.slots,
                                frag,
                                stream,
                            )?;
                            c.out_proj.forward_plan_prerotated(rot_xh0, &mut scratch.h_bf16_c, rows, sk, wk, exl3_ws, stream)?;
                        } else {
                            let mut y = scratch.conv_out.subview(0, rows * h * 2);
                            if batched {
                                lfm3_ops::conv7_forward(
                                    &bcx,
                                    &c.conv,
                                    &mut state.conv_state[ci],
                                    &mut y,
                                    undo_opt,
                                    &scratch.slot_ids,
                                    conv_row_off,
                                    conv_row_len,
                                    rows,
                                    h,
                                    state.slots,
                                    stream,
                                )?;
                            } else {
                                lfm3_ops::conv7_forward(
                                    &bcx,
                                    &c.conv,
                                    &mut state.conv_state[ci],
                                    &mut y,
                                    undo_opt,
                                    conv_slots,
                                    conv_row_off,
                                    conv_row_len,
                                    1,
                                    h,
                                    state.slots,
                                    stream,
                                )?;
                            }
                            if prefill_pinned && c.out_proj.k2 % 2 == 0 {
                                if c.out_proj.k <= gb_cuda::exl3_linear::MAX_FP8_K && lfm3_prefill_fp8_enabled() {
                                    c.out_proj.forward_prefill_pinned_fp8_rmsnorm_add_norm(
                                        &scratch.conv_out,
                                        &mut scratch.h_bf16_a,
                                        Some(&mut scratch.h_bf16_b),
                                        &lw.post_operator_norm,
                                        Some(&lw.ffn_norm),
                                        eps,
                                        rows,
                                        Dtype::BF16,
                                        exl3_prefill_ws,
                                        stream,
                                    )?;
                                } else {
                                    c.out_proj.forward_prefill_pinned_rmsnorm_add_norm(
                                        &scratch.conv_out,
                                        &mut scratch.h_bf16_a,
                                        Some(&mut scratch.h_bf16_b),
                                        &lw.post_operator_norm,
                                        Some(&lw.ffn_norm),
                                        eps,
                                        rows,
                                        Dtype::BF16,
                                        exl3_prefill_ws,
                                        stream,
                                    )?;
                                }
                                conv_norm_fused = true;
                            } else {
                                run_trunk_linear(
                                    *sm121,
                                    prefill_pinned,
                                    &c.out_proj,
                                    &scratch.conv_out,
                                    &mut scratch.h_bf16_c,
                                    rows,
                                    true,
                                    exl3_ws,
                                    exl3_prefill_ws,
                                    stream,
                                )?;
                            }
                        }
                    }
                    if !conv_norm_fused {
                        lfm3_ops::rmsnorm_add_norm(
                            &scratch.h_bf16_c,
                            &lw.post_operator_norm,
                            &mut scratch.h_bf16_a,
                            &lw.ffn_norm,
                            &mut scratch.h_bf16_b,
                            rows,
                            h,
                            eps,
                            stream,
                        )?;
                    }
                    ci += 1;
                }
                LayerOp::Attn(a) => {
                    let mut qkv_grouped = false;
                    if !prefill_pinned
                        && rows <= 64
                        && a.q_proj.k2 == a.k_proj.k2
                        && a.k_proj.k2 == a.v_proj.k2
                        && a.q_proj.k2 % 2 == 0
                        && a.q_proj.codebook == a.k_proj.codebook
                        && a.k_proj.codebook == a.v_proj.codebook
                    {
                        // NT=2 grouped decode plan (sk = 4, wk = 4): one rotated-input launch + one grouped
                        // decode launch + one finish launch for all three projections; bits == q/k/v default (4, 4).
                        gb_cuda::exl3_split::forward_batch_plan(
                            &[&a.q_proj, &a.k_proj, &a.v_proj],
                            &[&scratch.h_bf16_b, &scratch.h_bf16_b, &scratch.h_bf16_b],
                            &mut [&mut scratch.q, &mut scratch.k, &mut scratch.v],
                            rows,
                            4,
                            4,
                            exl3_ws,
                            stream,
                        )?;
                        qkv_grouped = true;
                    }
                    if !qkv_grouped {
                        if prefill_pinned && a.q_proj.k2 % 2 == 0 && a.k_proj.k2 % 2 == 0 && a.v_proj.k2 % 2 == 0 {
                            // Single-read triple rot_in for (q, k, v): reads `h_bf16_b` once instead of 3x (0-ULP).
                            if a.q_proj.k <= gb_cuda::exl3_linear::MAX_FP8_K && lfm3_prefill_fp8_enabled() {
                                a.q_proj.forward_prefill_pinned_fp8_qkv(
                                    &a.k_proj,
                                    &a.v_proj,
                                    &scratch.h_bf16_b,
                                    &mut scratch.q,
                                    &mut scratch.k,
                                    &mut scratch.v,
                                    rows,
                                    Dtype::BF16,
                                    Dtype::BF16,
                                    exl3_prefill_ws,
                                    stream,
                                )?;
                            } else {
                                a.q_proj.forward_prefill_pinned_qkv(
                                    &a.k_proj,
                                    &a.v_proj,
                                    &scratch.h_bf16_b,
                                    &mut scratch.q,
                                    &mut scratch.k,
                                    &mut scratch.v,
                                    rows,
                                    Dtype::BF16,
                                    Dtype::BF16,
                                    exl3_prefill_ws,
                                    stream,
                                )?;
                            }
                        } else {
                            // q_proj stays on the default (4, 4) plan at every row count so the grouped plan and the
                            // serial decode are bit-identical.
                            for (w, y) in [(&a.q_proj, &mut scratch.q), (&a.k_proj, &mut scratch.k), (&a.v_proj, &mut scratch.v)]
                            {
                                run_trunk_linear(
                                    *sm121,
                                    prefill_pinned,
                                    w,
                                    &scratch.h_bf16_b,
                                    y,
                                    rows,
                                    false,
                                    exl3_ws,
                                    exl3_prefill_ws,
                                    stream,
                                )?;
                            }
                        }
                    }
                    let full = cfg.layer_types[l] == "full_attention";
                    let (rotary, theta, window, ring, mode) = if full {
                        (FULL_ROTARY_PAIRS, FULL_THETA, 0usize, false, 0usize)
                    } else {
                        (SLIDING_ROTARY_PAIRS, SLIDING_THETA, cfg.sliding_window, true, 1usize)
                    };
                    let qbytes = rows * q_dim * 2;
                    let kvbytes = rows * kv_dim * 2;
                    let mut qo = scratch.q_rope.subview(0, qbytes);
                    let mut ko = scratch.k_rope.subview(0, kvbytes);
                    let mut vo = scratch.v.subview(0, kvbytes);
                    let mut ao = scratch.attn_out.subview(0, qbytes);
                    if prefill_mode && !attn_legacy {
                        // Causal FlashAttention-2 prefill attention (`gqa_attn_prefill_mma`, workspace-free) for
                        // EVERY prefill piece (any row count: a 256-row tail chunk of a 4,352-token prompt takes
                        // the exact same chunk-invariant arithmetic as the 4,096-row head chunk).
                        if full {
                            // mode 0: the chunk's rows go into the paged full cache, then the prefill kernel
                            // reads every key from that cache.
                            lfm3_ops::qk_rope_kv_write(
                                &scratch.q,
                                &scratch.k,
                                &scratch.v,
                                &a.q_norm,
                                &a.k_norm,
                                &mut qo,
                                &mut ko,
                                &mut vo,
                                &scratch.positions,
                                Some(&scratch.slot_ids),
                                Some(&state.full_block_table),
                                Some(&state.full_k[fi]),
                                Some(&state.full_v[fi]),
                                rows,
                                HEADS,
                                KV_HEADS,
                                HEAD_DIM,
                                state.max_pages,
                                state.slots,
                                rotary,
                                theta,
                                eps,
                                0,
                                stream,
                            )?;
                            lfm3_ops::gqa_attn_prefill_mma(
                                &qo,
                                &state.full_k[fi],
                                &state.full_v[fi],
                                None,
                                None,
                                Some(&state.full_block_table),
                                &mut ao,
                                slot,
                                start_pos,
                                rows,
                                HEADS,
                                KV_HEADS,
                                HEAD_DIM,
                                0,
                                state.max_pages,
                                state.slots,
                                false,
                                scale,
                                stream,
                            )?;
                        } else {
                            // mode 3 (rope-only): qo / ko / vo are written, the intact 512-token sliding ring
                            // history is NOT touched; the prefill kernel reads `[ring history || chunk K/V]`
                            // (0 extra KV bytes) and `swa_ring_commit_tail` folds the piece's tail into the
                            // ring afterwards (ring identical to writing every row in order with mode 1).
                            lfm3_ops::qk_rope_kv_write(
                                &scratch.q,
                                &scratch.k,
                                &scratch.v,
                                &a.q_norm,
                                &a.k_norm,
                                &mut qo,
                                &mut ko,
                                &mut vo,
                                &scratch.positions,
                                Some(&scratch.slot_ids),
                                None,
                                None,
                                None,
                                rows,
                                HEADS,
                                KV_HEADS,
                                HEAD_DIM,
                                state.max_pages,
                                state.slots,
                                rotary,
                                theta,
                                eps,
                                3,
                                stream,
                            )?;
                            lfm3_ops::gqa_attn_prefill_mma(
                                &qo,
                                &state.swa_k[si],
                                &state.swa_v[si],
                                Some(&ko),
                                Some(&vo),
                                None,
                                &mut ao,
                                slot,
                                start_pos,
                                rows,
                                HEADS,
                                KV_HEADS,
                                HEAD_DIM,
                                window,
                                state.max_pages,
                                state.slots,
                                true,
                                scale,
                                stream,
                            )?;
                            lfm3_ops::swa_ring_commit_tail(
                                &ko,
                                &vo,
                                &mut state.swa_k[si],
                                &mut state.swa_v[si],
                                slot,
                                start_pos,
                                rows,
                                KV_HEADS,
                                HEAD_DIM,
                                state.slots,
                                stream,
                            )?;
                        }
                    } else {
                        // Decode, batched decode, chain verify, tree verify and `score_rows` keep the existing
                        // row-invariant tree-MMA path (0-ULP serial == chain == tree); `REXL3_LFM3_ATTN_MODE=legacy`
                        // is the explicit A/B debug fallback to the old 8-warp kernel.
                        if attn_legacy && prefill_mode && !full && rows > RING_TOKENS - SLIDING_WINDOW {
                            // the legacy mode-1 ring write wraps past 256 rows within one piece
                            return Err(CudaError(1));
                        }
                        let (k_cache, v_cache, bt) = if full {
                            (Some(&state.full_k[fi]), Some(&state.full_v[fi]), Some(&state.full_block_table))
                        } else {
                            (Some(&state.swa_k[si]), Some(&state.swa_v[si]), None)
                        };
                        lfm3_ops::qk_rope_kv_write(
                            &scratch.q,
                            &scratch.k,
                            &scratch.v,
                            &a.q_norm,
                            &a.k_norm,
                            &mut qo,
                            &mut ko,
                            &mut vo,
                            &scratch.positions,
                            Some(&scratch.slot_ids),
                            bt,
                            k_cache,
                            v_cache,
                            rows,
                            HEADS,
                            KV_HEADS,
                            HEAD_DIM,
                            state.max_pages,
                            state.slots,
                            rotary,
                            theta,
                            eps,
                            mode,
                            stream,
                        )?;
                        if attn_legacy {
                            lfm3_ops::gqa_attn(
                                &qo,
                                k_cache.unwrap(),
                                v_cache.unwrap(),
                                bt,
                                Some(&scratch.slot_ids),
                                &scratch.positions,
                                None,
                                None,
                                None,
                                &mut ao,
                                rows,
                                HEADS,
                                KV_HEADS,
                                HEAD_DIM,
                                window,
                                state.max_pages,
                                state.slots,
                                0,
                                ring,
                                scale,
                                stream,
                            )?;
                        } else {
                            // the tree-attention workspace is sized for ATTN_SPLIT_ROWS (decode/verify/tree widths)
                            if rows > attn_split_rows {
                                return Err(CudaError(1));
                            }
                            lfm3_ops::gqa_attn_tree_mma(
                                &qo,
                                k_cache.unwrap(),
                                v_cache.unwrap(),
                                bt,
                                Some(&scratch.slot_ids),
                                &scratch.positions,
                                None,
                                None,
                                None,
                                &mut ao,
                                rows,
                                HEADS,
                                KV_HEADS,
                                HEAD_DIM,
                                window,
                                state.max_pages,
                                state.slots,
                                0,
                                ring,
                                scale,
                                attn_split_ws,
                                stream,
                            )?;
                        }
                    }
                    let mut o_norm_fused = false;
                    let o_plan =
                        if prefill_pinned { None } else { fused_single_plan(*sm121, &a.o_proj, rows, h, true, exl3_ws.bytes()) };
                    if let Some((sk, wk)) = o_plan {
                        lfm3_ops::gate_mul_rot_in(
                            &scratch.h_bf16_b,
                            &a.gate_proj,
                            &ao,
                            a.o_proj.suh_buf(),
                            rot_xh0,
                            rows,
                            HEADS,
                            h,
                            HEAD_DIM,
                            frag,
                            stream,
                        )?;
                        a.o_proj.forward_plan_prerotated(rot_xh0, &mut scratch.o_out, rows, sk, wk, exl3_ws, stream)?;
                    } else if prefill_pinned && a.o_proj.k2 % 2 == 0 {
                        // Fuse attn_head_gate + o_proj rot_in + o_proj rot_out + post_operator_norm residual add +
                        // ffn_norm (0-ULP): neither gated `attn_out` nor `o_out` touch DRAM. `gate_x` is read in
                        // stage 1 and `normed` (`h_bf16_b`) is written in stage 4 on the same stream.
                        let gate_x = scratch.h_bf16_b.subview(0, rows * h * 2);
                        if a.o_proj.k <= gb_cuda::exl3_linear::MAX_FP8_K && lfm3_prefill_fp8_enabled() {
                            a.o_proj.forward_prefill_pinned_fp8_gated_rmsnorm_add_norm(
                                &scratch.attn_out,
                                &gate_x,
                                &a.gate_proj,
                                HEADS,
                                HEAD_DIM,
                                &mut scratch.h_bf16_a,
                                Some(&mut scratch.h_bf16_b),
                                &lw.post_operator_norm,
                                Some(&lw.ffn_norm),
                                eps,
                                rows,
                                exl3_prefill_ws,
                                stream,
                            )?;
                        } else {
                            a.o_proj.forward_prefill_pinned_gated_rmsnorm_add_norm(
                                &scratch.attn_out,
                                &gate_x,
                                &a.gate_proj,
                                HEADS,
                                HEAD_DIM,
                                &mut scratch.h_bf16_a,
                                Some(&mut scratch.h_bf16_b),
                                &lw.post_operator_norm,
                                Some(&lw.ffn_norm),
                                eps,
                                rows,
                                exl3_prefill_ws,
                                stream,
                            )?;
                        }
                        o_norm_fused = true;
                    } else {
                        lfm3_ops::attn_head_gate(&scratch.h_bf16_b, &a.gate_proj, &mut ao, rows, HEADS, h, HEAD_DIM, stream)?;
                        run_trunk_linear(
                            *sm121,
                            prefill_pinned,
                            &a.o_proj,
                            &scratch.attn_out,
                            &mut scratch.o_out,
                            rows,
                            true,
                            exl3_ws,
                            exl3_prefill_ws,
                            stream,
                        )?;
                    }
                    if !o_norm_fused {
                        lfm3_ops::rmsnorm_add_norm(
                            &scratch.o_out,
                            &lw.post_operator_norm,
                            &mut scratch.h_bf16_a,
                            &lw.ffn_norm,
                            &mut scratch.h_bf16_b,
                            rows,
                            h,
                            eps,
                            stream,
                        )?;
                    }
                    if full {
                        fi += 1;
                    } else {
                        si += 1;
                    }
                }
            }

            // FFN: ffn_norm (already fused into the post-op norm above) -> w3(silu(w1) * w3) -> w2 -> post_ffn_norm +
            // residual, fused with the next layer's operator_norm (or the final embedding_norm on the last layer).
            let mut ffn_norm_fused = false;
            if prefill_pinned {
                // Pinned GEMM path: fuse w1 + w3 + SwiGLU + w2 + post_ffn_norm residual add + next operator_norm
                // so neither [rows, inter] gate/up/act nor [rows, hidden] mlp_out touch DRAM (0-ULP bit-identical).
                if lw.ffn.w1.k2 % 2 == 0 && lw.ffn.w3.k2 % 2 == 0 && lw.ffn.w2.k2 % 2 == 0 {
                    // `ffn_in` is read in stage 1 (w1/w3 rot_in) and `normed` is written in stage 4 (w2 epilogue) on
                    // the same stream, so reusing `h_bf16_b` for the next layer's normed input is strictly ordered.
                    let ffn_in = scratch.h_bf16_b.subview(0, rows * h * 2);
                    let (gamma2, normed): (Option<&DevBuf>, Option<&mut DevBuf>) = if l + 1 < cfg.layers {
                        (Some(&weights.layers[l + 1].operator_norm), Some(&mut scratch.h_bf16_b))
                    } else if emit_logits {
                        (Some(&weights.embedding_norm), Some(&mut scratch.h_bf16_c))
                    } else {
                        (None, None)
                    };
                    if cfg.hidden <= gb_cuda::exl3_linear::MAX_FP8_K
                        && cfg.intermediate <= gb_cuda::exl3_linear::MAX_FP8_K
                        && lfm3_prefill_fp8_enabled()
                    {
                        lw.ffn.w1.forward_prefill_pinned_fp8_ffn_rmsnorm_add_norm(
                            &lw.ffn.w3,
                            &lw.ffn.w2,
                            &ffn_in,
                            &mut scratch.h_bf16_a,
                            normed,
                            &lw.post_ffn_norm,
                            gamma2,
                            eps,
                            rows,
                            Dtype::BF16,
                            exl3_prefill_ws,
                            stream,
                        )?;
                    } else {
                        lw.ffn.w1.forward_prefill_pinned_ffn_rmsnorm_add_norm(
                            &lw.ffn.w3,
                            &lw.ffn.w2,
                            &ffn_in,
                            &mut scratch.h_bf16_a,
                            normed,
                            &lw.post_ffn_norm,
                            gamma2,
                            eps,
                            rows,
                            Dtype::BF16,
                            exl3_prefill_ws,
                            stream,
                        )?;
                    }
                    ffn_norm_fused = true;
                } else {
                    run_trunk_linear(
                        *sm121,
                        prefill_pinned,
                        &lw.ffn.w1,
                        &scratch.h_bf16_b,
                        &mut scratch.mlp_gate,
                        rows,
                        true,
                        exl3_ws,
                        exl3_prefill_ws,
                        stream,
                    )?;
                    run_trunk_linear(
                        *sm121,
                        prefill_pinned,
                        &lw.ffn.w3,
                        &scratch.h_bf16_b,
                        &mut scratch.mlp_up,
                        rows,
                        true,
                        exl3_ws,
                        exl3_prefill_ws,
                        stream,
                    )?;
                    unsafe {
                        glue::swiglu(
                            scratch.mlp_gate.ptr(),
                            scratch.mlp_up.ptr(),
                            scratch.mlp_act.ptr(),
                            rows * cfg.intermediate,
                            stream,
                        )?;
                    }
                    run_trunk_linear(
                        *sm121,
                        prefill_pinned,
                        &lw.ffn.w2,
                        &scratch.mlp_act,
                        &mut scratch.mlp_out,
                        rows,
                        true,
                        exl3_ws,
                        exl3_prefill_ws,
                        stream,
                    )?;
                }
            } else {
                run_w1_w3(
                    *sm121,
                    &lw.ffn.w1,
                    &lw.ffn.w3,
                    &scratch.h_bf16_b,
                    &mut scratch.mlp_gate,
                    &mut scratch.mlp_up,
                    rows,
                    exl3_ws,
                    stream,
                )?;
                run_w2(
                    *sm121,
                    &lw.ffn.w2,
                    &scratch.mlp_gate,
                    &scratch.mlp_up,
                    &mut scratch.mlp_act,
                    w2_xh,
                    &mut scratch.mlp_out,
                    rows,
                    cfg.intermediate,
                    cfg.hidden,
                    *w2_plan,
                    exl3_ws,
                    stream,
                )?;
            }
            if !ffn_norm_fused {
                if l + 1 < cfg.layers {
                    let nl = &weights.layers[l + 1];
                    match &nl.op {
                        LayerOp::Conv(_) => {
                            lfm3_ops::rmsnorm_add_norm(
                                &scratch.mlp_out,
                                &lw.post_ffn_norm,
                                &mut scratch.h_bf16_a,
                                &nl.operator_norm,
                                &mut scratch.h_bf16_b,
                                rows,
                                h,
                                eps,
                                stream,
                            )?;
                        }
                        LayerOp::Attn(_) => {
                            lfm3_ops::rmsnorm_add_norm(
                                &scratch.mlp_out,
                                &lw.post_ffn_norm,
                                &mut scratch.h_bf16_a,
                                &nl.operator_norm,
                                &mut scratch.h_bf16_b,
                                rows,
                                h,
                                eps,
                                stream,
                            )?;
                        }
                    }
                } else {
                    lfm3_ops::rmsnorm_add_norm(
                        &scratch.mlp_out,
                        &lw.post_ffn_norm,
                        &mut scratch.h_bf16_a,
                        &weights.embedding_norm,
                        &mut scratch.h_bf16_c,
                        rows,
                        h,
                        eps,
                        stream,
                    )?;
                }
            }

            // Tap capture: the post-layer residual h of the five tapped layers (h_bf16_a is the exact post-add residual).
            if *taps_enabled {
                if let Some(t) = tap_index(l) {
                    unsafe {
                        glue::copy_rows(scratch.h_bf16_a.ptr(), h, scratch.taps.ptr_at(t * h * 2), TAPS * h, rows, h, stream)?;
                    }
                }
            }
        }

        // 3. Drafter absorb of this pass's rows (before any rollback bookkeeping). Loop over ALL rows in
        // slices of the draft's context-row scratch width (`max_ctx_rows() <= ABSORB_ROWS`): a 4,096-row
        // prefill piece absorbs in two calls and ZERO tap rows are dropped at any row count.
        if let Some(d) = dflash.as_mut() {
            let step = d.draft.max_ctx_rows().min(ABSORB_ROWS).max(1);
            let row_bytes = TAPS * h * 2;
            let draft_fp8 = prefill_pinned && lfm3_prefill_fp8_enabled();
            let mut off = 0usize;
            while off < rows {
                let n = (rows - off).min(step);
                let taps_v = scratch.taps.subview(off * row_bytes, n * row_bytes);
                let pos_v = scratch.positions.subview(off * 4, n * 4);
                let slots_v = scratch.slot_ids.subview(off * 4, n * 4);
                d.draft.absorb_device_fp8(&taps_v, &pos_v, &slots_v, n, draft_fp8, stream).map_err(|e| {
                    eprintln!("lfm3: DFlash2 absorb of {n} rows at {off}: {e}");
                    CudaError(1)
                })?;
                off += n;
            }
        }

        // 4. Final norm (fused into layer 23's post_ffn_norm residual add, into h_bf16_c) and head.
        //    Intermediate prefill pieces (`emit_logits == false`) skip the head, top-k and the host
        //    readback entirely: the pass stays asynchronous on the stream with no host bubble.
        if emit_logits {
            {
                let head_x = if out_rows == rows {
                    scratch.h_bf16_c.subview(0, rows * h * 2)
                } else {
                    scratch.h_bf16_c.subview((rows - 1) * h * 2, h * 2)
                };
                run_linear(*sm121, &weights.lm_head, &head_x, &mut scratch.logits, out_rows, true, exl3_ws, stream)?;
            }
            if k_cand == 1 {
                // greedy decode: vectorized top-1 argmax (same bits and tie-breaking as glue::topk with count 1)
                lfm3_ops::argmax_bf16_ws(&scratch.logits, topk_ids, topk_vals, &mut *argmax_ws, out_rows, cfg.vocab, stream)?;
            } else {
                unsafe {
                    glue::topk(
                        scratch.logits.ptr(),
                        out_rows,
                        cfg.vocab,
                        k_cand,
                        topk_ids.ptr(),
                        topk_vals.ptr(),
                        topk_ws.ptr(),
                        topk_ws.bytes(),
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// One tree-verify device pass for `rows` nodes (all rows emit) whose buffers live at
    /// `base_row..base_row + rows` of [`TreeBufs`]. Inputs (`token_ids`, `positions`,
    /// `slot_ids`, `scratch.tree.parent`, `scratch.tree.path`) are queued on the stream.
    /// The committed context length is not a host scalar here: `gqa_attn_tree_mma` receives
    /// `ctx_len = usize::MAX`, which reads it on device from `scratch.positions[0]` (the root
    /// row, at `first_position`).
    fn tree_body(&mut self, slot: usize, rows: usize, base_row: usize, k_cand: usize) -> Result<(), CudaError> {
        let Self {
            cfg,
            weights,
            state,
            scratch,
            stream,
            sm121,
            exl3_ws,
            topk_ids,
            topk_vals,
            topk_ws,
            tree,
            taps_enabled,
            attn_split_ws,
            argmax_ws,
            w2_xh,
            w2_plan,
            rot_xh,
            ..
        } = self;
        let [rot_xh0, ..] = rot_xh;
        let h = cfg.hidden;
        let eps = RMS_EPS;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let tb = tree.as_ref().ok_or(CudaError(1))?;
        if base_row + rows > tb.cap {
            return Err(CudaError(1));
        }
        let attn_split_rows = scratch.max_rows.min(ATTN_SPLIT_ROWS).max(1);
        if rows > attn_split_rows {
            return Err(CudaError(1));
        }
        let out_rows = rows;
        let frag = rows > 16;

        unsafe {
            glue::embed(weights.embed.ptr(), scratch.token_ids.ptr(), scratch.h_bf16_a.ptr(), rows, h, cfg.vocab, stream)?;
        }

        let attn_legacy = lfm3_ops::attn_mode_legacy();
        let (mut fi, mut si, mut ai, mut ci) = (0usize, 0usize, 0usize, 0usize);
        for l in 0..cfg.layers {
            let lw = &weights.layers[l];
            // Every layer but the first arrives here with operator_norm already applied to h_bf16_b by the previous
            // layer's fused rmsnorm_add_norm (which also wrote the post-layer residual into h_bf16_a).
            if l == 0 {
                lfm3_ops::rmsnorm(&scratch.h_bf16_a, &lw.operator_norm, &mut scratch.h_bf16_b, rows, h, eps, stream)?;
            }
            match &lw.op {
                LayerOp::Conv(c) => {
                    let bcx_bytes = rows * 3 * h * 2;
                    let mut bcx_view = tb.bcx[ci].subview(base_row * 3 * h * 2, bcx_bytes);
                    run_linear(*sm121, &c.in_proj, &scratch.h_bf16_b, &mut bcx_view, rows, true, exl3_ws, stream)?;
                    let bcx_ro = tb.bcx[ci].subview(base_row * 3 * h * 2, bcx_bytes);
                    if let Some((sk, wk)) = fused_single_plan(*sm121, &c.out_proj, rows, h, true, exl3_ws.bytes()) {
                        lfm3_ops::conv7_tree_rot_in(
                            &bcx_ro,
                            &c.conv,
                            &state.conv_state[ci],
                            &scratch.tree.parent,
                            c.out_proj.suh_buf(),
                            rot_xh0,
                            rows,
                            h,
                            slot,
                            state.slots,
                            frag,
                            stream,
                        )?;
                        c.out_proj.forward_plan_prerotated(rot_xh0, &mut scratch.h_bf16_c, rows, sk, wk, exl3_ws, stream)?;
                    } else {
                        let mut y = scratch.conv_out.subview(0, rows * h * 2);
                        lfm3_ops::conv7_tree(
                            &bcx_ro,
                            &c.conv,
                            &state.conv_state[ci],
                            &scratch.tree.parent,
                            &mut y,
                            rows,
                            h,
                            slot,
                            state.slots,
                            stream,
                        )?;
                        run_linear(*sm121, &c.out_proj, &scratch.conv_out, &mut scratch.h_bf16_c, rows, true, exl3_ws, stream)?;
                    }
                    lfm3_ops::rmsnorm_add_norm(
                        &scratch.h_bf16_c,
                        &lw.post_operator_norm,
                        &mut scratch.h_bf16_a,
                        &lw.ffn_norm,
                        &mut scratch.h_bf16_b,
                        rows,
                        h,
                        eps,
                        stream,
                    )?;
                    ci += 1;
                }
                LayerOp::Attn(a) => {
                    let mut qkv_grouped = false;
                    if rows <= 64
                        && a.q_proj.k2 == a.k_proj.k2
                        && a.k_proj.k2 == a.v_proj.k2
                        && a.q_proj.k2 % 2 == 0
                        && a.q_proj.codebook == a.k_proj.codebook
                        && a.k_proj.codebook == a.v_proj.codebook
                    {
                        // NT=2 grouped decode plan (sk = 4, wk = 4); bits == q/k/v default (4, 4).
                        gb_cuda::exl3_split::forward_batch_plan(
                            &[&a.q_proj, &a.k_proj, &a.v_proj],
                            &[&scratch.h_bf16_b, &scratch.h_bf16_b, &scratch.h_bf16_b],
                            &mut [&mut scratch.q, &mut scratch.k, &mut scratch.v],
                            rows,
                            4,
                            4,
                            exl3_ws,
                            stream,
                        )?;
                        qkv_grouped = true;
                    }
                    if !qkv_grouped {
                        // q_proj stays on the default (4, 4) plan at every row count so the grouped plan and the
                        // serial decode are bit-identical.
                        run_linear(*sm121, &a.q_proj, &scratch.h_bf16_b, &mut scratch.q, rows, false, exl3_ws, stream)?;
                        run_linear(*sm121, &a.k_proj, &scratch.h_bf16_b, &mut scratch.k, rows, false, exl3_ws, stream)?;
                        run_linear(*sm121, &a.v_proj, &scratch.h_bf16_b, &mut scratch.v, rows, false, exl3_ws, stream)?;
                    }
                    let full = cfg.layer_types[l] == "full_attention";
                    let (rotary, theta, window, ring) = if full {
                        (FULL_ROTARY_PAIRS, FULL_THETA, 0usize, false)
                    } else {
                        (SLIDING_ROTARY_PAIRS, SLIDING_THETA, cfg.sliding_window, true)
                    };
                    let qbytes = rows * q_dim * 2;
                    let kvbytes = rows * kv_dim * 2;
                    let kv_off = base_row * kv_dim * 2;
                    let node_k_view = tb.node_k[ai].subview(kv_off, kvbytes);
                    let node_v_view = tb.node_v[ai].subview(kv_off, kvbytes);
                    let mut qo = scratch.q_rope.subview(0, qbytes);
                    let mut ko = scratch.k_rope.subview(0, kvbytes);
                    let mut vo = scratch.v.subview(0, kvbytes);
                    // mode 2: node-indexed tree K/V scratch (node_k_view / node_v_view), no cache write
                    lfm3_ops::qk_rope_kv_write(
                        &scratch.q,
                        &scratch.k,
                        &scratch.v,
                        &a.q_norm,
                        &a.k_norm,
                        &mut qo,
                        &mut ko,
                        &mut vo,
                        &scratch.positions,
                        None,
                        None,
                        Some(&node_k_view),
                        Some(&node_v_view),
                        rows,
                        HEADS,
                        KV_HEADS,
                        HEAD_DIM,
                        state.max_pages,
                        state.slots,
                        rotary,
                        theta,
                        eps,
                        2,
                        stream,
                    )?;
                    let (k_cache, v_cache, bt) = if full {
                        (&state.full_k[fi], &state.full_v[fi], Some(&state.full_block_table))
                    } else {
                        (&state.swa_k[si], &state.swa_v[si], None)
                    };
                    let mut ao = scratch.attn_out.subview(0, qbytes);
                    if attn_legacy {
                        lfm3_ops::gqa_attn(
                            &qo,
                            k_cache,
                            v_cache,
                            bt,
                            Some(&scratch.slot_ids),
                            &scratch.positions,
                            Some(&node_k_view),
                            Some(&node_v_view),
                            Some(&scratch.tree.path),
                            &mut ao,
                            rows,
                            HEADS,
                            KV_HEADS,
                            HEAD_DIM,
                            window,
                            state.max_pages,
                            state.slots,
                            // pinned contract: usize::MAX reads committed ctx_len from device positions[0]
                            usize::MAX,
                            ring,
                            scale,
                            stream,
                        )?;
                    } else {
                        lfm3_ops::gqa_attn_tree_mma(
                            &qo,
                            k_cache,
                            v_cache,
                            bt,
                            Some(&scratch.slot_ids),
                            &scratch.positions,
                            Some(&node_k_view),
                            Some(&node_v_view),
                            Some(&scratch.tree.path),
                            &mut ao,
                            rows,
                            HEADS,
                            KV_HEADS,
                            HEAD_DIM,
                            window,
                            state.max_pages,
                            state.slots,
                            // pinned contract: usize::MAX reads committed ctx_len from device positions[0]
                            usize::MAX,
                            ring,
                            scale,
                            attn_split_ws,
                            stream,
                        )?;
                    }
                    let o_plan = fused_single_plan(*sm121, &a.o_proj, rows, h, true, exl3_ws.bytes());
                    if let Some((sk, wk)) = o_plan {
                        lfm3_ops::gate_mul_rot_in(
                            &scratch.h_bf16_b,
                            &a.gate_proj,
                            &ao,
                            a.o_proj.suh_buf(),
                            rot_xh0,
                            rows,
                            HEADS,
                            h,
                            HEAD_DIM,
                            frag,
                            stream,
                        )?;
                        a.o_proj.forward_plan_prerotated(rot_xh0, &mut scratch.o_out, rows, sk, wk, exl3_ws, stream)?;
                    } else {
                        lfm3_ops::attn_head_gate(&scratch.h_bf16_b, &a.gate_proj, &mut ao, rows, HEADS, h, HEAD_DIM, stream)?;
                        run_linear(*sm121, &a.o_proj, &scratch.attn_out, &mut scratch.o_out, rows, true, exl3_ws, stream)?;
                    }
                    lfm3_ops::rmsnorm_add_norm(
                        &scratch.o_out,
                        &lw.post_operator_norm,
                        &mut scratch.h_bf16_a,
                        &lw.ffn_norm,
                        &mut scratch.h_bf16_b,
                        rows,
                        h,
                        eps,
                        stream,
                    )?;
                    if full {
                        fi += 1;
                    } else {
                        si += 1;
                    }
                    ai += 1;
                }
            }

            // FFN: ffn_norm (already fused into the post-op norm above) -> w3(silu(w1) * w3) -> w2 -> post_ffn_norm +
            // residual, fused with the next layer's operator_norm (or the final embedding_norm on the last layer).
            run_w1_w3(
                *sm121,
                &lw.ffn.w1,
                &lw.ffn.w3,
                &scratch.h_bf16_b,
                &mut scratch.mlp_gate,
                &mut scratch.mlp_up,
                rows,
                exl3_ws,
                stream,
            )?;
            run_w2(
                *sm121,
                &lw.ffn.w2,
                &scratch.mlp_gate,
                &scratch.mlp_up,
                &mut scratch.mlp_act,
                w2_xh,
                &mut scratch.mlp_out,
                rows,
                cfg.intermediate,
                cfg.hidden,
                *w2_plan,
                exl3_ws,
                stream,
            )?;
            if l + 1 < cfg.layers {
                let nl = &weights.layers[l + 1];
                match &nl.op {
                    LayerOp::Conv(_) => {
                        lfm3_ops::rmsnorm_add_norm(
                            &scratch.mlp_out,
                            &lw.post_ffn_norm,
                            &mut scratch.h_bf16_a,
                            &nl.operator_norm,
                            &mut scratch.h_bf16_b,
                            rows,
                            h,
                            eps,
                            stream,
                        )?;
                    }
                    LayerOp::Attn(_) => {
                        lfm3_ops::rmsnorm_add_norm(
                            &scratch.mlp_out,
                            &lw.post_ffn_norm,
                            &mut scratch.h_bf16_a,
                            &nl.operator_norm,
                            &mut scratch.h_bf16_b,
                            rows,
                            h,
                            eps,
                            stream,
                        )?;
                    }
                }
            } else {
                lfm3_ops::rmsnorm_add_norm(
                    &scratch.mlp_out,
                    &lw.post_ffn_norm,
                    &mut scratch.h_bf16_a,
                    &weights.embedding_norm,
                    &mut scratch.h_bf16_c,
                    rows,
                    h,
                    eps,
                    stream,
                )?;
            }

            if *taps_enabled {
                if let Some(t) = tap_index(l) {
                    unsafe {
                        glue::copy_rows(scratch.h_bf16_a.ptr(), h, scratch.taps.ptr_at(t * h * 2), TAPS * h, rows, h, stream)?;
                    }
                }
            }
        }

        // Final norm fused into layer 23's post_ffn_norm residual add (into h_bf16_c); head over every node row.
        run_linear(*sm121, &weights.lm_head, &scratch.h_bf16_c, &mut scratch.logits, out_rows, true, exl3_ws, stream)?;
        if k_cand == 1 {
            // greedy: vectorized top-1 argmax (same bits and tie-breaking as glue::topk with count 1)
            lfm3_ops::argmax_bf16_ws(&scratch.logits, topk_ids, topk_vals, &mut *argmax_ws, out_rows, cfg.vocab, stream)?;
        } else {
            unsafe {
                glue::topk(
                    scratch.logits.ptr(),
                    rows,
                    cfg.vocab,
                    k_cand,
                    topk_ids.ptr(),
                    topk_vals.ptr(),
                    topk_ws.ptr(),
                    topk_ws.bytes(),
                    stream,
                )?;
            }
        }
        // Keep the window's tap rows for the accepted path's DFlash2 absorb.
        if *taps_enabled {
            let row_bytes = TAPS * h * 2;
            let mut tap_dst = tree.as_mut().ok_or(CudaError(1))?.taps.subview(base_row * row_bytes, rows * row_bytes);
            // copy the pass's tap rows into the tree's window buffer
            tap_dst.copy_from_at(0, &scratch.taps, 0, rows * row_bytes, stream)?;
        }
        Ok(())
    }

    /// Multi-stream batched tree verify body: runs all 143 EXL3 linear projections, norms, RoPE,
    /// head-gate, FFN, lm_head, and argmax/topk ONCE across all `rows` packed from `slices`
    /// (`(slot, base_row, slice_len)`), while executing `conv7_tree` and `gqa_attn_tree_mma` per
    /// stream slice so every stream stays 100% isolated on the fast `uniform_slot >= 0` path.
    fn tree_body_batch(&mut self, slices: &[(usize, usize, usize)], rows: usize, k_cand: usize) -> Result<(), CudaError> {
        let Self {
            cfg,
            weights,
            state,
            scratch,
            stream,
            sm121,
            taps_enabled,
            exl3_ws,
            topk_ids,
            topk_vals,
            topk_ws,
            attn_split_ws,
            argmax_ws,
            w2_xh,
            rot_xh,
            w2_plan,
            tree,
            ..
        } = self;
        let rot_xh0 = &mut rot_xh[0];
        let h = cfg.hidden;
        let eps = RMS_EPS;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let tb = tree.as_ref().ok_or(CudaError(1))?;
        if rows > tb.cap || rows > MAX_TREE_ROWS {
            return Err(CudaError(1));
        }
        let attn_split_rows = scratch.max_rows.min(ATTN_SPLIT_ROWS).max(1);
        if rows > attn_split_rows {
            return Err(CudaError(1));
        }
        let out_rows = rows;
        let frag = rows > 16;

        unsafe {
            glue::embed(weights.embed.ptr(), scratch.token_ids.ptr(), scratch.h_bf16_a.ptr(), rows, h, cfg.vocab, stream)?;
        }

        let attn_legacy = lfm3_ops::attn_mode_legacy();
        let (mut fi, mut si, mut ai, mut ci) = (0usize, 0usize, 0usize, 0usize);
        for l in 0..cfg.layers {
            let lw = &weights.layers[l];
            if l == 0 {
                lfm3_ops::rmsnorm(&scratch.h_bf16_a, &lw.operator_norm, &mut scratch.h_bf16_b, rows, h, eps, stream)?;
            }
            match &lw.op {
                LayerOp::Conv(c) => {
                    let bcx_bytes = rows * 3 * h * 2;
                    let mut bcx_view = tb.bcx[ci].subview(0, bcx_bytes);
                    run_linear(*sm121, &c.in_proj, &scratch.h_bf16_b, &mut bcx_view, rows, true, exl3_ws, stream)?;
                    for &(slot_s, base_s, slen_s) in slices {
                        let bcx_s = tb.bcx[ci].subview(base_s * 3 * h * 2, slen_s * 3 * h * 2);
                        let par_s = scratch.tree.parent.subview(base_s * 4, slen_s * 4);
                        let mut y_s = scratch.conv_out.subview(base_s * h * 2, slen_s * h * 2);
                        lfm3_ops::conv7_tree(
                            &bcx_s,
                            &c.conv,
                            &state.conv_state[ci],
                            &par_s,
                            &mut y_s,
                            slen_s,
                            h,
                            slot_s,
                            state.slots,
                            stream,
                        )?;
                    }
                    run_linear(*sm121, &c.out_proj, &scratch.conv_out, &mut scratch.h_bf16_c, rows, true, exl3_ws, stream)?;
                    lfm3_ops::rmsnorm_add_norm(
                        &scratch.h_bf16_c,
                        &lw.post_operator_norm,
                        &mut scratch.h_bf16_a,
                        &lw.ffn_norm,
                        &mut scratch.h_bf16_b,
                        rows,
                        h,
                        eps,
                        stream,
                    )?;
                    ci += 1;
                }
                LayerOp::Attn(a) => {
                    let mut qkv_grouped = false;
                    if rows <= 64
                        && a.q_proj.k2 == a.k_proj.k2
                        && a.k_proj.k2 == a.v_proj.k2
                        && a.q_proj.k2 % 2 == 0
                        && a.q_proj.codebook == a.k_proj.codebook
                        && a.k_proj.codebook == a.v_proj.codebook
                    {
                        gb_cuda::exl3_split::forward_batch_plan(
                            &[&a.q_proj, &a.k_proj, &a.v_proj],
                            &[&scratch.h_bf16_b, &scratch.h_bf16_b, &scratch.h_bf16_b],
                            &mut [&mut scratch.q, &mut scratch.k, &mut scratch.v],
                            rows,
                            4,
                            4,
                            exl3_ws,
                            stream,
                        )?;
                        qkv_grouped = true;
                    }
                    if !qkv_grouped {
                        run_linear(*sm121, &a.q_proj, &scratch.h_bf16_b, &mut scratch.q, rows, false, exl3_ws, stream)?;
                        run_linear(*sm121, &a.k_proj, &scratch.h_bf16_b, &mut scratch.k, rows, false, exl3_ws, stream)?;
                        run_linear(*sm121, &a.v_proj, &scratch.h_bf16_b, &mut scratch.v, rows, false, exl3_ws, stream)?;
                    }
                    let full = cfg.layer_types[l] == "full_attention";
                    let (rotary, theta, window, ring) = if full {
                        (FULL_ROTARY_PAIRS, FULL_THETA, 0usize, false)
                    } else {
                        (SLIDING_ROTARY_PAIRS, SLIDING_THETA, cfg.sliding_window, true)
                    };
                    let qbytes = rows * q_dim * 2;
                    let kvbytes = rows * kv_dim * 2;
                    let node_k_view = tb.node_k[ai].subview(0, kvbytes);
                    let node_v_view = tb.node_v[ai].subview(0, kvbytes);
                    let mut qo = scratch.q_rope.subview(0, qbytes);
                    let mut ko = scratch.k_rope.subview(0, kvbytes);
                    let mut vo = scratch.v.subview(0, kvbytes);
                    lfm3_ops::qk_rope_kv_write(
                        &scratch.q,
                        &scratch.k,
                        &scratch.v,
                        &a.q_norm,
                        &a.k_norm,
                        &mut qo,
                        &mut ko,
                        &mut vo,
                        &scratch.positions,
                        None,
                        None,
                        Some(&node_k_view),
                        Some(&node_v_view),
                        rows,
                        HEADS,
                        KV_HEADS,
                        HEAD_DIM,
                        state.max_pages,
                        state.slots,
                        rotary,
                        theta,
                        eps,
                        2,
                        stream,
                    )?;
                    let (k_cache, v_cache, bt) = if full {
                        (&state.full_k[fi], &state.full_v[fi], Some(&state.full_block_table))
                    } else {
                        (&state.swa_k[si], &state.swa_v[si], None)
                    };
                    for &(_slot_s, base_s, slen_s) in slices {
                        let qo_s = scratch.q_rope.subview(base_s * q_dim * 2, slen_s * q_dim * 2);
                        let slot_s = scratch.slot_ids.subview(base_s * 4, slen_s * 4);
                        let pos_s = scratch.positions.subview(base_s * 4, slen_s * 4);
                        let nk_s = tb.node_k[ai].subview(base_s * kv_dim * 2, slen_s * kv_dim * 2);
                        let nv_s = tb.node_v[ai].subview(base_s * kv_dim * 2, slen_s * kv_dim * 2);
                        let path_s = scratch.tree.path.subview(base_s * PATH_STRIDE * 4, slen_s * PATH_STRIDE * 4);
                        let mut ao_s = scratch.attn_out.subview(base_s * q_dim * 2, slen_s * q_dim * 2);
                        if attn_legacy {
                            lfm3_ops::gqa_attn(
                                &qo_s,
                                k_cache,
                                v_cache,
                                bt,
                                Some(&slot_s),
                                &pos_s,
                                Some(&nk_s),
                                Some(&nv_s),
                                Some(&path_s),
                                &mut ao_s,
                                slen_s,
                                HEADS,
                                KV_HEADS,
                                HEAD_DIM,
                                window,
                                state.max_pages,
                                state.slots,
                                usize::MAX,
                                ring,
                                scale,
                                stream,
                            )?;
                        } else {
                            lfm3_ops::gqa_attn_tree_mma(
                                &qo_s,
                                k_cache,
                                v_cache,
                                bt,
                                Some(&slot_s),
                                &pos_s,
                                Some(&nk_s),
                                Some(&nv_s),
                                Some(&path_s),
                                &mut ao_s,
                                slen_s,
                                HEADS,
                                KV_HEADS,
                                HEAD_DIM,
                                window,
                                state.max_pages,
                                state.slots,
                                usize::MAX,
                                ring,
                                scale,
                                attn_split_ws,
                                stream,
                            )?;
                        }
                    }
                    let mut ao = scratch.attn_out.subview(0, qbytes);
                    let o_plan = fused_single_plan(*sm121, &a.o_proj, rows, h, true, exl3_ws.bytes());
                    if let Some((sk, wk)) = o_plan {
                        lfm3_ops::gate_mul_rot_in(
                            &scratch.h_bf16_b,
                            &a.gate_proj,
                            &ao,
                            a.o_proj.suh_buf(),
                            rot_xh0,
                            rows,
                            HEADS,
                            h,
                            HEAD_DIM,
                            frag,
                            stream,
                        )?;
                        a.o_proj.forward_plan_prerotated(rot_xh0, &mut scratch.o_out, rows, sk, wk, exl3_ws, stream)?;
                    } else {
                        lfm3_ops::attn_head_gate(&scratch.h_bf16_b, &a.gate_proj, &mut ao, rows, HEADS, h, HEAD_DIM, stream)?;
                        run_linear(*sm121, &a.o_proj, &scratch.attn_out, &mut scratch.o_out, rows, true, exl3_ws, stream)?;
                    }
                    lfm3_ops::rmsnorm_add_norm(
                        &scratch.o_out,
                        &lw.post_operator_norm,
                        &mut scratch.h_bf16_a,
                        &lw.ffn_norm,
                        &mut scratch.h_bf16_b,
                        rows,
                        h,
                        eps,
                        stream,
                    )?;
                    if full {
                        fi += 1;
                    } else {
                        si += 1;
                    }
                    ai += 1;
                }
            }

            run_w1_w3(
                *sm121,
                &lw.ffn.w1,
                &lw.ffn.w3,
                &scratch.h_bf16_b,
                &mut scratch.mlp_gate,
                &mut scratch.mlp_up,
                rows,
                exl3_ws,
                stream,
            )?;
            run_w2(
                *sm121,
                &lw.ffn.w2,
                &scratch.mlp_gate,
                &scratch.mlp_up,
                &mut scratch.mlp_act,
                w2_xh,
                &mut scratch.mlp_out,
                rows,
                cfg.intermediate,
                cfg.hidden,
                *w2_plan,
                exl3_ws,
                stream,
            )?;
            if l + 1 < cfg.layers {
                let nl = &weights.layers[l + 1];
                lfm3_ops::rmsnorm_add_norm(
                    &scratch.mlp_out,
                    &lw.post_ffn_norm,
                    &mut scratch.h_bf16_a,
                    &nl.operator_norm,
                    &mut scratch.h_bf16_b,
                    rows,
                    h,
                    eps,
                    stream,
                )?;
            } else {
                lfm3_ops::rmsnorm_add_norm(
                    &scratch.mlp_out,
                    &lw.post_ffn_norm,
                    &mut scratch.h_bf16_a,
                    &weights.embedding_norm,
                    &mut scratch.h_bf16_c,
                    rows,
                    h,
                    eps,
                    stream,
                )?;
            }
            if *taps_enabled {
                if let Some(t) = tap_index(l) {
                    unsafe {
                        glue::copy_rows(scratch.h_bf16_a.ptr(), h, scratch.taps.ptr_at(t * h * 2), TAPS * h, rows, h, stream)?;
                    }
                }
            }
        }

        run_linear(*sm121, &weights.lm_head, &scratch.h_bf16_c, &mut scratch.logits, out_rows, true, exl3_ws, stream)?;

        if k_cand == 1 {
            lfm3_ops::argmax_bf16_ws(&scratch.logits, topk_ids, topk_vals, &mut *argmax_ws, out_rows, cfg.vocab, stream)?;
        } else {
            unsafe {
                glue::topk(
                    scratch.logits.ptr(),
                    rows,
                    cfg.vocab,
                    k_cand,
                    topk_ids.ptr(),
                    topk_vals.ptr(),
                    topk_ws.ptr(),
                    topk_ws.bytes(),
                    stream,
                )?;
            }
        }
        if *taps_enabled {
            let row_bytes = TAPS * h * 2;
            let mut tap_dst = tree.as_mut().ok_or(CudaError(1))?.taps.subview(0, rows * row_bytes);
            tap_dst.copy_from_at(0, &scratch.taps, 0, rows * row_bytes, stream)?;
        }
        Ok(())
    }

    /// Run a decode pass through the CUDA graph cache (`key`), capturing it on first sight.
    #[allow(clippy::too_many_arguments)]
    fn run_graphed(
        &mut self,
        key: DecodeKey,
        slot: usize,
        start_pos: usize,
        rows: usize,
        batched: bool,
        all_rows: bool,
        undo: bool,
        k_cand: usize,
    ) -> Result<(), CudaError> {
        if let Some(g) = self.decode_graphs.get(&key) {
            return g.launch(&self.stream);
        }
        if self.graph_refused.contains(&key) {
            return self.serial_body(slot, start_pos, rows, batched, &[], all_rows, undo, k_cand, true, false, false);
        }
        let me: *mut Self = self;
        let res = Graph::capture(&self.stream, || -> Result<(), CudaError> {
            // SAFETY: the closure runs only inside `Graph::capture`; no other borrow of the model is live while it runs.
            let m = unsafe { &mut *me };
            m.serial_body(slot, start_pos, rows, batched, &[], all_rows, undo, k_cand, true, false, false)
        });
        match res {
            Ok(g) => {
                {
                    let (graphs, stage, stream) = (&mut self.decode_graphs, &mut self.stage, &self.stream);
                    graphs.make_room(|| stage.sync(stream))?;
                    g.launch(&self.stream)?;
                    graphs.insert(key, g);
                }
                Ok(())
            }
            Err(CaptureError::Closure(e)) => Err(e),
            Err(CaptureError::Refused(e)) => {
                if let Some(f) = CaptureError::<CudaError>::Refused(e).fatal() {
                    return Err(f.clone());
                }
                self.graph_refused.insert(key);
                self.serial_body(slot, start_pos, rows, batched, &[], all_rows, undo, k_cand, true, false, false)
            }
        }
    }

    /// Run a multi-stream batched tree-verify pass through the CUDA graph cache.
    fn run_batch_tree_graphed(
        &mut self,
        key: BatchTreeGraphKey,
        slices: &[(usize, usize, usize)],
        rows: usize,
        k_cand: usize,
    ) -> Result<(), CudaError> {
        if let Some(g) = self.batch_tree_graphs.get(&key) {
            return g.launch(&self.stream);
        }
        if self.batch_tree_refused.contains(&key) {
            return self.tree_body_batch(slices, rows, k_cand);
        }
        let me: *mut Self = self;
        let res = Graph::capture(&self.stream, || -> Result<(), CudaError> {
            // SAFETY: closure runs strictly inside Graph::capture; no other borrow of Self is live.
            let m = unsafe { &mut *me };
            m.tree_body_batch(slices, rows, k_cand)
        });
        match res {
            Ok(g) => {
                {
                    let (graphs, stage, stream) = (&mut self.batch_tree_graphs, &mut self.stage, &self.stream);
                    graphs.make_room(|| stage.sync(stream))?;
                    g.launch(&self.stream)?;
                    graphs.insert(key, g);
                }
                Ok(())
            }
            Err(CaptureError::Closure(e)) => Err(e),
            Err(CaptureError::Refused(e)) => {
                if let Some(f) = CaptureError::<CudaError>::Refused(e).fatal() {
                    return Err(f.clone());
                }
                self.batch_tree_refused.insert(key);
                self.tree_body_batch(slices, rows, k_cand)
            }
        }
    }

    /// Run a tree-verify pass through the tree graph cache (`key`), capturing it on first sight.
    fn run_tree_graphed(
        &mut self,
        key: TreeGraphKey,
        slot: usize,
        rows: usize,
        base_row: usize,
        k_cand: usize,
    ) -> Result<(), CudaError> {
        if let Some(g) = self.tree_graphs.get(&key) {
            return g.launch(&self.stream);
        }
        if self.tree_refused.contains(&key) {
            return self.tree_body(slot, rows, base_row, k_cand);
        }
        let me: *mut Self = self;
        let res = Graph::capture(&self.stream, || -> Result<(), CudaError> {
            // SAFETY: the closure runs only inside `Graph::capture`; no other borrow of the model is live while it runs.
            let m = unsafe { &mut *me };
            m.tree_body(slot, rows, base_row, k_cand)
        });
        match res {
            Ok(g) => {
                {
                    let (graphs, stage, stream) = (&mut self.tree_graphs, &mut self.stage, &self.stream);
                    graphs.make_room(|| stage.sync(stream))?;
                    g.launch(&self.stream)?;
                    graphs.insert(key, g);
                }
                Ok(())
            }
            Err(CaptureError::Closure(e)) => Err(e),
            Err(CaptureError::Refused(e)) => {
                if let Some(f) = CaptureError::<CudaError>::Refused(e).fatal() {
                    return Err(f.clone());
                }
                self.tree_refused.insert(key);
                self.tree_body(slot, rows, base_row, k_cand)
            }
        }
    }

    /// Read the emitted rows' top-k candidates back from the model's stream.
    fn download_rows(&mut self, out_rows: usize, k_cand: usize) -> Result<Vec<RowOutput>, CudaError> {
        self.stage.sync(&self.stream)?;
        let mut ids_host = vec![0i32; out_rows * k_cand];
        let mut vals_host = vec![0f32; out_rows * k_cand];
        self.topk_ids.download_range(0, &mut ids_host)?;
        self.topk_vals.download_range(0, &mut vals_host)?;
        Ok((0..out_rows)
            .map(|r| RowOutput {
                ids: ids_host[r * k_cand..(r + 1) * k_cand].iter().map(|&id| id.max(0) as u32).collect(),
                values: vals_host[r * k_cand..(r + 1) * k_cand].to_vec(),
            })
            .collect())
    }

    /// One serial forward pass for `tokens` of `slot` starting at absolute position `start_pos`,
    /// splicing encoded images (`Lfm3ImageFeatures`) where the spans cover the pass.
    /// `undo` records the short-conv windows for [`Lfm3Model::commit_round`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_serial(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
        images: &[ImageSpan],
        candidates: usize,
        all_rows: bool,
        undo: bool,
    ) -> Result<Vec<RowOutput>, CudaError> {
        let rows = tokens.len();
        if rows == 0 || rows > self.piece_cap() || rows > self.scratch.max_rows || slot >= self.state.slots {
            return Err(CudaError(1));
        }
        if start_pos + rows > self.state.max_pages * lfm3_ops::PAGE_TOKENS {
            return Err(CudaError(1));
        }
        if undo && rows > UNDO_ROWS {
            return Err(CudaError(1));
        }
        let k_cand = candidates.clamp(1, 64);
        let out_rows = if all_rows && rows > 1 { rows } else { 1 };
        if out_rows > self.logit_cap() {
            return Err(CudaError(1));
        }
        self.reserve([(slot, start_pos + rows)])?;
        {
            let Self {
                stage, stream: st, scratch, conv_slots, conv_row_off, conv_row_len, host_tok, host_pos, host_slot, ..
            } = self;
            for (i, &t) in tokens.iter().enumerate() {
                host_tok[i] = t as i32;
            }
            for i in 0..rows {
                host_pos[i] = (start_pos + i) as i32;
                host_slot[i] = slot as i32;
            }
            put(stage, &mut scratch.token_ids, &host_tok[..rows], st)?;
            put(stage, &mut scratch.positions, &host_pos[..rows], st)?;
            put(stage, &mut scratch.slot_ids, &host_slot[..rows], st)?;
            put(stage, conv_slots, &[slot as i32], st)?;
            put(stage, conv_row_off, &[0i32], st)?;
            put(stage, conv_row_len, &[rows as i32], st)?;
        }

        let all_rows_n = all_rows && rows > 1;
        // single-row decode and chain verify (rows <= UNDO_ROWS) capture into decode graphs;
        // images splice device features and stay eager, and wider prefill pieces stay eager.
        let graphable = images.is_empty() && rows <= UNDO_ROWS && (undo || (rows == 1 && !all_rows_n));
        // a multi-row prefill segment that does not fit the decode graph path (e.g. `score_rows` is all_rows,
        // decode is 1 row, verify carries undo): prefill pieces alone take the prefill kernels
        let prefill_mode = rows > 1 && !undo && !all_rows_n;
        if graphable {
            let key = DecodeKey { rows, batched: false, all_rows: all_rows_n, k_cand, taps: self.taps_enabled, slot, undo };
            self.run_graphed(key, slot, start_pos, rows, false, all_rows_n, undo, k_cand)?;
        } else {
            self.serial_body(slot, start_pos, rows, false, images, all_rows_n, undo, k_cand, true, false, prefill_mode)?;
        }
        // Drafter ring bookkeeping: the pass absorbed its rows at `start_pos..start_pos + rows`.
        if self.dflash.is_some() {
            let len = &mut self.state.dflash_absorbed[slot];
            if start_pos <= *len {
                *len = start_pos + rows;
            }
        }
        self.download_rows(out_rows, k_cand)
    }

    /// One prefill piece for `tokens` of `slot` starting at absolute position `start_pos` (at most
    /// [`PIECE_ROWS`] rows), splicing encoded images where the spans cover the piece.
    /// `emit_logits == false` skips the head, top-k and the host readback entirely: the piece runs
    /// asynchronously on the model's stream with no host bubble and returns `Ok(None)`, so a
    /// multi-piece prompt queues every intermediate piece back to back. `emit_logits == true`
    /// emits the last row's top-`k_cand` candidates like [`Lfm3Model::forward_serial`].
    ///
    /// The EXL3 prefill path follows [`PrefillPath::for_prompt`] of the whole prompt
    /// (`start_pos + tokens.len()` here): a prompt above `MAX_DECODE_ROWS` takes the row-invariant
    /// pinned `cublasLt` GEMM on every one of its pieces (tails included), a shorter one keeps the
    /// decode kernel. [`Lfm3Model::forward_prefill_piece_on_path`] takes the path from the caller
    /// when it knows the whole prompt's length (the engine's sliced prefill does).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_piece(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
        images: &[ImageSpan],
        k_cand: usize,
        emit_logits: bool,
    ) -> Result<Option<RowOutput>, CudaError> {
        let path = PrefillPath::for_prompt(start_pos + tokens.len());
        self.forward_prefill_piece_on_path(slot, start_pos, tokens, images, k_cand, emit_logits, path)
    }

    /// [`Lfm3Model::forward_prefill_piece`] with the prompt's [`PrefillPath`] chosen by its total
    /// length (never by the piece's row count), so how a prompt is cut into pieces, or where a
    /// served prefix ended, cannot change a bit.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_piece_on_path(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
        images: &[ImageSpan],
        k_cand: usize,
        emit_logits: bool,
        path: PrefillPath,
    ) -> Result<Option<RowOutput>, CudaError> {
        let rows = tokens.len();
        if rows == 0 || rows > self.piece_cap() || rows > self.scratch.max_rows || slot >= self.state.slots {
            return Err(CudaError(1));
        }
        if start_pos + rows > self.state.max_pages * lfm3_ops::PAGE_TOKENS {
            return Err(CudaError(1));
        }
        let k_cand = k_cand.clamp(1, 64);
        if emit_logits && self.logit_cap() < 1 {
            return Err(CudaError(1));
        }
        self.reserve([(slot, start_pos + rows)])?;
        {
            let Self {
                stage, stream: st, scratch, conv_slots, conv_row_off, conv_row_len, host_tok, host_pos, host_slot, ..
            } = self;
            for (i, &t) in tokens.iter().enumerate() {
                host_tok[i] = t as i32;
            }
            for i in 0..rows {
                host_pos[i] = (start_pos + i) as i32;
                host_slot[i] = slot as i32;
            }
            put(stage, &mut scratch.token_ids, &host_tok[..rows], st)?;
            put(stage, &mut scratch.positions, &host_pos[..rows], st)?;
            put(stage, &mut scratch.slot_ids, &host_slot[..rows], st)?;
            put(stage, conv_slots, &[slot as i32], st)?;
            put(stage, conv_row_off, &[0i32], st)?;
            put(stage, conv_row_len, &[rows as i32], st)?;
        }
        let prefill_pinned = path == PrefillPath::Tiled;
        self.serial_body(slot, start_pos, rows, false, images, false, false, k_cand, emit_logits, prefill_pinned, true)?;
        // Drafter ring bookkeeping: the pass absorbed its rows at `start_pos..start_pos + rows`.
        if self.dflash.is_some() {
            let len = &mut self.state.dflash_absorbed[slot];
            if start_pos <= *len {
                *len = start_pos + rows;
            }
        }
        if emit_logits {
            self.download_rows(1, k_cand)?.into_iter().next().map(Some).ok_or(CudaError(1))
        } else {
            Ok(None)
        }
    }

    /// One batched decode pass: row `r` is `(slot, position, token)` (one row per distinct
    /// slot). Every row emits its top-`candidates`, in row order; each row's bits are its own
    /// one-row step's (row-invariant kernels).
    pub fn forward_batch_decode(
        &mut self,
        rows_in: &[(usize, usize, u32)],
        candidates: usize,
    ) -> Result<Vec<RowOutput>, CudaError> {
        let n = rows_in.len();
        if !(2..=MAX_BATCH).contains(&n) || n > self.piece_cap() || n > self.logit_cap() {
            return Err(CudaError(1));
        }
        for (i, &(slot, pos, _)) in rows_in.iter().enumerate() {
            if slot >= self.state.slots || pos >= self.state.max_pages * lfm3_ops::PAGE_TOKENS {
                return Err(CudaError(1));
            }
            if rows_in[..i].iter().any(|r| r.0 == slot) {
                return Err(CudaError(1));
            }
        }
        self.reserve(rows_in.iter().map(|&(slot, pos, _)| (slot, pos + 1)))?;
        let k_cand = candidates.clamp(1, 64);
        {
            let Self {
                stage,
                stream: st,
                scratch,
                conv_row_off,
                conv_row_len,
                host_tok,
                host_pos,
                host_slot,
                host_off,
                host_len,
                ..
            } = self;
            for (i, &(slot, pos, tok)) in rows_in.iter().enumerate() {
                host_tok[i] = tok as i32;
                host_pos[i] = pos as i32;
                host_slot[i] = slot as i32;
                host_off[i] = i as i32;
                host_len[i] = 1;
            }
            put(stage, &mut scratch.token_ids, &host_tok[..n], st)?;
            put(stage, &mut scratch.positions, &host_pos[..n], st)?;
            put(stage, &mut scratch.slot_ids, &host_slot[..n], st)?;
            put(stage, conv_row_off, &host_off[..n], st)?;
            put(stage, conv_row_len, &host_len[..n], st)?;
        }
        let key = DecodeKey { rows: n, batched: true, all_rows: true, k_cand, taps: self.taps_enabled, slot: 0, undo: false };
        self.run_graphed(key, 0, 0, n, true, true, false, k_cand)?;
        if self.dflash.is_some() {
            for &(slot, pos, _) in rows_in {
                let len = &mut self.state.dflash_absorbed[slot];
                if pos <= *len {
                    *len = pos + 1;
                }
            }
        }
        self.batched_passes[n] += 1;
        self.download_rows(n, k_cand)
    }

    /// One exact tree verify pass for `slot` at `first_position` (the committed context length;
    /// the root row sits there): `tokens[0]` is the pending root, every other row a drafted
    /// token whose parent is `parents[i] < i` (`parents[0] == -1`). The window's rows live at
    /// `base_row..base_row + tokens.len()` of [`TreeBufs`]. Leaves committed state untouched
    /// until [`Lfm3Model::commit_tree_path`].
    pub fn forward_tree(
        &mut self,
        slot: usize,
        first_position: usize,
        tokens: &[u32],
        parents: &[i32],
        candidates: usize,
        base_row: usize,
    ) -> Result<Vec<RowOutput>, CudaError> {
        let rows = tokens.len();
        if rows == 0
            || rows > MAX_NODES
            || rows > self.logit_cap()
            || rows != parents.len()
            || self.tree.is_none()
            || slot >= self.state.slots
        {
            return Err(CudaError(1));
        }
        let k_cand = candidates.clamp(1, 64);
        let cap = self.tree.as_ref().unwrap().cap;
        if base_row + rows > cap {
            return Err(CudaError(1));
        }
        // depths (parents[i] < i, root -1) and path table rows (root..row node indices, -1 padded),
        // built in the model's preallocated host tables (no per-round Vec allocation).
        //
        // Row bucketing: a single-stream window whose rows fit the tree buffer and the scratch pads
        // up to `tree_graph_bucket(rows)` so serving hits one of a handful of pre-captured tree
        // graphs instead of instantiating one per exact row count. The padded rows are harmless root
        // clones (`tokens[0]`, position `first_position` at depth 0, parent -1, path `[0]`): the tree
        // kernels (`conv7_tree`, `qk_rope_kv_write` mode 2, `gqa_attn_tree_mma` tree path) are row-invariant and
        // read committed state without writing to it, so rows `0..rows` are bit-identical. The
        // `TreeRound` keeps the real `rows`, the download reads only `0..rows`, and a path commit
        // only ever folds real rows (`< rows`). `forward_serial` is never padded (its kernels mutate
        // committed conv/KV state).
        let want = if rows <= MAX_TREE_ROWS { tree_graph_bucket(rows) } else { rows };
        let padded = if base_row == 0 && want <= cap && want <= self.scratch.max_rows { want } else { rows };
        let path_len = padded * PATH_STRIDE;
        let taps = self.taps_enabled;
        {
            let Self {
                stage,
                stream: st,
                scratch,
                host_tok,
                host_pos,
                host_slot,
                tree_depth,
                tree_path,
                tree_chain,
                tree_parents,
                ..
            } = self;
            for i in 0..rows {
                tree_depth[i] = 0;
            }
            for i in 1..rows {
                let p = parents[i];
                if p < 0 || p as usize >= i {
                    return Err(CudaError(1));
                }
                tree_depth[i] = tree_depth[p as usize] + 1;
            }
            if parents[0] != -1 {
                return Err(CudaError(1));
            }
            tree_path[..path_len].fill(-1);
            for i in 0..rows {
                tree_chain.clear();
                let mut cur = i as i32;
                while cur >= 0 {
                    tree_chain.push(cur);
                    cur = parents[cur as usize];
                }
                tree_chain.reverse();
                for (d, &node) in tree_chain.iter().enumerate() {
                    if d < PATH_STRIDE {
                        tree_path[i * PATH_STRIDE + d] = node;
                    }
                }
            }
            // padded rows: root clones (path `[0]`, parent -1, token 0, `first_position`)
            for i in rows..padded {
                tree_path[i * PATH_STRIDE] = 0;
            }
            for (i, &t) in tokens.iter().enumerate() {
                host_tok[i] = t as i32;
            }
            for i in 0..rows {
                host_pos[i] = (first_position + tree_depth[i]) as i32;
                host_slot[i] = slot as i32;
            }
            for i in rows..padded {
                host_tok[i] = tokens[0] as i32;
                host_pos[i] = first_position as i32;
                host_slot[i] = slot as i32;
            }
            for i in 0..rows {
                tree_parents[i] = parents[i];
            }
            for i in rows..padded {
                tree_parents[i] = -1;
            }
            put(stage, &mut scratch.token_ids, &host_tok[..padded], st)?;
            put(stage, &mut scratch.positions, &host_pos[..padded], st)?;
            put(stage, &mut scratch.slot_ids, &host_slot[..padded], st)?;
            put(stage, &mut scratch.tree.parent, &tree_parents[..padded], st)?;
            put(stage, &mut scratch.tree.path, &tree_path[..path_len], st)?;
        }
        let key = TreeGraphKey { slot, base_row, rows: padded, k_cand, taps };
        self.run_tree_graphed(key, slot, padded, base_row, k_cand)?;
        let out = self.download_rows(rows, k_cand)?;
        if slot < self.rounds.len() {
            self.tree_rounds[slot] = Some(TreeRound { first: first_position, base_row, rows, parents: parents.to_vec() });
            self.rounds[slot] = None;
        }
        Ok(out)
    }

    /// Batched multi-stream tree verify: executes ONE target-model pass across all `reqs`
    /// (`(slot, first_position, tokens, parents)`), sharing a single weight read across all streams
    /// and avoiding per-stream `base_row > 0` graph capture/eviction thrashing.
    pub fn forward_tree_batch(
        &mut self,
        reqs: &[(usize, usize, &[u32], &[i32])],
        candidates: usize,
    ) -> Result<Vec<Vec<RowOutput>>, CudaError> {
        let total: usize = reqs.iter().map(|r| r.2.len()).sum();
        let lcap = self.logit_cap();
        if reqs.is_empty()
            || total == 0
            || total > MAX_TREE_ROWS
            || total > lcap
            || total > self.scratch.max_rows
            || self.tree.is_none()
            || reqs.iter().any(|r| r.0 >= self.state.slots)
        {
            return Err(CudaError(1));
        }
        let k_cand = candidates.clamp(1, 64);
        let cap = self.tree.as_ref().unwrap().cap;
        if total > cap {
            return Err(CudaError(1));
        }
        // Uniform per-stream slice bucketing when <= 4 streams fit cleanly inside a 64-row window:
        // gives a small fixed set of slice layouts so `batch_tree_graphs` replays a cached CUDA graph
        // on ~100% of concurrent steps instead of running eager launches.
        let row_limit = cap.min(lcap).min(self.scratch.max_rows).min(MAX_TREE_ROWS);
        let base_bucket = if total <= MAX_TREE_ROWS { tree_graph_bucket(total) } else { total };
        let max_len = reqs.iter().map(|r| r.2.len()).max().unwrap_or(0);
        let uniform_slice = if reqs.len() <= 4 {
            [8usize, 12, 16, 24, 32].into_iter().find(|&b| b >= max_len && reqs.len() * b <= base_bucket.min(row_limit))
        } else {
            None
        };
        let padded = match uniform_slice {
            Some(b) => reqs.len() * b,
            None => {
                let want = if total <= MAX_TREE_ROWS { tree_graph_bucket(total) } else { total };
                if want <= cap && want <= lcap && want <= self.scratch.max_rows {
                    want
                } else {
                    total
                }
            }
        };
        let path_len = padded * PATH_STRIDE;

        // Sort requests into canonical ascending-slot order so `BatchTreeGraphKey` depends only on
        // the active slot set (1 permutation for C=4 instead of 4! = 24), avoiding graph cache churn.
        let mut order: Vec<usize> = (0..reqs.len()).collect();
        order.sort_unstable_by_key(|&idx| reqs[idx].0);
        if order.windows(2).any(|w| reqs[w[0]].0 == reqs[w[1]].0) {
            return Err(CudaError(1));
        }

        let mut slices: Vec<(usize, usize, usize)> = Vec::with_capacity(reqs.len());
        let mut meta: Vec<(usize, usize, usize, usize, usize)> = Vec::with_capacity(reqs.len());
        {
            let Self {
                stage,
                stream: st,
                scratch,
                host_tok,
                host_pos,
                host_slot,
                tree_depth,
                tree_path,
                tree_chain,
                tree_parents,
                ..
            } = self;
            tree_path[..path_len].fill(-1);
            let mut base = 0usize;
            for (pos_idx, &orig_idx) in order.iter().enumerate() {
                let (slot, first_position, tokens, parents) = reqs[orig_idx];
                let len = tokens.len();
                if len == 0 || len != parents.len() || parents[0] != -1 {
                    return Err(CudaError(1));
                }
                let slice_len = match uniform_slice {
                    Some(b) => b,
                    None => {
                        if pos_idx + 1 == reqs.len() {
                            padded - base
                        } else {
                            len
                        }
                    }
                };
                tree_depth[0] = 0;
                for i in 1..len {
                    let p = parents[i];
                    if p < 0 || p as usize >= i {
                        return Err(CudaError(1));
                    }
                    tree_depth[i] = tree_depth[p as usize] + 1;
                }
                for i in 0..len {
                    tree_chain.clear();
                    let mut cur = i as i32;
                    while cur >= 0 {
                        tree_chain.push(cur);
                        cur = parents[cur as usize];
                    }
                    tree_chain.reverse();
                    for (d, &node) in tree_chain.iter().enumerate() {
                        if d < PATH_STRIDE {
                            tree_path[(base + i) * PATH_STRIDE + d] = node;
                        }
                    }
                    host_tok[base + i] = tokens[i] as i32;
                    host_pos[base + i] = (first_position + tree_depth[i]) as i32;
                    host_slot[base + i] = slot as i32;
                    tree_parents[base + i] = parents[i];
                }
                for i in len..slice_len {
                    tree_path[(base + i) * PATH_STRIDE] = 0;
                    host_tok[base + i] = tokens[0] as i32;
                    host_pos[base + i] = first_position as i32;
                    host_slot[base + i] = slot as i32;
                    tree_parents[base + i] = -1;
                }
                slices.push((slot, base, slice_len));
                meta.push((orig_idx, slot, first_position, base, len));
                base += slice_len;
            }
            put(stage, &mut scratch.token_ids, &host_tok[..padded], st)?;
            put(stage, &mut scratch.positions, &host_pos[..padded], st)?;
            put(stage, &mut scratch.slot_ids, &host_slot[..padded], st)?;
            put(stage, &mut scratch.tree.parent, &tree_parents[..padded], st)?;
            put(stage, &mut scratch.tree.path, &tree_path[..path_len], st)?;
        }

        if uniform_slice.is_some() {
            let key = BatchTreeGraphKey { slices: slices.clone(), padded, k_cand, taps: self.taps_enabled };
            self.run_batch_tree_graphed(key, &slices, padded, k_cand)?;
        } else {
            self.tree_body_batch(&slices, padded, k_cand)?;
        }
        let all_rows = self.download_rows(padded, k_cand)?;

        let mut out: Vec<Vec<RowOutput>> = vec![Vec::new(); reqs.len()];
        for (orig_idx, slot, first_position, base, len) in meta {
            out[orig_idx] = all_rows[base..base + len].to_vec();
            if slot < self.rounds.len() {
                self.tree_rounds[slot] =
                    Some(TreeRound { first: first_position, base_row: base, rows: len, parents: reqs[orig_idx].3.to_vec() });
                self.rounds[slot] = None;
            }
        }
        Ok(out)
    }

    /// Commit the first `keep` rows of `slot`'s last chain-verify round (`1 <= keep <= rows`),
    /// rewinding every short-conv state through its recorded undo window (no replay). With no
    /// round in flight it is a plain commit of `keep` rows (single-row decode).
    pub fn commit_round(&mut self, slot: usize, keep: usize) -> Result<(), CudaError> {
        if slot >= self.state.slots {
            return Err(CudaError(1));
        }
        let Some(round) = self.rounds[slot].take() else {
            self.state.seq_lens[slot] = self.state.seq_lens[slot].saturating_add(keep);
            self.state.pending_rows[slot] = 0;
            return Ok(());
        };
        if keep == 0 || keep > round.rows {
            return Err(CudaError(1));
        }
        if keep < round.rows {
            let h = self.cfg.hidden;
            let (stage, st) = (&mut self.stage, &self.stream);
            put(stage, &mut self.conv_slots, &[slot as i32], st)?;
            put(stage, &mut self.conv_row_off, &[0i32], st)?;
            put(stage, &mut self.seq_keep, &[keep as i32], st)?;
            for ci in 0..self.cfg.conv_count() {
                lfm3_ops::conv7_rewind(
                    &self.undo[ci][slot],
                    &mut self.state.conv_state[ci],
                    &self.conv_slots,
                    &self.conv_row_off,
                    &self.seq_keep,
                    1,
                    h,
                    self.state.slots,
                    st,
                )?;
            }
            // No stream drain here: the rewind kernels are ordered on the model's stream before
            // any later draft/verify launch, and the HostStage buffers stay valid until the next
            // forward's `download_rows` syncs and releases them.
            if self.dflash.is_some() {
                let len = &mut self.state.dflash_absorbed[slot];
                if round.first <= *len {
                    *len = round.first + keep;
                }
            }
        }
        self.state.seq_lens[slot] = round.first + keep;
        self.state.pending_rows[slot] = 0;
        Ok(())
    }

    /// Commit the accepted root-to-leaf path of `slot`'s last tree verify window: fold the
    /// path's conv history into all 13 short-conv states, its K/V rows into the 6 full-attention
    /// caches and 5 sliding-window rings, and absorb its tap rows into the DFlash2 context ring.
    /// The 13 conv layers and the 11 attention layers each commit in one batched launch
    /// (`conv7_commit_path_all`, `kv_commit_path_all`), so a tree round adds two launches, not 24.
    /// `path` is window-local row indices, root first, each the parent of the next.
    pub fn commit_tree_path(&mut self, slot: usize, path: &[usize]) -> Result<(), CudaError> {
        if slot >= self.state.slots {
            return Err(CudaError(1));
        }
        let Some(tr) = self.tree_rounds[slot].take() else {
            return Err(CudaError(1));
        };
        if path.is_empty() || path.len() > tr.rows || path.iter().any(|&r| r >= tr.rows) || path[0] != 0 {
            return Err(CudaError(1));
        }
        check_tree_path(tr.first, self.state.seq_lens[slot], tr.rows, &tr.parents, path)?;
        let keep = path.len();
        self.reserve([(slot, tr.first + keep)])?;
        let h = self.cfg.hidden;
        let global: Vec<i32> = path.iter().map(|&r| (tr.base_row + r) as i32).collect();
        {
            let (stage, st) = (&mut self.stage, &self.stream);
            put(stage, &mut self.commit_path, &global, st)?;
        }
        let Some(tb) = self.tree.as_ref() else {
            return Err(CudaError(1));
        };
        let path_buf = self.commit_path.subview(0, keep * 4);
        // all 13 short-conv layers in one launch (the pointer table holds each layer's bcx and state)
        lfm3_ops::conv7_commit_path_all(
            &tb.conv_bcx_ptrs,
            &tb.conv_state_ptrs,
            self.cfg.conv_count(),
            &path_buf,
            keep,
            slot,
            h,
            self.state.slots,
            &self.stream,
        )?;
        // all 11 attention layers (6 full paged caches + 5 sliding rings) in one launch
        lfm3_ops::kv_commit_path_all(
            &tb.kv_k_row_ptrs,
            &tb.kv_v_row_ptrs,
            &tb.kv_k_cache_ptrs,
            &tb.kv_v_cache_ptrs,
            &tb.kv_is_ring,
            self.cfg.attention_layers().len(),
            &path_buf,
            keep,
            tr.first,
            slot,
            &self.state.full_block_table,
            KV_HEADS,
            HEAD_DIM,
            self.state.max_pages,
            self.state.slots,
            &self.stream,
        )?;
        // DFlash2: gather the accepted path's tap rows and absorb them at their positions.
        if let Some(d) = self.dflash.as_mut() {
            unsafe {
                glue::gather_rows(tb.taps.ptr(), path_buf.ptr(), self.scratch.taps.ptr(), keep, TAPS * h, &self.stream)?;
            }
            d.draft.absorb(&self.scratch.taps, 0, keep, slot, tr.first, &self.stream).map_err(|e| {
                eprintln!("lfm3: DFlash2 path absorb: {e}");
                CudaError(1)
            })?;
            if self.state.dflash_absorbed[slot] <= tr.first {
                self.state.dflash_absorbed[slot] = tr.first + keep;
            }
        }
        // No stream drain here: the commit kernels and the path absorb stay ordered on the model's
        // stream before the next draft/verify launches, so the round never stalls the pipeline.
        self.state.seq_lens[slot] = tr.first + keep;
        self.state.pending_rows[slot] = 0;
        Ok(())
    }

    /// Whether `slot`'s DFlash2 context ring holds its committed context (`seq_lens`).
    pub fn dflash_ready(&self, slot: usize) -> bool {
        self.dflash.is_some() && slot < self.state.slots && self.state.dflash_absorbed[slot] >= self.state.seq_lens[slot]
    }

    /// One DFlash2 draft round for `slot` at position `state.seq_lens[slot]`. Returns the full
    /// [`crate::draft::Picked`] (tokens, score, margin and any captured lattice).
    pub fn propose_dflash(
        &mut self,
        slot: usize,
        last_token: u32,
        max_drafts: usize,
        sampling: &gb_sampling::Sampling,
    ) -> Result<Option<crate::draft::Picked>, ModelError> {
        if slot >= self.state.slots || max_drafts == 0 || !self.dflash_ready(slot) {
            return Ok(None);
        }
        let p = self.state.seq_lens[slot];
        let Self { cfg, weights, dflash, stream, .. } = self;
        let Some(d) = dflash.as_mut() else { return Ok(None) };
        let picked = d.propose(cfg, &weights.embed, &weights.lm_head, slot, p, last_token, max_drafts, sampling, stream)?;
        Ok(Some(picked))
    }

    /// One batched DFlash2 draft round over ready sequences (`DraftReq` carries slot, anchor,
    /// position `p` and sampling). All requests must be ready; the backend filters.
    pub fn propose_dflash_reqs(&mut self, reqs: &[DraftReq]) -> Result<Vec<crate::draft::Picked>, ModelError> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let Self { cfg, weights, dflash, stream, .. } = self;
        let Some(d) = dflash.as_mut() else { return Ok(Vec::new()) };
        d.propose_batch(cfg, &weights.embed, &weights.lm_head, reqs, stream)
    }

    /// Teacher-forced readout: run `tokens` of `slot` at `start_pos` (at most `logit_cap()` rows) and append the log-probability
    /// record of every row (row `i` after tokens `..=i`) to `out`: its log-sum-exp, the logit of token `chosen[i]` (-1: none) and
    /// its top `out.k` logits, reduced on the device ([`gb_cuda::logprob`]), so only those are read back. The full rows stay in the
    /// logits buffer until the next pass ([`Self::head_row`]).
    pub fn forward_row_records(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
        chosen: &[i32],
        out: &mut gb_engine::score::RowRecords,
    ) -> Result<(), CudaError> {
        let (rows, vocab, k, cap) = (tokens.len(), self.cfg.vocab, out.k, self.logit_cap());
        if rows == 0
            || rows > cap
            || chosen.len() != rows
            || k == 0
            || k > logprob::MAX_TOP
            || logprob::workspace_bytes(rows, vocab, k) > self.topk_ws.bytes()
        {
            return Err(CudaError(1));
        }
        self.forward_serial(slot, start_pos, tokens, &[], 1, true, false)?;
        self.stage.sync(&self.stream)?;
        // the pass has read its own candidates back: their buffers hold 64 entries a row. The chosen ids go in front of the top ids, the
        // normalisers behind the top values
        const { assert!(logprob::MAX_TOP + 2 <= 64) };
        let (ids_at, norm_at) = (cap * 4, cap * logprob::MAX_TOP * 4);
        self.topk_ids.upload(chosen)?;
        // SAFETY: bf16 logits `[rows, vocab]`; i32 chosen `[rows]` at the front of the ids buffer and the top ids behind it; the top values at
        // the front of the values buffer and the `[rows, 2]` normalisers behind them; the top-k workspace, checked above.
        unsafe {
            logprob::rows(
                self.scratch.logits.ptr().cast_const(),
                rows,
                vocab,
                vocab,
                k,
                self.topk_ids.ptr().cast_const(),
                self.topk_vals.ptr_at(norm_at),
                self.topk_ids.ptr_at(ids_at),
                self.topk_vals.ptr(),
                self.topk_ws.ptr(),
                self.topk_ws.bytes(),
                &self.stream,
            )
        }?;
        self.stream.sync()?;
        let (mut norm, mut ids, mut vals) = (vec![0f32; rows * 2], vec![0i32; rows * k], vec![0f32; rows * k]);
        self.topk_vals.download_range(norm_at, &mut norm)?;
        self.topk_ids.download_range(ids_at, &mut ids)?;
        self.topk_vals.download_range(0, &mut vals)?;
        out.lse.extend(norm.chunks_exact(2).map(|p| p[0]));
        out.chosen.extend(norm.chunks_exact(2).map(|p| p[1]));
        out.top_ids.extend(ids.into_iter().map(|t| t as u32));
        out.top_logits.extend(vals);
        Ok(())
    }

    /// Row `row` of the last head pass, widened to f32: the values its top-k was cut from.
    pub fn head_row(&self, row: usize) -> Result<Vec<f32>, CudaError> {
        self.stream.sync()?;
        crate::full_row::read_row(&self.scratch.logits, row, head_layout(&self.cfg))
    }
}

/// Checks an accepted tree path against the verify window it was measured on: the window must still sit on the
/// committed context (`first == seq_len`), the path must start at the root (`path[0] == 0`), hold in-range window
/// rows, and every step must be the child of the previous node (`parents[path[d]] == path[d - 1]`). Returns the
/// number of rows the commit folds in.
pub fn check_tree_path(first: usize, seq_len: usize, rows: usize, parents: &[i32], path: &[usize]) -> Result<usize, CudaError> {
    if first != seq_len || rows == 0 || path.is_empty() || path.len() > rows || parents.len() != rows {
        return Err(CudaError(1));
    }
    if path[0] != 0 || path.iter().any(|&r| r >= rows) {
        return Err(CudaError(1));
    }
    for d in 1..path.len() {
        let node = path[d];
        if parents[node] != path[d - 1] as i32 {
            return Err(CudaError(1));
        }
    }
    Ok(path.len())
}

/// Mutable view of the tree parents buffer for a staged upload (unused helper kept private).
#[allow(dead_code)]
fn tree_parent(buf: &mut DevBuf) -> DevBuf {
    let bytes = buf.bytes();
    buf.subview(0, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_piece_width_is_the_full_prefill_chunk_and_the_split_workspace_is_bounded() {
        assert_eq!(PIECE_ROWS, 4096);
        assert!(
            PIECE_ROWS > RING_TOKENS - SLIDING_WINDOW,
            "SWA prefill reads [ring history || chunk K/V]; it never wraps the ring"
        );
        assert_eq!(ATTN_SPLIT_ROWS, 256);
        assert!(ATTN_SPLIT_ROWS >= UNDO_ROWS && ATTN_SPLIT_ROWS >= MAX_NODES, "decode/verify/tree windows fit attn_split_ws");
        assert_eq!(RING_TOKENS, 512);
        assert_eq!(SLIDING_WINDOW, 256);
        assert_eq!(UNDO_ROWS, 128);
        assert_eq!(DECODE_GRAPH_CAP, 128);
        assert_eq!(TAP_LAYERS, [2, 6, 10, 18, 22]);
    }

    #[test]
    fn prefill_kernels_are_wired_only_into_the_prefill_branch() {
        let src = include_str!("model.rs");
        assert!(src.contains("if prefill_mode && rows >= 32 {"));
        assert!(src.contains("lfm3_ops::conv7_prefill("));
        assert!(src.contains("if prefill_mode && !attn_legacy {"));
        assert!(src.contains("lfm3_ops::gqa_attn_prefill_mma("));
        assert!(src.contains("lfm3_ops::swa_ring_commit_tail("));
        assert!(src.contains("let prefill_mode = prefill && !batched && !undo && !all_rows;"));
        assert!(src.contains("let step = d.draft.max_ctx_rows().min(ABSORB_ROWS).max(1);"));
        assert!(src.contains("pub fn lfm3_prefill_fp8_enabled() -> bool {"));
        assert!(src.contains("w.forward_prefill_pinned_fp8(x, y, m, Dtype::BF16, pws, st)"));
        assert!(src.contains("prefill_fp8_workspace_bytes(&weights, scratch.max_rows)"));
        assert!(src.contains("gqa_attn_tree_mma_workspace_bytes(scratch.max_rows.min(ATTN_SPLIT_ROWS).max(1), HEADS, HEAD_DIM)"));
    }

    #[test]
    fn the_fp8_prefill_switch_is_opt_in_and_parses_only_one_on_true() {
        assert!(!prefill_fp8_switch_on(None));
        assert!(!prefill_fp8_switch_on(Some("0")));
        assert!(!prefill_fp8_switch_on(Some("off")));
        assert!(!prefill_fp8_switch_on(Some("false")));
        assert!(!prefill_fp8_switch_on(Some("yes")));
        assert!(prefill_fp8_switch_on(Some("1")));
        assert!(prefill_fp8_switch_on(Some("on")));
        assert!(prefill_fp8_switch_on(Some("true")));
        assert!(prefill_fp8_switch_on(Some(" 1 ")));
    }

    #[test]
    fn decode_windows_tile_any_row_count_at_most_128() {
        let w = |m: usize| decode_windows(m).collect::<Vec<_>>();
        assert_eq!(w(0), Vec::<(usize, usize)>::new());
        assert_eq!(w(1), vec![(0, 1)]);
        assert_eq!(w(128), vec![(0, 128)]);
        assert_eq!(w(129), vec![(0, 128), (128, 1)]);
        assert_eq!(w(256), vec![(0, 128), (128, 128)]);
        for m in [1usize, 7, 64, 127, 128, 129, 255, 256, 1000] {
            let t: usize = decode_windows(m).map(|(_, l)| l).sum();
            assert_eq!(t, m);
            assert!(decode_windows(m).all(|(_, l)| l >= 1 && l <= MAX_DECODE_ROWS));
        }
    }

    #[test]
    fn tap_slots_are_the_five_draft_layers() {
        assert_eq!(tap_index(0), None);
        assert_eq!(tap_index(2), Some(0));
        assert_eq!(tap_index(6), Some(1));
        assert_eq!(tap_index(10), Some(2));
        assert_eq!(tap_index(14), None, "layer 14 is full attention but not tapped");
        assert_eq!(tap_index(22), Some(4));
        assert_eq!(tap_index(23), None);
    }

    #[test]
    fn a_tree_commit_path_must_be_a_parent_chain_of_the_window() {
        // a 4-node window: root 0, 1 and 2 its children, 3 the child of 1
        let parents = [-1i32, 0, 0, 1];
        assert_eq!(check_tree_path(10, 10, 4, &parents, &[0]), Ok(1));
        assert_eq!(check_tree_path(10, 10, 4, &parents, &[0, 1, 3]), Ok(3));
        assert_eq!(check_tree_path(10, 10, 4, &parents, &[0, 2]), Ok(2));
        // a jump that is not a parent edge: 0 -> 3 (3's parent is 1), and 0 -> 1 -> 2 (2's parent is 0)
        assert!(check_tree_path(10, 10, 4, &parents, &[0, 3]).is_err());
        assert!(check_tree_path(10, 10, 4, &parents, &[0, 1, 2]).is_err());
        assert!(check_tree_path(10, 10, 4, &parents, &[0, 2, 3]).is_err());
        // the path starts at the root and holds in-range rows
        assert!(check_tree_path(10, 10, 4, &parents, &[1, 3]).is_err());
        assert!(check_tree_path(10, 10, 4, &parents, &[0, 4]).is_err());
        assert!(check_tree_path(10, 10, 4, &parents, &[]).is_err());
        assert!(check_tree_path(10, 10, 4, &parents, &[0, 1, 2, 3, 0]).is_err(), "longer than the window");
        // the window must still sit on the committed context, and the parents array must be the window's own
        assert!(check_tree_path(10, 11, 4, &parents, &[0, 1]).is_err());
        assert!(check_tree_path(10, 9, 4, &parents, &[0, 1]).is_err());
        assert!(check_tree_path(10, 10, 4, &parents[..3], &[0, 1]).is_err());
        assert!(check_tree_path(10, 10, 0, &[], &[0]).is_err());
    }

    #[test]
    fn the_commit_path_is_a_view_and_each_slot_owns_its_undo_window() {
        // `commit_tree_path` subviews `commit_path` at `keep * 4`, which panics on a standalone allocation; the undo
        // window is per conv layer AND per slot so two slots' verify rounds never overwrite each other.
        let src = include_str!("model.rs");
        assert!(src.contains("let commit_path = DevBuf::zeroed_view(MAX_NODES * 4)?;"));
        assert!(src.contains("undo: Vec<Vec<DevBuf>>,"));
        assert!(src.contains("for _ in 0..cfg.conv_count() {\n            let mut per_slot = Vec::with_capacity(slots);"));
        assert!(src.contains("undo_opt = if undo && !batched { Some(&undo_bufs[ci][slot]) } else { None };"));
        assert!(src.contains("&self.undo[ci][slot],"));
    }

    #[test]
    fn decode_and_tree_graph_keys_pin_slot_undo_and_taps() {
        let a = DecodeKey { rows: 8, batched: false, all_rows: true, k_cand: 4, taps: true, slot: 0, undo: true };
        assert_ne!(a, DecodeKey { slot: 1, ..a });
        assert_ne!(a, DecodeKey { undo: false, ..a });
        assert_ne!(a, DecodeKey { rows: 16, ..a });
        assert_ne!(a, DecodeKey { k_cand: 8, ..a });
        assert_ne!(a, DecodeKey { taps: false, ..a });
        assert_eq!(a, DecodeKey { rows: 8, batched: false, all_rows: true, k_cand: 4, taps: true, slot: 0, undo: true });
        let t = TreeGraphKey { slot: 0, base_row: 0, rows: 16, k_cand: 4, taps: true };
        assert_ne!(t, TreeGraphKey { slot: 1, ..t });
        assert_ne!(t, TreeGraphKey { base_row: 16, ..t });
        assert_ne!(t, TreeGraphKey { rows: 24, ..t });
        assert_ne!(t, TreeGraphKey { k_cand: 8, ..t });
        assert_ne!(t, TreeGraphKey { taps: false, ..t });
        assert_eq!(t, TreeGraphKey { slot: 0, base_row: 0, rows: 16, k_cand: 4, taps: true });
        // source invariants: both graph caches are cleared when taps turn on, the tree body uses
        // the device ctx_len sentinel, and forward_tree uploads from the preallocated host tables.
        let src = include_str!("model.rs");
        assert!(src.contains("self.decode_graphs.clear();"));
        assert!(src.contains("self.tree_graphs.clear();"));
        assert!(src.contains("self.tree_refused.clear();"));
        assert!(src.contains("tree_graphs: GraphLru::new(TREE_GRAPH_CAP)"));
        assert!(src.contains("tree_refused: HashSet<TreeGraphKey>"));
        assert!(src.contains("// pinned contract: usize::MAX reads committed ctx_len from device positions[0]"));
        assert!(src.contains("self.run_tree_graphed(key, slot, padded, base_row, k_cand)?;"));
        assert!(src.contains("tree_path[..path_len].fill(-1);"));
        assert!(src.contains("host_tok: vec![0; max_rows],"));
        assert!(src.contains("host_pos: vec![0; max_rows],"));
        assert!(src.contains("host_slot: vec![0; max_rows],"));
        assert!(src.contains("tree_path: vec![-1; MAX_NODES * PATH_STRIDE],"));
    }

    #[test]
    fn prefill_pieces_skip_dead_heads_and_route_tiled_prompts_through_the_pinned_gemm() {
        assert_eq!(PrefillPath::for_prompt(MAX_DECODE_ROWS), PrefillPath::Gemv);
        assert_eq!(PrefillPath::for_prompt(MAX_DECODE_ROWS + 1), PrefillPath::Tiled);
        assert_eq!(PrefillPath::for_prompt(PIECE_ROWS), PrefillPath::Tiled);
        assert_eq!(PrefillPath::for_prompt(4096), PrefillPath::Tiled);
        let src = include_str!("model.rs");
        assert!(src.contains("if emit_logits {"), "intermediate prefill pieces skip the head/top-k block");
        assert!(src.contains("let prefill_pinned = path == PrefillPath::Tiled;"));
        assert!(src.contains("w.forward_prefill_pinned(x, y, m, Dtype::BF16, pws, st)"));
        assert!(src.contains("let mut pin_shapes: Vec<(usize, usize)>"));
        assert!(src.contains("exl3_prefill_ws: DevBuf,"));
        // decode, chain verify and tree verify keep the decode path and always emit their rows
        assert!(src.contains("m.serial_body(slot, start_pos, rows, batched, &[], all_rows, undo, k_cand, true, false, false)"));
        assert!(src.contains(
            "self.serial_body(slot, start_pos, rows, false, images, all_rows_n, undo, k_cand, true, false, prefill_mode)?;"
        ));
    }

    #[test]
    fn tree_graph_bucket_maps_rows_to_the_prewarmed_buckets() {
        for r in 1..=8 {
            assert_eq!(tree_graph_bucket(r), 8);
        }
        for r in 9..=16 {
            assert_eq!(tree_graph_bucket(r), 16);
        }
        for r in 17..=24 {
            assert_eq!(tree_graph_bucket(r), 24);
        }
        for r in 25..=32 {
            assert_eq!(tree_graph_bucket(r), 32);
        }
        for r in 33..=48 {
            assert_eq!(tree_graph_bucket(r), 48);
        }
        for r in 49..=64 {
            assert_eq!(tree_graph_bucket(r), 64);
        }
        // beyond the bucket table the exact row count is kept (never shrunk below the request)
        assert_eq!(tree_graph_bucket(65), 65);
        assert_eq!(tree_graph_bucket(MAX_NODES), MAX_NODES);
        assert_eq!(MAX_TREE_ROWS, 64);
    }

    #[test]
    fn tree_round_rows_stay_exact_under_bucketing() {
        // The tree round records the real window (never the padded bucket); the download and the
        // commit path validate against it, and only the tree graph key/body see the padded rows.
        let src = include_str!("model.rs");
        assert!(src.contains("let key = TreeGraphKey { slot, base_row, rows: padded, k_cand, taps };"));
        assert!(src.contains("let out = self.download_rows(rows, k_cand)?;"));
        assert!(src.contains(
            "self.tree_rounds[slot] = Some(TreeRound { first: first_position, base_row, rows, parents: parents.to_vec() });"
        ));
        assert!(
            src.contains("if path.is_empty() || path.len() > tr.rows || path.iter().any(|&r| r >= tr.rows) || path[0] != 0 {")
        );
        let tr = TreeRound { first: 10, base_row: 0, rows: 17, parents: vec![-1, 0, 1] };
        assert_eq!(tr.rows, 17);
        assert_eq!(tree_graph_bucket(17), 24);
        assert_eq!(tr.parents, [-1, 0, 1]);
    }
}
