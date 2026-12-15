//! Inkling-2-Mini 48-logical-layer looped forward pass (`Inkling2Model`).
//!
//! Mirrors `inkling2_mini/forward.py` (`InklingLoopForward`) equation for equation:
//! - Embedding lookup + optional image splice + `embed_norm` (`_init_stream`), the residual stream `partial` is kept in
//!   FP32 but always holds bf16-representable values (the reference's `(residual + hidden).to(dtype)` at every layer end).
//! - Prelude `L00..05` (visits 0..5, once).
//! - Looped core `L06..17` (visits `6 + 12 * pass + j`, three passes). Each pass restarts from the prelude state
//!   (`pre_loop_partial`, `pre_kb`). Passes 1 and 2 add cross-pass messages: `block_attn_res` over
//!   `prev_blocks = blocks[npre + 1 ..]` and `prev_h` (the previous pass's final state), queries `message_input.query[j]`
//!   (`[q, k, v, mlp]`), gated per sublayer by `controllers.{attn,k,v,mlp}`.
//! - Coda `L18..23` (visits 42..47, once).
//! - Final `block_attn_res(output_query)` over `[blocks, partial]` -> RMSNorm -> EXL3 unembed over `unpadded_vocab`
//!   -> `logit_softcap(30)`.
//! - DSpark taps: `tap{k}` = the stream entering visit `k` for `k in [5, 23, 41]`; `tap48` = post-final-norm state.
//!
//! Block states: a block is appended at the physical layers `L % n_layers_per_attn_res_block == 0` (`L00, L06, L12, L18`),
//! after the layer runs, holding that layer's input. The attention query of layer `L` reads `[blocks, partial]` before the
//! append; the MLP query reads `[blocks, layer input (if appended), attention output]`.
//!
//! The model's stream is non-blocking (graph capture beside the vision thread needs it), so a step's inputs (token ids,
//! positions, slots, the expert groups' table, the readout's chosen ids) are queued on that stream from bytes the model keeps
//! until its next stream sync ([`HostStage`]), never with a pageable `cudaMemcpy` on the legacy default stream, which the
//! stream does not wait for.

use super::alloc::{Scratch, State, MAX_ATTN_RES_BLOCKS, MSG_PASS_ROWS, SWA_RING_TOKENS};
use super::config::{Inkling2Config, SLIDING_WINDOW};
use super::device::{AttnNormWeights, ControllerWeights, DeviceWeights, KvSconvWeights, LayerDeviceWeights};
use super::dspark::{self, DsparkScratch};
use super::plan::{passes, Pass};
use super::vision::Inkling2ImageFeatures;
use crate::graph_cache::{GraphLru, GRAPH_CACHE_CAP};
use crate::serve::feature_ref;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights, MAX_DECODE_ROWS};
use gb_cuda::glue;
use gb_cuda::graph::Graph;
use gb_cuda::inkling2_loop::{self, attn_prompt_scratch_bytes, AttnIo, AttnShape, KvFmt, D_REL, HEAD_DIM, SCONV_W, TOPK};
use gb_cuda::rt::{CudaError, DevBuf, HostStage, Stream};
use gb_engine::{ImageSpan, RowOutput};
use std::collections::HashSet;

use super::moe_fast::{self, FastMoeScratch};

/// Rows one device pass runs at most (before the scratch's own cap). Above [`MAX_DECODE_ROWS`] the EXL3 linears run as decode-path
/// windows ([`exl3_forward_batched`]); the attention and the sliding-window ring take the whole pass (see the assert below).
/// The pass size is bounded by the sliding-window ring: `SWA_RING_TOKENS >= SLIDING_WINDOW + PIECE_ROWS - 1`.
pub const PIECE_ROWS: usize = 4096;

// A pass of `PIECE_ROWS` rows writes `PIECE_ROWS` ring positions before its attention reads them. The ring holds
// `SWA_RING_TOKENS` positions, and the oldest key row `p0` reads (a window of `SLIDING_WINDOW` keys ending at `p0`)
// must still be there when the last row `p0 + PIECE_ROWS - 1` has been written: `ring >= SLIDING_WINDOW + PIECE_ROWS - 1`.
const _: () = assert!(SWA_RING_TOKENS >= SLIDING_WINDOW + PIECE_ROWS - 1);

/// Largest verify round (rows of one pass) the zero-replay rollback records: a draft block of `1 + MAX_DRAFTS` rows.
pub const REWIND_MAX_ROWS: usize = 8;

/// What a device pass serves, which picks its attention arithmetic (`run_layer` step 4).
///
/// * [`PassKind::Prompt`]: rows of a prompt (`Backend::prefill*`, including the tail after a prefix-cache hit). Every prompt row takes
///   ONE prefill arithmetic whatever the chunk or piece it sits in ([`inkling2_loop::attn_prompt`]), so chunked == whole and
///   cached == cold hold: a snapshot only ever holds prompt-arithmetic state (snapshots are taken at prompt cuts only).
/// * [`PassKind::Decode`]: decode steps and verify windows (`Backend::step`, and the replay of a round's kept rows). They share the
///   key-parallel scan ([`inkling2_loop::attn_decode`]), which is row invariant across windows, so drafted == serial holds.
///
/// A prompt row and a decode row at the same position need not agree bit for bit: that identity was given up for prefill throughput.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PassKind {
    Prompt,
    Decode,
}

/// Largest pass (rows) captured into a CUDA graph. The zero-sync MoE ([`moe_fast::MAX_ROWS`]) and the top-k fast path (`TOPK_MAX_ROWS`)
/// both take up to this many rows, so every such pass has a graph with no host work between its kernels.
pub const GRAPH_MAX_ROWS: usize = moe_fast::MAX_ROWS;

/// Slots one batched decode pass ([`Inkling2Model::decode_rows`]) takes at most: one row each, so the pass stays a graphed decode pass.
pub const BATCH_MAX_SLOTS: usize = GRAPH_MAX_ROWS;

/// The `slot` of a batched decode pass's graph key: its rows' slots are device inputs, so one graph per row count serves any slot set.
const BATCH_KEY_SLOT: usize = usize::MAX;

/// The four short-conv kinds of a pass, in [`RoundRewind`]'s window order.
const KIND_ATTN: usize = 0;
const KIND_MLP: usize = 1;
const KIND_K: usize = 2;
const KIND_V: usize = 3;

/// Device buffers that undo a verify round's short-conv state without replaying it.
///
/// A round of `rows` rows (`2..=REWIND_MAX_ROWS`) records, for every pass and every conv kind, a window of
/// `(SCONV_W - 1) + REWIND_MAX_ROWS` rows: the conv state the round started from, then the round's conv inputs (one
/// [`inkling2_loop::sconv_save_window`] before each conv). [`inkling2_loop::sconv_rewind_batch`] then writes a slot's state to the
/// window after `keep` rows, the state a serial decode of those rows leaves. The round's tap rows are kept too, so the drafter's
/// last taps can be restored. Every address is fixed once allocated, so the records capture into the verify graphs.
pub struct RoundRewind {
    /// bf16 windows: `[slot][pass][kind]`, each `win` rows of the kind's channels (see [`RoundRewind::window_off`]).
    hist: DevBuf,
    /// Per slot: u64 `[passes * 4]`, the device address of each `(pass, kind)` window in `hist`.
    hist_ptrs: Vec<DevBuf>,
    /// Per slot: u64 `[passes * 4]`, the device address of each `(pass, kind)` conv state of the slot.
    state_ptrs: Vec<DevBuf>,
    /// i32 `[passes * 4]`: the channels of each entry (attn and mlp: `hidden`; k and v: `kv_dim`).
    channels_arr: DevBuf,
    /// bf16 `[slots, REWIND_MAX_ROWS, taps, hidden]`: each round row's tap block (with a drafter).
    round_taps: Option<DevBuf>,
    /// Entries per slot (`passes * 4`).
    count: usize,
    /// Bytes of one pass's windows, and one slot's.
    pass_bytes: usize,
    slot_bytes: usize,
    /// Byte offset of each kind's window within a pass.
    kind_off: [usize; 4],
}

impl RoundRewind {
    /// Byte offset of the window of `(slot, pass, kind)` in `hist`.
    fn window_off(&self, slot: usize, pass: usize, kind: usize) -> usize {
        slot * self.slot_bytes + pass * self.pass_bytes + self.kind_off[kind]
    }
}

/// Whether a pass of `rows` rows with `all_rows` is a verify round that records its conv windows (see [`Inkling2Model::records_round`]).
pub fn round_records(rows: usize, all_rows: bool) -> bool {
    all_rows && (2..=REWIND_MAX_ROWS).contains(&rows)
}

/// Byte offset into `msg_mix_pass` for sublayer input `which` (`0..4`: q, k, v, mlp) of looped-core layer
/// `phys`, or `None` when `phys` is outside `core_start..core_end` (prelude or coda) or `which >= 4`.
pub fn msg_pass_slab_offset(phys: usize, core_start: usize, core_end: usize, which: usize, slab: usize) -> Option<usize> {
    if phys < core_start || phys >= core_end || which >= 4 {
        return None;
    }
    let j = phys - core_start;
    (j * 4 + which).checked_mul(slab)
}

/// The byte layout of a [`RoundRewind`] history: each kind's window offset within a pass (attn, mlp, k, v), the bytes of a pass and of a
/// slot. A window holds `(SCONV_W - 1) + REWIND_MAX_ROWS` rows of its kind's channels (`hidden` for attn and mlp, `kv_dim` for k and v).
fn rewind_layout(hidden: usize, kv_dim: usize, passes: usize) -> ([usize; 4], usize, usize) {
    let win = (SCONV_W - 1) + REWIND_MAX_ROWS;
    let kind_off = [0, win * hidden * 2, 2 * win * hidden * 2, 2 * win * hidden * 2 + win * kv_dim * 2];
    let pass_bytes = 2 * win * hidden * 2 + 2 * win * kv_dim * 2;
    (kind_off, pass_bytes, passes * pass_bytes)
}

/// Record one conv's window of a round: the pre-round state at `state[state_off..]`, then the round's `rows` inputs `x`.
#[allow(clippy::too_many_arguments)]
fn record_window(
    rw: &mut RoundRewind,
    state: &DevBuf,
    state_off: usize,
    x: &DevBuf,
    slot: usize,
    pass: usize,
    kind: usize,
    rows: usize,
    channels: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let off = rw.window_off(slot, pass, kind);
    inkling2_loop::sconv_save_window(state, state_off, x, &mut rw.hist, off, rows, channels, st)
}

/// GPU-resident Inkling-2-Mini model owning weights, per-slot state, scratch and CUDA stream.
pub struct Inkling2Model {
    pub cfg: Inkling2Config,
    pub schedule: Vec<Pass>,
    pub weights: DeviceWeights,
    pub state: State,
    pub scratch: Scratch,
    pub dspark_scratch: Option<DsparkScratch>,
    /// The DFlash2 draft (`--draft DIR`, [`super::dflash2`]), given by [`Inkling2Model::enable_dflash`]; a model drafts with it or with the
    /// DSpark sidecar, not both.
    pub dflash: Option<super::dflash2::InklingDflash>,
    /// The expert-grouped MoE buffers, sized for [`piece_cap_for`] rows.
    pub moe: MoeBuffers,
    /// The split attention pair's partials, sized for [`piece_cap_for`] rows, and the prompt kernel's transposed rel bank
    /// ([`attn_prompt_scratch_bytes`]).
    pub split: DevBuf,
    /// The pinned prefill GEMM's scratch for the attention linears of a prompt pass ([`pinned_scratch_bytes`]); `None` when
    /// `REXL3_INKLING2_PROMPT_GEMM=0` keeps those linears on the 128-row decode windows.
    pub pinned: Option<DevBuf>,
    /// Activation / down buffers of the zero-sync decode MoE (rows <= [`moe_fast::MAX_ROWS`]).
    pub fast_moe: FastMoeScratch,
    /// Whether passes above [`moe_fast::MAX_ROWS`] rows take the grouped MoE (`gb_cuda::inkling2_moe::prefill`) on layers whose tables
    /// allow it (on by default; `REXL3_INKLING2_GROUPED_MOE=0` keeps the per-expert loop, for A/B runs).
    pub grouped_moe: bool,
    /// Whether the current loop pass's message mixes are in `scratch.msg_mix_pass` (computed at the pass start, rows <=
    /// [`MSG_PASS_ROWS`]) rather than in `scratch.msg_mix_out` (one layer at a time). Set by `layers_body` per pass.
    msg_from_pass: bool,
    /// Whether the pass in flight is a batched decode pass ([`Inkling2Model::decode_rows`]): row `r` belongs to slot
    /// `scratch.slot_ids[r]` (one row a slot), so the short convolutions index their state rows by slot on the device, the last-row taps
    /// are scattered by slot, and no verify records are kept. Set only around such a pass.
    row_slots: bool,
    /// Batched decode passes run, by slot count (index `n`, `1..=BATCH_MAX_SLOTS`): lets a test show batching happened.
    pub batched_passes: [u64; BATCH_MAX_SLOTS + 1],
    /// `REXL3_INKLING2_ROUTE_CENSUS=1`: the fast MoE path reads its router picks back once a visit and counts the distinct experts
    /// among the slots ([`route_census_line`]), for the verify window's expert-union question. Off by default: a sync a visit is not
    /// a serving path.
    pub route_census: bool,
    /// `REXL3_INKLING2_VERIFY_GROUPED=1`: verify windows (2..=8 rows) take the grouped expert schedule, which reads each distinct
    /// expert once for all its rows, instead of the per-slot zero-sync path ([`per_slot_rows`]). Off by default. No bit changes: the
    /// grouped schedule gives the per-slot loop's bits (`inkling2_loop_perf_parity`).
    pub verify_grouped: bool,
    /// `REXL3_INKLING2_PROJ_BATCH` ([`proj_batch_from`]): a decode visit's five attention projections as one batch of the EXL3
    /// chain's rotation stages. On unless set to `0`. No bit changes.
    pub proj_batch: bool,
    /// `REXL3_INKLING2_PROJ_GROUPED` ([`proj_grouped_from`]): inside the batch, the five decode kernels' blocks in one launch.
    /// On unless set to `0`. No bit changes.
    pub proj_grouped: bool,
    pub stream: Stream,
    /// The host bytes of the per-step inputs queued on `stream` ([`HostStage`]): every write of a step's input goes through
    /// [`put`], and every wait of the model is [`HostStage::sync`], which also releases them.
    stage: HostStage,
    /// One captured pass graph per `(slot, rows, candidates, all_rows)`: `layers_body` and the head (final block_attn_res, norm,
    /// unembed, softcap, top-k), with the live block count it was captured with. Rows are `1..=GRAPH_MAX_ROWS`.
    pub decode_graphs: GraphLru<(usize, usize, usize, bool), (Graph, usize)>,
    /// The keys whose capture the runtime refused once: those passes run eagerly, without a new capture attempt.
    pub decode_graph_refused: HashSet<(usize, usize, usize, bool)>,
    /// The zero-replay rollback buffers, allocated by [`Inkling2Model::enable_round_rewind`] (a drafting backend). `None`: no
    /// verify round records its windows.
    pub round_rewind: Option<RoundRewind>,
    /// The logits rows kept on the host for slots whose request reads full rows (`HostRows::watch`): entry `(slot, 0)` is the
    /// finished prompt's last row, `(slot, 1 + r)` row `r` of the slot's request in the last step (each pass of a step overwrites the
    /// head buffer, so a watched slot's rows are downloaded as its passes emit them). A slot nobody watches costs nothing.
    pub host_rows: crate::full_row::HostRows,
    /// While a watched request's passes run (`begin_stash` .. `end_stash`): its slot and the next step row.
    stash_cursor: Option<(usize, usize)>,
}

/// How the head's rows sit in `scratch.logits`: f32 at the padded head width, the first `unpadded_vocab` columns the vocabulary
/// (the softcap and the top-k read those).
pub fn head_layout(cfg: &Inkling2Config) -> crate::full_row::RowLayout {
    crate::full_row::RowLayout { dtype: crate::full_row::RowDtype::F32, stride: cfg.lm_head_width(), valid: cfg.unpadded_vocab }
}

/// `REXL3_INKLING2_ROUTE_CENSUS=1`: the fast MoE path counts the distinct experts among a visit's router picks ([`route_census_line`]).
pub const ROUTE_CENSUS_ENV: &str = "REXL3_INKLING2_ROUTE_CENSUS";
/// `(slots, distinct experts)` of every visit the census saw, in order.
static ROUTE_CENSUS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// The census as one event line from `(slots, distinct)` pairs: the means and the p10, p50 and max of the distinct count. `None`
/// when nothing was counted.
pub fn route_census_summary(visits: &[(usize, usize)]) -> Option<String> {
    let n = visits.len();
    if n == 0 {
        return None;
    }
    let mut distinct: Vec<usize> = visits.iter().map(|v| v.1).collect();
    distinct.sort_unstable();
    let slots: usize = visits.iter().map(|v| v.0).sum();
    let sum: usize = distinct.iter().sum();
    Some(format!(
        "rexl3 event=route_census visits={n} mean_slots={:.1} mean_distinct={:.2} p10_distinct={} p50_distinct={} max_distinct={}",
        slots as f64 / n as f64,
        sum as f64 / n as f64,
        distinct[n / 10],
        distinct[n / 2],
        distinct[n - 1]
    ))
}

/// [`route_census_summary`] of what this process counted so far.
pub fn route_census_line() -> Option<String> {
    route_census_summary(&ROUTE_CENSUS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// `REXL3_INKLING2_VERIFY_GROUPED=1`: verify windows (2..=8 rows) take the grouped expert schedule, which reads each distinct expert
/// once for all its rows, instead of the per-slot zero-sync path. Off by default (the default is the measured faster path until a
/// route census says otherwise). No bit changes: the grouped schedule gives the per-slot loop's bits.
pub const VERIFY_GROUPED_ENV: &str = "REXL3_INKLING2_VERIFY_GROUPED";
/// Whether [`VERIFY_GROUPED_ENV`] is on: unset, empty or `0` is off, `1` is on, anything else is refused by name.
pub fn verify_grouped_from(get: impl Fn(&str) -> Option<String>) -> Result<bool, String> {
    match get(VERIFY_GROUPED_ENV).as_deref().map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => Err(format!("{VERIFY_GROUPED_ENV}={v:?}: expected 0 or 1")),
    }
}
/// The most rows that take the per-slot path: [`moe_fast::MAX_ROWS`], or 1 when the verify windows go grouped (a serial step stays
/// per slot).
pub fn per_slot_rows(verify_grouped: bool) -> usize {
    if verify_grouped {
        1
    } else {
        moe_fast::MAX_ROWS
    }
}
/// `REXL3_INKLING2_PROJ_BATCH=0`: a decode visit's attention projections (q, k, v, rel and the attention gate: five EXL3 layers of
/// one K) run one layer at a time, each with its own two rotation launches. Unset or `1` (the default), they run as one batch
/// (`gb_cuda::exl3_split::forward_batch`): one rotation launch for the five inputs and one for the five finishes, the five decode
/// kernels unchanged. No bit changes: every layer's blocks do the single layer's arithmetic (`exl3_split`'s test). The same-binary
/// A/B arm of the lever; prompt passes on the pinned GEMM and passes above 16 rows keep the per-layer path either way.
pub const PROJ_BATCH_ENV: &str = "REXL3_INKLING2_PROJ_BATCH";
/// Whether [`PROJ_BATCH_ENV`] is on: unset, empty or `1` is on, `0` is off, anything else is refused by name.
pub fn proj_batch_from(get: impl Fn(&str) -> Option<String>) -> Result<bool, String> {
    match get(PROJ_BATCH_ENV).as_deref().map(str::trim) {
        None | Some("") | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(v) => Err(format!("{PROJ_BATCH_ENV}={v:?}: expected 0 or 1")),
    }
}
/// `REXL3_INKLING2_PROJ_GROUPED=0`: inside the projection batch the five decode kernels launch one layer at a time, each
/// layer's blocks on their own, instead of as one launch of all their blocks (`gb_exl3_linear_grouped_pre`; a layer of 2304 x
/// 1024 is 32 blocks on 82 SMs). Unset or `1` (the default) groups them when the layers share a plan and a width. No bit changes:
/// every block is the same body on the same pointers. The same-binary A/B arm of the grouped-launch lever.
pub const PROJ_GROUPED_ENV: &str = "REXL3_INKLING2_PROJ_GROUPED";
/// Whether [`PROJ_GROUPED_ENV`] is on: unset, empty or `1` is on, `0` is off, anything else is refused by name.
pub fn proj_grouped_from(get: impl Fn(&str) -> Option<String>) -> Result<bool, String> {
    match get(PROJ_GROUPED_ENV).as_deref().map(str::trim) {
        None | Some("") | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(v) => Err(format!("{PROJ_GROUPED_ENV}={v:?}: expected 0 or 1")),
    }
}
/// Writes `v` at the start of `dst` in the order of `st`, the model's stream (every per-step input goes through here): a kernel or
/// graph launched on `st` after this call reads the new bytes, and one of an earlier step still running reads the old ones. The
/// bytes are copied into `stage`, which keeps them until the model's next [`HostStage::sync`], so `v` may be a temporary.
fn put<T: Copy>(stage: &mut HostStage, dst: &mut DevBuf, v: &[T], st: &Stream) -> Result<(), CudaError> {
    stage.upload(dst, v, st)
}

/// Read one visit's router picks back and count the distinct experts among them ([`ROUTE_CENSUS_ENV`]).
fn census_routes(stream: &Stream, router_idx: &DevBuf, rows: usize) -> Result<(), CudaError> {
    stream.sync()?;
    let mut idx = vec![0i32; rows * TOPK];
    router_idx.download_range(0, &mut idx)?;
    idx.sort_unstable();
    idx.dedup();
    ROUTE_CENSUS.lock().unwrap_or_else(|e| e.into_inner()).push((rows * TOPK, idx.len()));
    Ok(())
}

impl Inkling2Model {
    pub fn new(cfg: Inkling2Config, weights: DeviceWeights, state: State, scratch: Scratch) -> Result<Self, CudaError> {
        // non-blocking: CUDA graph capture (`Graph::capture`) requires a stream that does not order with the legacy default
        // stream, otherwise concurrent vision uploads on another thread invalidate capture with `CudaError(901)`.
        let stream = Stream::new_nonblocking()?;
        let dspark_scratch = if weights.dspark.is_some() && state.dspark.is_some() {
            Some(DsparkScratch::alloc(&cfg, scratch.max_rows)?)
        } else {
            None
        };
        let schedule = passes(&cfg);
        let cap = piece_cap_for(scratch.max_rows);
        let moe = MoeBuffers::alloc(&cfg, cap)?;
        // prompt passes of `cap` rows, or a decode pass (rows <= GRAPH_MAX_ROWS) at any depth of the pool
        let split = DevBuf::zeroed_view(split_scratch_bytes(&cfg, cap, state.max_pages))?;
        let fast_moe = FastMoeScratch::alloc()?;
        // the attention linears of prompt passes on the pinned prefill GEMM (row invariant at any row count: chunked == whole and
        // cached == cold hold; prompt-row bits differ from the decode windows'); every shape is checked against cuBLAS at boot
        let pinned = if prompt_gemm_from(std::env::var("REXL3_INKLING2_PROMPT_GEMM").ok().as_deref()) {
            gb_cuda::exl3_linear::prefill_init()?;
            let mut need = 0usize;
            for lw in &weights.layers {
                for w in [&lw.wq_du, &lw.wk_dv, &lw.wv_dv, &lw.wr_du, &lw.gate_attn, &lw.wo_ud] {
                    gb_cuda::exl3_linear::prefill_pin_check(cap, w.k, w.n)?;
                    need = need.max(w.prefill_scratch_bytes(cap));
                }
            }
            let bytes = pinned_scratch_bytes(&cfg, cap);
            if need > bytes {
                eprintln!("inkling2: the attention linears need {need} bytes of prefill scratch, the plan priced {bytes}");
                return Err(CudaError(1));
            }
            Some(DevBuf::zeroed_view(bytes)?)
        } else {
            None
        };
        let grouped_moe = std::env::var("REXL3_INKLING2_GROUPED_MOE").map_or(true, |v| v != "0");
        // Programmatic dependent launch on the EXL3 chain (rot_in, the linear kernel, rot_out: pdl.cuh): a launch may start while its
        // predecessor still runs and reads the predecessor's writes only after pdl_wait, so only the timing changes, never a bit.
        // Default 1 (the EXL3 chain; the loop's own kernels carry no PDL hooks); `REXL3_GLM_PDL` (0..7) overrides, as for Ling.
        let pdl = std::env::var("REXL3_GLM_PDL").ok().and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(1) & 7;
        if let Err(e) = gb_cuda::exl3_linear::set_pdl_mask(pdl) {
            eprintln!("inkling2: pdl mask {pdl} not set ({e:?}); launches stay serial");
        }
        let route_census = std::env::var(ROUTE_CENSUS_ENV).map_or(false, |v| v == "1");
        let verify_grouped = match verify_grouped_from(|k| std::env::var(k).ok()) {
            Ok(v) => v,
            Err(reason) => {
                eprintln!("rexl3 event=moe_verify refused reason={reason:?}");
                return Err(CudaError(1));
            }
        };
        let proj_batch = match proj_batch_from(|k| std::env::var(k).ok()) {
            Ok(v) => v,
            Err(reason) => {
                eprintln!("rexl3 event=proj_batch refused reason={reason:?}");
                return Err(CudaError(1));
            }
        };
        let proj_grouped = match proj_grouped_from(|k| std::env::var(k).ok()) {
            Ok(v) => v,
            Err(reason) => {
                eprintln!("rexl3 event=proj_grouped refused reason={reason:?}");
                return Err(CudaError(1));
            }
        };
        eprintln!(
            "rexl3 event=moe_verify path={} (REXL3_INKLING2_VERIFY_GROUPED=0|1)",
            if verify_grouped { "grouped" } else { "per_slot" }
        );
        let mut scratch = scratch;
        let mut dspark_scratch = dspark_scratch;
        // The weights, the state, the scratch and the buffers above were written on the legacy default stream (`DevBuf::upload`,
        // `DevBuf::zeroed`), which the model's non-blocking stream does not wait for: settle that work before the first kernel
        // on `stream`.
        gb_cuda::rt::device_sync()?;
        // the draft head's Markov fold (`dspark::build_fold`): unembed(hidden_out) once at load, so a round reads the head once
        if let (Some(ds_w), Some(ds_sc)) = (weights.dspark.as_ref(), dspark_scratch.as_mut()) {
            dspark::build_fold(&cfg, ds_w, &weights.unembed, ds_sc, &mut scratch.exl3_ws, &stream)?;
        }
        let host_rows = crate::full_row::HostRows::new(state.slots, head_layout(&cfg));
        Ok(Self {
            cfg,
            schedule,
            weights,
            state,
            scratch,
            dspark_scratch,
            dflash: None,
            moe,
            split,
            pinned,
            fast_moe,
            grouped_moe,
            msg_from_pass: false,
            row_slots: false,
            batched_passes: [0; BATCH_MAX_SLOTS + 1],
            route_census,
            verify_grouped,
            proj_batch,
            proj_grouped,
            stream,
            stage: HostStage::new(),
            decode_graphs: GraphLru::new(GRAPH_CACHE_CAP),
            decode_graph_refused: HashSet::new(),
            round_rewind: None,
            host_rows,
            stash_cursor: None,
        })
    }

    /// Allocate the zero-replay rollback buffers ([`RoundRewind`]) for `slots` slots: the windows of every pass and conv kind, their
    /// device addresses, and (with a drafter) the round taps. Called by a drafting backend (`Inkling2Backend::with_rounds`). Without it no
    /// pass records a window, so a decode without speculation pays nothing for it.
    pub fn enable_round_rewind(&mut self) -> Result<(), CudaError> {
        if self.round_rewind.is_some() {
            return Ok(());
        }
        let (h, kv) = (self.cfg.hidden, self.cfg.kv_dim());
        let passes = self.cfg.logical_passes();
        let slots = self.state.slots;
        if self.state.sconv_attn.len() != passes || self.state.sconv_k.len() != passes {
            return Err(CudaError(1));
        }
        let (kind_off, pass_bytes, slot_bytes) = rewind_layout(h, kv, passes);
        // what this allocates is what the planner prices ([`rewind_bytes`]: the same layout and tables)
        let count = passes * 4;
        let hist = DevBuf::zeroed(slots * slot_bytes)?;
        let st_bytes = [(SCONV_W - 1) * h * 2, (SCONV_W - 1) * h * 2, (SCONV_W - 1) * kv * 2, (SCONV_W - 1) * kv * 2];
        let mut hist_ptrs = Vec::with_capacity(slots);
        let mut state_ptrs = Vec::with_capacity(slots);
        for slot in 0..slots {
            let mut hp: Vec<u64> = Vec::with_capacity(count);
            let mut sp: Vec<u64> = Vec::with_capacity(count);
            for p in 0..passes {
                let bufs = [&self.state.sconv_attn[p], &self.state.sconv_mlp[p], &self.state.sconv_k[p], &self.state.sconv_v[p]];
                for kind in 0..4 {
                    hp.push(hist.ptr_at(slot * slot_bytes + p * pass_bytes + kind_off[kind]) as u64);
                    sp.push(bufs[kind].ptr_at(slot * st_bytes[kind]) as u64);
                }
            }
            hist_ptrs.push(DevBuf::from_slice(&hp)?);
            state_ptrs.push(DevBuf::from_slice(&sp)?);
        }
        let chans: Vec<i32> = (0..passes).flat_map(|_| [h as i32, h as i32, kv as i32, kv as i32]).collect();
        let channels_arr = DevBuf::from_slice(&chans)?;
        let round_taps = if self.has_dspark() {
            let row = self.cfg.mtp.target_layer_ids.len() * h * 2;
            Some(DevBuf::zeroed(slots * REWIND_MAX_ROWS * row)?)
        } else {
            None
        };
        // the zeroing and the address tables above went on the legacy default stream: land them before a pass on the model's
        // stream records into the windows or a rewind reads the tables
        gb_cuda::rt::device_sync()?;
        self.round_rewind =
            Some(RoundRewind { hist, hist_ptrs, state_ptrs, channels_arr, round_taps, count, pass_bytes, slot_bytes, kind_off });
        Ok(())
    }

    /// Whether [`Inkling2Model::enable_round_rewind`] has run: a verify round can then be rolled back with [`Inkling2Model::rewind_slot`].
    pub fn round_rewind_enabled(&self) -> bool {
        self.round_rewind.is_some()
    }

    /// Whether a pass of `rows` rows records its round's conv windows: a verify round (every row emits, `all_rows`) of
    /// `2..=REWIND_MAX_ROWS` rows on a model with rewind buffers. A pass with the same `(rows, all_rows)` always records alike, so a
    /// graph keyed by them replays the same kernels.
    fn records_round(&self, rows: usize, all_rows: bool) -> bool {
        self.round_rewind.is_some() && !self.row_slots && round_records(rows, all_rows)
    }

    /// Zero-replay rollback of `slot` after the verify round that began at `first` ran `rows` rows and `keep` of them are kept
    /// (`1 <= keep <= rows <= REWIND_MAX_ROWS`). Device copies only: each conv state of the slot is rewritten to the window after
    /// `keep` rows, the drafter's last taps to the kept last row's, and the drafter's absorbed length to `first + keep` (as a replay of
    /// those rows would leave it). Then the kept rows are committed as [`Inkling2Model::commit`] does. The full-attention KV and the
    /// rings need nothing (`backend::rollback_plan`).
    pub fn rewind_slot(&mut self, slot: usize, first: usize, keep: usize) -> Result<(), CudaError> {
        let Some(rw) = self.round_rewind.as_ref() else {
            return Err(CudaError(1));
        };
        if slot >= self.state.slots || keep == 0 || keep > REWIND_MAX_ROWS {
            return Err(CudaError(1));
        }
        inkling2_loop::sconv_rewind_batch(
            &rw.hist_ptrs[slot],
            &rw.state_ptrs[slot],
            &rw.channels_arr,
            rw.count,
            keep,
            self.cfg.hidden,
            &self.stream,
        )?;
        if self.dflash.is_some() && first <= self.state.dflash_absorbed[slot] {
            // the ring holds every row of the round at its position; the kept ones are the context from here
            self.state.dflash_absorbed[slot] = first + keep;
        }
        if let (Some(ds), Some(rt)) = (self.state.dspark.as_mut(), rw.round_taps.as_ref()) {
            let row = self.cfg.mtp.target_layer_ids.len() * self.cfg.hidden * 2;
            ds.last_taps.copy_from_at(slot * row, rt, (slot * REWIND_MAX_ROWS + keep - 1) * row, row, &self.stream)?;
            // the same bookkeeping a replay of the kept rows does (`mark_absorbed`)
            if first <= ds.absorbed_len[slot] {
                ds.absorbed_len[slot] = first + keep;
            }
        }
        self.commit(slot, keep);
        Ok(())
    }

    /// Give the model a DFlash2 draft ([`super::dflash2`]). Before the first decode graph is captured: every pass from then on taps
    /// its rows and absorbs them into the draft's ring (inside the graphs). Refused beside the DSpark sidecar.
    pub fn enable_dflash(&mut self, draft: crate::draft::Draft) -> Result<(), crate::error::ModelError> {
        use crate::error::ModelError;
        if self.has_dspark() {
            return Err(ModelError::Config(
                "inkling2: a model drafts with the DSpark sidecar or with a DFlash2 draft, not both".into(),
            ));
        }
        if !self.decode_graphs.is_empty() {
            return Err(ModelError::Config("inkling2: the DFlash2 draft joins the model before its first decode graph".into()));
        }
        if draft.slots < self.state.slots || draft.max_ctx_rows() < super::dflash2::ABSORB_ROWS.min(self.piece_cap()) {
            return Err(ModelError::Config(format!(
                "inkling2: the DFlash2 draft has {} slots and absorbs {} rows a call; the model needs {} and {}",
                draft.slots,
                draft.max_ctx_rows(),
                self.state.slots,
                super::dflash2::ABSORB_ROWS.min(self.piece_cap())
            )));
        }
        let d =
            super::dflash2::InklingDflash::new(draft, &self.cfg, &self.weights.embed, &self.weights.embed_norm, &self.stream)?;
        self.dflash = Some(d);
        Ok(())
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Whether the passes tap their rows for a drafter (the DSpark sidecar or the DFlash2 draft): the same four taps feed both.
    pub fn has_taps(&self) -> bool {
        self.has_dspark() || self.dflash.is_some()
    }

    pub fn has_dspark(&self) -> bool {
        self.weights.dspark.is_some() && self.state.dspark.is_some() && self.dspark_scratch.is_some()
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.unpadded_vocab
    }

    /// Rows one device pass runs at most: [`piece_cap_for`] of this model's scratch.
    pub fn piece_cap(&self) -> usize {
        piece_cap_for(self.scratch.max_rows)
    }

    /// The passes that run until [`Inkling2Model::end_stash`] are `slot`'s request of this step: when `slot` is watched, their emitted
    /// rows are kept on the host, in order (the slot's last step rows forgotten first). Nothing happens for a slot nobody watches.
    pub fn begin_stash(&mut self, slot: usize) {
        if self.host_rows.watched(slot) {
            self.host_rows.forget_from(slot, 1);
            self.stash_cursor = Some((slot, 0));
        }
    }

    pub fn end_stash(&mut self) {
        self.stash_cursor = None;
    }

    /// Keep the `out_rows` rows the pass just emitted (rows `0..out_rows` of `scratch.logits`) as the open request's next step rows.
    /// Outside [`Inkling2Model::begin_stash`] of a watched slot (a prompt pass, a rollback replay, a neutral request) nothing happens.
    fn stash_emitted(&mut self, out_rows: usize) -> Result<(), CudaError> {
        let Some((slot, next)) = self.stash_cursor else { return Ok(()) };
        for i in 0..out_rows {
            self.host_rows.keep(slot, 1 + next + i, &self.scratch.logits, i, &self.stream)?;
        }
        self.stash_cursor = Some((slot, next + out_rows));
        Ok(())
    }

    /// Keep the last pass's row 0 (a prompt's last row) as `slot`'s finished prompt row, when `slot` is watched.
    pub fn keep_prompt_row(&mut self, slot: usize) -> Result<(), CudaError> {
        self.host_rows.keep(slot, 0, &self.scratch.logits, 0, &self.stream)?;
        Ok(())
    }

    /// Drop `slot`'s kept rows (its sequence ended or restarted).
    pub fn forget_rows(&mut self, slot: usize) {
        self.host_rows.forget(slot);
    }

    /// The head's f32 logits of the last `rows` emitted rows of the last pass, padded columns dropped: `[rows][unpadded_vocab]`.
    /// A readout for scoring a pack against a reference engine; the serving path reads the top-k candidates instead.
    pub fn take_logits_rows(&mut self, rows: usize) -> Result<Vec<Vec<f32>>, CudaError> {
        let padded_v = self.cfg.lm_head_width();
        let vocab = self.cfg.unpadded_vocab;
        let mut host = vec![0f32; rows * padded_v];
        self.scratch.logits.download_range(0, &mut host)?;
        Ok((0..rows).map(|r| host[r * padded_v..r * padded_v + vocab].to_vec()).collect())
    }

    /// Run one forward pass for `tokens` in `slot` starting at `start_pos` (prefill or decode), optionally splicing encoded images,
    /// and returning top-`candidates` predictions for the requested output rows (`all_rows = false` returns only the last row).
    ///
    /// Any number of rows is accepted. The rows run as balanced pieces of at most [`Inkling2Model::piece_cap`] (see
    /// [`forward_in_pieces`]), one after another on the same slot: each piece reads the KV cache and the short-conv state that the
    /// piece before it wrote, which is the state one pass over all the rows would read. Only the pieces whose outputs the caller
    /// reads compute logits (every piece when `all_rows`, else the last one).
    pub fn forward_slot(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
        images: &[ImageSpan],
        candidates: usize,
        all_rows: bool,
        kind: PassKind,
    ) -> Result<Vec<RowOutput>, CudaError> {
        if tokens.is_empty() || slot >= self.state.slots {
            return Err(CudaError(1));
        }
        if start_pos.saturating_add(tokens.len()) > self.state.max_pages.saturating_mul(inkling2_loop::PAGE_TOKENS) {
            return Err(CudaError(1));
        }
        let cap = self.piece_cap();
        let outputs = forward_in_pieces(cap, start_pos, tokens, all_rows, |start, piece, emit| {
            self.forward_piece(slot, start, piece, images, candidates, all_rows, emit, kind)
        })?;
        self.state.pending_rows[slot] = tokens.len();
        Ok(outputs)
    }

    /// Steps 1-4 of one device pass: the embedding, every layer (prelude, three looped passes, coda). Only launches on `self.stream`
    /// (no host sync, no host-side input besides `start_pos` and the image spans), so a decode pass (`rows == 1`) can be captured
    /// into one CUDA graph and replayed. `kind` picks the attention arithmetic ([`PassKind`]). Returns the live block count `kb` the final
    /// block_attn_res reads.
    #[allow(clippy::too_many_arguments)]
    fn layers_body(
        &mut self,
        slot: usize,
        start_pos: usize,
        rows: usize,
        images: &[ImageSpan],
        rec: bool,
        kind: PassKind,
    ) -> Result<usize, CudaError> {
        // An aborted pass must never leave the pass-wide message flag set for the next entry.
        self.msg_from_pass = false;
        let h = self.cfg.hidden;
        let eps = self.cfg.rms_norm_eps as f32;
        // 1. Embedding lookup + optional multimodal feature splice + embed_norm -> the residual stream.
        unsafe {
            glue::embed(
                self.weights.embed.ptr(),
                self.scratch.token_ids.ptr(),
                self.scratch.h_bf16_a.ptr(),
                rows,
                h,
                self.cfg.vocab,
                &self.stream,
            )?;
        }
        for span in images {
            if let Some(feats) = feature_ref::<Inkling2ImageFeatures>(span.features.as_ref()) {
                let span_end = span.start.saturating_add(span.tokens);
                let chunk_end = start_pos.saturating_add(rows);
                let lo = span.start.max(start_pos);
                let hi = span_end.min(chunk_end);
                if hi > lo {
                    let dst_row = lo - start_pos;
                    let src_row = lo - span.start;
                    let n = (hi - lo).min(feats.tokens.saturating_sub(src_row));
                    if n > 0 {
                        self.scratch.h_bf16_a.copy_from_at(
                            dst_row * h * 2,
                            &feats.buf,
                            src_row * h * 2,
                            n * h * 2,
                            &self.stream,
                        )?;
                    }
                }
            }
        }
        inkling2_loop::rmsnorm(
            &self.scratch.h_bf16_a,
            &self.weights.embed_norm,
            &mut self.scratch.h_bf16_b,
            rows,
            h,
            eps,
            &self.stream,
        )?;
        inkling2_loop::cast_bf16_to_f32(&self.scratch.h_bf16_b, &mut self.scratch.partial, rows * h, &self.stream)?;

        let lc = self.cfg.loop_config.clone();
        let n_core = lc.core_end - lc.core_start;
        let tap_ids = self.cfg.mtp.target_layer_ids.clone();
        let num_visits = self.cfg.logical_passes();
        // Block states: `kb` live blocks in `block_states` (row stride MAX_ATTN_RES_BLOCKS).
        let mut kb = 0usize;

        // 2. Prelude L00..L05: visits 0..5, once.
        for layer in 0..lc.core_start {
            self.capture_tap(layer, rows, &tap_ids, num_visits)?;
            self.run_layer(layer, layer, slot, rows, &mut kb, false, rec, kind)?;
        }
        // pre-loop state: `pre_h` / `pre_blocks` of the reference
        let npre = kb;
        self.scratch.pre_loop_partial.copy_from(&self.scratch.partial, rows * h * 4, &self.stream)?;
        let pre_kb = kb;

        // 3. Looped core L06..L17, three passes. Passes 1 and 2 restart from the prelude state and take messages from the previous pass.
        for pass in 0..lc.num_passes {
            let (mut prev_start, mut prev_end) = (0usize, 0usize);
            if pass > 0 {
                // prev_blocks = blocks[npre + 1 ..]; prev_h = the previous pass's final state
                prev_start = npre + 1;
                prev_end = kb;
                if kb > 0 {
                    self.scratch.prev_block_states.copy_from(
                        &self.scratch.block_states,
                        rows * MAX_ATTN_RES_BLOCKS * h * 2,
                        &self.stream,
                    )?;
                }
                self.scratch.prev_partial.copy_from(&self.scratch.partial, rows * h * 4, &self.stream)?;
                self.scratch.partial.copy_from(&self.scratch.pre_loop_partial, rows * h * 4, &self.stream)?;
                kb = pre_kb;
            }
            // The message mixes of all core layers depend only on the previous pass's states: one launch for the pass when the
            // batch is decode-sized (same bits as the per-layer reads).
            self.msg_from_pass = pass > 0 && rows <= MSG_PASS_ROWS;
            if self.msg_from_pass {
                self.pass_messages(n_core, rows, prev_start, prev_end)?;
            }
            for j in 0..n_core {
                let layer = lc.core_start + j;
                let visit = lc.core_start + pass * n_core + j;
                self.capture_tap(visit, rows, &tap_ids, num_visits)?;
                if pass > 0 && !self.msg_from_pass {
                    self.loop_messages(j, rows, prev_start, prev_end)?;
                }
                self.run_layer(layer, visit, slot, rows, &mut kb, pass > 0, rec, kind)?;
            }
        }

        self.msg_from_pass = false;
        // 4. Coda L18..L23: visits 42..47, once.
        for layer in lc.core_end..self.cfg.layers {
            let visit = lc.core_start + lc.num_passes * n_core + (layer - lc.core_end);
            self.capture_tap(visit, rows, &tap_ids, num_visits)?;
            self.run_layer(layer, visit, slot, rows, &mut kb, false, rec, kind)?;
        }
        Ok(kb)
    }

    /// `layers_body` and the head for a DECODE pass ([`PassKind::Decode`]) of `rows` rows (`1..=GRAPH_MAX_ROWS`, `all_rows` normalised),
    /// replayed from a CUDA graph (one
    /// per `(slot, rows, candidates, all_rows)`). The first pass of a key captures it (the capture runs no kernel) and then launches it. A
    /// replay reads the tokens, positions and slots of the pass from the device buffers the caller uploaded, and writes the top-`k` into
    /// `topk_ids` / `topk_vals`. The head's shapes depend only on the key, so the graph does not depend on the context length. A capture
    /// the runtime refuses runs the pass eagerly.
    fn decode_pass_graphed(
        &mut self,
        slot: usize,
        start_pos: usize,
        rows: usize,
        k_cand: usize,
        all_rows: bool,
    ) -> Result<(), CudaError> {
        let key = (slot, rows, k_cand, all_rows);
        if let Some((g, _)) = self.decode_graphs.get(&key) {
            return g.launch(&self.stream);
        }
        if self.decode_graph_refused.contains(&key) {
            return self.decode_pass_eager(slot, start_pos, rows, k_cand, all_rows);
        }
        let rec = self.records_round(rows, all_rows);
        let me: *mut Self = self;
        let mut kb_cap = 0usize;
        let captured = Graph::capture(&self.stream, || -> Result<(), CudaError> {
            // SAFETY: the closure runs only inside `Graph::capture` (no other borrow of the model is live while it runs); it
            // launches on `self.stream`, which is never moved or mutated, and `self` outlives the call.
            let m = unsafe { &mut *me };
            kb_cap = m.layers_body(slot, start_pos, rows, &[], rec, PassKind::Decode)?;
            m.head_body(slot, rows, kb_cap, all_rows, k_cand)
        });
        match captured {
            Ok(g) => {
                eprintln!(
                    "rexl3 event=decode_graph_captured slot={slot} rows={rows} candidates={k_cand} all_rows={all_rows} kb={kb_cap}"
                );
                // the victims' launches are done before they are destroyed: `make_room` waits for the stream first
                self.decode_graphs.make_room(|| self.stage.sync(&self.stream))?;
                g.launch(&self.stream)?;
                self.decode_graphs.insert(key, (g, kb_cap));
                Ok(())
            }
            Err(e) => {
                if let Some(f) = e.fatal() {
                    return Err(f.clone());
                }
                self.msg_from_pass = false;
                self.decode_graph_refused.insert(key);
                eprintln!(
                    "rexl3 event=decode_graph_capture_refused slot={slot} rows={rows} candidates={k_cand} all_rows={all_rows} reason={e:?}"
                );
                self.decode_pass_eager(slot, start_pos, rows, k_cand, all_rows)
            }
        }
    }

    /// What the decode graph cache has done: replays, captures, evictions (the engine's `GraphCounters`).
    pub fn graph_counters(&self) -> gb_engine::GraphCounters {
        self.decode_graphs.graph_counters()
    }

    /// The same decode pass without a graph: `layers_body` then the head, launched eagerly.
    fn decode_pass_eager(
        &mut self,
        slot: usize,
        start_pos: usize,
        rows: usize,
        k_cand: usize,
        all_rows: bool,
    ) -> Result<(), CudaError> {
        let rec = self.records_round(rows, all_rows);
        let kb = self.layers_body(slot, start_pos, rows, &[], rec, PassKind::Decode)?;
        self.head_body(slot, rows, kb, all_rows, k_cand)
    }

    /// Step 5 of an emitting pass: final block_attn_res over `[blocks (kb live), partial]` -> RMSNorm (FP32 input) -> the DSpark tap
    /// `num_visits` (the post-final-norm state) -> EXL3 unembed over `unpadded_vocab` for the last row (every row when `all_rows`) ->
    /// `logit_softcap(30)` -> top-`k_cand` into `topk_ids` / `topk_vals`, and the last row's DSpark taps saved for `slot`. Only launches on
    /// `self.stream` (every buffer is a fixed scratch or state buffer), so it is captured with the layers; the caller syncs before it reads.
    fn head_body(&mut self, slot: usize, rows: usize, kb: usize, all_rows: bool, k_cand: usize) -> Result<(), CudaError> {
        let h = self.cfg.hidden;
        let tap_ids = self.cfg.mtp.target_layer_ids.clone();
        self.final_norm(rows, kb)?;
        // A verify round keeps its rows' tap blocks, so a rollback can restore the drafter's last taps with a device copy.
        if self.records_round(rows, all_rows) {
            let row = tap_ids.len() * h * 2;
            if let Some(rt) = self.round_rewind.as_mut().and_then(|rw| rw.round_taps.as_mut()) {
                rt.copy_from_at(slot * REWIND_MAX_ROWS * row, &self.scratch.tap_hiddens, 0, rows * row, &self.stream)?;
            }
        }
        // The drafter's context K/V of this pass's rows (every tap of them is in `tap_hiddens` now).
        self.absorb_piece(rows)?;

        let out_rows = if all_rows { rows } else { 1 };
        let head_in = if all_rows {
            self.scratch.h_bf16_a.subview(0, rows * h * 2)
        } else {
            self.scratch.h_bf16_a.subview((rows - 1) * h * 2, h * 2)
        };
        let padded_v = self.cfg.lm_head_width();
        exl3_forward_batched(
            &self.weights.unembed,
            &head_in,
            &mut self.scratch.logits,
            out_rows,
            Dtype::BF16,
            Dtype::F32,
            &mut self.scratch.exl3_ws,
            &self.stream,
        )?;
        inkling2_loop::logit_softcap(
            &mut self.scratch.logits,
            out_rows,
            padded_v,
            self.cfg.unpadded_vocab,
            self.cfg.final_logit_softcapping as f32,
            &self.stream,
        )?;
        inkling2_loop::topk_f32(
            &self.scratch.logits,
            &mut self.scratch.topk_ids,
            &mut self.scratch.topk_vals,
            out_rows,
            padded_v,
            self.cfg.unpadded_vocab,
            k_cand,
            &self.stream,
        )?;

        // Save the last row's DSpark taps for this slot so `propose` can draft immediately (a batched pass: every row's, by its slot).
        if let (true, Some(ds)) = (self.row_slots, self.state.dspark.as_mut()) {
            let tap_row_bytes = tap_ids.len() * h * 2;
            inkling2_loop::scatter_rows_slot(
                &self.scratch.tap_hiddens,
                &mut ds.last_taps,
                &self.scratch.slot_ids,
                rows,
                tap_row_bytes,
                self.state.slots,
                &self.stream,
            )?;
        } else if let Some(ds) = self.state.dspark.as_mut() {
            let tap_row_bytes = tap_ids.len() * h * 2;
            ds.last_taps.copy_from_at(
                slot * tap_row_bytes,
                &self.scratch.tap_hiddens,
                (rows - 1) * tap_row_bytes,
                tap_row_bytes,
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// The final `block_attn_res` over `[blocks (kb live), partial]` -> RMSNorm (FP32 input) into `h_bf16_a`, for `rows` rows. With a
    /// drafter, the DSpark tap `num_visits` (the post-final-norm state) of every row goes to `tap_hiddens`, so a pass that emits no
    /// logits still hands the drafter its taps. The same `h_bf16_a` is the unembed's input when the pass emits.
    fn final_norm(&mut self, rows: usize, kb: usize) -> Result<(), CudaError> {
        let h = self.cfg.hidden;
        let eps = self.cfg.rms_norm_eps as f32;
        let num_visits = self.cfg.logical_passes();
        let blocks_opt = if kb > 0 { Some(&self.scratch.block_states) } else { None };
        inkling2_loop::block_attn_res(
            blocks_opt,
            &self.scratch.partial,
            &self.weights.attn_res.output_query,
            &mut self.scratch.attn_res_out,
            rows,
            kb,
            1,
            MAX_ATTN_RES_BLOCKS,
            h,
            &self.stream,
        )?;
        let final_in = self.scratch.attn_res_out.subview(0, rows * h * 4);
        inkling2_loop::rmsnorm_f32in(&final_in, &self.weights.norm, &mut self.scratch.h_bf16_a, rows, h, eps, &self.stream)?;
        if self.has_taps() {
            if let Some(pos) = self.cfg.mtp.target_layer_ids.iter().position(|&id| id == num_visits) {
                let taps = self.cfg.mtp.target_layer_ids.len();
                unsafe {
                    glue::copy_rows(
                        self.scratch.h_bf16_a.ptr(),
                        h,
                        self.scratch.tap_hiddens.ptr_at(pos * h * 2),
                        taps * h,
                        rows,
                        h,
                        &self.stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Absorb the drafter's context K/V of this pass's `rows` rows into the slot's drafter caches ([`dspark::absorb_taps`]), from the
    /// pass's tap block and the pass's positions and slots (`scratch.positions`, `scratch.slot_ids`, uploaded before the pass). A no-op
    /// without a drafter. Device-only, so a one-row pass captures it in its decode graph.
    fn absorb_piece(&mut self, rows: usize) -> Result<(), CudaError> {
        if let Some(d) = self.dflash.as_mut() {
            // the pass's last ABSORB_ROWS rows (a round reads only the window before its anchor): their taps are the fc's input as they lie
            let n = rows.min(super::dflash2::ABSORB_ROWS);
            let r0 = rows - n;
            let tap_row = self.cfg.mtp.target_layer_ids.len() * self.cfg.hidden * 2;
            let taps = self.scratch.tap_hiddens.subview(r0 * tap_row, n * tap_row);
            let pos = self.scratch.positions.subview(r0 * 4, n * 4);
            let slots = self.scratch.slot_ids.subview(r0 * 4, n * 4);
            d.absorbed += n as u64;
            return d.draft.absorb_device(&taps, &pos, &slots, n, &self.stream).map_err(|e| {
                eprintln!("inkling2: DFlash2 absorb of {n} rows: {e}");
                CudaError(1)
            });
        }
        let (Some(ds_w), Some(ds_st), Some(ds_sc)) =
            (self.weights.dspark.as_ref(), self.state.dspark.as_mut(), self.dspark_scratch.as_mut())
        else {
            return Ok(());
        };
        dspark::absorb_taps(
            &self.cfg,
            ds_w,
            ds_st,
            ds_sc,
            &self.scratch.tap_hiddens,
            &self.scratch.positions,
            &self.scratch.slot_ids,
            &self.state.full_block_table,
            &self.state.swa_block_table,
            self.state.max_pages,
            &mut self.scratch.exl3_ws,
            rows,
            &self.stream,
        )
    }

    /// Record that a pass wrote the drafter's context for positions `[start_pos, start_pos + rows)` of `slot`. The context is valid
    /// up to `absorbed_len`: a pass that starts past it (a gap) leaves the record where it was, so a draft over that slot is refused
    /// until the prefix is refilled from its start. Host bookkeeping after each pass (never inside a graph).
    fn mark_absorbed(&mut self, slot: usize, start_pos: usize, rows: usize) {
        if self.dflash.is_some() {
            if let Some(len) = self.state.dflash_absorbed.get_mut(slot) {
                if start_pos <= *len {
                    *len = start_pos + rows;
                }
            }
        }
        if let Some(ds) = self.state.dspark.as_mut() {
            if let Some(len) = ds.absorbed_len.get_mut(slot) {
                if start_pos <= *len {
                    *len = start_pos + rows;
                }
            }
        }
    }

    /// One device pass over `tokens` (at most [`Inkling2Model::piece_cap`] of them) in `slot` at `start_pos`. With `emit` false the
    /// pass stops after the last layer and returns no outputs. Every pass writes its rows' KV and, with a drafter, their taps' context
    /// K/V; the slot's last-row taps (`DsparkState::last_taps`) are saved only by an emitting pass.
    #[allow(clippy::too_many_arguments)]
    fn forward_piece(
        &mut self,
        slot: usize,
        start_pos: usize,
        tokens: &[u32],
        images: &[ImageSpan],
        candidates: usize,
        all_rows: bool,
        emit: bool,
        kind: PassKind,
    ) -> Result<Vec<RowOutput>, CudaError> {
        let rows = tokens.len();
        // one row's head reads the same row either way: `all_rows` only changes the pass's shape for more rows
        let all_rows = all_rows && rows > 1;
        if rows == 0 || rows > self.piece_cap() || slot >= self.state.slots {
            return Err(CudaError(1));
        }
        let k_cand = candidates.clamp(1, 64);

        // Token IDs, positions and slot indices, queued on the model's stream ahead of the pass that reads them.
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos_i32: Vec<i32> = (0..rows).map(|i| (start_pos + i) as i32).collect();
        let slot_i32 = vec![slot as i32; rows];
        let (stage, st) = (&mut self.stage, &self.stream);
        put(stage, &mut self.scratch.token_ids, &tok_i32, st)?;
        put(stage, &mut self.scratch.positions, &pos_i32, st)?;
        put(stage, &mut self.scratch.slot_ids, &slot_i32, st)?;

        // 1-5. Embedding, every layer, the head. An emitting decode pass of up to `GRAPH_MAX_ROWS` rows with no images replays its captured
        // graph: after the uploads above, its only host work is the launch and the two top-k downloads below. A prompt pass always runs
        // eagerly (the graphs hold the decode arithmetic and are keyed without the kind).
        if kind == PassKind::Decode && images.is_empty() && emit && rows <= GRAPH_MAX_ROWS {
            self.decode_pass_graphed(slot, start_pos, rows, k_cand, all_rows)?;
        } else {
            let rec = self.records_round(rows, all_rows);
            let kb = self.layers_body(slot, start_pos, rows, images, rec, kind)?;
            if !emit {
                // a piece whose outputs no one reads: its KV, its short-conv state and (with a drafter) the context K/V of its rows are
                // written; the head belongs to the piece that emits. Drain the stream so the next piece's uploads cannot overtake this
                // one's kernels.
                if self.has_taps() {
                    self.final_norm(rows, kb)?;
                    self.absorb_piece(rows)?;
                }
                self.mark_absorbed(slot, start_pos, rows);
                self.stage.sync(&self.stream)?;
                return Ok(Vec::new());
            }
            self.head_body(slot, rows, kb, all_rows, k_cand)?;
        }
        self.mark_absorbed(slot, start_pos, rows);
        let out_rows = if all_rows { rows } else { 1 };
        self.stash_emitted(out_rows)?;
        self.stage.sync(&self.stream)?;

        let mut ids_host = vec![0i32; out_rows * k_cand];
        let mut vals_host = vec![0f32; out_rows * k_cand];
        self.scratch.topk_ids.download_range(0, &mut ids_host)?;
        self.scratch.topk_vals.download_range(0, &mut vals_host)?;

        let mut outputs = Vec::with_capacity(out_rows);
        for r in 0..out_rows {
            let ids = ids_host[r * k_cand..(r + 1) * k_cand].iter().map(|&id| id.max(0) as u32).collect();
            let values = vals_host[r * k_cand..(r + 1) * k_cand].to_vec();
            outputs.push(RowOutput { ids, values });
        }
        Ok(outputs)
    }

    /// Store the stream entering `visit` into its DSpark tap slot when `visit` is a tap (`tap{k}` = input of visit `k`). Without a drafter
    /// nothing reads the taps, so nothing is copied.
    fn capture_tap(&mut self, visit: usize, rows: usize, tap_ids: &[usize], num_visits: usize) -> Result<(), CudaError> {
        let _ = num_visits;
        if !self.has_taps() {
            return Ok(());
        }
        let Some(pos) = tap_ids.iter().position(|&id| id == visit) else {
            return Ok(());
        };
        let h = self.cfg.hidden;
        // the stream is bf16-valued at every visit boundary, so this cast is exact
        inkling2_loop::cast_f32_to_bf16(&self.scratch.partial, &mut self.scratch.h_bf16_b, rows * h, &self.stream)?;
        unsafe {
            glue::copy_rows(
                self.scratch.h_bf16_b.ptr(),
                h,
                self.scratch.tap_hiddens.ptr_at(pos * h * 2),
                tap_ids.len() * h,
                rows,
                h,
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// The cross-pass message mix of core layer `j` (`[q, k, v, mlp]`, query-major): `block_attn_res` over the previous pass's
    /// `prev_blocks = blocks[start..end]` and `prev_h`, with the layer's `message_input.query[j]` queries.
    fn loop_messages(&mut self, j: usize, rows: usize, start: usize, end: usize) -> Result<(), CudaError> {
        let h = self.cfg.hidden;
        let kbp = end.saturating_sub(start);
        let msg_q = &self.weights.attn_res.core_message_queries[j];
        if kbp > 0 {
            // row r, block k of the view = (r * MAX + start + k) * h: the view starts at block `start`, row stride MAX
            let span = ((rows - 1) * MAX_ATTN_RES_BLOCKS + kbp) * h * 2;
            let blocks = self.scratch.prev_block_states.subview(start * h * 2, span);
            inkling2_loop::block_attn_res(
                Some(&blocks),
                &self.scratch.prev_partial,
                msg_q,
                &mut self.scratch.msg_mix_out,
                rows,
                kbp,
                4,
                MAX_ATTN_RES_BLOCKS,
                h,
                &self.stream,
            )?;
        } else {
            inkling2_loop::block_attn_res(
                None,
                &self.scratch.prev_partial,
                msg_q,
                &mut self.scratch.msg_mix_out,
                rows,
                0,
                4,
                MAX_ATTN_RES_BLOCKS,
                h,
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// [`Self::loop_messages`] for every core layer of a pass at once, into `scratch.msg_mix_pass` (rows <= [`MSG_PASS_ROWS`]).
    fn pass_messages(&mut self, n_core: usize, rows: usize, start: usize, end: usize) -> Result<(), CudaError> {
        let h = self.cfg.hidden;
        let kbp = end.saturating_sub(start);
        let set = 4 * rows * h * 4;
        let queries: Vec<&DevBuf> = self.weights.attn_res.core_message_queries[..n_core].iter().collect();
        let mut outs: Vec<DevBuf> = (0..n_core).map(|j| self.scratch.msg_mix_pass.subview(j * set, set)).collect();
        let blocks = if kbp > 0 {
            let span = ((rows - 1) * MAX_ATTN_RES_BLOCKS + kbp) * h * 2;
            Some(self.scratch.prev_block_states.subview(start * h * 2, span))
        } else {
            None
        };
        inkling2_loop::block_attn_res_multi(
            blocks.as_ref(),
            &self.scratch.prev_partial,
            &queries,
            &mut outs,
            rows,
            kbp,
            4,
            MAX_ATTN_RES_BLOCKS,
            h,
            &self.stream,
        )
    }

    /// The message mix slab of sublayer input `which` (0..3 = q, k, v, mlp) for core layer `phys`, `rows` rows: from the pass-wide
    /// buffer when [`Self::pass_messages`] filled it, else from `msg_mix_out` ([`Self::loop_messages`]).
    fn msg_slab(&self, phys: usize, which: usize, rows: usize) -> DevBuf {
        let slab = rows * self.cfg.hidden * 4;
        if self.msg_from_pass {
            let lc = &self.cfg.loop_config;
            let off =
                msg_pass_slab_offset(phys, lc.core_start, lc.core_end, which, slab).expect("msg_slab called outside looped core");
            self.scratch.msg_mix_pass.subview(off, slab)
        } else {
            self.scratch.msg_mix_out.subview(which * slab, slab)
        }
    }

    /// One physical layer of the reference's `_decoder_layer` + `_step`, for logical visit `visit` (pass slot `visit`).
    /// `kb` is the live block count (updated when the layer appends its input as a block). `has_msg` gates the sublayer inputs
    /// with the loop controllers (`loop_messages` must have filled `msg_mix_out`).
    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &mut self,
        phys: usize,
        visit: usize,
        slot: usize,
        rows: usize,
        kb: &mut usize,
        has_msg: bool,
        rec: bool,
        kind: PassKind,
    ) -> Result<(), CudaError> {
        let h = self.cfg.hidden;
        let eps = self.cfg.rms_norm_eps as f32;
        let gate_rank = self.cfg.loop_config.gate_rank;
        let n_block = self.cfg.n_layers_per_attn_res_block;
        let lw: &LayerDeviceWeights = &self.weights.layers[phys];
        let is_full = lw.is_full;
        let nq = if is_full { 3 } else { 1 };
        let slab = rows * h * 4; // one [rows, hidden] f32 slab
        let ctrls: Option<&super::device::LoopControllers> = lw.controllers.as_ref();
        if has_msg && ctrls.is_none() {
            return Err(CudaError(1));
        }
        let ctrls = if has_msg { ctrls } else { None };
        let kb_in = *kb;

        // ---- 1. attention inputs: `block_attn_res` over [blocks.., partial] per query (q, k, v on full layers), layer 0 reads
        // the raw embedding (`qh = kh = vh = h`).
        if phys == 0 {
            for q in 0..nq {
                self.scratch.attn_res_out.copy_from_at(q * slab, &self.scratch.partial, 0, slab, &self.stream)?;
            }
        } else {
            let aq = self.weights.attn_res.attn_queries[phys].as_ref().ok_or(CudaError(1))?;
            let blocks = if kb_in > 0 { Some(&self.scratch.block_states) } else { None };
            inkling2_loop::block_attn_res(
                blocks,
                &self.scratch.partial,
                aq,
                &mut self.scratch.attn_res_out,
                rows,
                kb_in,
                nq,
                MAX_ATTN_RES_BLOCKS,
                h,
                &self.stream,
            )?;
        }

        // q/k/v inputs (BF16): qi -> h_bf16_a, ki -> h_bf16_b, vi -> h_bf16_c. Message gate (if any), then RMSNorm over the FP32 value.
        let norms: [&DevBuf; 3] = match &lw.attn_norm {
            AttnNormWeights::Full { q_norm, k_norm, v_norm } => [q_norm, k_norm, v_norm],
            AttnNormWeights::Sliding { attn_norm } => [attn_norm, attn_norm, attn_norm],
        };
        // The three q/k/v inputs are independent (own state, message slab and controller each), so their gates run as one launch
        // pair and their norms as one launch (each output keeps its own call's bits; see `message_gate_n`). The three gated values
        // need three `msg_gated` slabs, which holds `max_rows` rows: wider passes gate one input at a time.
        let srcs: [DevBuf; 3] =
            [0usize, 1, 2].map(|w| self.scratch.attn_res_out.subview((if is_full { w } else { 0 }) * slab, slab));
        let batch_gates = 3 * rows <= self.scratch.max_rows;
        match ctrls {
            Some(c) if batch_gates => {
                let msgs: [DevBuf; 3] = [0usize, 1, 2].map(|w| self.msg_slab(phys, w, rows));
                let mut gated: [DevBuf; 3] = [0usize, 1, 2].map(|w| self.scratch.msg_gated.subview(w * slab, slab));
                {
                    let [g0, g1, g2] = &mut gated;
                    let mut gates = [
                        inkling2_loop::GateIo {
                            h: &srcs[0],
                            msg: &msgs[0],
                            down: &c.attn.down,
                            forget: &c.attn.forget,
                            gain: &c.attn.gain,
                            out: g0,
                        },
                        inkling2_loop::GateIo {
                            h: &srcs[1],
                            msg: &msgs[1],
                            down: &c.k.down,
                            forget: &c.k.forget,
                            gain: &c.k.gain,
                            out: g1,
                        },
                        inkling2_loop::GateIo {
                            h: &srcs[2],
                            msg: &msgs[2],
                            down: &c.v.down,
                            forget: &c.v.forget,
                            gain: &c.v.gain,
                            out: g2,
                        },
                    ];
                    inkling2_loop::message_gate_n(&mut gates, rows, h, gate_rank, eps, &self.stream)?;
                }
                inkling2_loop::rmsnorm_f32in_n(
                    &mut [
                        (&gated[0], norms[0], &mut self.scratch.h_bf16_a),
                        (&gated[1], norms[1], &mut self.scratch.h_bf16_b),
                        (&gated[2], norms[2], &mut self.scratch.h_bf16_c),
                    ],
                    rows,
                    h,
                    eps,
                    &self.stream,
                )?;
            }
            Some(c) => {
                for which in 0..3usize {
                    let msg_slab = self.msg_slab(phys, which, rows);
                    let ctl: &ControllerWeights = match which {
                        0 => &c.attn,
                        1 => &c.k,
                        _ => &c.v,
                    };
                    let dst = match which {
                        0 => &mut self.scratch.h_bf16_a,
                        1 => &mut self.scratch.h_bf16_b,
                        _ => &mut self.scratch.h_bf16_c,
                    };
                    gate_and_norm(
                        &self.stream,
                        &srcs[which],
                        Some((&msg_slab, ctl)),
                        &mut self.scratch.msg_gated,
                        norms[which],
                        dst,
                        rows,
                        h,
                        gate_rank,
                        eps,
                    )?;
                }
            }
            None => inkling2_loop::rmsnorm_f32in_n(
                &mut [
                    (&srcs[0], norms[0], &mut self.scratch.h_bf16_a),
                    (&srcs[1], norms[1], &mut self.scratch.h_bf16_b),
                    (&srcs[2], norms[2], &mut self.scratch.h_bf16_c),
                ],
                rows,
                h,
                eps,
                &self.stream,
            )?,
        }

        // ---- 2. attention projections (q, k, v, rel, gate, sink); K/V short convolutions. A decode or verify pass of at most
        // 16 rows batches the five EXL3 layers when `REXL3_INKLING2_PROJ_BATCH` is on ([`PROJ_BATCH_ENV`]): the same five decode
        // kernels, one rotation launch for the inputs and one for the finishes; a prompt pass on the pinned GEMM, a wider pass or
        // the switch off takes the layers one at a time.
        let proj: [&Exl3Weights; 5] = [&lw.wq_du, &lw.wk_dv, &lw.wv_dv, &lw.wr_du, &lw.gate_attn];
        let proj_x: [&DevBuf; 5] = [
            &self.scratch.h_bf16_a,
            &self.scratch.h_bf16_b,
            &self.scratch.h_bf16_c,
            &self.scratch.h_bf16_a,
            &self.scratch.h_bf16_a,
        ];
        let proj_batch = self.proj_batch
            && !(matches!(kind, PassKind::Prompt) && self.pinned.is_some())
            && rows <= gb_cuda::exl3_split::BATCH_MAX_ROWS
            && gb_cuda::exl3_split::batch_workspace_bytes(&proj, rows) <= self.scratch.exl3_ws.bytes();
        let mut proj_y: [&mut DevBuf; 5] =
            [&mut self.scratch.q, &mut self.scratch.k, &mut self.scratch.v, &mut self.scratch.rel, &mut self.scratch.gate_attn];
        if proj_batch {
            gb_cuda::exl3_split::forward_batch(
                &proj,
                &proj_x,
                &mut proj_y,
                rows,
                Dtype::BF16,
                Dtype::BF16,
                self.proj_grouped,
                &self.scratch.exl3_ws,
                &self.stream,
            )?;
        } else {
            for (w, (x, y)) in proj.iter().zip(proj_x.iter().zip(proj_y.iter_mut())) {
                attn_linear(w, x, y, rows, kind, self.pinned.as_mut(), &mut self.scratch.exl3_ws, &self.stream)?;
            }
        }
        inkling2_loop::bf16_linear(
            &self.scratch.h_bf16_a,
            &lw.attn_sink_proj,
            None,
            &mut self.scratch.sink,
            rows,
            h,
            self.cfg.heads,
            &self.stream,
        )?;

        let kv_dim = self.cfg.kv_dim();
        let kv_sconv_stride = (SCONV_W - 1) * kv_dim * 2;
        // K: the dynamic taps read the key input ki (= h_bf16_b); V reads vi (= h_bf16_c).
        if rec {
            if let Some(rw) = self.round_rewind.as_mut() {
                record_window(
                    rw,
                    &self.state.sconv_k[visit],
                    slot * kv_sconv_stride,
                    &self.scratch.k,
                    slot,
                    visit,
                    KIND_K,
                    rows,
                    kv_dim,
                    &self.stream,
                )?;
            }
        }
        if self.row_slots {
            let n_slots = self.state.slots;
            sconv_kv_slots(
                &lw.k_sconv,
                &self.scratch.k,
                &self.scratch.h_bf16_b,
                &mut self.state.sconv_k[visit],
                &self.scratch.slot_ids,
                n_slots,
                &mut self.scratch.dyn_sconv_w,
                &mut self.scratch.k_conv,
                rows,
                h,
                kv_dim,
                self.cfg.kv_heads,
                &self.stream,
            )?;
        } else {
            let mut st = self.state.sconv_k[visit].subview(slot * kv_sconv_stride, kv_sconv_stride);
            match &lw.k_sconv {
                KvSconvWeights::Static { weight } => {
                    inkling2_loop::sconv_static(
                        &self.scratch.k,
                        weight,
                        &mut st,
                        &mut self.scratch.k_conv,
                        1,
                        rows,
                        kv_dim,
                        &self.stream,
                    )?;
                }
                KvSconvWeights::Dynamic { static_w, weight_proj } => {
                    inkling2_loop::bf16_linear(
                        &self.scratch.h_bf16_b,
                        weight_proj,
                        None,
                        &mut self.scratch.dyn_sconv_w,
                        rows,
                        h,
                        self.cfg.kv_heads * SCONV_W,
                        &self.stream,
                    )?;
                    inkling2_loop::sconv_dynamic(
                        &self.scratch.k,
                        &self.scratch.dyn_sconv_w,
                        static_w,
                        &mut st,
                        &mut self.scratch.k_conv,
                        1,
                        rows,
                        kv_dim,
                        self.cfg.kv_heads,
                        &self.stream,
                    )?;
                }
            }
        }
        if rec {
            if let Some(rw) = self.round_rewind.as_mut() {
                record_window(
                    rw,
                    &self.state.sconv_v[visit],
                    slot * kv_sconv_stride,
                    &self.scratch.v,
                    slot,
                    visit,
                    KIND_V,
                    rows,
                    kv_dim,
                    &self.stream,
                )?;
            }
        }
        if self.row_slots {
            let n_slots = self.state.slots;
            sconv_kv_slots(
                &lw.v_sconv,
                &self.scratch.v,
                &self.scratch.h_bf16_c,
                &mut self.state.sconv_v[visit],
                &self.scratch.slot_ids,
                n_slots,
                &mut self.scratch.dyn_sconv_w,
                &mut self.scratch.v_conv,
                rows,
                h,
                kv_dim,
                self.cfg.kv_heads,
                &self.stream,
            )?;
        } else {
            let mut st = self.state.sconv_v[visit].subview(slot * kv_sconv_stride, kv_sconv_stride);
            match &lw.v_sconv {
                KvSconvWeights::Static { weight } => {
                    inkling2_loop::sconv_static(
                        &self.scratch.v,
                        weight,
                        &mut st,
                        &mut self.scratch.v_conv,
                        1,
                        rows,
                        kv_dim,
                        &self.stream,
                    )?;
                }
                KvSconvWeights::Dynamic { static_w, weight_proj } => {
                    inkling2_loop::bf16_linear(
                        &self.scratch.h_bf16_c,
                        weight_proj,
                        None,
                        &mut self.scratch.dyn_sconv_w,
                        rows,
                        h,
                        self.cfg.kv_heads * SCONV_W,
                        &self.stream,
                    )?;
                    inkling2_loop::sconv_dynamic(
                        &self.scratch.v,
                        &self.scratch.dyn_sconv_w,
                        static_w,
                        &mut st,
                        &mut self.scratch.v_conv,
                        1,
                        rows,
                        kv_dim,
                        self.cfg.kv_heads,
                        &self.stream,
                    )?;
                }
            }
        }

        // ---- 3. Q / K / rel L2 clips (full layers: learned scale + log scaling by position), value unweighted RMSNorm.
        let log_cfg = if is_full { Some((self.cfg.log_scaling_alpha as f32, self.cfg.log_scaling_n_floor as f32)) } else { None };
        let pos_opt = if is_full { Some(&self.scratch.positions) } else { None };
        inkling2_loop::qk_l2_clip(
            &self.scratch.q,
            Some(&lw.q_l2_clip),
            pos_opt,
            &mut self.scratch.q_clip,
            rows,
            self.cfg.heads,
            HEAD_DIM,
            self.cfg.qk_l2_clip_threshold as f32,
            log_cfg,
            &self.stream,
        )?;
        inkling2_loop::qk_l2_clip(
            &self.scratch.k_conv,
            None,
            None,
            &mut self.scratch.k_clip,
            rows,
            self.cfg.kv_heads,
            HEAD_DIM,
            self.cfg.qk_l2_clip_threshold as f32,
            None,
            &self.stream,
        )?;
        inkling2_loop::qk_l2_clip(
            &self.scratch.rel,
            Some(&lw.rel_l2_clip),
            pos_opt,
            &mut self.scratch.rel_clip,
            rows,
            self.cfg.heads,
            D_REL,
            self.cfg.rel_l2_clip_threshold as f32,
            log_cfg,
            &self.stream,
        )?;
        inkling2_loop::value_norm(
            &self.scratch.v_conv,
            &mut self.scratch.v_norm,
            rows,
            self.cfg.kv_heads,
            HEAD_DIM,
            eps,
            &self.stream,
        )?;

        // ---- 4. KV write + attention (full: paged pool of the whole context; sliding: `SWA_RING_PAGES`-page ring, window 1024).
        let (is_full_pool, pool_idx) = self.state.pass_pool[visit];
        let (kv_fmt, window, bt, kc, vc) = if is_full_pool {
            (
                self.state.kv_mode.to_kv_fmt(),
                0usize,
                &self.state.full_block_table,
                &mut self.state.full_k[pool_idx],
                &mut self.state.full_v[pool_idx],
            )
        } else {
            (
                KvFmt::Bf16,
                self.cfg.sliding_window,
                &self.state.swa_block_table,
                &mut self.state.swa_k[pool_idx],
                &mut self.state.swa_v[pool_idx],
            )
        };
        inkling2_loop::kv_write(
            &self.scratch.k_clip,
            &self.scratch.v_norm,
            &self.scratch.slot_ids,
            &self.scratch.positions,
            bt,
            kc,
            vc,
            rows,
            self.cfg.kv_heads,
            self.state.max_pages,
            kv_fmt,
            &self.stream,
        )?;
        let attn_io = AttnIo {
            q: &self.scratch.q_clip,
            rel: &self.scratch.rel_clip,
            sink: &self.scratch.sink,
            gate: &self.scratch.gate_attn,
            pos: &self.scratch.positions,
            block_table: bt,
            k_cache: kc,
            v_cache: vc,
            rel_proj: &lw.rel_logits_proj,
        };
        let shape = AttnShape {
            rows,
            heads: self.cfg.heads,
            kv_heads: self.cfg.kv_heads,
            window,
            kv_fmt,
            max_pages: self.state.max_pages,
            extent: if is_full { self.cfg.rel_extent } else { self.cfg.sliding_window },
            scale: (HEAD_DIM as f32).sqrt().recip(),
        };
        // The call kind picks the arithmetic, not the row count ([`PassKind`]): decode steps and verify windows share the scan, prompt rows
        // of every chunk size share the tensor-core prefill kernel (the scan for a q4 cache).
        match kind {
            PassKind::Decode => inkling2_loop::attn_decode(
                &attn_io,
                &self.scratch.slot_ids,
                &shape,
                &mut self.split,
                &mut self.scratch.attn_out,
                &self.stream,
            )?,
            PassKind::Prompt => {
                inkling2_loop::attn_prompt(&attn_io, slot, &shape, &mut self.split, &mut self.scratch.attn_out, &self.stream)?
            }
        }
        attn_linear(
            &lw.wo_ud,
            &self.scratch.attn_out,
            &mut self.scratch.o_out,
            rows,
            kind,
            self.pinned.as_mut(),
            &mut self.scratch.exl3_ws,
            &self.stream,
        )?;

        // Post-attention short convolution AFTER o_proj (`post_attention_convolution`), then the attention residual.
        if rec {
            if let Some(rw) = self.round_rewind.as_mut() {
                record_window(
                    rw,
                    &self.state.sconv_attn[visit],
                    slot * (SCONV_W - 1) * h * 2,
                    &self.scratch.o_out,
                    slot,
                    visit,
                    KIND_ATTN,
                    rows,
                    h,
                    &self.stream,
                )?;
            }
        }
        if self.row_slots {
            inkling2_loop::sconv_static_slots(
                &self.scratch.o_out,
                &lw.attn_sconv,
                &mut self.state.sconv_attn[visit],
                &self.scratch.slot_ids,
                self.state.slots,
                &mut self.scratch.h_bf16_d,
                rows,
                1,
                h,
                &self.stream,
            )?;
        } else {
            let mut st = self.state.sconv_attn[visit].subview(slot * (SCONV_W - 1) * h * 2, (SCONV_W - 1) * h * 2);
            inkling2_loop::sconv_static(
                &self.scratch.o_out,
                &lw.attn_sconv,
                &mut st,
                &mut self.scratch.h_bf16_d,
                1,
                rows,
                h,
                &self.stream,
            )?;
        }
        if phys % n_block == 0 {
            // Block boundary: the layer input (the stream, bf16-valued) is appended as block `kb`; the residual restarts from the
            // attention output alone (`residual = hidden`).
            inkling2_loop::cast_f32_to_bf16(&self.scratch.partial, &mut self.scratch.h_bf16_b, rows * h, &self.stream)?;
            unsafe {
                glue::copy_rows(
                    self.scratch.h_bf16_b.ptr(),
                    h,
                    self.scratch.block_states.ptr_at(*kb * h * 2),
                    MAX_ATTN_RES_BLOCKS * h,
                    rows,
                    h,
                    &self.stream,
                )?;
            }
            *kb += 1;
            inkling2_loop::cast_bf16_to_f32(&self.scratch.h_bf16_d, &mut self.scratch.partial, rows * h, &self.stream)?;
        } else {
            // Inside a block: `residual = block_residual + attn_out`.
            inkling2_loop::add_bf16_to_f32(&mut self.scratch.partial, &self.scratch.h_bf16_d, rows * h, &self.stream)?;
        }

        // ---- 5. MLP sublayer: block_attn_res over [blocks (incl. a block appended above), partial], message gate, RMSNorm.
        let kb_mlp = *kb;
        {
            let mq = &self.weights.attn_res.mlp_queries[phys];
            let blocks = if kb_mlp > 0 { Some(&self.scratch.block_states) } else { None };
            inkling2_loop::block_attn_res(
                blocks,
                &self.scratch.partial,
                mq,
                &mut self.scratch.attn_res_out,
                rows,
                kb_mlp,
                1,
                MAX_ATTN_RES_BLOCKS,
                h,
                &self.stream,
            )?;
        }
        {
            let src = self.scratch.attn_res_out.subview(0, slab);
            let msg_slab = ctrls.map(|_| self.msg_slab(phys, 3, rows));
            gate_and_norm(
                &self.stream,
                &src,
                msg_slab.as_ref().zip(ctrls).map(|(m, c)| (m, &c.mlp)),
                &mut self.scratch.msg_gated,
                &lw.mlp_norm,
                &mut self.scratch.h_bf16_a,
                rows,
                h,
                gate_rank,
                eps,
            )?;
        }

        // ---- 6. FP32 top-8 routing + routed experts (softcapped SwiGLU) + post-MoE short convolution + residual.
        inkling2_loop::route_topk8(
            &self.scratch.h_bf16_a,
            &lw.router_weight,
            &lw.router_bias,
            &mut self.scratch.router_idx,
            &mut self.scratch.router_w,
            None,
            rows,
            h,
            self.cfg.experts,
            self.cfg.route_scale as f32,
            &self.stream,
        )?;
        let per_slot = per_slot_rows(self.verify_grouped);
        let fast = match lw.fast_moe.as_ref() {
            Some(t) if rows <= per_slot => Some(t),
            _ => None,
        };
        let grouped = match lw.fast_moe.as_ref() {
            Some(t) if rows > per_slot && self.grouped_moe && t.grouped() => Some(t),
            _ => None,
        };
        if let Some(t) = grouped {
            // Grouped, zero-sync: plan, rotations, gate+up, down and the ordered combine on the device; every row's bits are the
            // decode path's (gb_cuda::inkling2_moe::prefill). The workspace aliases the per-expert path's buffers (one runs a layer).
            gb_cuda::inkling2_moe::prefill(
                &self.scratch.h_bf16_a,
                &self.scratch.router_idx,
                &self.scratch.router_w,
                t,
                &mut self.moe.grouped_ws,
                &mut self.scratch.h_bf16_b,
                rows,
                &self.stream,
            )?;
        } else if let Some(t) = fast {
            if self.route_census {
                census_routes(&self.stream, &self.scratch.router_idx, rows)?;
            }
            // Zero-sync: the router output stays on the device; the kernels write the bf16 routed sum into h_bf16_b.
            moe_fast::decode_forward(
                t,
                &self.scratch.h_bf16_a,
                &self.scratch.router_idx,
                &self.scratch.router_w,
                &mut self.scratch.h_bf16_b,
                &mut self.fast_moe,
                rows,
                &self.stream,
            )?;
        } else {
            // The picks come back to the host once per layer: the expert groups are planned from them, and every kernel after this
            // reads device buffers only.
            self.stage.sync(&self.stream)?;
            let mut r_idx = vec![0i32; rows * TOPK];
            let mut r_w = vec![0f32; rows * TOPK];
            self.scratch.router_idx.download_range(0, &mut r_idx)?;
            self.scratch.router_w.download_range(0, &mut r_w)?;
            let groups = plan_expert_groups(&r_idx, &r_w, rows, self.cfg.experts);
            put(&mut self.stage, &mut self.moe.meta, &groups.meta(rows)[..], &self.stream)?;

            // Zero the per-row accumulators on the stream (a host upload would be a legacy-default-stream copy). One gather lays every
            // slot's normalised input out in expert order; each active expert then runs its gate, up, activation and down ONCE over its
            // group's rows (EXL3 decode path, row invariant, so each row's bits do not depend on the group's size: a group above 128 rows
            // runs as [`exl3_forward_batched`]'s windows); the combine adds each row's slots in slot order, as the per-slot loop did.
            self.scratch.moe_acc.memset_range_async(0, rows * h * 4, 0, &self.stream)?;
            let n_slots = groups.gather.len();
            inkling2_loop::gather_rows_bf16(
                &self.scratch.h_bf16_a,
                rows,
                &self.moe.meta,
                &mut self.moe.gathered,
                n_slots,
                h,
                &self.stream,
            )?;
            let inter = self.cfg.intermediate;
            for &(e, off, m) in &groups.groups {
                let x = self.moe.gathered.subview(off * h * 2, m * h * 2);
                let mut g = self.moe.gate.subview(off * inter * 2, m * inter * 2);
                let mut u = self.moe.up.subview(off * inter * 2, m * inter * 2);
                let mut a = self.moe.act.subview(off * inter * 2, m * inter * 2);
                let mut d = self.moe.down.subview(off * h * 2, m * h * 2);
                exl3_forward_batched(
                    &lw.experts_gate[e],
                    &x,
                    &mut g,
                    m,
                    Dtype::BF16,
                    Dtype::BF16,
                    &mut self.scratch.exl3_ws,
                    &self.stream,
                )?;
                exl3_forward_batched(
                    &lw.experts_up[e],
                    &x,
                    &mut u,
                    m,
                    Dtype::BF16,
                    Dtype::BF16,
                    &mut self.scratch.exl3_ws,
                    &self.stream,
                )?;
                inkling2_loop::softcapped_swiglu(&g, &u, &mut a, m * inter, &self.stream)?;
                exl3_forward_batched(
                    &lw.experts_down[e],
                    &a,
                    &mut d,
                    m,
                    Dtype::BF16,
                    Dtype::BF16,
                    &mut self.scratch.exl3_ws,
                    &self.stream,
                )?;
            }
            let slot_pos = self.moe.meta.subview(rows * TOPK * 4, rows * TOPK * 4);
            inkling2_loop::moe_combine(
                &mut self.scratch.moe_acc,
                &self.moe.down,
                n_slots,
                &slot_pos,
                &self.scratch.router_w,
                rows,
                h,
                &self.stream,
            )?;
            inkling2_loop::cast_f32_to_bf16(&self.scratch.moe_acc, &mut self.scratch.h_bf16_b, rows * h, &self.stream)?;
        }
        if rec {
            if let Some(rw) = self.round_rewind.as_mut() {
                record_window(
                    rw,
                    &self.state.sconv_mlp[visit],
                    slot * (SCONV_W - 1) * h * 2,
                    &self.scratch.h_bf16_b,
                    slot,
                    visit,
                    KIND_MLP,
                    rows,
                    h,
                    &self.stream,
                )?;
            }
        }
        if self.row_slots {
            inkling2_loop::sconv_static_slots(
                &self.scratch.h_bf16_b,
                &lw.mlp_sconv,
                &mut self.state.sconv_mlp[visit],
                &self.scratch.slot_ids,
                self.state.slots,
                &mut self.scratch.h_bf16_d,
                rows,
                1,
                h,
                &self.stream,
            )?;
        } else {
            let mut st = self.state.sconv_mlp[visit].subview(slot * (SCONV_W - 1) * h * 2, (SCONV_W - 1) * h * 2);
            inkling2_loop::sconv_static(
                &self.scratch.h_bf16_b,
                &lw.mlp_sconv,
                &mut st,
                &mut self.scratch.h_bf16_d,
                1,
                rows,
                h,
                &self.stream,
            )?;
        }
        // residual add in FP32, then the layer output is stored as bf16 (`(residual + hidden).to(dtype)`)
        inkling2_loop::add_bf16_to_f32(&mut self.scratch.partial, &self.scratch.h_bf16_d, rows * h, &self.stream)?;
        inkling2_loop::round_bf16_inplace(&mut self.scratch.partial, rows * h, &self.stream)?;
        Ok(())
    }

    /// One batched decode pass: row `r` is the next token `rows[r].2` of slot `rows[r].0` at position `rows[r].1` (the slot's committed
    /// length), one row a slot, `2..=BATCH_MAX_SLOTS` distinct slots in any order. Every row emits its top-`candidates`, returned in row
    /// order. The EXL3, MoE and head weights are read once for all the slots. Each row's bits are its own one-row step's (the batch
    /// invariance contract): every kernel of a decode pass is row invariant (the verify-window contract), the attention and the KV write
    /// take each row's slot and position, and the short convolutions index their state rows by slot (`sconv_*_slots`). Replays one
    /// graph per `(row count, candidates)` whatever the slots; no verify records are kept (a batched pass is never a speculative round).
    pub fn decode_rows(&mut self, rows: &[(usize, usize, u32)], candidates: usize) -> Result<Vec<RowOutput>, CudaError> {
        let n = rows.len();
        if !(2..=BATCH_MAX_SLOTS).contains(&n) || n > self.scratch.max_rows {
            return Err(CudaError(1));
        }
        let cap_tokens = self.state.max_pages.saturating_mul(inkling2_loop::PAGE_TOKENS);
        for (i, &(slot, pos, _)) in rows.iter().enumerate() {
            if slot >= self.state.slots || pos >= cap_tokens || rows[..i].iter().any(|r| r.0 == slot) {
                return Err(CudaError(1));
            }
        }
        let k_cand = candidates.clamp(1, 64);
        let tok_i32: Vec<i32> = rows.iter().map(|r| r.2 as i32).collect();
        let pos_i32: Vec<i32> = rows.iter().map(|r| r.1 as i32).collect();
        let slot_i32: Vec<i32> = rows.iter().map(|r| r.0 as i32).collect();
        let (stage, st) = (&mut self.stage, &self.stream);
        put(stage, &mut self.scratch.token_ids, &tok_i32, st)?;
        put(stage, &mut self.scratch.positions, &pos_i32, st)?;
        put(stage, &mut self.scratch.slot_ids, &slot_i32, st)?;
        self.row_slots = true;
        let ran = self.decode_pass_graphed(BATCH_KEY_SLOT, 0, n, k_cand, true);
        self.row_slots = false;
        ran?;
        for &(slot, pos, _) in rows {
            self.mark_absorbed(slot, pos, 1);
            self.state.pending_rows[slot] = 1;
        }
        self.batched_passes[n] += 1;
        // row i of the batched pass is the one row of `rows[i]`'s slot: a watched slot's step row 0
        if self.host_rows.any() {
            for (i, &(slot, _, _)) in rows.iter().enumerate() {
                if self.host_rows.keep(slot, 1, &self.scratch.logits, i, &self.stream)? {
                    self.host_rows.forget_from(slot, 2);
                }
            }
        }
        self.stage.sync(&self.stream)?;
        let mut ids_host = vec![0i32; n * k_cand];
        let mut vals_host = vec![0f32; n * k_cand];
        self.scratch.topk_ids.download_range(0, &mut ids_host)?;
        self.scratch.topk_vals.download_range(0, &mut vals_host)?;
        Ok((0..n)
            .map(|r| RowOutput {
                ids: ids_host[r * k_cand..(r + 1) * k_cand].iter().map(|&id| id.max(0) as u32).collect(),
                values: vals_host[r * k_cand..(r + 1) * k_cand].to_vec(),
            })
            .collect())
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
    }

    /// Draft up to `max_drafts` tokens for `slot` after `last_token`, which sits at position `seq_len` (the slot's committed length). The
    /// drafter attends over the slot's absorbed context `[0, seq_len)`. Refused (`None`, no drafts) when that context is not all absorbed.
    /// `keyed` is the round's pick record ([`dspark::draft_keying`]): the argmax by default, the target's keyed draw for a sampled request.
    pub fn propose(
        &mut self,
        slot: usize,
        last_token: u32,
        max_drafts: usize,
        keyed: &gb_cuda::inkling2_loop::DraftKeyed,
    ) -> Result<Option<Vec<u32>>, CudaError> {
        if slot >= self.state.slots {
            return Ok(None);
        }
        let ctx_len = self.state.seq_lens[slot];
        let (Some(ds_w), Some(ds_st), Some(ds_sc)) =
            (self.weights.dspark.as_ref(), self.state.dspark.as_mut(), self.dspark_scratch.as_mut())
        else {
            return Ok(None);
        };
        if ds_st.absorbed_len[slot] < ctx_len {
            return Ok(None);
        }
        let toks = dspark::propose_slot(
            &self.cfg,
            ds_w,
            ds_st,
            ds_sc,
            &self.weights.embed,
            &self.weights.embed_norm,
            &self.weights.unembed,
            &mut self.scratch,
            &self.state.full_block_table,
            &self.state.swa_block_table,
            self.state.max_pages,
            self.state.slots,
            slot,
            ctx_len,
            last_token,
            max_drafts,
            keyed,
            &mut self.split,
            &self.stream,
        )?;
        Ok(Some(toks))
    }

    /// Draft up to `max_drafts` tokens for `slot` with the DFlash2 draft, after `last_token` at position `seq_len` (the slot's committed
    /// length). Refused (`None`) without a draft or when the draft's ring does not hold the slot's committed context. `sampling` keys the
    /// walk (temperature 0: the selector's argmax).
    pub fn propose_dflash(
        &mut self,
        slot: usize,
        last_token: u32,
        max_drafts: usize,
        sampling: &gb_sampling::Sampling,
    ) -> Result<Option<Vec<u32>>, crate::error::ModelError> {
        if slot >= self.state.slots || max_drafts == 0 {
            return Ok(None);
        }
        let ctx_len = self.state.seq_lens[slot];
        let Some(d) = self.dflash.as_mut() else { return Ok(None) };
        if self.state.dflash_absorbed[slot] < ctx_len {
            return Ok(None);
        }
        let toks = d.propose(
            &self.cfg,
            &self.weights.embed,
            &self.weights.embed_norm,
            &self.weights.unembed,
            slot,
            ctx_len,
            last_token,
            max_drafts,
            sampling,
            &self.stream,
        )?;
        Ok(Some(toks))
    }

    /// The `prompt_logprobs` records of the rows of the pass that just ran with every row emitting (a one-piece
    /// [`Inkling2Model::forward_slot`] with `all_rows`): their softcapped f32 logits are still in `scratch.logits`. Each row is reduced
    /// on the device to its log-sum-exp over the unpadded vocabulary and the logit of `chosen[r]` (-1: none;
    /// [`inkling2_loop::logprob_norm_f32`]) and its top `out.k` (value descending, the lower id on a tie; [`inkling2_loop::topk_f32`]),
    /// and only those are read back; the chosen ids and the normalisers sit behind the top-k entries in the top-k buffers. Returns the
    /// last row's logits (unpadded) when `last`.
    pub fn pass_row_records(
        &mut self,
        chosen: &[i32],
        out: &mut gb_engine::score::RowRecords,
        last: bool,
    ) -> Result<Option<Vec<f32>>, CudaError> {
        let (rows, k) = (chosen.len(), out.k);
        let (padded_v, valid) = (self.cfg.lm_head_width(), self.cfg.unpadded_vocab);
        if rows == 0 || rows > self.scratch.max_rows || k == 0 || k > 32 || k > valid {
            return Err(CudaError(1));
        }
        let back = rows * k * 4;
        {
            let mut ch = self.scratch.topk_ids.slice(back, rows * 4);
            put(&mut self.stage, &mut ch, chosen, &self.stream)?;
        }
        let ch = self.scratch.topk_ids.slice(back, rows * 4);
        let mut norm = self.scratch.topk_vals.slice(back, rows * 8);
        inkling2_loop::logprob_norm_f32(&self.scratch.logits, &ch, &mut norm, rows, padded_v, valid, &self.stream)?;
        inkling2_loop::topk_f32(
            &self.scratch.logits,
            &mut self.scratch.topk_ids,
            &mut self.scratch.topk_vals,
            rows,
            padded_v,
            valid,
            k,
            &self.stream,
        )?;
        self.stage.sync(&self.stream)?;
        let (mut nv, mut iv, mut vv) = (vec![0f32; rows * 2], vec![0i32; rows * k], vec![0f32; rows * k]);
        self.scratch.topk_vals.download_range(back, &mut nv)?;
        self.scratch.topk_ids.download_range(0, &mut iv)?;
        self.scratch.topk_vals.download_range(0, &mut vv)?;
        out.lse.extend(nv.chunks_exact(2).map(|p| p[0]));
        out.chosen.extend(nv.chunks_exact(2).map(|p| p[1]));
        out.top_ids.extend(iv.iter().map(|&t| t.max(0) as u32));
        out.top_logits.extend(vv);
        if !last {
            return Ok(None);
        }
        let mut row = vec![0f32; valid];
        self.scratch.logits.download_range((rows - 1) * padded_v * 4, &mut row)?;
        Ok(Some(row))
    }

    pub fn quiesce(&mut self) -> Result<(), CudaError> {
        self.stage.sync(&self.stream)
    }
}

/// The expert groups of one layer's router picks: which slots each active expert runs, in what sorted order, and where each slot's output
/// lands in the sorted buffers. Built on the host from the downloaded picks (the kernels then read the metadata from the device).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertGroups {
    /// The experts with at least one slot, ascending: `(expert, first sorted index of its group, its slot count)`.
    pub groups: Vec<(usize, usize, usize)>,
    /// Sorted index `i` reads the normalised MLP input of row `gather[i]`.
    pub gather: Vec<i32>,
    /// Per (row, slot) of the router output, its sorted index, or -1 when the slot contributes nothing (an expert outside
    /// `[0, experts)`, or a weight of exactly zero: the per-slot loop skipped both).
    pub slot_pos: Vec<i32>,
}

impl ExpertGroups {
    /// The i32 metadata uploaded per layer: `gather` at offset 0, `slot_pos` at offset `TOPK * rows`, in a buffer of `2 * TOPK * rows`
    /// entries (`gather` is padded to `TOPK * rows`).
    pub fn meta(&self, rows: usize) -> Vec<i32> {
        let mut m = vec![0i32; 2 * TOPK * rows];
        m[..self.gather.len()].copy_from_slice(&self.gather);
        m[TOPK * rows..TOPK * rows + self.slot_pos.len()].copy_from_slice(&self.slot_pos);
        m
    }
}

/// Plan the expert groups of a `rows`-row pass: `idx` i32 and `w` f32 are the router's `[rows, TOPK]` picks and weights. Slots with an
/// expert id outside `[0, experts)` or a weight of exactly zero are dropped, as the per-slot MoE loop dropped them. Each row picks an
/// expert at most once (the router's top-8 selects distinct experts), so a group holds at most `rows` slots.
pub fn plan_expert_groups(idx: &[i32], w: &[f32], rows: usize, experts: usize) -> ExpertGroups {
    let slots = rows * TOPK;
    assert!(idx.len() >= slots && w.len() >= slots, "the router output covers rows * TOPK slots");
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); experts];
    for s in 0..slots {
        let e = idx[s];
        if e < 0 || e as usize >= experts || w[s] == 0.0 {
            continue;
        }
        members[e as usize].push(s);
    }
    let mut groups = Vec::new();
    let mut gather = Vec::with_capacity(slots);
    let mut slot_pos = vec![-1i32; slots];
    for (e, mem) in members.iter().enumerate() {
        if mem.is_empty() {
            continue;
        }
        groups.push((e, gather.len(), mem.len()));
        for &s in mem {
            slot_pos[s] = gather.len() as i32;
            gather.push((s / TOPK) as i32);
        }
    }
    ExpertGroups { groups, gather, slot_pos }
}

/// Device buffers of the expert-grouped MoE, sized for `cap` rows (`cap` = [`piece_cap_for`]): every slot's gathered input, gate, up,
/// activation and down output in sorted order (up to `TOPK * cap` slots), and the i32 metadata of the plan.
pub struct MoeBuffers {
    /// bf16 `[TOPK * cap, hidden]`.
    pub gathered: DevBuf,
    /// bf16 `[TOPK * cap, intermediate]`.
    pub gate: DevBuf,
    /// bf16 `[TOPK * cap, intermediate]`.
    pub up: DevBuf,
    /// bf16 `[TOPK * cap, intermediate]`.
    pub act: DevBuf,
    /// bf16 `[TOPK * cap, hidden]`.
    pub down: DevBuf,
    /// i32 `[2 * TOPK * cap]`: see [`ExpertGroups::meta`].
    pub meta: DevBuf,
    /// The grouped MoE's workspace ([`gb_cuda::inkling2_moe::prefill_ws_bytes`]), over the same bytes as the buffers above: a layer
    /// runs one path or the other, never both, and the passes run in order on one stream.
    pub grouped_ws: DevBuf,
}

impl MoeBuffers {
    pub fn alloc(cfg: &Inkling2Config, cap: usize) -> Result<Self, CudaError> {
        let slots = TOPK * cap;
        let (hs, is) = (slots * cfg.hidden * 2, slots * cfg.intermediate * 2);
        let arena = DevBuf::zeroed_view(moe_piece_bytes(cfg, cap))?;
        let grouped = gb_cuda::inkling2_moe::prefill_ws_bytes(cap, cfg.experts);
        Ok(Self {
            gathered: arena.subview(0, hs),
            gate: arena.subview(hs, is),
            up: arena.subview(hs + is, is),
            act: arena.subview(hs + 2 * is, is),
            down: arena.subview(hs + 3 * is, hs),
            meta: arena.subview(2 * hs + 3 * is, 2 * slots * 4),
            grouped_ws: arena.subview(0, grouped),
        })
    }
}

/// Device bytes of the MoE buffers of a pass of `cap` rows: the larger of the per-expert path's buffers and the grouped path's
/// workspace (they share the bytes).
pub fn moe_piece_bytes(cfg: &Inkling2Config, cap: usize) -> usize {
    let slots = TOPK * cap;
    let per_expert = slots * cfg.hidden * 2 * 2 // gathered, down
        + slots * cfg.intermediate * 2 * 3 // gate, up, act
        + 2 * slots * 4; // meta
    per_expert.max(gb_cuda::inkling2_moe::prefill_ws_bytes(cap, cfg.experts))
}

/// Rows one device pass runs at most, given the scratch's rows: [`PIECE_ROWS`] (4,096), or less when the scratch is smaller. The EXL3
/// linears of a pass take more than [`MAX_DECODE_ROWS`] (128) rows through [`exl3_forward_batched`], which splits them into decode-path
/// windows; the other kernels take a pass of any size up to the scratch.
pub fn piece_cap_for(scratch_rows: usize) -> usize {
    scratch_rows.min(PIECE_ROWS).max(1)
}

/// Device bytes of the attention scratch [`Inkling2Model::new`] allocates (`split`): the larger of a prompt pass of `cap` rows (the
/// split partials or the prompt kernel's rel bank) and a decode pass of up to [`GRAPH_MAX_ROWS`] rows at any depth of a pool of
/// `max_pages` pages (the shared-KV partials, which grow with the window: about 204 MB at 262,144 tokens). One function for the
/// allocation and the plan, so the two cannot drift.
pub fn split_scratch_bytes(cfg: &Inkling2Config, cap: usize, max_pages: usize) -> usize {
    attn_prompt_scratch_bytes(cap, cfg.heads, cfg.rel_extent.max(cfg.sliding_window))
        .max(inkling2_loop::attn_decode_scratch_bytes(GRAPH_MAX_ROWS, cfg.heads, max_pages))
}

/// Device bytes of the per-piece buffers [`Inkling2Model::new`] allocates beside the [`Scratch`] for passes of `cap` rows over a pool
/// of `max_pages` pages: the expert-grouped MoE buffers (`MoeBuffers::alloc`) and the attention scratch ([`split_scratch_bytes`]).
/// `Scratch::total_bytes` does not hold them. Neither depends on the slot count (a batched decode pass is at most
/// [`GRAPH_MAX_ROWS`] rows).
pub fn piece_scratch_bytes(cfg: &Inkling2Config, cap: usize, max_pages: usize) -> usize {
    let pinned = if prompt_gemm_from(std::env::var("REXL3_INKLING2_PROMPT_GEMM").ok().as_deref()) {
        pinned_scratch_bytes(cfg, cap)
    } else {
        0
    };
    moe_piece_bytes(cfg, cap) + split_scratch_bytes(cfg, cap, max_pages) + pinned
}

/// Device bytes [`Inkling2Model::enable_round_rewind`] allocates for `slots` slots: the conv windows of every (slot, pass, kind),
/// the per-slot window and state address tables (u64), the channel table (i32) and, with a drafter, every slot's round tap rows.
pub fn rewind_bytes(cfg: &Inkling2Config, slots: usize, with_drafter: bool) -> u64 {
    let passes = cfg.logical_passes();
    let (_, _, slot_bytes) = rewind_layout(cfg.hidden, cfg.kv_dim(), passes);
    let tables = 2 * slots * passes * 4 * 8 + passes * 4 * 4;
    let taps = if with_drafter { slots * REWIND_MAX_ROWS * cfg.mtp.target_layer_ids.len() * cfg.hidden * 2 } else { 0 };
    (slots * slot_bytes + tables + taps) as u64
}

/// The windows of at most [`MAX_DECODE_ROWS`] rows that tile `m` rows, as `(offset, len)` in order.
pub fn decode_windows(m: usize) -> Vec<(usize, usize)> {
    (0..m.div_ceil(MAX_DECODE_ROWS))
        .map(|i| {
            let off = i * MAX_DECODE_ROWS;
            (off, (m - off).min(MAX_DECODE_ROWS))
        })
        .collect()
}

/// `Exl3Weights::forward_any` over `m` rows, where one call takes at most [`MAX_DECODE_ROWS`]. Above that, the rows run as the
/// [`decode_windows`] of `m`: one `forward_any` per window, on that window's rows of `x` (`x_dtype`) and of `y` (`y_dtype`). The
/// decode path is row invariant, so every row gets the bits of its own call, whatever the window it sits in: the result equals what
/// `forward_any` gives row by row. `x` and `y` must be block views (`DevBuf::subview` of a scratch or MoE buffer), as all callers pass.
#[allow(clippy::too_many_arguments)]
fn exl3_forward_batched(
    w: &Exl3Weights,
    x: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    x_dtype: Dtype,
    y_dtype: Dtype,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if m <= MAX_DECODE_ROWS {
        return w.forward_any(x, y, m, x_dtype, y_dtype, ws, st);
    }
    let (x_row, y_row) = (w.k * x_dtype.size(), w.n * y_dtype.size());
    for (off, len) in decode_windows(m) {
        let xs = x.subview(off * x_row, len * x_row);
        let mut ys = y.subview(off * y_row, len * y_row);
        w.forward_any(&xs, &mut ys, len, x_dtype, y_dtype, ws, st)?;
    }
    Ok(())
}

/// Whether the attention linears of prompt passes take the pinned prefill GEMM (`REXL3_INKLING2_PROMPT_GEMM`): unset or `1` yes, `0`
/// the 128-row decode windows. Anything else counts as on (the speed path; both are row invariant).
pub fn prompt_gemm_from(v: Option<&str>) -> bool {
    !matches!(v.map(str::trim), Some("0"))
}

/// Device bytes of the pinned prefill GEMM's scratch for the attention linears of a prompt pass of `cap` rows: `gb_exl3`'s
/// `prefill_scratch_bytes(cap, d, d)` at the widest attention dimension `d` (hidden, query heads x head dim or the KV width), an
/// upper bound of every one of those linears (fp16 x, the reconstructed fp16 W, the fp32 product). `Inkling2Model::new` checks it.
pub fn pinned_scratch_bytes(cfg: &Inkling2Config, cap: usize) -> usize {
    let d = cfg.hidden.max(cfg.heads * cfg.head_dim).max(cfg.kv_dim());
    let a = |b: usize| b.div_ceil(256) * 256;
    a(cap * d * 2) + a(d * d * 2) + a(cap * d * 4)
}

/// An attention linear of a pass: a prompt pass with the pinned scratch takes the pinned prefill GEMM (`forward_prefill_pinned_any`,
/// any row count, row invariant), everything else the decode path's windows ([`exl3_forward_batched`]). x and y BF16.
#[allow(clippy::too_many_arguments)]
fn attn_linear(
    w: &Exl3Weights,
    x: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    kind: PassKind,
    pinned: Option<&mut DevBuf>,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    match (kind, pinned) {
        (PassKind::Prompt, Some(scratch)) => w.forward_prefill_pinned_any(x, y, rows, Dtype::BF16, scratch, st),
        _ => exl3_forward_batched(w, x, y, rows, Dtype::BF16, Dtype::BF16, ws, st),
    }
}

/// The K or V short convolution of a batched decode pass (one row a slot, state rows by `slot_ids`): the static or the dynamic kind as
/// the layer has it, `dyn_in` the projection input of the dynamic taps.
#[allow(clippy::too_many_arguments)]
fn sconv_kv_slots(
    kind: &KvSconvWeights,
    x: &DevBuf,
    dyn_in: &DevBuf,
    state: &mut DevBuf,
    slot_ids: &DevBuf,
    n_slots: usize,
    dyn_w: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    h: usize,
    kv_dim: usize,
    kv_heads: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    match kind {
        KvSconvWeights::Static { weight } => {
            inkling2_loop::sconv_static_slots(x, weight, state, slot_ids, n_slots, out, rows, 1, kv_dim, st)
        }
        KvSconvWeights::Dynamic { static_w, weight_proj } => {
            inkling2_loop::bf16_linear(dyn_in, weight_proj, None, dyn_w, rows, h, kv_heads * SCONV_W, st)?;
            inkling2_loop::sconv_dynamic_slots(x, dyn_w, static_w, state, slot_ids, n_slots, out, rows, 1, kv_dim, kv_heads, st)
        }
    }
}

/// The balanced pieces of `rows` rows, at most `cap` each, as `(offset, len)` in order. Balanced, so the pieces differ by at most
/// one row; with `cap` of four or more no piece is a single row unless `rows` is one. A lone trailing row would run the decode
/// attention kernel where the other rows run the prefill one, which is why the split is not `cap`-sized pieces and a remainder.
pub fn row_pieces(rows: usize, cap: usize) -> Vec<(usize, usize)> {
    if rows == 0 {
        return Vec::new();
    }
    let n = rows.div_ceil(cap.max(1));
    let (base, extra) = (rows / n, rows % n);
    let mut off = 0;
    (0..n)
        .map(|i| {
            let len = base + usize::from(i < extra);
            let piece = (off, len);
            off += len;
            piece
        })
        .collect()
}

/// Run `tokens` (absolute positions from `start_pos`) as the pieces of [`row_pieces`] of at most `cap` rows, in order: `run(start,
/// piece, emit)` for each. `emit` is true for every piece when `all_rows`, else for the last only. The outputs of the emitting
/// pieces are concatenated in row order. A failing piece ends the call; the pieces before it have already written their state.
pub fn forward_in_pieces<F>(
    cap: usize,
    start_pos: usize,
    tokens: &[u32],
    all_rows: bool,
    mut run: F,
) -> Result<Vec<RowOutput>, CudaError>
where
    F: FnMut(usize, &[u32], bool) -> Result<Vec<RowOutput>, CudaError>,
{
    let pieces = row_pieces(tokens.len(), cap);
    let last = pieces.len().saturating_sub(1);
    let mut out = Vec::new();
    for (i, &(off, len)) in pieces.iter().enumerate() {
        let emit = all_rows || i == last;
        out.extend(run(start_pos + off, &tokens[off..off + len], emit)?);
    }
    Ok(out)
}

/// The sublayer input of one q/k/v/mlp slot: `src` (f32) through the optional message gate (`msg`, the controller and the message
/// slab), then RMSNorm with FP32 input (`_rms` of the float tensor), into the BF16 `dst`.
#[allow(clippy::too_many_arguments)]
fn gate_and_norm(
    stream: &Stream,
    src: &DevBuf,
    msg: Option<(&DevBuf, &ControllerWeights)>,
    msg_gated: &mut DevBuf,
    norm: &DevBuf,
    dst: &mut DevBuf,
    rows: usize,
    h: usize,
    gate_rank: usize,
    eps: f32,
) -> Result<(), CudaError> {
    match msg {
        Some((slab, c)) => {
            inkling2_loop::message_gate(src, slab, &c.down, &c.forget, &c.gain, msg_gated, rows, h, gate_rank, eps, stream)?;
            inkling2_loop::rmsnorm_f32in(msg_gated, norm, dst, rows, h, eps, stream)
        }
        None => inkling2_loop::rmsnorm_f32in(src, norm, dst, rows, h, eps, stream),
    }
}

#[cfg(test)]
mod tests {
    /// The model's stream and the vision tower's are non-blocking, so a write on the legacy default stream (`DevBuf::upload`, a
    /// pageable `cudaMemcpy` that can return before its DMA lands; `DevBuf::zeroed`, an asynchronous `cudaMemset`) is not ordered
    /// before the kernels that read it. Every per-step input of the model goes through `put` (a `HostStage` on the model's
    /// stream), every wait of the model releases the stage, the DFlash2 anchor goes through the draft's stage, and the tower
    /// writes nothing on the legacy stream once built.
    #[test]
    fn every_per_step_upload_is_queued_on_the_stream_that_reads_it() {
        let code_of = |src: &'static str| src.split("#[cfg(test)]").next().unwrap();
        let call = [".up", "load("].concat();
        let receivers = |code: &str| -> Vec<(usize, String)> {
            let mut out = Vec::new();
            for (i, line) in code.lines().enumerate() {
                let c = line.split("//").next().unwrap();
                if let Some(at) = c.find(&call) {
                    let recv = c[..at].rsplit(|ch: char| !(ch.is_alphanumeric() || ch == '_' || ch == '.')).next().unwrap();
                    out.push((i + 1, recv.to_string()));
                }
            }
            out
        };
        let model = code_of(include_str!("model.rs"));
        let r = receivers(model);
        assert_eq!(r.iter().map(|(_, r)| r.as_str()).collect::<Vec<_>>(), ["stage"], "model.rs uploads: {r:?}");
        assert!(!model.contains(&["self.stream", ".sync()"].concat()), "a model stream sync that does not release the stage");
        // the steps of the model: from the first method after the build (and `enable_round_rewind`, which settles its own) to the
        // end of `impl Inkling2Model`
        let built = model.find("    pub fn round_rewind_enabled(").expect("the first method after the build");
        let end = built + model[built..].find("    pub fn quiesce(").expect("the last method of the model");
        for pat in ["DevBuf::zeroed(", "DevBuf::zeroed_view(", "DevBuf::from_slice("] {
            assert!(!model[built..end].contains(pat), "`{pat}` in a step writes on the legacy default stream");
        }
        let dflash = code_of(include_str!("dflash2.rs"));
        let r = receivers(dflash);
        let names: Vec<&str> = r.iter().map(|(_, r)| r.as_str()).collect();
        assert_eq!(names, ["anchor_id", "self.stage"], "dflash2.rs uploads (the first one is at build, then settled): {r:?}");
        let vision = code_of(include_str!("vision.rs"));
        for pat in ["DevBuf::zeroed(", "DevBuf::zeroed_view(", "DevBuf::from_slice(", "self.stream.sync()", "st.sync()"] {
            assert!(
                !vision.contains(pat),
                "vision.rs: `{pat}` (a legacy-stream write, or a sync that does not release the stage)"
            );
        }
        let r = receivers(vision);
        assert_eq!(r.iter().map(|(_, r)| r.as_str()).collect::<Vec<_>>(), ["stage"], "vision.rs uploads: {r:?}");
    }

    #[test]
    fn the_verify_windows_take_the_grouped_schedule_only_when_a_profile_asks() {
        let of = |v: Option<&str>| verify_grouped_from(|k| (k == VERIFY_GROUPED_ENV).then(|| v.map(String::from)).flatten());
        assert_eq!(of(None), Ok(false), "unset: the per-slot zero-sync path, as before");
        assert_eq!(of(Some("")), Ok(false));
        assert_eq!(of(Some(" 0 ")), Ok(false));
        assert_eq!(of(Some("1")), Ok(true));
        for bad in ["true", "2", "-1", "on"] {
            let e = of(Some(bad)).unwrap_err();
            assert!(e.contains(VERIFY_GROUPED_ENV), "{bad:?}: {e}");
        }
        assert_eq!(per_slot_rows(false), moe_fast::MAX_ROWS, "decode steps and verify windows per slot");
        assert_eq!(per_slot_rows(true), 1, "verify windows grouped; a serial step stays per slot");
    }

    #[test]
    fn the_route_census_summarises_slots_and_distinct_experts_a_visit() {
        let line = route_census_summary(&[(8, 8), (64, 41), (64, 44), (8, 6)]).expect("four visits");
        assert!(line.starts_with("rexl3 event=route_census visits=4 "), "{line}");
        assert!(line.contains(" mean_slots=36.0 ") && line.contains(" mean_distinct=24.75 "), "{line}");
        assert!(
            line.contains(" p10_distinct=6 ") && line.contains(" p50_distinct=41 ") && line.contains(" max_distinct=44"),
            "{line}"
        );
        assert_eq!(route_census_summary(&[]), None, "no visits: no line");
    }

    use super::super::alloc::SWA_RING_PAGES;
    use super::*;
    use gb_cuda::inkling2_loop::PAGE_TOKENS;

    /// What a device pass returns for rows `start..start + n` in these tests: one output per row, its id the absolute position.
    fn rows_at(start: usize, n: usize) -> Vec<RowOutput> {
        (start..start + n).map(|p| RowOutput { ids: vec![p as u32], values: vec![p as f32] }).collect()
    }

    #[test]
    fn a_device_pass_is_capped_at_the_piece_rows_and_at_the_scratch() {
        assert_eq!(MAX_DECODE_ROWS, 128);
        assert_eq!(PIECE_ROWS, 4096);
        // a 4,096-row scratch is one 4,096-row pass; its EXL3 linears run as 32 128-row decode windows, its MoE as one grouped pass
        assert_eq!(piece_cap_for(4096), 4096, "a 4,096-row scratch runs 4,096-row passes");
        assert_eq!(piece_cap_for(8192), 4096, "the piece rows cap a larger scratch");
        assert_eq!(piece_cap_for(512), 512);
        assert_eq!(piece_cap_for(256), 256);
        assert_eq!(piece_cap_for(128), 128, "a 128-row scratch is the cap");
        assert_eq!(piece_cap_for(64), 64, "a smaller scratch is the cap");
        assert_eq!(piece_cap_for(0), 1);
    }

    #[test]
    fn the_swa_ring_holds_a_full_piece_of_keys_for_every_window_position() {
        // The ring is `SWA_RING_TOKENS` positions, addressed as `pos % ring` (page `pos / 256` in slot `page % SWA_RING_PAGES`). Simulate
        // one piece of `PIECE_ROWS` rows at several starts: write every row's key, then check each row's `SLIDING_WINDOW` visible keys
        // are still the keys it should read (`ring[k % ring] == k`).
        let ring = SWA_RING_TOKENS;
        assert_eq!(ring, SWA_RING_PAGES * PAGE_TOKENS);
        assert_eq!(ring, 5120, "1,024 window + a 4,096-row piece");
        for &p0 in &[0usize, 1, 255, 256, 1023, 1024, 1279, 1280, 1535, 1536, 3071, 3072, 5119, 5120, 12_345, 40_000] {
            // the history before the piece, then the piece's own rows, all in position order
            let mut slot = vec![usize::MAX; ring];
            for p in 0..p0 + PIECE_ROWS {
                slot[p % ring] = p;
            }
            for p in p0..p0 + PIECE_ROWS {
                for k in (p + 1).saturating_sub(SLIDING_WINDOW)..=p {
                    assert_eq!(slot[k % ring], k, "row {p} (piece at {p0}) lost key {k} to a later row");
                }
            }
        }
    }

    #[test]
    fn decode_windows_tile_any_piece_in_decode_sized_windows() {
        assert!(decode_windows(0).is_empty());
        for m in 1..=PIECE_ROWS {
            let w = decode_windows(m);
            assert_eq!(w.len(), m.div_ceil(MAX_DECODE_ROWS), "m {m}");
            let mut at = 0;
            for &(off, len) in &w {
                assert_eq!(off, at, "windows are contiguous: m {m}");
                assert!((1..=MAX_DECODE_ROWS).contains(&len), "window {len} over the decode cap: m {m}");
                at += len;
            }
            assert_eq!(at, m);
        }
        assert_eq!(decode_windows(256), vec![(0, 128), (128, 128)]);
        assert_eq!(decode_windows(200), vec![(0, 128), (128, 72)]);
    }

    #[test]
    fn the_rewind_windows_tile_each_pass_and_fit_a_round_of_eight_rows() {
        let cfg = super::super::config::tests::real();
        let (kind_off, pass_bytes, slot_bytes) = rewind_layout(cfg.hidden, cfg.kv_dim(), cfg.logical_passes());
        let win = (SCONV_W - 1) + REWIND_MAX_ROWS;
        assert_eq!(win, 11, "3 state rows then an 8-row round");
        let chans = [cfg.hidden, cfg.hidden, cfg.kv_dim(), cfg.kv_dim()];
        for k in 0..4 {
            let end = kind_off[k] + win * chans[k] * 2;
            let next = if k < 3 { kind_off[k + 1] } else { pass_bytes };
            assert_eq!(end, next, "kind {k}'s window ends where the next one begins");
        }
        assert_eq!(slot_bytes, cfg.logical_passes() * pass_bytes);
        assert!(slot_bytes < 8 << 20, "the records are under 8 MiB a slot: {slot_bytes}");
    }

    #[test]
    fn only_a_verify_round_of_two_to_eight_rows_records_and_every_such_round_is_graphed() {
        for rows in 1..=12usize {
            for all_rows in [false, true] {
                assert_eq!(round_records(rows, all_rows), all_rows && (2..=8).contains(&rows), "rows {rows} all {all_rows}");
            }
        }
        assert_eq!(GRAPH_MAX_ROWS, 8);
        assert!(REWIND_MAX_ROWS <= GRAPH_MAX_ROWS, "a recorded round is a graphed pass");
    }

    #[test]
    fn the_piece_buffers_scale_with_the_piece_rows() {
        let cfg = super::super::config::tests::real();
        let (a, b) = (moe_piece_bytes(&cfg, 128), moe_piece_bytes(&cfg, 256));
        // the grouped MoE's workspace holds the padded sorted rows (affine in the rows), so the pieces are not exactly linear
        assert!(b > a && b <= 2 * a, "the per-piece buffers grow with the rows, at most linearly ({a} -> {b})");
        // the decode partials grow with the window, not the slots: they are counted (the plan used to leave them out)
        let pages_262k = 262_144 / gb_cuda::inkling2_loop::PAGE_TOKENS;
        let ds = gb_cuda::inkling2_loop::attn_decode_scratch_bytes(GRAPH_MAX_ROWS, cfg.heads, pages_262k);
        assert!(ds > 150 << 20, "the 262K decode partials are about 204 MB ({ds})");
        assert!(piece_scratch_bytes(&cfg, 256, pages_262k) >= moe_piece_bytes(&cfg, 256) + ds);
        assert!(piece_scratch_bytes(&cfg, 4096, 1) >= moe_piece_bytes(&cfg, 4096) + split_scratch_bytes(&cfg, 4096, 1));
        assert_eq!(split_scratch_bytes(&cfg, 256, pages_262k), split_scratch_bytes(&cfg, 256, pages_262k).max(ds));
        for cap in [9usize, 16, 128, 512] {
            assert!(moe_piece_bytes(&cfg, cap) >= gb_cuda::inkling2_moe::prefill_ws_bytes(cap, cfg.experts));
        }
    }

    #[test]
    fn row_pieces_tile_the_rows_in_balanced_pieces_no_larger_than_the_cap() {
        for cap in [4usize, 64, 128, 512] {
            for rows in 1..=1100usize {
                let p = row_pieces(rows, cap);
                assert_eq!(p.len(), rows.div_ceil(cap), "rows {rows} cap {cap}");
                let mut at = 0;
                for &(off, len) in &p {
                    assert_eq!(off, at, "pieces are contiguous: rows {rows} cap {cap}");
                    assert!((1..=cap).contains(&len), "piece {len} over cap {cap}");
                    at += len;
                }
                assert_eq!(at, rows);
                let lo = p.iter().map(|x| x.1).min().unwrap();
                let hi = p.iter().map(|x| x.1).max().unwrap();
                assert!(hi - lo <= 1, "rows {rows} cap {cap}: {p:?} is not balanced");
                if rows > 1 {
                    assert!(lo >= 2, "rows {rows} cap {cap}: a lone row would change kernels: {p:?}");
                }
            }
        }
        assert!(row_pieces(0, 128).is_empty());
        assert_eq!(row_pieces(129, 128), vec![(0, 65), (65, 64)]);
        assert_eq!(row_pieces(512, 128), vec![(0, 128), (128, 128), (256, 128), (384, 128)]);
    }

    #[test]
    fn a_prefill_longer_than_one_pass_runs_in_chained_pieces_and_only_the_last_emits() {
        let tokens: Vec<u32> = (0..300).map(|i| 1000 + i as u32).collect();
        let mut calls: Vec<(usize, usize, bool)> = Vec::new();
        let out = forward_in_pieces(128, 40, &tokens, false, |start, piece, emit| {
            calls.push((start, piece.len(), emit));
            // each piece is fed the prompt's own tokens at its own absolute positions
            assert_eq!(piece[0], 1000 + (start - 40) as u32, "piece at {start} starts on the wrong token");
            Ok(if emit { rows_at(start + piece.len() - 1, 1) } else { Vec::new() })
        })
        .expect("a 300-row prefill over 128-row passes");
        assert_eq!(calls, vec![(40, 100, false), (140, 100, false), (240, 100, true)]);
        assert_eq!(out.len(), 1, "one output: the prompt's last row");
        assert_eq!(out[0].ids, vec![339], "the last row is absolute position 40 + 299");
    }

    #[test]
    fn an_all_rows_window_returns_every_row_in_order_across_pieces() {
        let tokens: Vec<u32> = (0..512).map(|i| i as u32).collect();
        let mut emitted = 0;
        let out = forward_in_pieces(128, 7, &tokens, true, |start, piece, emit| {
            assert!(emit, "every piece emits when all rows are wanted");
            emitted += 1;
            Ok(rows_at(start, piece.len()))
        })
        .unwrap();
        assert_eq!(emitted, 4, "512 rows over 128-row passes is four passes");
        assert_eq!(out.iter().map(|r| r.ids[0] as usize).collect::<Vec<_>>(), (7..519).collect::<Vec<_>>());
    }

    #[test]
    fn a_failing_pass_ends_the_call_with_its_error_and_the_passes_before_it_stay_run() {
        let tokens: Vec<u32> = (0..400).map(|i| i as u32).collect();
        let mut calls = 0;
        let err = forward_in_pieces(128, 0, &tokens, false, |start, piece, _| {
            calls += 1;
            if calls == 2 {
                return Err(CudaError(7));
            }
            Ok(rows_at(start, piece.len()))
        })
        .err();
        assert_eq!(err, Some(CudaError(7)));
        assert_eq!(calls, 2, "no pass runs after the failing one");
    }
}
