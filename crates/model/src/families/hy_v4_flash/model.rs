//! Host-side execution contracts and the Engram/Embed/L00 launch order.

use super::engram::{EngramStore, StagedPrefetch};
use super::graphs::{self, GraphCache, GraphKey, GraphStats, Head, Mode, ProposeGraphKey, Segment, TailKey, TrunkKey};
use gb_cuda::graph::{CaptureError, Graph};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepEvent {
    L01PrefetchStarted,
    Embed,
    L00,
    L01PrefetchJoined,
    L01,
}

/// The admission path for a step with an L01 Engram: token-derived row IDs are
/// already available, so all four prefetches (L01 first) start before the
/// embedding lookup. Embed and L00 overlap the I/O; only L01 waits for it.
pub fn run_admission_through_l01(
    store: &Arc<EngramStore>,
    rows: Vec<Vec<usize>>,
    embed: impl FnOnce(),
    l00: impl FnOnce(),
    l01: impl FnOnce(Vec<u16>),
) -> Result<Vec<StepEvent>, String> {
    // L01 is queued first. Only table 0 is joined here, so L11/L21/L31 stay in flight.
    let mut prefetch = store.start_staged_prefetch(rows)?;
    let mut trace = vec![StepEvent::L01PrefetchStarted];
    embed();
    trace.push(StepEvent::Embed);
    l00();
    trace.push(StepEvent::L00);
    let gathered = prefetch.join_table(0)?;
    trace.push(StepEvent::L01PrefetchJoined);
    l01(gathered);
    trace.push(StepEvent::L01);
    Ok(trace)
}

use super::alloc::{
    ihc_fast_max_rows, index_batches, mla_splits_for_device, swa_ring_stride, topk_fast_fits, DflySnapshots, LayerState, Scratch,
    State, DECODE_MOE_ROWS, INDEX_BATCH_ROWS, MLA_DECODE_MAX_ROWS, MLA_INNER_ROWS, MLA_SPLITS, MLA_SPLIT_MAX_ROWS,
    SELECTION_STRIDE,
};
use super::config::HyV4FlashConfig;
use super::device::HcWeights;
use super::device::{AttentionWeights, DeviceWeights, DraftCorrection, FfnWeights, GatedMlp, LayerWeights, Linear};
use gb_cuda::hy_v4_flash as hy4;
use gb_cuda::rt::Stream;
use gb_engine::RowOutput;

// The verified wave-7 kernel selections are always on: the Hy4 family has no unregistered environment switches.
fn fast_engram() -> bool {
    true
}
fn fast_mla() -> bool {
    true
}
/// Constant key-tile split count for the decode SWA WMMA flash (rows <= 8). A constant — never a function of `rows` or
/// `nkeys` — keeps every row on the identical split path and merge order at every position `p`, in serial (rows = 1) and
/// speculative verify (rows = 2..8) alike, so the per-row result is bit-identical across row counts.
const SWA_DECODE_SPLIT: i32 = 4;

fn swa_decode_split() -> i32 {
    static SPLIT: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *SPLIT.get_or_init(|| {
        let cap = mla_splits_for_device() as i32;
        if let Some(v) = std::env::var("REXL3_HY4_SWA_SPLIT").ok().and_then(|s| s.trim().parse::<i32>().ok()) {
            if matches!(v, 1 | 2 | 4 | 8 | 16) && v <= cap {
                return v;
            }
        }
        if !gb_cuda::rt::device_is_integrated() && matches!(gb_cuda::rt::compute_capability(), Some((10, 0 | 3))) {
            cap
        } else {
            SWA_DECODE_SPLIT
        }
    })
}

fn sparse_decode_split() -> i32 {
    static SPLIT: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *SPLIT.get_or_init(|| {
        let cap = mla_splits_for_device() as i32;
        if let Some(v) = std::env::var("REXL3_HY4_SPARSE_SPLIT").ok().and_then(|s| s.trim().parse::<i32>().ok()) {
            if matches!(v, 1 | 2 | 4 | 8 | 16) && v <= cap {
                return v;
            }
        }
        if !gb_cuda::rt::device_is_integrated() && matches!(gb_cuda::rt::compute_capability(), Some((10, 0 | 3))) {
            cap
        } else {
            MLA_SPLITS as i32
        }
    })
}
/// Blackwell programmatic dependent launch (GB10/P1000): a launch may start while its predecessor still runs, reading the
/// predecessor's writes only after `pdl_wait`. Default 0 on Hy4 (Wave-25 head-to-head A/B: PDL=0 beat PDL=7 on 5/5
/// prompts with bit-identical output); `REXL3_GLM_PDL` (0..7) overrides. Speed only — the kernel bits do not depend on it.
fn init_pdl() -> Result<(), String> {
    let pdl = std::env::var("REXL3_GLM_PDL").ok().and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(0) & 7;
    if gb_cuda::rt::device_available() {
        gb_cuda::exl3_linear::set_pdl_mask(pdl).map_err(|e| format!("pdl mask: {e}"))?;
    }
    Ok(())
}
/// SWA chunks take the shared-latent flash kernel.
fn fast_mla_flash() -> bool {
    true
}
/// SWA flash runs the <= 48 KiB WMMA kernel (`hy4_mla_swa_flash_wmma_kernel`).
fn fast_swa_wmma() -> bool {
    true
}
/// Whether a chunk of `rows` rows of a layer takes the shared-latent flash kernel: an SWA layer (no q4 cache, no sparse selection),
/// whole 16-head groups, and a window the kernel stages in shared memory (1..=512) on a ring that holds the window and the batch's
/// other rows (`ring_stride >= window + rows - 1`). `kv_write` stores all `rows` before attention, so a smaller ring lets a row's own
/// batch overwrite a key an earlier row of the batch still reads.
fn swa_flash_eligible(q4_absent: bool, sel_absent: bool, heads: usize, window: usize, ring_stride: usize, rows: usize) -> bool {
    q4_absent
        && sel_absent
        && heads > 0
        && heads % 16 == 0
        && (1..=512).contains(&window)
        && ring_stride >= window + rows.saturating_sub(1)
}
/// Whether a decode batch's sparse layer takes the split sparse flash (wave 4): a q4 layer of at most `MLA_SPLIT_MAX_ROWS`
/// rows. Runs at every position (`min_pos` no longer gates it): the split flash handles 0 .. 1M keys with the same kernels, so
/// all sparse decode rows take the 16-head Tensor-Core split (`nsplit = 8`) + merge at every sequence length.
pub(super) fn mla_split_decode_eligible(sparse: bool, rows: usize, _min_pos: i32) -> bool {
    sparse && (1..=MLA_SPLIT_MAX_ROWS).contains(&rows)
}
fn fast_indexer() -> bool {
    true
}
/// Tensor-core indexer score (wave 4): prefill batches (rows >= 16) on one slot. The legacy scalar score serves the rest.
fn fast_idx_score_tc() -> bool {
    true
}
/// Multi-SM indexer projection for decode batches (rows <= 8), using the idle `idx_q` buffer as f32 scratch.
fn fast_idx_proj() -> bool {
    true
}
/// Shared-latent sparse flash MLA (wave 4) for the q4 layers, replacing the per-head `hy4_mla_attn_kernel`.
fn fast_mla_sparse_flash() -> bool {
    true
}
/// The sparse flash runs the <= 48 KiB static-smem kernel (`hy4_mla_sparse_flash_v2_kernel`) on the chunk path and the decode split.
fn fast_mla_sparse_v2() -> bool {
    true
}
fn fast_propose() -> bool {
    true
}
fn fast_route() -> bool {
    true
}
/// Two-stage exact top-k: the multi-block selection of the decode logits.
fn fast_topk() -> bool {
    true
}
/// Multi-SM iHC: the two-stage mix for decode batches and the multi-block accumulate.
fn fast_ihc() -> bool {
    true
}
/// 2-stream CUDA Graph overlap for `linear_gate` (overlaps kv_write/MLA) and `shared_experts` (overlaps routed MoE) on
/// discrete Blackwell (`sm_10x`). Lossless (0-ULP identical to sequential); disable with `REXL3_B300_OVERLAP=0`.
fn b300_overlap_enabled() -> bool {
    if !gb_cuda::b300_fp8::is_discrete_sm10x() {
        return false;
    }
    !matches!(
        std::env::var("REXL3_B300_OVERLAP").ok().as_deref().map(str::trim),
        Some("0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO")
    )
}
/// Adaptive DFly2 draft count: each slot's accept estimate picks its draft count.
fn adaptive_k() -> bool {
    true
}

/// Top-k of `rows` logit rows into `ids`/`vals` (`count` each). Shapes that `topk_fast_fits` on take
/// the two-stage kernel, the rest the legacy single-block kernel.
/// # Safety
/// Every pointer addresses a live device buffer of the size its kernel writes (see `alloc::Scratch`).
#[allow(clippy::too_many_arguments)]
unsafe fn topk_step(
    logits: *const u8,
    ids: *mut u8,
    vals: *mut u8,
    part_vals: *mut u8,
    part_ids: *mut u8,
    rows: usize,
    vocab: usize,
    count: usize,
    stream: &Stream,
) -> Result<(), String> {
    unsafe { topk_group_step(logits, ids, vals, part_vals, part_ids, rows, rows, vocab, count, stream) }
}

/// Top-k of one group of `rows` logit rows, out of a forward of `total_rows` rows. The group takes the two-stage kernel exactly when the
/// whole forward would (`topk_fast_fits(total_rows)`), so splitting a forward into groups changes no kernel choice.
/// # Safety
/// Every pointer addresses a live device buffer of the size its kernel writes (see `alloc::Scratch`).
#[allow(clippy::too_many_arguments)]
unsafe fn topk_group_step(
    logits: *const u8,
    ids: *mut u8,
    vals: *mut u8,
    part_vals: *mut u8,
    part_ids: *mut u8,
    rows: usize,
    _total_rows: usize,
    vocab: usize,
    count: usize,
    stream: &Stream,
) -> Result<(), String> {
    unsafe {
        if fast_topk() && topk_fast_fits(rows, vocab, count) {
            hy4::topk_f32_fast(logits, ids, vals, part_vals, part_ids, rows as i32, vocab as i32, count as i32, stream)
        } else {
            hy4::topk_f32(logits, ids, vals, rows as i32, vocab as i32, count as i32, stream)
        }
    }
    .map_err(|e| e.to_string())
}

/// `x += post * y` over the four iHC streams. The multi-SM kernel is bit-identical to the legacy one, so it is on by default.
/// # Safety
/// Every pointer addresses a live device buffer of the size its kernel reads or writes.
unsafe fn ihc_accum_step(
    x: *mut u8,
    y: *const u8,
    post: *const u8,
    rows: usize,
    hidden: usize,
    stream: &Stream,
) -> Result<(), String> {
    unsafe {
        if fast_ihc() {
            hy4::ihc_accum_fast(x, y, post, rows as i32, hidden as i32, stream)
        } else {
            hy4::ihc_accum(x, y, post, rows as i32, hidden as i32, stream)
        }
    }
    .map_err(|e| e.to_string())
}

/// One iHC mix of `rows` rows into the normalised `out` and the per-stream `post`. Decode batches up to `IHC_FAST_MAX_ROWS`
/// use the two-stage multi-SM kernel, which differs from the legacy kernel only in f32 summation order.
/// # Safety
/// Every pointer addresses a live device buffer of the size its kernel reads or writes.
#[allow(clippy::too_many_arguments)]
unsafe fn ihc_mix_step(
    x: *const u8,
    hc: &HcWeights,
    out: *mut u8,
    post: *mut u8,
    part: *mut u8,
    rows: usize,
    hidden: usize,
    stream: &Stream,
) -> Result<(), String> {
    unsafe {
        if fast_ihc() && rows <= ihc_fast_max_rows() {
            hy4::ihc_fast(
                x,
                hc.fn_.ptr().cast(),
                hc.base.ptr().cast(),
                hc.scale.ptr().cast(),
                hc.norm.ptr().cast(),
                out,
                post,
                part,
                rows as i32,
                hidden as i32,
                1e-5,
                1e-6,
                stream,
            )
        } else {
            hy4::ihc(
                x,
                hc.fn_.ptr().cast(),
                hc.base.ptr().cast(),
                hc.scale.ptr().cast(),
                hc.norm.ptr().cast(),
                out,
                post,
                rows as i32,
                hidden as i32,
                1e-5,
                1e-6,
                stream,
            )
        }
    }
    .map_err(|e| e.to_string())
}

/// Whether the fused accumulate + mix path ([`ihc_accum_mix_step`]) covers a batch: prefill rows on the two-row smem
/// kernel (`rows >= 9`, hidden == 3072) or decode rows (`rows <= IHC_FAST_MAX_ROWS`) on the fused accum + part kernel.
fn ihc_can_fuse(rows: usize, hidden: usize) -> bool {
    fast_ihc() && (rows <= ihc_fast_max_rows() || (rows >= 9 && hidden == 3072))
}

/// `x += post * y` followed by one iHC mix of `hc` (`out`, `post`), fused into the fewest launches that stay 0-ULP
/// bit-identical to [`ihc_accum_step`] then [`ihc_mix_step`]:
/// - prefill (`rows >= 9`, hidden == 3072): `hy4_ihc_accum_mix_kernel`, one pass over x with x' cached in smem;
/// - decode (`rows <= IHC_FAST_MAX_ROWS`): `hy4_ihc_accum_part_kernel` (accum + stage 1) then the apply kernel;
/// - anything else: the two steps as before.
/// `hc` is the mix that follows the accumulate; `post` is read as the previous post and overwritten with the new one.
/// # Safety
/// Every pointer addresses a live device buffer of the size its kernel reads or writes.
#[allow(clippy::too_many_arguments)]
unsafe fn ihc_accum_mix_step(
    x: *mut u8,
    y: *const u8,
    post: *mut u8,
    hc: &HcWeights,
    out: *mut u8,
    part: *mut u8,
    rows: usize,
    hidden: usize,
    stream: &Stream,
) -> Result<(), String> {
    if fast_ihc() && rows >= 9 && hidden == 3072 {
        return unsafe {
            hy4::ihc_accum_mix(
                x,
                y,
                post,
                hc.fn_.ptr().cast(),
                hc.base.ptr().cast(),
                hc.scale.ptr().cast(),
                hc.norm.ptr().cast(),
                out,
                rows as i32,
                hidden as i32,
                1e-5,
                1e-6,
                stream,
            )
        }
        .map_err(|e| e.to_string());
    }
    if fast_ihc() && rows <= ihc_fast_max_rows() {
        unsafe {
            hy4::ihc_accum_part(x, y, post, hc.fn_.ptr().cast(), part, rows as i32, hidden as i32, stream)
                .map_err(|e| e.to_string())?;
            hy4::ihc_apply_only(
                x,
                hc.base.ptr().cast(),
                hc.scale.ptr().cast(),
                hc.norm.ptr().cast(),
                part,
                out,
                post,
                rows as i32,
                hidden as i32,
                1e-5,
                1e-6,
                stream,
            )
        }
        .map_err(|e| e.to_string())?;
        return Ok(());
    }
    ihc_accum_step(x, y, post, rows, hidden, stream)?;
    ihc_mix_step(x, hc, out, post, part, rows, hidden, stream)
}
/// The NaN trace and the telemetry line are off until a calibration build turns them on; they stay constants so the
/// forward pays no environment lookup per layer or token.
fn trace_nan() -> bool {
    false
}
/// JSON commit/engram/expert telemetry lines on stderr, off in serving.
fn profile_telemetry() -> bool {
    false
}

/// Opt-in per-stage GPU/host timing breakdown (`REXL3_HY4_STAGE_PROF=1`), off by default (zero overhead when off).
fn stage_prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("REXL3_HY4_STAGE_PROF").ok().as_deref(), Some("1" | "on" | "true")))
}

#[derive(Default)]
struct StageProf {
    engram_host_us: f64,
    engram_gpu_us: f64,
    ihc_us: f64,
    attn_us: f64,
    shared_us: f64,
    lat_route_us: f64,
    moe_us: f64,
    lat_up_comb_us: f64,
    dense0_us: f64,
    tail_us: f64,
}
/// Distinct routed experts named by a routing pick block (`rows x top_k` ids out of the 512 routed experts). Negative ids are empty picks.
fn unique_routed_experts(pick: &[i32]) -> usize {
    let mut seen = [false; 512];
    for &e in pick {
        if (0..512).contains(&e) {
            seen[e as usize] = true;
        }
    }
    seen.iter().filter(|&&b| b).count()
}
/// One commit's telemetry line: the verify's rows and keep, the accepted drafts, the accept estimate after the commit, and the
/// DFly confidences of the proposal it verified (`conf`, empty when the head was not read).
fn commit_event(slot: usize, pos: usize, rows: usize, keep: usize, accept_ewma: f32, conf: &[f32]) -> String {
    let conf = if conf.is_empty() {
        String::new()
    } else {
        // A non-finite confidence has no JSON number: `null` keeps the line parseable.
        let p: Vec<String> = conf.iter().map(|c| if c.is_finite() { format!("{c:.4}") } else { "null".to_string() }).collect();
        format!(",\"conf\":[{}]", p.join(","))
    };
    format!(
        "{{\"ev\":\"commit\",\"slot\":{slot},\"pos\":{pos},\"rows\":{rows},\"keep\":{keep},\"accepted\":{},\"accept_ewma\":{accept_ewma:.4}{conf}}}",
        keep.saturating_sub(1)
    )
}
fn verify_experts_event(rows: usize, counts: &[(usize, usize)]) -> String {
    let fields: Vec<String> = counts.iter().map(|(l, n)| format!("\"unique_experts_l{l}\":{n}")).collect();
    format!("{{\"ev\":\"verify_experts\",\"rows\":{rows},{},\"routed_experts\":512}}", fields.join(","))
}
fn engram_gather_event(layer: usize, rows: usize, submit_us: u128, join_us: u128) -> String {
    format!("{{\"ev\":\"engram_gather\",\"layer\":{layer},\"rows\":{rows},\"submit_us\":{submit_us},\"join_us\":{join_us}}}")
}

/// The Engram table joined before zero-based layer `layer`, if that layer carries one. Table `t` is joined at its own
/// layer and never earlier, so L01's join never waits on L11, L21 or L31.
pub fn engram_table_at_layer(layers: &[usize], layer: usize) -> Option<usize> {
    layers.iter().position(|&x| x == layer)
}

/// Starting accept estimate for every slot, and the value a new request resets it to: a request begins at five drafts.
pub const ACCEPT_EWMA_INIT: f32 = 0.80;
/// Share of the EWMA kept each verify round; the round's observed accept fraction gets the rest.
const ACCEPT_EWMA_KEEP: f32 = 0.75;

/// Default band edges of the adaptive draft count: an accept estimate below `ADAPTIVE_K_LO` drafts two, below `ADAPTIVE_K_HI`
/// three, and from there up five. Wave 5 moved the three-to-five edge down from 0.55 to 0.42.
pub const ADAPTIVE_K_LO_DEFAULT: f32 = 0.28;
pub const ADAPTIVE_K_HI_DEFAULT: f32 = 0.42;

/// The adaptive draft-count bands: the verified wave-5 defaults.
fn adaptive_k_bands() -> (f32, f32) {
    (ADAPTIVE_K_LO_DEFAULT, ADAPTIVE_K_HI_DEFAULT)
}

/// Parses the two band edges. An edge that is unset, unparsable, NaN or outside 0..=1 takes its default, and an out-of-order
/// pair (lo > hi) takes both defaults.
pub fn parse_adaptive_k_bands(lo: Option<&str>, hi: Option<&str>) -> (f32, f32) {
    let edge = |v: Option<&str>, default: f32| {
        v.and_then(|s| s.trim().parse::<f32>().ok()).filter(|x| (0.0..=1.0).contains(x)).unwrap_or(default)
    };
    let (lo, hi) = (edge(lo, ADAPTIVE_K_LO_DEFAULT), edge(hi, ADAPTIVE_K_HI_DEFAULT));
    if lo <= hi {
        (lo, hi)
    } else {
        (ADAPTIVE_K_LO_DEFAULT, ADAPTIVE_K_HI_DEFAULT)
    }
}

/// The draft count an accept estimate picks inside the given edges: two below `lo`, three below `hi`, five from `hi` up.
pub fn adaptive_draft_count_with(ewma: f32, lo: f32, hi: f32) -> usize {
    if ewma < lo {
        2
    } else if ewma < hi {
        3
    } else {
        5
    }
}

/// The draft count an accept estimate picks: two below 0.28, three below 0.42, five from there up (see `adaptive_k_bands`).
pub fn adaptive_draft_count(ewma: f32) -> usize {
    let (lo, hi) = adaptive_k_bands();
    adaptive_draft_count_with(ewma, lo, hi)
}

/// Drafts a `propose` may ask for: `max` capped at the five DFly predictions, and at the adaptive count when that is on.
pub fn draft_budget(max: usize, adaptive: Option<usize>) -> usize {
    let count = max.min(5);
    adaptive.map_or(count, |k| count.min(k))
}

/// Drafts a `propose` may ask for with `predictions` DFly slots (five for DFly2.0, seven for DFly2.1), capped by the
/// adaptive count when that is on.
pub fn draft_budget_for(max: usize, adaptive: Option<usize>, predictions: usize) -> usize {
    let count = max.min(predictions);
    adaptive.map_or(count, |k| count.min(k))
}

/// Adaptive draft count for `predictions` DFly slots: DFly2.0 picks 2/3/5 by the accept bands; DFly2.1 (seven
/// predictions) picks 3/5/7 on the same bands.
pub fn adaptive_draft_count_for(ewma: f32, predictions: usize) -> usize {
    if predictions <= 5 {
        return adaptive_draft_count(ewma);
    }
    let (lo, hi) = adaptive_k_bands();
    if ewma < lo {
        3
    } else if ewma < hi {
        5
    } else {
        predictions
    }
}

/// Default confidence gate threshold. Overridable at runtime with `REXL3_MTP_CONF`, the registered MTP confidence-gate
/// switch (same meaning as Flash-Next's), so a threshold A/B runs on one binary without a rebuild. Unset, unparsable,
/// NaN or outside 0..=1 keeps the default. Wave-10 A/B proved 0.65 beat 0.80 (bit-identical output, 5/5 tokens); the
/// wave-15 live GB10 policy sweep then proved 0.75 wins: 29.58 tok/s at cond=0.75 vs 29.28 at 0.65, 29.10 at 0.82,
/// 28.01 at 0.35 and 26.65 at 0.0. So 0.75 is the default.
pub const DFLY_CONF_THRESH_DEFAULT: f32 = 0.75;

fn dfly_conf_thresh_from(v: Option<&str>) -> f32 {
    v.and_then(|s| s.trim().parse::<f32>().ok()).filter(|x| (0.0..=1.0).contains(x)).unwrap_or(DFLY_CONF_THRESH_DEFAULT)
}

/// The confidence gate threshold, read once per process.
fn dfly_conf_thresh() -> f32 {
    static THRESH: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *THRESH.get_or_init(|| dfly_conf_thresh_from(std::env::var("REXL3_MTP_CONF").ok().as_deref()))
}

pub fn parse_dfly_conf_thresh(v: Option<&str>) -> f32 {
    v.and_then(|s| s.trim().parse::<f32>().ok()).filter(|x| (0.0..=1.0).contains(x)).unwrap_or(0.0)
}

/// The drafts the confidence gate keeps out of `count`. `probs[j - 1]` is draft `j`'s confidence, and the loop stops before the
/// first draft `j >= 2` whose confidence is below `thresh`, so draft 1 is never gated. `thresh <= 0` keeps `count`.
pub fn gate_drafts(count: usize, probs: &[f32], thresh: f32) -> usize {
    if thresh <= 0.0 {
        return count;
    }
    (2..=count).find(|&j| probs.get(j - 1).is_some_and(|&p| p < thresh)).map_or(count, |j| j - 1)
}

/// Drafts a forward of `rows` rows verifies: a speculative verify is 2..=DECODE_MOE_ROWS rows, an anchor plus its drafts.
fn speculative_drafts(rows: usize) -> usize {
    if (2..=DECODE_MOE_ROWS).contains(&rows) {
        rows - 1
    } else {
        0
    }
}

/// A new slot's confidence-gated keep estimate starts optimistic at the seven DFly2.1 predictions.
pub const KEPT_EWMA_INIT: f32 = 7.0;
/// Share of the gated-keep estimate kept each round; the round's observed gate keep gets the rest.
const KEPT_EWMA_KEEP: f32 = 0.5;

/// Per-slot draft accept estimate behind the adaptive draft count. It holds no device state, so the policy
/// is unit-tested directly. Every commit folds `accepted / verified` of its slot's last verify into the EWMA, and a new request
/// starts over at `ACCEPT_EWMA_INIT`: one low-accept request never lowers the draft count of the next.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftAcceptance {
    ewma_accept_rate: Vec<f32>,
    /// Drafts each slot's latest forward verified (`rows - 1`). Zero after a prefill or a decode row with no drafts.
    pending: Vec<usize>,
    /// EMA of the drafts the DFly2.1 confidence gate actually kept, per slot. The verify only sees the gated drafts, so
    /// `ewma_accept_rate` stays near 1.0 and asks for all seven slots; this estimate caps the tail at its real keep.
    kept_ewma: Vec<f32>,
}

impl DraftAcceptance {
    pub fn new(slots: usize) -> Self {
        Self { ewma_accept_rate: vec![ACCEPT_EWMA_INIT; slots], pending: vec![0; slots], kept_ewma: vec![KEPT_EWMA_INIT; slots] }
    }

    /// A slot starts a new request (its prefill begins at position 0): the estimate returns to the optimistic start.
    pub fn reset(&mut self, slot: usize) {
        if let (Some(e), Some(p)) = (self.ewma_accept_rate.get_mut(slot), self.pending.get_mut(slot)) {
            *e = ACCEPT_EWMA_INIT;
            *p = 0;
        }
        if let Some(k) = self.kept_ewma.get_mut(slot) {
            *k = KEPT_EWMA_INIT;
        }
    }

    /// The confidence gate's average kept draft count for `slot` (see [`Self::record_kept`]).
    pub fn kept_ewma(&self, slot: usize) -> f32 {
        self.kept_ewma.get(slot).copied().unwrap_or(KEPT_EWMA_INIT)
    }

    /// Records how many drafts the confidence gate kept out of `count` on a propose of `slot`. DFly2.1's logit-correction
    /// tail computes every slot it is given and `gate_drafts` then drops the low-confidence tail, so the verify's accept
    /// estimate stays near 1.0 and keeps asking for all seven slots; this EMA lets `cap_gated_count` stop computing the
    /// slots the gate is about to discard.
    pub fn record_kept(&mut self, slot: usize, kept: usize) {
        if let Some(k) = self.kept_ewma.get_mut(slot) {
            *k = KEPT_EWMA_KEEP * *k + (1.0 - KEPT_EWMA_KEEP) * kept as f32;
        }
    }

    /// The confidence gate's average kept draft count for `slot` (see [`Self::record_kept`]); telemetry only now that
    /// `propose` no longer caps the requested count by it (wave 13 killed the self-confirming ratchet).
    pub fn kept_estimate_for_telemetry(&self, slot: usize) -> f32 {
        self.kept_ewma(slot)
    }

    pub fn ewma(&self, slot: usize) -> f32 {
        self.ewma_accept_rate.get(slot).copied().unwrap_or(ACCEPT_EWMA_INIT)
    }

    /// The draft count this slot's estimate picks, before the caller's `max` caps it.
    pub fn draft_count(&self, slot: usize) -> usize {
        adaptive_draft_count(self.ewma(slot))
    }

    /// The draft count this slot's estimate picks for `predictions` DFly slots (2/3/5 for DFly2.0, 3/5/7 for DFly2.1).
    pub fn draft_count_for(&self, slot: usize, predictions: usize) -> usize {
        adaptive_draft_count_for(self.ewma(slot), predictions)
    }

    /// Forgets what the previous forward verified. Every forward calls this first, so a slot a forward skipped has nothing pending.
    pub fn clear_pending(&mut self) {
        self.pending.iter_mut().for_each(|p| *p = 0);
    }

    pub fn set_pending(&mut self, slot: usize, drafts: usize) {
        if let Some(p) = self.pending.get_mut(slot) {
            *p = drafts;
        }
    }

    /// Settles `slot`'s pending verify with a commit that keeps `keep` rows (the anchor plus the accepted drafts). A round that
    /// verified drafts folds `accepted / verified` into the EWMA. A round that verified none leaves the estimate alone.
    pub fn commit(&mut self, slot: usize, keep: usize) {
        let verified = match self.pending.get_mut(slot) {
            Some(p) => std::mem::take(p),
            None => return,
        };
        if verified == 0 {
            return;
        }
        let alpha = keep.saturating_sub(1).min(verified) as f32 / verified as f32;
        if let Some(e) = self.ewma_accept_rate.get_mut(slot) {
            *e = ACCEPT_EWMA_KEEP * *e + (1.0 - ACCEPT_EWMA_KEEP) * alpha;
        }
    }
}

pub struct ForwardRow<'a> {
    pub slot: usize,
    pub first_position: u64,
    pub tokens: &'a [u32],
}

/// One window's host-side values as its launches take them: the ones `GraphKey` names, and the rest of the forward's arguments.
struct Window<'a> {
    rows: usize,
    anchors: &'a [usize],
    slots: &'a [i32],
    min_pos: i32,
    head: Head,
    candidates: usize,
    engram_layers: Vec<usize>,
    tel: bool,
    submit_us: u128,
    expert_counts: Vec<(usize, usize)>,
    prof: Option<StageProf>,
}

/// How a window's segments run: eagerly, replayed from its shape's graphs, or captured as they run (the shape's second sighting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drive {
    Eager,
    Capture(GraphKey),
    Replay(GraphKey),
}

pub struct Hy4Model {
    pub cfg: HyV4FlashConfig,
    pub weights: DeviceWeights,
    pub state: State,
    pub scratch: Scratch,
    pub snapshots: DflySnapshots,
    pub engram: Arc<EngramStore>,
    pub stream: Stream,
    pub stream_aux: Stream,
    pub ev_fork: gb_cuda::rt::Event,
    pub ev_join: gb_cuda::rt::Event,
    pub histories: Vec<Vec<u32>>,
    pub committed: Vec<usize>,
    /// (slot, first_pos, rows) of the last speculative verify (2..=DECODE_MOE_ROWS rows, one slot). commit() rolls back from it.
    pub last_verify_meta: Option<(usize, usize, usize)>,
    /// Per-slot draft accept estimate that picks the next `propose`'s draft count.
    pub accept: DraftAcceptance,
    /// Per-slot DFly confidences of the last proposal, kept for the telemetry commit line only.
    pub dfly_conf: Vec<Vec<f32>>,
    /// The CUDA graphs of the forward's windows (on; see `graphs.rs`).
    pub graphs: GraphCache,
    /// The host snapshots of the prefix cache (`prefix.rs`): empty until the cache is enabled.
    pub snaps: super::prefix::Hy4SnapPool,
    /// The next prefill chunk's Engram admission, started while the current chunk runs: `(slot, next_pos, next_len, prefetch)`.
    pub next_prefetch: Option<(usize, u64, usize, StagedPrefetch)>,
    /// Multi-GPU TP+EP communicator (None for single-GPU runs).
    pub tp: Option<Arc<super::tp::Hy4TpComm>>,
}

impl Hy4Model {
    pub fn new(
        cfg: HyV4FlashConfig,
        weights: DeviceWeights,
        state: State,
        scratch: Scratch,
        engram: Arc<EngramStore>,
    ) -> Result<Self, String> {
        super::alloc::same_prefill_chunk(state.chunk, scratch.chunk)?;
        init_pdl()?;
        let slots = state.slots;
        let snapshots = DflySnapshots::alloc(slots, cfg.hidden)?;
        let stream = Stream::new_nonblocking().map_err(|e| e.to_string())?;
        let stream_aux = Stream::new_nonblocking().map_err(|e| e.to_string())?;
        let ev_fork = gb_cuda::rt::Event::new().map_err(|e| e.to_string())?;
        let ev_join = gb_cuda::rt::Event::new().map_err(|e| e.to_string())?;
        hy4::prewarm_b300(&stream);
        let _ = gb_cuda::b300_fp8::prewarm(&stream);
        Ok(Self {
            histories: vec![Vec::new(); slots],
            committed: vec![0; slots],
            last_verify_meta: None,
            accept: DraftAcceptance::new(slots),
            dfly_conf: vec![Vec::new(); slots],
            graphs: GraphCache::new(),
            snaps: super::prefix::Hy4SnapPool::default(),
            next_prefetch: None,
            tp: None,
            cfg,
            weights,
            state,
            scratch,
            snapshots,
            engram,
            stream,
            stream_aux,
            ev_fork,
            ev_join,
        })
    }

    pub fn with_slots(
        cfg: HyV4FlashConfig,
        weights: DeviceWeights,
        state: State,
        scratch: Scratch,
        snapshots: DflySnapshots,
        engram: Arc<EngramStore>,
        slots: usize,
    ) -> Result<Self, String> {
        super::alloc::same_prefill_chunk(state.chunk, scratch.chunk)?;
        init_pdl()?;
        let stream = Stream::new_nonblocking().map_err(|e| e.to_string())?;
        let stream_aux = Stream::new_nonblocking().map_err(|e| e.to_string())?;
        let ev_fork = gb_cuda::rt::Event::new().map_err(|e| e.to_string())?;
        let ev_join = gb_cuda::rt::Event::new().map_err(|e| e.to_string())?;
        hy4::prewarm_b300(&stream);
        let _ = gb_cuda::b300_fp8::prewarm(&stream);
        Ok(Self {
            histories: vec![Vec::new(); slots],
            committed: vec![0; slots],
            last_verify_meta: None,
            accept: DraftAcceptance::new(slots),
            dfly_conf: vec![Vec::new(); slots],
            graphs: GraphCache::new(),
            snaps: super::prefix::Hy4SnapPool::default(),
            next_prefetch: None,
            tp: None,
            cfg,
            weights,
            state,
            scratch,
            snapshots,
            engram,
            stream,
            stream_aux,
            ev_fork,
            ev_join,
        })
    }

    pub fn with_tp(mut self, tp: Arc<super::tp::Hy4TpComm>) -> Self {
        self.tp = Some(tp);
        self
    }

    pub fn begin_prefill(&mut self, slot: usize) {
        self.histories[slot].clear();
        self.committed[slot] = 0;
        self.accept.reset(slot);
        self.next_prefetch = None;
        if let Some(c) = self.dfly_conf.get_mut(slot) {
            c.clear();
        }
    }

    pub fn release(&mut self, slot: usize) {
        self.begin_prefill(slot);
    }

    /// The widest forward this model runs: the default prefill chunk `alloc::prefill_chunk`. Its `State` rings and `Scratch` are sized for it.
    pub fn prefill_chunk(&self) -> usize {
        self.scratch.chunk
    }

    /// Commit the first `keep` rows of the last forward on `slot`. A rejected speculative verify (`keep < rows`) first rolls
    /// every sparse indexer back: `current` returns to its pre-verify snapshot and the accepted rows are replayed. That is the
    /// state a serial run of those rows leaves (F2).
    pub fn commit(&mut self, slot: usize, keep: usize) -> Result<(), String> {
        if slot >= self.histories.len() {
            return Err(format!("HY4 commit for slot {slot} of {}", self.histories.len()));
        }
        let verify = self.last_verify_meta.take();
        if let Some((s, first, rows)) = verify {
            if s == slot {
                if keep > rows {
                    return Err(format!("HY4 commit keeps {keep} of a {rows}-row verify"));
                }
                if keep < rows {
                    self.rollback_indexers(slot, first, keep)?;
                }
            }
        }
        self.accept.commit(slot, keep);
        let conf = self.dfly_conf.get_mut(slot).map(std::mem::take).unwrap_or_default();
        if profile_telemetry() {
            let (pos, rows) = match verify {
                Some((s, first, rows)) if s == slot => (first, rows),
                _ => (self.committed[slot], keep),
            };
            eprintln!("{}", commit_event(slot, pos, rows, keep, self.accept.ewma(slot), &conf));
        }
        let n = self.committed[slot].saturating_add(keep).min(self.histories[slot].len());
        self.histories[slot].truncate(n);
        self.committed[slot] = n;
        if slot < self.snapshots.active_row.len() {
            self.snapshots.active_row[slot] = keep.saturating_sub(1).min(DECODE_MOE_ROWS.saturating_sub(1));
        }
        Ok(())
    }

    /// Restore every sparse layer's indexer `current` to its pre-verify snapshot, then replay the first `keep` verified rows
    /// (`gb_hy4_index_rollback_replay`, F2). Stream-ordered after the verify.
    fn rollback_indexers(&mut self, slot: usize, first: usize, keep: usize) -> Result<(), String> {
        let stream = &self.stream;
        for layer in self.state.layers.iter_mut() {
            if let LayerState::Sparse { current, prev_current, verify_cur, .. } = layer {
                unsafe {
                    hy4::index_rollback_replay(
                        prev_current.ptr().cast(),
                        verify_cur.ptr().cast(),
                        current.ptr().cast(),
                        slot as i32,
                        first as i32,
                        keep as i32,
                        stream,
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }

    fn run_gated_on(
        mlp: &GatedMlp,
        h: usize,
        s: &mut Scratch,
        rows: usize,
        f32_out: bool,
        use_aux: bool,
        stream: &Stream,
    ) -> Result<(), String> {
        let i = mlp.intermediate;
        let ws = if use_aux { &mut s.ws_aux } else { &mut s.ws };
        let c_buf = if use_aux { &mut s.c_aux } else { &mut s.c };
        // Blackwell B300 native FP8 fused gate + up + SwiGLU (1 fused launch + epilogue -> c_buf)
        let mut swiglu_done = false;
        if let (super::device::Linear::Fp8B300(g), super::device::Linear::Fp8B300(u)) = (&mlp.gate, &mlp.up) {
            if g.k == h && g.n == i && u.k == h && u.n == i {
                gb_cuda::b300_fp8::gate_up_swiglu(g, u, &s.norm, gb_cuda::exl3_linear::Dtype::F16, c_buf, rows, 0.0, ws, stream)
                    .map_err(|e| e.to_string())?;
                swiglu_done = true;
            }
        }
        if !swiglu_done {
            let mut fused = false;
            if rows > 0 && rows <= gb_cuda::exl3_split::BATCH_MAX_ROWS {
                if let (super::device::Linear::Exl3(g), super::device::Linear::Exl3(u)) = (&mlp.gate, &mlp.up) {
                    let need = gb_cuda::exl3_split::batch_workspace_bytes(&[g, u], rows);
                    if g.k == h && g.n == i && u.k == h && u.n == i && g.k2() % 2 == 0 && u.k2() % 2 == 0 && ws.bytes() >= need {
                        let dt = gb_cuda::exl3_linear::Dtype::F16;
                        let xs = [&s.norm, &s.norm];
                        let mut ys = [&mut s.a, &mut s.b];
                        gb_cuda::exl3_split::forward_batch(&[g, u], &xs, &mut ys, rows, dt, dt, true, ws, stream)
                            .map_err(|e| e.to_string())?;
                        fused = true;
                    }
                }
            }
            if !fused {
                mlp.gate.forward(&s.norm, &mut s.a, rows, h, i, false, ws, stream)?;
                mlp.up.forward(&s.norm, &mut s.b, rows, h, i, false, ws, stream)?;
            }
            unsafe {
                hy4::swiglu(s.a.ptr().cast(), s.b.ptr().cast(), c_buf.ptr().cast(), rows * i, stream)
                    .map_err(|e| e.to_string())?;
            }
        }
        if f32_out {
            mlp.down.forward(c_buf, &mut s.f32a, rows, i, h, true, ws, stream)?;
        } else {
            mlp.down.forward(c_buf, &mut s.a, rows, i, h, false, ws, stream)?;
        }
        Ok(())
    }

    fn gated(&mut self, mlp: &GatedMlp, rows: usize, f32_out: bool) -> Result<(), String> {
        Self::run_gated_on(mlp, self.cfg.hidden, &mut self.scratch, rows, f32_out, false, &self.stream)
    }

    fn attention(
        &mut self,
        l: usize,
        w: &AttentionWeights,
        rows: usize,
        anchor_rows: &[usize],
        slots: &[i32],
        external: Option<usize>,
        min_pos: i32,
    ) -> Result<(), String> {
        let _fast_mla = fast_mla();
        let h = self.cfg.hidden;
        let qrank = self.cfg.q_rank;
        let qwidth = w.heads * 256;
        let s = &mut self.scratch;
        // q_a and kv_a are two bf16 linears on the same input s.norm; decode windows (rows <= 8) run them as one paired
        // GEMV launch (`bf16_gemv_ksplit2_pair_k`, 0-ULP identical to the two separate GEMVs, 47 launches saved a round).
        let qkv_pair = rows <= 8
            && h % 8 == 0
            && (h >> 3) >= 16
            && qrank % 4 == 0
            && qrank + 576 <= 3072
            && matches!((&w.q_a, &w.kv_a), (Linear::Bf16(_), Linear::Bf16(_)));
        let mut qkv_fused = false;
        if qkv_pair {
            if let (Linear::Bf16(wq), Linear::Bf16(wkv)) = (&w.q_a, &w.kv_a) {
                gb_cuda::bf16_linear::forward_pair_gemv(
                    &s.norm,
                    wq,
                    wkv,
                    &mut s.q_a,
                    &mut s.kv,
                    rows,
                    h,
                    qrank,
                    576,
                    false,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
                qkv_fused = true;
            }
        }
        if !qkv_fused {
            w.q_a.forward(&s.norm, &mut s.q_a, rows, h, qrank, false, &mut s.ws, &self.stream)?;
        }
        unsafe {
            hy4::rmsnorm(
                s.q_a.ptr().cast(),
                w.q_a_norm.ptr().cast(),
                s.b.ptr().cast(),
                rows as i32,
                qrank as i32,
                1e-5,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
        }
        w.q_b.forward(&s.b, &mut s.q, rows, qrank, qwidth, false, &mut s.ws, &self.stream)?;
        if !qkv_fused {
            w.kv_a.forward(&s.norm, &mut s.kv, rows, h, 576, false, &mut s.ws, &self.stream)?;
        }
        let sparse = w.sparse;
        let (cs, sn) = if sparse { &self.state.sparse_rope } else { &self.state.swa_rope };
        if let (Some(ix), LayerState::Sparse { pool, current, prev_current, verify_cur, .. }) =
            (&w.indexer, &mut self.state.layers[l])
        {
            // Every row on one slot. `first == last` accepts [0, 1, 0], and the WMMA score kernel reads one slot per
            // block and drops the other rows silently (wave4_kernels_review 2.8).
            let s0 = slots.first().copied().unwrap_or(-1);
            let single_slot = slots.iter().all(|&s| s == s0);
            // A speculative verify (one slot, 2..=DECODE_MOE_ROWS rows) snapshots `current` and keeps each row's projection, so a
            // rejection can roll the indexer back (F2). Serial decode and prefill write without the snapshot.
            let verify = single_slot && self.last_verify_meta.is_some() && (2..=DECODE_MOE_ROWS).contains(&rows);
            let (prev_ptr, verify_ptr): (*mut u8, *mut u8) = if verify {
                (prev_current.ptr().cast(), verify_cur.ptr().cast())
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut())
            };
            if fast_indexer() {
                unsafe {
                    // The projection scratch is the idx_q buffer: idle until index_select rewrites it later in this layer.
                    let proj: *mut u8 = if fast_idx_proj() && rows <= 8 { s.idx_q.ptr().cast() } else { std::ptr::null_mut() };
                    hy4::index_write_fast(
                        s.norm.ptr().cast(),
                        ix.token.ptr().cast(),
                        ix.token_norm.ptr().cast(),
                        ix.gate.ptr().cast(),
                        ix.value.ptr().cast(),
                        ix.key_norm.ptr().cast(),
                        ix.ape.ptr().cast(),
                        s.slots.ptr().cast(),
                        s.positions.ptr().cast(),
                        cs.ptr().cast(),
                        sn.ptr().cast(),
                        s.idx_cur.ptr().cast(),
                        current.ptr().cast(),
                        pool.ptr().cast(),
                        prev_ptr,
                        verify_ptr,
                        proj,
                        rows as i32,
                        h as i32,
                        self.state.capacity as i32,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                    // The indexer scores its rows in pieces of at most INDEX_BATCH_ROWS: `scores` and `idx_q` hold one piece. A piece reads
                    // its own rows of the query, the norm, the slots and the positions, and writes its own rows of the selection.
                    for (r0, n) in index_batches(rows, INDEX_BATCH_ROWS) {
                        hy4::index_select_fast(
                            s.b.ptr_at(r0 * qrank * 2).cast(),
                            ix.query.ptr().cast(),
                            s.norm.ptr_at(r0 * h * 2).cast(),
                            ix.head.ptr().cast(),
                            pool.ptr().cast(),
                            cs.ptr().cast(),
                            sn.ptr().cast(),
                            s.slots.ptr_at(r0 * 4).cast(),
                            s.positions.ptr_at(r0 * 4).cast(),
                            s.idx_q.ptr().cast(),
                            s.scores.ptr().cast(),
                            s.indices.ptr_at(r0 * SELECTION_STRIDE * 4).cast(),
                            s.meta.ptr_at(r0 * 2 * 4).cast(),
                            n as i32,
                            h as i32,
                            self.state.capacity as i32,
                            single_slot && fast_idx_score_tc() && rows >= 16,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
            } else {
                unsafe {
                    hy4::index_write(
                        s.norm.ptr().cast(),
                        ix.token.ptr().cast(),
                        ix.token_norm.ptr().cast(),
                        ix.gate.ptr().cast(),
                        ix.value.ptr().cast(),
                        ix.key_norm.ptr().cast(),
                        ix.ape.ptr().cast(),
                        s.slots.ptr().cast(),
                        s.positions.ptr().cast(),
                        cs.ptr().cast(),
                        sn.ptr().cast(),
                        current.ptr().cast(),
                        pool.ptr().cast(),
                        prev_ptr,
                        verify_ptr,
                        rows as i32,
                        h as i32,
                        self.state.capacity as i32,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                    for (r0, n) in index_batches(rows, INDEX_BATCH_ROWS) {
                        hy4::index_select(
                            s.b.ptr_at(r0 * qrank * 2).cast(),
                            ix.query.ptr().cast(),
                            s.norm.ptr_at(r0 * h * 2).cast(),
                            ix.head.ptr().cast(),
                            pool.ptr().cast(),
                            cs.ptr().cast(),
                            sn.ptr().cast(),
                            s.slots.ptr_at(r0 * 4).cast(),
                            s.positions.ptr_at(r0 * 4).cast(),
                            s.scores.ptr().cast(),
                            s.indices.ptr_at(r0 * SELECTION_STRIDE * 4).cast(),
                            s.meta.ptr_at(r0 * 2 * 4).cast(),
                            n as i32,
                            h as i32,
                            self.state.capacity as i32,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
            }
            if let Some(draft) = self.cfg.dfly.target_index_layers.iter().position(|&target| target == l) {
                let mut prev: isize = -1;
                for (&row, &slot) in anchor_rows.iter().zip(slots) {
                    let start = (prev + 1) as usize;
                    let w = row.saturating_sub(start) + 1;
                    let at = slot as usize * 5 + draft;
                    if w <= DECODE_MOE_ROWS {
                        for j in 0..w {
                            let src_row = start + j;
                            self.snapshots.indices[at]
                                .copy_from_at(
                                    j * SELECTION_STRIDE * 4,
                                    &s.indices,
                                    src_row * SELECTION_STRIDE * 4,
                                    SELECTION_STRIDE * 4,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                            self.snapshots.meta[at]
                                .copy_from_at(j * 2 * 4, &s.meta, src_row * 2 * 4, 2 * 4, &self.stream)
                                .map_err(|e| e.to_string())?;
                        }
                    }
                    prev = row as isize;
                }
            }
        }
        if let Some(draft) = external {
            let at = slots[0] as usize * 5 + draft;
            let ar = self.snapshots.active_row.get(slots[0] as usize).copied().unwrap_or(0);
            let idx_off = ar * SELECTION_STRIDE * 4;
            let meta_off = ar * 2 * 4;
            unsafe {
                hy4::extend_dfly(
                    self.snapshots.indices[at].ptr().cast::<u8>().add(idx_off).cast(),
                    self.snapshots.meta[at].ptr().cast::<u8>().add(meta_off).cast(),
                    s.indices.ptr().cast(),
                    s.meta.ptr().cast(),
                    s.positions.ptr().cast(),
                    rows as i32,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
            }
        }
        // The gate projection is independent of the indexer (it reads `s.norm` and writes `s.gate`, which is a subview of
        // the same pool slot as `s.b`). `s.b` holds the normalised `q_a` rows the indexer reads above, so the gate write
        // runs here, after `index_select` is done with `s.b` and before attention reads `s.gate` in `uvt_gate`.
        let overlap_gate = b300_overlap_enabled() && rows <= 64 && s.ws_aux.bytes() >= (32 << 20);
        if overlap_gate {
            gb_cuda::graph::fork(&self.stream, &self.stream_aux, &self.ev_fork).map_err(|e| e.to_string())?;
            w.gate.forward(&s.norm, &mut s.gate, rows, h, qwidth, false, &mut s.ws_aux, &self.stream_aux)?;
        } else {
            w.gate.forward(&s.norm, &mut s.gate, rows, h, qwidth, false, &mut s.ws, &self.stream)?;
        }
        let mut gate_joined = !overlap_gate;
        let (q4, bf, window): (*mut u8, *mut u8, i32) = match &mut self.state.layers[l] {
            LayerState::Sparse { kv, .. } => (kv.ptr().cast(), std::ptr::null_mut(), 0),
            LayerState::Swa { kv } => (std::ptr::null_mut(), kv.ptr().cast(), self.cfg.sliding_window as i32),
        };
        // SWA layers index a ring of window + chunk slots (F1). Full-cap sparse layers index the position directly.
        let ring_stride: i32 = if window > 0 {
            swa_ring_stride(self.cfg.sliding_window, self.state.chunk) as i32
        } else {
            self.state.capacity as i32
        };
        unsafe {
            hy4::kv_write(
                s.kv.ptr().cast(),
                w.kv_norm.ptr().cast(),
                cs.ptr().cast(),
                sn.ptr().cast(),
                s.slots.ptr().cast(),
                s.positions.ptr().cast(),
                q4,
                bf,
                rows as i32,
                self.state.capacity as i32,
                window,
                ring_stride,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
            let (sel, meta): (*const u8, *const u8) =
                if sparse { (s.indices.ptr().cast(), s.meta.ptr().cast()) } else { (std::ptr::null(), std::ptr::null()) };
            // G3.2: SWA layers take the shared-latent flash kernel; sparse layers keep the scalar hy4_mla_attn_kernel.
            let flash_ok = fast_mla_flash()
                && swa_flash_eligible(
                    q4.is_null(),
                    sel.is_null(),
                    w.heads,
                    window.max(0) as usize,
                    ring_stride.max(0) as usize,
                    rows,
                );
            if fast_mla() && rows >= 16 {
                // `mla_ql` holds MLA_INNER_ROWS fp16 rows when the fp16 prefill ql predicate holds (`rows >= 16`,
                // heads % 32 == 0, sm_80+): half the row width of an fp32 `mla_ql`. On pre-sm_80 or non-multiple-of-32
                // heads the producer writes fp32 rows, so the inner chunk is capped at MLA_INNER_ROWS / 2 (1024).
                let q16_capable =
                    w.heads > 0 && w.heads % 32 == 0 && gb_cuda::rt::compute_capability().is_some_and(|(major, _)| major >= 8);
                let inner_rows = if q16_capable { MLA_INNER_ROWS } else { MLA_INNER_ROWS / 2 };
                for chunk_start in (0..rows).step_by(inner_rows) {
                    let chunk_rows = (rows - chunk_start).min(inner_rows);
                    let q_off = chunk_start * w.heads * 256 * 2;
                    let gate_off = chunk_start * w.heads * 256 * 2;
                    let attn_off = chunk_start * w.heads * 256 * 2;
                    let slot_off = chunk_start * 4;
                    let pos_off = chunk_start * 4;
                    let sel_off = chunk_start * SELECTION_STRIDE * 4;
                    let meta_off = chunk_start * 2 * 4;
                    let sel_ptr: *const u8 =
                        if sparse { s.indices.ptr().cast::<u8>().add(sel_off).cast() } else { std::ptr::null() };
                    let meta_ptr: *const u8 =
                        if sparse { s.meta.ptr().cast::<u8>().add(meta_off).cast() } else { std::ptr::null() };
                    hy4::mla_uk(
                        s.q.ptr().cast::<u8>().add(q_off).cast(),
                        w.uk.ptr().cast(),
                        s.mla_ql.ptr().cast(),
                        chunk_rows as i32,
                        w.heads as i32,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                    if flash_ok {
                        let swa = if fast_swa_wmma() { hy4::mla_swa_flash_wmma } else { hy4::mla_swa_flash };
                        swa(
                            s.q.ptr().cast::<u8>().add(q_off).cast(),
                            s.mla_ql.ptr().cast(),
                            w.sinks.ptr().cast(),
                            cs.ptr().cast(),
                            sn.ptr().cast(),
                            s.slots.ptr().cast::<u8>().add(slot_off).cast(),
                            s.positions.ptr().cast::<u8>().add(pos_off).cast(),
                            bf,
                            s.mla_ov.ptr().cast(),
                            chunk_rows as i32,
                            w.heads as i32,
                            window,
                            ring_stride,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                    } else if sparse && fast_mla_sparse_flash() {
                        let s0 = slots.first().copied().unwrap_or(-1);
                        let single_slot_attn = s0 >= 0 && slots.iter().all(|&sl| sl == s0);
                        let nkv =
                            if single_slot_attn && min_pos >= 0 { (min_pos as usize + rows).min(self.state.capacity) } else { 0 };
                        let use_f16kv = single_slot_attn
                            && fast_mla_sparse_v2()
                            && chunk_rows >= 256
                            && nkv > 0
                            && (w.heads % 32 == 0)
                            && s.ws.bytes() >= nkv * 576 * 2
                            && !gb_cuda::rt::device_is_integrated()
                            && matches!(gb_cuda::rt::compute_capability(), Some((10, 0 | 3)));
                        if use_f16kv {
                            hy4::mla_sparse_flash_v3_f16kv(
                                s.q.ptr().cast::<u8>().add(q_off).cast(),
                                s.mla_ql.ptr().cast(),
                                w.sinks.ptr().cast(),
                                cs.ptr().cast(),
                                sn.ptr().cast(),
                                s.positions.ptr().cast::<u8>().add(pos_off).cast(),
                                q4,
                                sel_ptr,
                                meta_ptr,
                                s.mla_ov.ptr().cast(),
                                s.ws.ptr().cast(),
                                chunk_rows as i32,
                                w.heads as i32,
                                self.state.capacity as i32,
                                SELECTION_STRIDE as i32,
                                s0,
                                nkv as i32,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        } else {
                            // Wave 4: the 16-head shared-latent sparse flash (one dequant per key per block, not per head). Wave 6 runs
                            // its <= 48 KiB static-smem variant.
                            let sparse_flash =
                                if fast_mla_sparse_v2() { hy4::mla_sparse_flash_v2 } else { hy4::mla_sparse_flash };
                            sparse_flash(
                                s.q.ptr().cast::<u8>().add(q_off).cast(),
                                s.mla_ql.ptr().cast(),
                                w.sinks.ptr().cast(),
                                cs.ptr().cast(),
                                sn.ptr().cast(),
                                s.slots.ptr().cast::<u8>().add(slot_off).cast(),
                                s.positions.ptr().cast::<u8>().add(pos_off).cast(),
                                q4,
                                sel_ptr,
                                meta_ptr,
                                s.mla_ov.ptr().cast(),
                                std::ptr::null_mut(),
                                chunk_rows as i32,
                                w.heads as i32,
                                self.state.capacity as i32,
                                SELECTION_STRIDE as i32,
                                1,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                    } else {
                        hy4::mla_attn(
                            s.q.ptr().cast::<u8>().add(q_off).cast(),
                            s.mla_ql.ptr().cast(),
                            w.sinks.ptr().cast(),
                            cs.ptr().cast(),
                            sn.ptr().cast(),
                            s.slots.ptr().cast::<u8>().add(slot_off).cast(),
                            s.positions.ptr().cast::<u8>().add(pos_off).cast(),
                            q4,
                            bf,
                            sel_ptr,
                            meta_ptr,
                            s.mla_ov.ptr().cast(),
                            chunk_rows as i32,
                            w.heads as i32,
                            self.state.capacity as i32,
                            window,
                            SELECTION_STRIDE as i32,
                            ring_stride,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    if !gate_joined {
                        gb_cuda::graph::join(&self.stream, &self.stream_aux, &self.ev_join).map_err(|e| e.to_string())?;
                        gate_joined = true;
                    }
                    hy4::mla_uvt_gate_fast(
                        s.mla_ov.ptr().cast(),
                        w.uvt.ptr().cast(),
                        s.gate.ptr().cast::<u8>().add(gate_off).cast(),
                        s.positions.ptr().cast::<u8>().add(pos_off).cast(),
                        s.attn.ptr().cast::<u8>().add(attn_off).cast(),
                        chunk_rows as i32,
                        w.heads as i32,
                        s.mla_ql.ptr().cast(),
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                }
            } else if fast_mla() && fast_mla_sparse_flash() && mla_split_decode_eligible(sparse, rows, min_pos) {
                // Wave 4 decode: uk, then the sparse flash split 8 ways over the keys (so 16 blocks cover the 48 SMs), a merge,
                // then uvt and the gate. Same chain as the chunk path above, with a single chunk of `rows` rows.
                hy4::mla_decode_uk(
                    s.q.ptr().cast(),
                    w.uk.ptr().cast(),
                    s.mla_ql.ptr().cast(),
                    rows as i32,
                    w.heads as i32,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
                let sparse_flash = if fast_mla_sparse_v2() { hy4::mla_sparse_flash_v2 } else { hy4::mla_sparse_flash };
                sparse_flash(
                    s.q.ptr().cast(),
                    s.mla_ql.ptr().cast(),
                    w.sinks.ptr().cast(),
                    cs.ptr().cast(),
                    sn.ptr().cast(),
                    s.slots.ptr().cast(),
                    s.positions.ptr().cast(),
                    q4,
                    sel,
                    meta,
                    s.mla_ov.ptr().cast(),
                    s.mla_split.ptr().cast(),
                    rows as i32,
                    w.heads as i32,
                    self.state.capacity as i32,
                    SELECTION_STRIDE as i32,
                    sparse_decode_split(),
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
                if !gate_joined {
                    gb_cuda::graph::join(&self.stream, &self.stream_aux, &self.ev_join).map_err(|e| e.to_string())?;
                    gate_joined = true;
                }
                hy4::mla_uvt_gate(
                    s.mla_ov.ptr().cast(),
                    w.uvt.ptr().cast(),
                    s.gate.ptr().cast(),
                    s.positions.ptr().cast(),
                    s.attn.ptr().cast(),
                    rows as i32,
                    w.heads as i32,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
            } else if rows <= MLA_DECODE_MAX_ROWS {
                // 0-ULP bit-exact multi-row decode (rows 1..=8). Every row takes the SAME path at every row count, so
                // serial rows = 1 and verify rows = 2..8 agree 0-ULP per row (drafted == serial, 5/5 EXACT_MATCH).
                hy4::mla_decode_uk(
                    s.q.ptr().cast(),
                    w.uk.ptr().cast(),
                    s.mla_ql.ptr().cast(),
                    rows as i32,
                    w.heads as i32,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
                // Wave 16 SWA decode: one CTA owns (row, 16-head group) of the <= 48 KiB static-smem WMMA flash
                // (hy4_mla_swa_flash_wmma_kernel, grid = rows x heads/16, non-split). Compared with the per-(row, head)
                // scalar hy4_mla_decode_attn_kernel (grid = rows x heads: 256-512 CTAs re-reading the same 295 KB SWA
                // ring and running a scalar 576-dot + 8 __syncthreads per 8-key tile), the 16-head block stages each
                // 16-key tile ONCE for 16 heads on Tensor Cores: 16-32x less ring traffic and 8x fewer CTAs. Each row
                // is its own blockIdx.x and the kernel's arithmetic depends only on that row's pos/slot, never on
                // `rows`, so rows = 1 and rows = 2..8 are bit-identical per row.
                let swa_wmma_ok = fast_mla_flash()
                    && swa_flash_eligible(
                        q4.is_null(),
                        sel.is_null(),
                        w.heads,
                        window.max(0) as usize,
                        ring_stride.max(0) as usize,
                        rows,
                    )
                    && !bf.is_null()
                    && (bf as usize) % 16 == 0;
                if swa_wmma_ok {
                    // Wave 24: constant-nsplit SWA decode split (grid = rows x heads/16 x SWA_DECODE_SPLIT, then the
                    // sparse merge). `SWA_DECODE_SPLIT` is a compile-time constant, never a function of rows or nkeys,
                    // and each row's split range comes from its own pos, so rows = 1 and rows = 2..8 stay bit-identical
                    // per row at every position. `mla_split` holds MLA_SPLIT_MAX_ROWS x heads x MLA_SPLITS partials.
                    hy4::mla_swa_flash_wmma_split(
                        s.q.ptr().cast(),
                        s.mla_ql.ptr().cast(),
                        w.sinks.ptr().cast(),
                        cs.ptr().cast(),
                        sn.ptr().cast(),
                        s.slots.ptr().cast(),
                        s.positions.ptr().cast(),
                        bf,
                        s.mla_ov.ptr().cast(),
                        s.mla_split.ptr().cast(),
                        rows as i32,
                        w.heads as i32,
                        window,
                        ring_stride,
                        swa_decode_split(),
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                    // Rows 1..=8: gb_hy4_mla_uvt_gate dispatches the 4-column uint2-load decode gate kernel
                    // (hy4_mla_uvt_gate_decode_kernel<ROWS>, 8 K-splits, fixed left-to-right merge).
                    if !gate_joined {
                        gb_cuda::graph::join(&self.stream, &self.stream_aux, &self.ev_join).map_err(|e| e.to_string())?;
                        gate_joined = true;
                    }
                    hy4::mla_uvt_gate(
                        s.mla_ov.ptr().cast(),
                        w.uvt.ptr().cast(),
                        s.gate.ptr().cast(),
                        s.positions.ptr().cast(),
                        s.attn.ptr().cast(),
                        rows as i32,
                        w.heads as i32,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                } else {
                    // Fallback decode chain (e.g. an SWA window past the WMMA kernel's 512-key smem limit): shared-KV
                    // scalar attention into fp32 o_out/gnorm, then the 4-column uint2-load decode uvt projection.
                    hy4::mla_decode_attn(
                        s.q.ptr().cast(),
                        s.mla_ql.ptr().cast(),
                        w.sinks.ptr().cast(),
                        cs.ptr().cast(),
                        sn.ptr().cast(),
                        s.slots.ptr().cast(),
                        s.positions.ptr().cast(),
                        q4,
                        bf,
                        sel,
                        meta,
                        s.mla_ql.ptr().cast(),
                        s.mla_gnorm.ptr().cast(),
                        rows as i32,
                        w.heads as i32,
                        self.state.capacity as i32,
                        window,
                        SELECTION_STRIDE as i32,
                        ring_stride,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                    if !gate_joined {
                        gb_cuda::graph::join(&self.stream, &self.stream_aux, &self.ev_join).map_err(|e| e.to_string())?;
                        gate_joined = true;
                    }
                    hy4::mla_decode_uvt_fast(
                        s.mla_ql.ptr().cast(),
                        w.uvt.ptr().cast(),
                        s.gate.ptr().cast(),
                        s.positions.ptr().cast(),
                        s.mla_gnorm.ptr().cast(),
                        s.attn.ptr().cast(),
                        rows as i32,
                        w.heads as i32,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                }
            } else {
                if !gate_joined {
                    gb_cuda::graph::join(&self.stream, &self.stream_aux, &self.ev_join).map_err(|e| e.to_string())?;
                    gate_joined = true;
                }
                hy4::mla(
                    s.q.ptr().cast(),
                    w.uk.ptr().cast(),
                    w.uvt.ptr().cast(),
                    s.gate.ptr().cast(),
                    w.sinks.ptr().cast(),
                    cs.ptr().cast(),
                    sn.ptr().cast(),
                    s.slots.ptr().cast(),
                    s.positions.ptr().cast(),
                    q4,
                    bf,
                    sel,
                    meta,
                    s.attn.ptr().cast(),
                    rows as i32,
                    w.heads as i32,
                    self.state.capacity as i32,
                    window,
                    SELECTION_STRIDE as i32,
                    ring_stride,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
            }
        }
        if !gate_joined {
            gb_cuda::graph::join(&self.stream, &self.stream_aux, &self.ev_join).map_err(|e| e.to_string())?;
        }
        if external.is_none() {
            if let Some(tp) = self.tp.as_ref() {
                w.o.forward(&s.attn, &mut s.f32a, rows, qwidth, h, true, &mut s.ws, &self.stream)?;
                tp.allreduce_sum_f32_to_f16(&mut s.f32a, &mut s.b, rows * h, &self.stream)
                    .map_err(|e| format!("hy4 tp attn o_proj allreduce: {e}"))?;
            } else {
                w.o.forward(&s.attn, &mut s.b, rows, qwidth, h, false, &mut s.ws, &self.stream)?;
            }
        } else {
            w.o.forward(&s.attn, &mut s.b, rows, qwidth, h, false, &mut s.ws, &self.stream)?;
        }
        unsafe {
            hy4::rmsnorm(s.b.ptr().cast(), w.post_norm.ptr().cast(), s.a.ptr().cast(), rows as i32, h as i32, 1e-5, &self.stream)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// The host half of an Engram table: normalise its joined rows and queue their copy into the window's engram buffer, on the stream before
    /// the segment that reads it. Never captured.
    fn engram_upload(&mut self, w: &super::device::EngramWeights, gathered: &[u16]) -> Result<(), String> {
        let normalised = super::engram::normalise_engram_bf16(gathered, &w.lookup_norms);
        self.scratch.stage.upload(&mut self.scratch.engram, &normalised, &self.stream).map_err(|e| e.to_string())
    }

    /// The device half of an Engram table: its two projections and the epilogue into the layer's input, from the staged rows (the legacy
    /// kernel otherwise).
    fn engram_gpu(&mut self, w: &super::device::EngramWeights, rows: usize) -> Result<(), String> {
        if fast_engram() {
            gb_cuda::bf16_linear::forward_gemv(
                &self.scratch.engram,
                &w.key,
                &mut self.scratch.eng_k,
                rows,
                1536,
                4 * self.cfg.hidden,
                true,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
            gb_cuda::bf16_linear::forward_gemv(
                &self.scratch.engram,
                &w.value,
                &mut self.scratch.eng_v,
                rows,
                1536,
                self.cfg.hidden,
                true,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
            unsafe {
                hy4::engram_epilogue(
                    self.scratch.streams.ptr().cast(),
                    self.scratch.eng_k.ptr().cast(),
                    self.scratch.eng_v.ptr().cast(),
                    w.key_bias.ptr().cast(),
                    w.value_bias.ptr().cast(),
                    w.norm_key.ptr().cast(),
                    w.norm_query.ptr().cast(),
                    w.pre.ptr().cast(),
                    w.per.ptr().cast(),
                    self.scratch.alive.ptr().cast(),
                    rows as i32,
                    self.cfg.hidden as i32,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
            }
        } else {
            unsafe {
                hy4::engram(
                    self.scratch.streams.ptr().cast(),
                    self.scratch.engram.ptr().cast(),
                    w.key.ptr().cast(),
                    w.key_bias.ptr().cast(),
                    w.value.ptr().cast(),
                    w.value_bias.ptr().cast(),
                    w.norm_key.ptr().cast(),
                    w.norm_query.ptr().cast(),
                    w.pre.ptr().cast(),
                    w.per.ptr().cast(),
                    self.scratch.alive.ptr().cast(),
                    rows as i32,
                    self.cfg.hidden as i32,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    pub fn forward(
        &mut self,
        reqs: &[ForwardRow<'_>],
        candidates: usize,
        commit_prefill: bool,
    ) -> Result<Vec<Vec<RowOutput>>, String> {
        self.forward_ext(reqs, candidates, commit_prefill, true)
    }

    pub fn forward_ext(
        &mut self,
        reqs: &[ForwardRow<'_>],
        candidates: usize,
        commit_prefill: bool,
        need_output: bool,
    ) -> Result<Vec<Vec<RowOutput>>, String> {
        self.forward_ext_with_next(reqs, candidates, commit_prefill, need_output, None)
    }

    /// `forward_ext` with the next prefill chunk's tokens: when `commit_prefill` and the call is a single request,
    /// the next chunk's Engram admission starts now, while this chunk runs, and the next chunk's forward reuses it.
    pub fn forward_ext_with_next(
        &mut self,
        reqs: &[ForwardRow<'_>],
        candidates: usize,
        commit_prefill: bool,
        need_output: bool,
        next_tokens: Option<&[u32]>,
    ) -> Result<Vec<Vec<RowOutput>>, String> {
        self.last_verify_meta = None;
        let rows: usize = reqs.iter().map(|r| r.tokens.len()).sum();
        let chunk = self.scratch.chunk;
        if rows == 0 || rows > chunk || reqs.is_empty() {
            return Err(format!("HY4 forward needs 1..={chunk} rows, got {rows}"));
        }
        if !(1..=64).contains(&candidates) {
            return Err("HY4 candidates must be in 1..=64".into());
        }
        let mut ids = Vec::with_capacity(rows);
        let mut positions = Vec::with_capacity(rows);
        let mut slots = Vec::with_capacity(rows);
        let mut anchors = Vec::with_capacity(reqs.len());
        for r in reqs {
            if r.tokens.is_empty() || r.slot >= self.histories.len() {
                return Err("invalid HY4 forward request".into());
            }
            let first = r.first_position as usize;
            if first + r.tokens.len() > self.state.capacity {
                return Err(format!("HY4 position {} exceeds capacity {}", first + r.tokens.len(), self.state.capacity));
            }
            for (j, &token) in r.tokens.iter().enumerate() {
                ids.push(token as i32);
                positions.push((first + j) as i32);
                slots.push(r.slot as i32);
            }
            anchors.push(ids.len() - 1);
        }
        // A speculative verify records its slot, first position and row count for commit() to roll back from.
        if !commit_prefill && reqs.len() == 1 && (2..=DECODE_MOE_ROWS).contains(&rows) {
            self.last_verify_meta = Some((reqs[0].slot, reqs[0].first_position as usize, rows));
        }
        // Every forward says how many drafts each of its slots verifies, so the commit that follows settles the accept estimate.
        self.accept.clear_pending();
        for r in reqs {
            self.accept.set_pending(r.slot, if commit_prefill { 0 } else { speculative_drafts(r.tokens.len()) });
        }
        let tel = profile_telemetry();
        // Token-derived L01/L11/L21/L31 gathers start before Embed and L00. The tail-only hash reads each history in place:
        // cloning it on every forward was O(context) per decode token (B3).
        let mut row_lists = vec![Vec::new(); 4];
        for r in reqs {
            for j in 0..r.tokens.len() {
                for table in 0..4 {
                    let layer = self.cfg.engram.zero_based_layers()[table];
                    let lookup = &self.weights.layers[layer].engram.as_ref().unwrap().lookup;
                    row_lists[table].extend(super::engram::ngram_rows_tail(
                        &self.cfg.engram,
                        table,
                        lookup,
                        &self.histories[r.slot],
                        r.tokens,
                        j,
                    )?);
                }
            }
        }
        let use_gpu_engram = self.engram.has_gpu();
        let t_submit = tel.then(Instant::now);
        let mut prefetch: Option<StagedPrefetch> = if use_gpu_engram {
            self.next_prefetch = None;
            let per_table = rows * 16;
            let mut flat_ids = Vec::with_capacity(4 * per_table);
            for list in &row_lists {
                flat_ids.extend(list.iter().map(|&idx| idx as u32));
            }
            self.scratch.stage.upload(&mut self.scratch.engram_row_ids, &flat_ids, &self.stream).map_err(|e| e.to_string())?;
            None
        } else {
            let reuse = match self.next_prefetch.take() {
                Some((slot, pos, len, p))
                    if commit_prefill
                        && reqs.len() == 1
                        && slot == reqs[0].slot
                        && pos == reqs[0].first_position
                        && len == rows
                        && p.matches(&row_lists) =>
                {
                    Some(p)
                }
                _ => None,
            };
            let p = match reuse {
                Some(p) => p,
                None => self.engram.start_staged_prefetch(row_lists)?,
            };
            // Pipelining: start the next prefill chunk's Engram admission now, so its reads overlap this chunk's layers.
            if commit_prefill && reqs.len() == 1 {
                if let Some(next) = next_tokens.filter(|n| !n.is_empty()) {
                    let r = &reqs[0];
                    let mut next_lists = vec![Vec::new(); 4];
                    for j in 0..next.len() {
                        for table in 0..4 {
                            let layer = self.cfg.engram.zero_based_layers()[table];
                            let lookup = &self.weights.layers[layer].engram.as_ref().unwrap().lookup;
                            next_lists[table].extend(super::engram::ngram_rows_from_parts(
                                &self.cfg.engram,
                                table,
                                lookup,
                                &self.histories[r.slot],
                                r.tokens,
                                next,
                                j,
                            )?);
                        }
                    }
                    let np = self.engram.start_staged_prefetch(next_lists)?;
                    self.next_prefetch = Some((r.slot, r.first_position + r.tokens.len() as u64, next.len(), np));
                }
            }
            Some(p)
        };
        let submit_us = t_submit.map_or(0, |t| t.elapsed().as_micros());
        // Every per-window input is uploaded before the first segment: a graph replay reads these buffers and nothing from the host.
        self.scratch.stage.upload(&mut self.scratch.ids, &ids, &self.stream).map_err(|e| e.to_string())?;
        self.scratch.stage.upload(&mut self.scratch.slots, &slots, &self.stream).map_err(|e| e.to_string())?;
        self.scratch.stage.upload(&mut self.scratch.positions, &positions, &self.stream).map_err(|e| e.to_string())?;
        self.scratch.stage.upload(&mut self.scratch.alive, &vec![1i32; rows], &self.stream).map_err(|e| e.to_string())?;
        // Smallest position of the batch: the decode split gate (`mla_split_decode_eligible`) reads it, and so does the window's key.
        let min_pos = positions.iter().copied().min().unwrap_or(0);
        let key = self.graph_key_of(reqs, rows, candidates, commit_prefill, need_output, min_pos);
        let mut win = Window {
            rows,
            anchors: anchors.as_slice(),
            slots: slots.as_slice(),
            min_pos,
            head: graphs::head_of(commit_prefill, need_output, reqs.len()),
            candidates,
            engram_layers: self.cfg.engram.zero_based_layers(),
            tel,
            submit_us,
            expert_counts: Vec::new(),
            prof: stage_prof_enabled().then(StageProf::default),
        };
        let t_fwd = win.prof.is_some().then(Instant::now);
        self.run_segments(&mut prefetch, &mut win, key)?;
        if let (Some(t0), Some(pr)) = (t_fwd, win.prof.as_ref()) {
            let _ = self.stream.sync();
            let tot = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[hy4_prof] rows={} reqs={} total={:.2}ms | eng_host={:.2} eng_gpu={:.2} ihc={:.2} attn={:.2} dense0={:.2} shared={:.2} lat_rt={:.2} moe={:.2} lat_up={:.2} tail={:.2}",
                win.rows, reqs.len(), tot,
                pr.engram_host_us / 1e3, pr.engram_gpu_us / 1e3, pr.ihc_us / 1e3, pr.attn_us / 1e3,
                pr.dense0_us / 1e3, pr.shared_us / 1e3, pr.lat_route_us / 1e3, pr.moe_us / 1e3,
                pr.lat_up_comb_us / 1e3, pr.tail_us / 1e3
            );
        }
        self.graphs.note_forward();
        if tel && !win.expert_counts.is_empty() {
            eprintln!("{}", verify_experts_event(rows, &win.expert_counts));
        }
        self.finish_forward(&win, reqs, commit_prefill)
    }

    /// The graph key of this forward, or `None` when it runs eagerly: graphs off, telemetry or the NaN trace on (their syncs sit in the layer
    /// loop), or a window the cache does not graph (`graphs::window_key`).
    fn graph_key_of(
        &self,
        reqs: &[ForwardRow<'_>],
        rows: usize,
        candidates: usize,
        commit_prefill: bool,
        need_output: bool,
        min_pos: i32,
    ) -> Option<GraphKey> {
        if !self.graphs.enabled() || profile_telemetry() || stage_prof_enabled() || trace_nan() {
            return None;
        }
        graphs::window_key(rows, reqs.first()?.slot, reqs.len(), commit_prefill, need_output, candidates, min_pos)
    }

    /// Runs the segments of one forward in order: each segment's host boundary, then its launches, eager or through the graph cache.
    /// When Engram tables are GPU-resident, there are zero host joins so all 42 layers collapse into ONE unified CUDA graph!
    fn run_segments(
        &mut self,
        prefetch: &mut Option<StagedPrefetch>,
        win: &mut Window<'_>,
        key: Option<GraphKey>,
    ) -> Result<(), String> {
        let plan = if prefetch.is_none() {
            graphs::plan(&[], self.cfg.layers)
        } else {
            graphs::plan(&win.engram_layers, self.cfg.layers)
        };
        let drive = match key {
            None => Drive::Eager,
            Some(k) => match self.graphs.sighting(k) {
                Mode::Eager => Drive::Eager,
                Mode::Capture => Drive::Capture(k),
                Mode::Replay => Drive::Replay(k),
            },
        };
        let started = Instant::now();
        if let Drive::Capture(_) = drive {
            self.graphs.make_room(&self.stream)?;
        }
        let mut built: Vec<Graph> = Vec::with_capacity(plan.len());
        match self.run_plan(&plan, prefetch, win, drive, &mut built) {
            Ok(true) => {
                if let Drive::Capture(k) = drive {
                    self.graphs.install(k, built, started.elapsed().as_secs_f64() * 1e3);
                }
                Ok(())
            }
            Ok(false) => Ok(()),
            Err(e) => {
                // graphs built so far may still be running: drain the stream before they are dropped (an eager window has none)
                if !built.is_empty() {
                    let _ = self.stream.sync();
                }
                Err(e)
            }
        }
    }

    /// The segments of one forward, in order. Returns whether every segment was captured (only a capture window can be). A replay the
    /// runtime refuses without a sticky fault demotes the shape: the stream drains, the shape runs eagerly from now on, and this segment and
    /// the rest run eagerly (the segments before it ran as replayed, so each segment runs exactly once). A capture whose first launch is
    /// refused is refused the same way.
    fn run_plan(
        &mut self,
        plan: &[Segment],
        prefetch: &mut Option<StagedPrefetch>,
        win: &mut Window<'_>,
        drive: Drive,
        built: &mut Vec<Graph>,
    ) -> Result<bool, String> {
        let mut capture = match drive {
            Drive::Capture(key) => Some(key),
            _ => None,
        };
        let mut replay = match drive {
            Drive::Replay(key) => Some(key),
            _ => None,
        };
        for (k, seg) in plan.iter().enumerate() {
            self.boundary(seg, prefetch, win)?;
            if let Some(key) = replay {
                match self.graphs.launch(key, k, &self.stream) {
                    Ok(()) => continue,
                    Err(fault) if fault.is_fatal() => {
                        return Err(format!("HY4 graph replay of segment {k} hit a device fault: {fault}"))
                    }
                    Err(fault) => {
                        // the launch never ran: the segments before it did, this one and the rest run eagerly
                        self.graphs.demote(key, format!("the replay of segment {k} did not run: {fault}"), &self.stream)?;
                        replay = None;
                    }
                }
            }
            if let Some(key) = capture {
                match self.capture_segment(seg, win) {
                    Ok(graph) => match graph.launch(&self.stream) {
                        Ok(()) => {
                            built.push(graph);
                            continue;
                        }
                        Err(e) if e.is_fatal() => return Err(format!("HY4 graph of segment {k} hit a device fault: {e}")),
                        Err(e) => {
                            // the captured graph never ran; the segments captured before it did, so they drain before they are dropped
                            self.stream.sync().map_err(|e| e.to_string())?;
                            built.clear();
                            self.graphs.refuse(key, format!("the first launch of segment {k} was refused: {e}"));
                            capture = None;
                        }
                    },
                    Err(e) => {
                        if let Some(fatal) = e.fatal() {
                            return Err(format!("HY4 graph capture of segment {k} hit a device fault: {fatal}"));
                        }
                        let why = match &e {
                            CaptureError::Refused(c) => format!("the runtime refused the capture of segment {k}: {c}"),
                            CaptureError::Closure(m) => format!("segment {k} did not capture: {m}"),
                        };
                        // the refused capture ran nothing; the segments captured so far are drained before they are dropped
                        self.stream.sync().map_err(|e| e.to_string())?;
                        built.clear();
                        self.graphs.refuse(key, why);
                        capture = None;
                    }
                }
            }
            self.segment_gpu(seg, win)?;
        }
        Ok(capture.is_some())
    }

    /// The host work before segment `seg`: join its Engram table and queue the copy of the normalised rows. The join is per table, right before
    /// its Engram layer: its reads sit behind the earlier tables' reads on each FIFO worker, so the wait never covers another table's reads.
    /// Never captured.
    fn boundary(&mut self, seg: &Segment, prefetch: &mut Option<StagedPrefetch>, win: &mut Window<'_>) -> Result<(), String> {
        let Some(table) = seg.join else { return Ok(()) };
        let Some(pf) = prefetch.as_mut() else { return Ok(()) };
        let layer = seg.layers.start;
        let lw: *const LayerWeights = &self.weights.layers[layer];
        let lw = unsafe { &*lw };
        let t_join = (win.tel || win.prof.is_some()).then(Instant::now);
        let values = pf.join_table(table)?;
        if win.tel {
            if let Some(t) = t_join {
                eprintln!("{}", engram_gather_event(layer, win.rows, win.submit_us, t.elapsed().as_micros()));
            }
        }
        let r = self.engram_upload(lw.engram.as_ref().unwrap(), &values);
        if let (Some(pr), Some(t)) = (win.prof.as_mut(), t_join) {
            let _ = self.stream.sync();
            pr.engram_host_us += t.elapsed().as_secs_f64() * 1e6;
        }
        r
    }

    /// The GPU launches of one segment: embed and the stream init (the first segment), its layers, and the tail (the last segment).
    fn segment_gpu(&mut self, seg: &Segment, win: &mut Window<'_>) -> Result<(), String> {
        if seg.embed {
            unsafe {
                gb_cuda::glue::embed(
                    self.weights.embed.ptr(),
                    self.scratch.ids.ptr(),
                    self.scratch.embedded.ptr(),
                    win.rows,
                    self.cfg.hidden,
                    self.cfg.vocab,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
                hy4::init_streams(
                    self.scratch.embedded.ptr().cast(),
                    self.scratch.streams.ptr().cast(),
                    win.rows as i32,
                    self.cfg.hidden as i32,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
            }
        }
        let layers = seg.layers.clone();
        let mut mixed = false;
        for l in layers.clone() {
            let next = if l + 1 < layers.end { Some(l + 1) } else { None };
            mixed = self.layer_gpu(l, win, mixed, next)?;
        }
        if seg.tail {
            let t0 = if win.prof.is_some() {
                let _ = self.stream.sync();
                Some(Instant::now())
            } else {
                None
            };
            self.tail_gpu(win)?;
            if let (Some(pr), Some(t)) = (win.prof.as_mut(), t0) {
                let _ = self.stream.sync();
                pr.tail_us += t.elapsed().as_secs_f64() * 1e6;
            }
        }
        Ok(())
    }

    /// Captures one segment's launches on the capture stream (see [`Hy4Model::capture_with`]).
    fn capture_segment(&mut self, seg: &Segment, win: &mut Window<'_>) -> Result<Graph, CaptureError<String>> {
        self.capture_with(|m| m.segment_gpu(seg, win))
    }

    /// Captures what `launches` enqueues on the model's stream: a capture records the launches and runs nothing. The model's stream trades
    /// places with the capture stream for the capture, and is put back either way.
    fn capture_with(&mut self, launches: impl FnOnce(&mut Self) -> Result<(), String>) -> Result<Graph, CaptureError<String>> {
        let Some(mut cap) = self.graphs.take_capture_stream() else {
            return Err(CaptureError::Closure("the capture stream was not put back after the last capture".to_string()));
        };
        std::mem::swap(&mut self.stream, &mut cap);
        let out = match Graph::begin(&self.stream) {
            Ok(capture) => {
                let ran = launches(self);
                capture.finish(ran)
            }
            Err(e) => Err(CaptureError::Refused(e)),
        };
        std::mem::swap(&mut self.stream, &mut cap);
        self.graphs.put_capture_stream(cap);
        out
    }

    /// One layer's GPU work, from `segment_gpu`. An Engram layer's projections run first (the boundary before this segment staged its rows);
    /// then the layer's attention and feed-forward, the same launches as before the segments. `mixed` is true when the
    /// previous layer fused its tail accumulate into this layer's `attn_hc` mix (its `norm` is already written); returns
    /// whether this layer did the same for `next`.
    fn layer_gpu(&mut self, l: usize, win: &mut Window<'_>, mixed: bool, next: Option<usize>) -> Result<bool, String> {
        let layer: *const LayerWeights = &self.weights.layers[l];
        let layer = unsafe { &*layer };
        let rows = win.rows;
        let tel = win.tel;
        let anchors = win.anchors;
        let slots = win.slots;
        let min_pos = win.min_pos;
        debug_assert!(!mixed || engram_table_at_layer(&win.engram_layers, l).is_none());
        let prof_on = win.prof.is_some();
        if let Some(table_idx) = engram_table_at_layer(&win.engram_layers, l) {
            let t0 = if prof_on {
                let _ = self.stream.sync();
                Some(Instant::now())
            } else {
                None
            };
            let ew = layer.engram.as_ref().unwrap();
            if let Some(gt) = self.engram.gpu_table(table_idx) {
                let ids_off = table_idx * rows * 16 * 4;
                unsafe {
                    hy4::engram_gather_norm(
                        gt.q.ptr().cast(),
                        gt.scale.ptr().cast(),
                        gt.scale_is_f32,
                        ew.lookup_norms_dev.ptr().cast(),
                        self.scratch.engram_row_ids.ptr_at(ids_off).cast(),
                        self.scratch.engram.ptr().cast(),
                        rows as i32,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            self.engram_gpu(ew, rows)?;
            if let (Some(pr), Some(t)) = (win.prof.as_mut(), t0) {
                let _ = self.stream.sync();
                pr.engram_gpu_us += t.elapsed().as_secs_f64() * 1e6;
            }
        }
        if !mixed {
            let t0 = if prof_on {
                let _ = self.stream.sync();
                Some(Instant::now())
            } else {
                None
            };
            unsafe {
                ihc_mix_step(
                    self.scratch.streams.ptr().cast(),
                    &layer.attn_hc,
                    self.scratch.norm.ptr().cast(),
                    self.scratch.post.ptr().cast(),
                    self.scratch.ihc_part.ptr().cast(),
                    rows,
                    self.cfg.hidden,
                    &self.stream,
                )?;
            }
            if let (Some(pr), Some(t)) = (win.prof.as_mut(), t0) {
                let _ = self.stream.sync();
                pr.ihc_us += t.elapsed().as_secs_f64() * 1e6;
            }
        }
        {
            let t0 = if prof_on {
                let _ = self.stream.sync();
                Some(Instant::now())
            } else {
                None
            };
            self.attention(l, &layer.attention, rows, anchors, slots, None, min_pos)?;
            if let (Some(pr), Some(t)) = (win.prof.as_mut(), t0) {
                let _ = self.stream.sync();
                pr.attn_us += t.elapsed().as_secs_f64() * 1e6;
            }
        }
        {
            let t0 = if prof_on {
                let _ = self.stream.sync();
                Some(Instant::now())
            } else {
                None
            };
            unsafe {
                ihc_accum_mix_step(
                    self.scratch.streams.ptr().cast(),
                    self.scratch.a.ptr().cast(),
                    self.scratch.post.ptr().cast(),
                    &layer.mlp_hc,
                    self.scratch.norm.ptr().cast(),
                    self.scratch.ihc_part.ptr().cast(),
                    rows,
                    self.cfg.hidden,
                    &self.stream,
                )?;
            }
            if let (Some(pr), Some(t)) = (win.prof.as_mut(), t0) {
                let _ = self.stream.sync();
                pr.ihc_us += t.elapsed().as_secs_f64() * 1e6;
            }
        }
        // Fuse the tail accumulate with the next layer's attn_hc mix when the next layer runs in this segment and has no
        // Engram step of its own before its mix (an Engram layer updates the streams first, so it must mix itself).
        let next_hc: Option<*const LayerWeights> = match next {
            Some(nl) if ihc_can_fuse(rows, self.cfg.hidden) && engram_table_at_layer(&win.engram_layers, nl).is_none() => {
                Some(&self.weights.layers[nl] as *const LayerWeights)
            }
            _ => None,
        };
        match &layer.ffn {
            FfnWeights::Dense { mlp, post_norm } => {
                let t0 = if prof_on {
                    let _ = self.stream.sync();
                    Some(Instant::now())
                } else {
                    None
                };
                if self.tp.is_some() {
                    self.gated(mlp, rows, true)?;
                    let tp = self.tp.as_ref().unwrap();
                    tp.allreduce_sum_f32_to_f16(
                        &mut self.scratch.f32a,
                        &mut self.scratch.c,
                        rows * self.cfg.hidden,
                        &self.stream,
                    )
                    .map_err(|e| format!("hy4 tp dense ffn allreduce: {e}"))?;
                    unsafe {
                        hy4::rmsnorm(
                            self.scratch.c.ptr().cast(),
                            post_norm.ptr().cast(),
                            self.scratch.b.ptr().cast(),
                            rows as i32,
                            self.cfg.hidden as i32,
                            1e-5,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                } else {
                    self.gated(mlp, rows, false)?;
                    unsafe {
                        hy4::rmsnorm(
                            self.scratch.a.ptr().cast(),
                            post_norm.ptr().cast(),
                            self.scratch.b.ptr().cast(),
                            rows as i32,
                            self.cfg.hidden as i32,
                            1e-5,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
                if let (Some(pr), Some(t)) = (win.prof.as_mut(), t0) {
                    let _ = self.stream.sync();
                    pr.dense0_us += t.elapsed().as_secs_f64() * 1e6;
                }
            }
            FfnWeights::Moe { router, router_bias, experts, shared, latent_down, latent_up, combine_norm } => {
                let overlap_shared = b300_overlap_enabled()
                    && !prof_on
                    && rows <= self.scratch.moe_decode_max_rows
                    && rows <= 64
                    && self.scratch.ws_aux.bytes() >= (32 << 20)
                    && self.scratch.c_aux.bytes() >= rows * shared.intermediate * 2;
                if overlap_shared {
                    gb_cuda::graph::fork(&self.stream, &self.stream_aux, &self.ev_fork).map_err(|e| e.to_string())?;
                    Self::run_gated_on(shared, self.cfg.hidden, &mut self.scratch, rows, true, true, &self.stream_aux)?;
                } else {
                    let t0 = if prof_on {
                        let _ = self.stream.sync();
                        Some(Instant::now())
                    } else {
                        None
                    };
                    self.gated(shared, rows, true)?;
                    if let (Some(pr), Some(t)) = (win.prof.as_mut(), t0) {
                        let _ = self.stream.sync();
                        pr.shared_us += t.elapsed().as_secs_f64() * 1e6;
                    }
                }
                {
                    let t_lr = if prof_on {
                        let _ = self.stream.sync();
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let s = &mut self.scratch;
                    latent_down.forward(
                        &s.norm,
                        &mut s.latent,
                        rows,
                        self.cfg.hidden,
                        self.cfg.moe.latent,
                        false,
                        &mut s.ws,
                        &self.stream,
                    )?;
                    // Decode windows (rows <= 8) with the Hy4 geometry take the row-invariant vectorized router GEMV
                    // (`hy4_router_logits_fast_kernel`, 2-warp K-split, gate read once for the whole batch); every other
                    // shape and larger window keeps `MoeRouter::logits`.
                    let hy4_fast_router =
                        rows <= 64 && self.cfg.hidden == 3072 && self.cfg.moe.experts == 512 && self.cfg.moe.top_k == 16;
                    if hy4_fast_router {
                        router
                            .logits_hy4_decode(&s.norm, rows, &mut s.moe_prefill.logits, &self.stream)
                            .map_err(|e| e.to_string())?;
                    } else {
                        router
                            .logits(&s.norm, gb_cuda::exl3_linear::Dtype::F16, rows, &mut s.moe_prefill.logits, &self.stream)
                            .map_err(|e| e.to_string())?;
                    }
                    if rows <= s.moe_decode_max_rows {
                        let mut route_fused = false;
                        if fast_route() {
                            let moe = &self.cfg.moe;
                            if rows <= 8
                                && moe.experts == 512
                                && moe.top_k == 16
                                && moe.n_group >= 1
                                && moe.n_group == moe.topk_group
                            {
                                // One launch: `hy4_route_select_fast_kernel`'s exact selection plus the fp16 weights
                                // (`wts_f32_to_f16` fused), 0-ULP identical to the two separate kernels.
                                unsafe {
                                    hy4::route_select_fused(
                                        s.moe_prefill.logits.ptr().cast(),
                                        router_bias.ptr().cast(),
                                        s.moe_decode.pick.ptr().cast(),
                                        s.moe_prefill.wts_f32.ptr().cast(),
                                        s.moe_decode.wts.ptr().cast(),
                                        router.scale,
                                        rows as i32,
                                        moe.n_group as i32,
                                        moe.topk_group as i32,
                                        moe.top_k as i32,
                                        &self.stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                }
                                route_fused = true;
                            } else {
                                unsafe {
                                    hy4::route_select_fast(
                                        s.moe_prefill.logits.ptr().cast(),
                                        router_bias.ptr().cast(),
                                        s.moe_decode.pick.ptr().cast(),
                                        s.moe_prefill.wts_f32.ptr().cast(),
                                        router.scale,
                                        rows as i32,
                                        self.cfg.moe.n_group as i32,
                                        self.cfg.moe.topk_group as i32,
                                        self.cfg.moe.top_k as i32,
                                        &self.stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                }
                            }
                        } else {
                            unsafe {
                                hy4::route_select(
                                    s.moe_prefill.logits.ptr().cast(),
                                    router_bias.ptr().cast(),
                                    s.moe_decode.pick.ptr().cast(),
                                    s.moe_prefill.wts_f32.ptr().cast(),
                                    router.scale,
                                    rows as i32,
                                    self.cfg.moe.n_group as i32,
                                    self.cfg.moe.topk_group as i32,
                                    self.cfg.moe.top_k as i32,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                            }
                        }
                        if tel && rows > 1 && matches!(l, 1 | 20 | 40) {
                            // Telemetry only: the routing decision is the pick block (rows x top_k i32s), read after the route.
                            self.stream.sync().map_err(|e| e.to_string())?;
                            let mut host = vec![0i32; rows * self.cfg.moe.top_k];
                            s.moe_decode.pick.download_range(0, &mut host).map_err(|e| e.to_string())?;
                            win.expert_counts.push((l, unique_routed_experts(&host)));
                        }
                        match experts {
                            super::device::Hy4MoeExperts::Exl3(ex) => {
                                if !route_fused {
                                    gb_cuda::moe_prefill::wts_f32_to_f16(
                                        &s.moe_prefill.wts_f32,
                                        &mut s.moe_decode.wts,
                                        rows * self.cfg.moe.top_k,
                                        &self.stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                }
                                if let (Some(pr), Some(t)) = (win.prof.as_mut(), t_lr) {
                                    let _ = self.stream.sync();
                                    pr.lat_route_us += t.elapsed().as_secs_f64() * 1e6;
                                }
                                let t_moe = if prof_on {
                                    let _ = self.stream.sync();
                                    Some(Instant::now())
                                } else {
                                    None
                                };
                                ex.run(
                                    &s.latent,
                                    gb_cuda::exl3_linear::Dtype::F16,
                                    rows,
                                    None,
                                    &mut s.f32b,
                                    &mut s.moe_decode,
                                    false,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                                if let (Some(pr), Some(t)) = (win.prof.as_mut(), t_moe) {
                                    let _ = self.stream.sync();
                                    pr.moe_us += t.elapsed().as_secs_f64() * 1e6;
                                }
                            }
                            super::device::Hy4MoeExperts::Fp8B300(fp8) => {
                                if let (Some(pr), Some(t)) = (win.prof.as_mut(), t_lr) {
                                    let _ = self.stream.sync();
                                    pr.lat_route_us += t.elapsed().as_secs_f64() * 1e6;
                                }
                                let t_moe = if prof_on {
                                    let _ = self.stream.sync();
                                    Some(Instant::now())
                                } else {
                                    None
                                };
                                fp8.run_decode_f32_wts(
                                    &s.latent,
                                    gb_cuda::exl3_linear::Dtype::F16,
                                    rows,
                                    None,
                                    &mut s.f32b,
                                    &s.moe_prefill.wts_f32,
                                    &mut s.moe_decode,
                                    &mut s.ws,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                                if let (Some(pr), Some(t)) = (win.prof.as_mut(), t_moe) {
                                    let _ = self.stream.sync();
                                    pr.moe_us += t.elapsed().as_secs_f64() * 1e6;
                                }
                            }
                        }
                    } else {
                        if fast_route() {
                            unsafe {
                                hy4::route_select_fast(
                                    s.moe_prefill.logits.ptr().cast(),
                                    router_bias.ptr().cast(),
                                    s.moe_prefill.pick.ptr().cast(),
                                    s.moe_prefill.wts_f32.ptr().cast(),
                                    router.scale,
                                    rows as i32,
                                    self.cfg.moe.n_group as i32,
                                    self.cfg.moe.topk_group as i32,
                                    self.cfg.moe.top_k as i32,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                            }
                        } else {
                            unsafe {
                                hy4::route_select(
                                    s.moe_prefill.logits.ptr().cast(),
                                    router_bias.ptr().cast(),
                                    s.moe_prefill.pick.ptr().cast(),
                                    s.moe_prefill.wts_f32.ptr().cast(),
                                    router.scale,
                                    rows as i32,
                                    self.cfg.moe.n_group as i32,
                                    self.cfg.moe.topk_group as i32,
                                    self.cfg.moe.top_k as i32,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                            }
                        }
                        if let (Some(pr), Some(t)) = (win.prof.as_mut(), t_lr) {
                            let _ = self.stream.sync();
                            pr.lat_route_us += t.elapsed().as_secs_f64() * 1e6;
                        }
                        let t_moe = if prof_on {
                            let _ = self.stream.sync();
                            Some(Instant::now())
                        } else {
                            None
                        };
                        // Ring-fed cp.async MoE prefill for uniform-width Mul1 layers (and per-band over mixed-width
                        // bands); the proven grouped kernels remain the fallback whenever any guard fails.
                        match experts {
                            super::device::Hy4MoeExperts::Exl3(ex) => {
                                if ex.ring_prefill(&s.moe_prefill) {
                                    ex.run_prefill_ring_f32_wts(
                                        &s.latent,
                                        gb_cuda::exl3_linear::Dtype::F16,
                                        rows,
                                        None,
                                        &mut s.f32b,
                                        &mut s.moe_prefill,
                                        &self.stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                } else {
                                    ex.run_prefill_f32_wts(
                                        &s.latent,
                                        gb_cuda::exl3_linear::Dtype::F16,
                                        rows,
                                        None,
                                        &mut s.f32b,
                                        &mut s.moe_prefill,
                                        &self.stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                }
                            }
                            super::device::Hy4MoeExperts::Fp8B300(fp8) => {
                                fp8.run_prefill_f32_wts(
                                    &s.latent,
                                    gb_cuda::exl3_linear::Dtype::F16,
                                    rows,
                                    None,
                                    &mut s.f32b,
                                    &mut s.moe_prefill,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                            }
                        }
                        if let (Some(pr), Some(t)) = (win.prof.as_mut(), t_moe) {
                            let _ = self.stream.sync();
                            pr.moe_us += t.elapsed().as_secs_f64() * 1e6;
                        }
                    }
                    let t_up = if prof_on {
                        let _ = self.stream.sync();
                        Some(Instant::now())
                    } else {
                        None
                    };
                    if let Some(tp) = self.tp.as_ref() {
                        tp.allreduce_sum_f32_to_f16(&mut s.f32b, &mut s.latent, rows * self.cfg.moe.latent, &self.stream)
                            .map_err(|e| format!("hy4 tp moe allreduce: {e}"))?;
                    } else {
                        unsafe {
                            hy4::cast_f32_f16(
                                s.f32b.ptr().cast(),
                                s.latent.ptr().cast(),
                                rows * self.cfg.moe.latent,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                    }
                    latent_up.forward(
                        &s.latent,
                        &mut s.f32b,
                        rows,
                        self.cfg.moe.latent,
                        self.cfg.hidden,
                        true,
                        &mut s.ws,
                        &self.stream,
                    )?;
                    if overlap_shared {
                        gb_cuda::graph::join(&self.stream, &self.stream_aux, &self.ev_join).map_err(|e| e.to_string())?;
                    }
                    unsafe {
                        hy4::combine(
                            s.f32a.ptr().cast(),
                            s.f32b.ptr().cast(),
                            combine_norm.ptr().cast(),
                            s.b.ptr().cast(),
                            rows as i32,
                            self.cfg.hidden as i32,
                            1e-5,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    if let (Some(pr), Some(t)) = (win.prof.as_mut(), t_up) {
                        let _ = self.stream.sync();
                        pr.lat_up_comb_us += t.elapsed().as_secs_f64() * 1e6;
                    }
                }
            }
        }
        // Tail accumulate of the feed-forward output (`scratch.b`), fused with the next layer's attn_hc mix when
        // `next_hc` names one; else the plain accumulate (the last layer and the segment ends keep it unfused).
        let y: *const u8 = self.scratch.b.ptr().cast();
        let tail_fused = if let Some(p) = next_hc {
            let nl = unsafe { &*p };
            unsafe {
                ihc_accum_mix_step(
                    self.scratch.streams.ptr().cast(),
                    y,
                    self.scratch.post.ptr().cast(),
                    &nl.attn_hc,
                    self.scratch.norm.ptr().cast(),
                    self.scratch.ihc_part.ptr().cast(),
                    rows,
                    self.cfg.hidden,
                    &self.stream,
                )?;
            }
            true
        } else {
            unsafe {
                ihc_accum_step(
                    self.scratch.streams.ptr().cast(),
                    y,
                    self.scratch.post.ptr().cast(),
                    rows,
                    self.cfg.hidden,
                    &self.stream,
                )?;
            }
            false
        };
        if trace_nan() {
            self.stream.sync().map_err(|e| e.to_string())?;
            let mut buf = [0f32; 16];
            self.scratch.streams.download_range(0, &mut buf).map_err(|e| e.to_string())?;
            if buf.iter().any(|x| !x.is_finite()) {
                eprintln!("NaN first appeared at layer {l}");
            }
        }
        Ok(tail_fused)
    }

    /// The tail's GPU work for the window's head: none, the head of the last row, or the head of every row, each with its top-k and the hidden
    /// snapshots the drafter reads. Captured with the last segment.
    fn tail_gpu(&mut self, win: &Window<'_>) -> Result<(), String> {
        let (rows, candidates) = (win.rows, win.candidates);
        match win.head {
            Head::NoLogits => {}
            Head::LastRow => {
                let slot = win.slots[0] as usize;
                unsafe {
                    hy4::head(
                        self.scratch.streams.ptr_at((rows - 1) * 4 * self.cfg.hidden * 4).cast(),
                        self.weights.hc_fn.ptr().cast(),
                        self.weights.hc_base.ptr().cast(),
                        self.weights.hc_scale.ptr().cast(),
                        self.weights.final_norm.ptr().cast(),
                        self.scratch.norm.ptr().cast(),
                        1,
                        self.cfg.hidden as i32,
                        1e-5,
                        1e-6,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                }
                self.snapshots.hidden[slot]
                    .copy_from_at(0, &self.scratch.norm, 0, self.cfg.hidden * 2, &self.stream)
                    .map_err(|e| e.to_string())?;
                self.weights.lm_head.forward(
                    &self.scratch.norm,
                    &mut self.scratch.logits,
                    1,
                    self.cfg.hidden,
                    self.cfg.vocab,
                    true,
                    &mut self.scratch.ws,
                    &self.stream,
                )?;
                unsafe {
                    topk_step(
                        self.scratch.logits.ptr().cast(),
                        self.scratch.top_ids.ptr().cast(),
                        self.scratch.top_vals.ptr().cast(),
                        self.scratch.topk_part_vals.ptr().cast(),
                        self.scratch.topk_part_ids.ptr().cast(),
                        1,
                        self.cfg.vocab,
                        candidates,
                        &self.stream,
                    )?;
                }
            }
            Head::AllRows => {
                unsafe {
                    hy4::head(
                        self.scratch.streams.ptr().cast(),
                        self.weights.hc_fn.ptr().cast(),
                        self.weights.hc_base.ptr().cast(),
                        self.weights.hc_scale.ptr().cast(),
                        self.weights.final_norm.ptr().cast(),
                        self.scratch.norm.ptr().cast(),
                        rows as i32,
                        self.cfg.hidden as i32,
                        1e-5,
                        1e-6,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                }
                // The logits hold one DECODE_MOE_ROWS block, so the rows go through the head in groups of that many: each group's normalised
                // rows are copied into `head_norm`, and its top-k lands at the group's first row. The GEMV and the top-k are per-row, so a group
                // gives its rows what one call over all of them would.
                let (h, vocab, cand) = (self.cfg.hidden, self.cfg.vocab, candidates);
                for (first, n) in index_batches(rows, DECODE_MOE_ROWS) {
                    self.scratch
                        .head_norm
                        .copy_from_at(0, &self.scratch.norm, first * h * 2, n * h * 2, &self.stream)
                        .map_err(|e| e.to_string())?;
                    self.weights.lm_head.forward(
                        &self.scratch.head_norm,
                        &mut self.scratch.logits,
                        n,
                        h,
                        vocab,
                        true,
                        &mut self.scratch.ws,
                        &self.stream,
                    )?;
                    let ids = self.scratch.top_ids.ptr_at(first * cand * 4).cast::<u8>();
                    let vals = self.scratch.top_vals.ptr_at(first * cand * 4).cast::<u8>();
                    unsafe {
                        topk_group_step(
                            self.scratch.logits.ptr().cast(),
                            ids,
                            vals,
                            self.scratch.topk_part_vals.ptr().cast(),
                            self.scratch.topk_part_ids.ptr().cast(),
                            n,
                            rows,
                            vocab,
                            cand,
                            &self.stream,
                        )?;
                    }
                }
                let mut prev: isize = -1;
                for (&row, &slot) in win.anchors.iter().zip(win.slots) {
                    let start = (prev + 1) as usize;
                    let w = row.saturating_sub(start) + 1;
                    if w <= DECODE_MOE_ROWS {
                        for j in 0..w {
                            self.snapshots.hidden[slot as usize]
                                .copy_from_at(
                                    j * self.cfg.hidden * 2,
                                    &self.scratch.norm,
                                    (start + j) * self.cfg.hidden * 2,
                                    self.cfg.hidden * 2,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                        }
                    }
                    prev = row as isize;
                }
            }
        }
        Ok(())
    }

    /// The host half of a forward once its segments ran: the logits come back (after the stream drains), the histories and commits advance,
    /// and the output rows are returned.
    fn finish_forward(
        &mut self,
        win: &Window<'_>,
        reqs: &[ForwardRow<'_>],
        commit_prefill: bool,
    ) -> Result<Vec<Vec<RowOutput>>, String> {
        match win.head {
            Head::NoLogits => {
                // Skip lm_head/topk/snapshot entirely; just update history/committed.
                self.scratch.stage.sync(&self.stream).map_err(|e| e.to_string())?;
                self.advance_histories(reqs, commit_prefill);
                Ok(Vec::new())
            }
            Head::LastRow => {
                let slot = reqs[0].slot;
                if slot < self.snapshots.active_row.len() {
                    self.snapshots.active_row[slot] = 0;
                }
                self.scratch.stage.sync(&self.stream).map_err(|e| e.to_string())?;
                let mut top_ids = vec![0i32; win.candidates];
                let mut top_vals = vec![0.0f32; win.candidates];
                self.scratch.top_ids.download(&mut top_ids).map_err(|e| e.to_string())?;
                self.scratch.top_vals.download(&mut top_vals).map_err(|e| e.to_string())?;
                let ids: Vec<u32> = top_ids.iter().map(|&v| v as u32).collect();
                let values = top_vals.to_vec();
                self.advance_histories(reqs, commit_prefill);
                Ok(vec![vec![RowOutput { ids, values }]])
            }
            Head::AllRows => {
                let (rows, candidates) = (win.rows, win.candidates);
                self.scratch.stage.sync(&self.stream).map_err(|e| e.to_string())?;
                let mut top_ids = vec![0i32; rows * candidates];
                let mut top_vals = vec![0.0f32; rows * candidates];
                self.scratch.top_ids.download(&mut top_ids).map_err(|e| e.to_string())?;
                self.scratch.top_vals.download(&mut top_vals).map_err(|e| e.to_string())?;
                let mut out = Vec::with_capacity(reqs.len());
                let mut at = 0usize;
                for r in reqs {
                    let mut seq = Vec::with_capacity(r.tokens.len());
                    for _ in 0..r.tokens.len() {
                        let ids = top_ids[at * candidates..(at + 1) * candidates].iter().map(|&v| v as u32).collect();
                        let values = top_vals[at * candidates..(at + 1) * candidates].to_vec();
                        seq.push(RowOutput { ids, values });
                        at += 1;
                    }
                    self.histories[r.slot].extend_from_slice(r.tokens);
                    if commit_prefill {
                        self.committed[r.slot] = self.histories[r.slot].len();
                    }
                    out.push(seq);
                }
                Ok(out)
            }
        }
    }

    fn advance_histories(&mut self, reqs: &[ForwardRow<'_>], commit_prefill: bool) {
        for r in reqs {
            self.histories[r.slot].extend_from_slice(r.tokens);
            if commit_prefill {
                self.committed[r.slot] = self.histories[r.slot].len();
            }
        }
    }

    /// What the CUDA graph path has done so far.
    pub fn graph_stats(&self) -> GraphStats {
        self.graphs.stats.clone()
    }

    /// Forgets every captured window shape (the stream is drained first): each shape runs eagerly, then captures again.
    pub fn clear_graphs(&mut self) -> Result<(), String> {
        self.graphs.clear(&self.stream)
    }

    /// Runs the DFly confidence head over the trunk's six rows (row `j` is draft `j`'s hidden state) and returns `count` cut by
    /// the confidence gate threshold. With the head absent, or with the gate and telemetry both off, it launches nothing.
    fn confidence_gate(&mut self, slot: usize, count: usize) -> Result<usize, String> {
        let Some(head) = self.weights.dfly.confidence.as_ref() else {
            return Ok(count);
        };
        let thresh = dfly_conf_thresh();
        let tel = profile_telemetry();
        if thresh <= 0.0 && !tel {
            return Ok(count);
        }
        let h = self.cfg.hidden;
        unsafe {
            hy4::dfly_conf(
                self.scratch.dfly_h.ptr().cast(),
                head.weight.ptr().cast(),
                head.bias.ptr().cast(),
                self.scratch.dfly_conf.ptr().cast(),
                6,
                h as i32,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
        }
        self.stream.sync().map_err(|e| e.to_string())?;
        let mut rows = [0f32; 6];
        self.scratch.dfly_conf.download(&mut rows).map_err(|e| e.to_string())?;
        let probs = &rows[1..];
        if tel {
            if let Some(c) = self.dfly_conf.get_mut(slot) {
                *c = probs.to_vec();
            }
        }
        Ok(gate_drafts(count, probs, thresh))
    }

    /// Execute the 5-layer DFly2 speculative drafter (`slot0` `mtp_fusion`,
    /// 5 Sparse-MLA blocks reusing `[25,29,33,37,41]` KV + top-2048 indices,
    /// and sequential `j=1..=count` `hidden_correction` + shared `lm_head`).
    ///
    /// The DFly trunk always runs its six query rows, whatever `count` is. Only the per-draft correction and `lm_head` loop
    /// (and so the verify window the engine builds from the result, `count + 1` rows) shrinks with the draft count. With
    /// adaptive draft counts are on: the slot's accept estimate picks `count` out of `max`. With the confidence threshold above
    /// zero, the confidence head cuts `count` before the loop.
    ///
    /// The fast propose keeps the drafts on the device, and its trunk and draft loop are the two graphs
    /// of a propose (see `graphs`). The host work sits between and around them, and the one download is last.
    /// Whether a propose may use the graph-captured draft tail. Both correction kinds keep their draft loop entirely on the
    /// device now: DFly2.0's hidden correction and DFly2.1's logit correction (the slot scale and logit sum are kernels, and
    /// the argmax feeds the next step in `draft_ids`), so both tails are graphs. DFly2.1's confidence head writes its
    /// per-step confidences on the device inside the tail; `propose` reads them back after the drain.
    pub fn can_graph_propose(&self) -> bool {
        match &self.weights.dfly.correction {
            // DFly2.1's logit-correction tail stays on the device: the confidence head and the gate readback run after the
            // tail drains (`propose`), so the graph policy does not depend on the confidence threshold or telemetry.
            DraftCorrection::Hidden { .. } | DraftCorrection::Logit { .. } => true,
        }
    }

    pub fn propose(&mut self, slot: usize, tokens: &[u32], max: usize) -> Result<Vec<u32>, String> {
        if tokens.is_empty() || slot >= self.histories.len() {
            return Ok(Vec::new());
        }
        let predictions = self.cfg.dfly.predictions;
        let mut count = draft_budget_for(max, adaptive_k().then(|| self.accept.draft_count_for(slot, predictions)), predictions);
        // Wave 13: DFly2.1 always evaluates the full draft count (all seven slots); the old kept-EWMA cap was a
        // self-confirming ratchet (it fed an already-truncated count back into the estimate).
        count = count.min(7);
        if count == 0 {
            return Ok(Vec::new());
        }

        let anchor_tok = *tokens.last().unwrap();
        let anchor_pos = self.committed[slot];
        let qrows = self.cfg.dfly.query_slots();
        if anchor_pos + qrows > self.state.capacity {
            return Ok(Vec::new());
        }
        let qblock = super::dfly::QueryBlock::new(anchor_tok, anchor_pos, &self.cfg.dfly)?;
        let ids: Vec<i32> = qblock.tokens.iter().map(|&t| t as i32).collect();
        let positions: Vec<i32> = qblock.positions.iter().map(|&p| p as i32).collect();
        let slots = vec![slot as i32; qrows];
        let h = self.cfg.hidden;
        self.scratch.stage.upload(&mut self.scratch.ids, &ids, &self.stream).map_err(|e| e.to_string())?;
        self.scratch.stage.upload(&mut self.scratch.slots, &slots, &self.stream).map_err(|e| e.to_string())?;
        self.scratch.stage.upload(&mut self.scratch.positions, &positions, &self.stream).map_err(|e| e.to_string())?;
        // The trunk's first DFly layer adds to a carry that starts at zero. It is uploaded here, before the trunk graph reads it.
        self.scratch
            .stage
            .upload(&mut self.scratch.dfly_carry, &vec![0u16; qrows * h], &self.stream)
            .map_err(|e| e.to_string())?;

        let min_pos = positions.iter().copied().min().unwrap_or(0);
        let active_row = self.snapshots.active_row.get(slot).copied().unwrap_or(0);
        let slot_offset = if self.cfg.dfly.sample_from_anchor { 0 } else { 1 };
        if !self.can_graph_propose() {
            // DFly2.1 with confidence early-stop or telemetry: the trunk still runs through the trunk graph policy; the
            // logit-correction draft loop is eager (its device tail runs, then one readback of drafts and confidences).
            let trunk = TrunkKey { slot, active_row, sparse_regime: graphs::sparse_regime(qrows, min_pos) };
            self.run_trunk(trunk, min_pos)?;
            return self.propose_logit(slot, count);
        }
        let key = ProposeGraphKey::new(slot, active_row, min_pos, qrows, count)
            .ok_or_else(|| format!("HY4 propose of {count} drafts is outside 1..={}", graphs::draft_max_for(qrows)))?;
        self.run_trunk(key.trunk(), min_pos)?;
        // Wave 5: the confidence head reads the trunk rows once, before the draft loop. The rows never depend on the drafts, so
        // the gate can cut `count` up front. DFly2.1's logit correction writes its confidences in the draft loop, so it gates
        // after the tail drains instead (the early head reads the wrong rows for it).
        let count = if matches!(self.weights.dfly.correction, DraftCorrection::Logit { .. }) {
            count
        } else {
            self.confidence_gate(slot, count)?
        };
        if fast_propose() {
            self.run_tail(ProposeGraphKey { count, ..key }.tail())?;
            // one drain for the cycle; it also releases the staged uploads the cycle queued
            self.scratch.stage.sync(&self.stream).map_err(|e| e.to_string())?;
            let mut out_ids = vec![0i32; count];
            self.scratch.draft_ids.download_range(0, &mut out_ids).map_err(|e| e.to_string())?;
            let thresh = dfly_conf_thresh();
            let tel = profile_telemetry();
            if matches!(self.weights.dfly.correction, DraftCorrection::Logit { .. })
                && self.weights.dfly.confidence.is_some()
                && (thresh > 0.0 || tel)
            {
                let mut probs = vec![0f32; count];
                self.scratch.dfly_conf.download_range(0, &mut probs).map_err(|e| e.to_string())?;
                if tel {
                    if let Some(c) = self.dfly_conf.get_mut(slot) {
                        *c = probs.clone();
                    }
                }
                let kept = gate_drafts(count, &probs, thresh);
                self.accept.record_kept(slot, kept);
                out_ids.truncate(kept);
            }
            return Ok(out_ids.iter().map(|&x| x as u32).collect());
        }

        let DraftCorrection::Hidden { hidden_norm, embed_norm, correction } = &self.weights.dfly.correction else {
            return Err("HY4 hidden-correction propose needs a hidden-correction draft head".into());
        };
        let mut prev = anchor_tok as i32;
        let mut proposed = Vec::with_capacity(count);
        for s in 0..count {
            let row = slot_offset + s;
            self.scratch.stage.upload(&mut self.scratch.ids, &[prev], &self.stream).map_err(|e| e.to_string())?;
            unsafe {
                hy4::embed_f16(
                    self.weights.embed.ptr().cast(),
                    self.scratch.ids.ptr().cast(),
                    self.scratch.dfly_e.ptr().cast(),
                    1,
                    h as i32,
                    self.cfg.vocab as i32,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
                hy4::rmsnorm(
                    self.scratch.dfly_h.ptr().add(row * h * 2).cast(),
                    hidden_norm.ptr().cast(),
                    self.scratch.c.ptr().cast(),
                    1,
                    h as i32,
                    1e-5,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
                hy4::rmsnorm(
                    self.scratch.dfly_e.ptr().cast(),
                    embed_norm.ptr().cast(),
                    self.scratch.c.ptr().add(h * 2).cast(),
                    1,
                    h as i32,
                    1e-5,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
            }
            {
                let s_ = &mut self.scratch;
                let inter = correction.intermediate;
                correction.gate.forward(&s_.c, &mut s_.a, 1, 2 * h, inter, false, &mut s_.ws, &self.stream)?;
                correction.up.forward(&s_.c, &mut s_.b, 1, 2 * h, inter, false, &mut s_.ws, &self.stream)?;
                unsafe {
                    hy4::swiglu(s_.a.ptr().cast(), s_.b.ptr().cast(), s_.dfly_f.ptr().cast(), inter, &self.stream)
                        .map_err(|e| e.to_string())?;
                }
                correction.down.forward(&s_.dfly_f, &mut s_.a, 1, inter, h, false, &mut s_.ws, &self.stream)?;
                unsafe {
                    hy4::add_f16(
                        s_.dfly_h.ptr().add(row * h * 2).cast(),
                        s_.a.ptr().cast(),
                        s_.norm.ptr().cast(),
                        h,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                }
                self.weights.lm_head.forward(&s_.norm, &mut s_.logits, 1, h, self.cfg.vocab, true, &mut s_.ws, &self.stream)?;
                unsafe {
                    topk_step(
                        s_.logits.ptr().cast(),
                        s_.top_ids.ptr().cast(),
                        s_.top_vals.ptr().cast(),
                        s_.topk_part_vals.ptr().cast(),
                        s_.topk_part_ids.ptr().cast(),
                        1,
                        self.cfg.vocab,
                        1,
                        &self.stream,
                    )?;
                }
                s_.stage.sync(&self.stream).map_err(|e| e.to_string())?;
            }
            let mut top_id = [0i32; 1];
            self.scratch.top_ids.download(&mut top_id).map_err(|e| e.to_string())?;
            prev = top_id[0];
            proposed.push(prev as u32);
        }
        Ok(proposed)
    }

    /// DFly2.1's eager logit-correction propose: the device tail ([`Self::propose_tail_gpu`]) runs all `count` steps back to
    /// back on the stream with no host sync, then one drain reads back the drafts and (when the confidence gate or telemetry
    /// is on) the per-step confidences. Used only when confidence early-stop or telemetry keeps the tail off the graph policy.
    fn propose_logit(&mut self, slot: usize, count: usize) -> Result<Vec<u32>, String> {
        self.propose_tail_gpu(TailKey { count })?;
        self.scratch.stage.sync(&self.stream).map_err(|e| e.to_string())?;
        let mut out_ids = vec![0i32; count];
        self.scratch.draft_ids.download_range(0, &mut out_ids).map_err(|e| e.to_string())?;
        let mut proposed: Vec<u32> = out_ids.iter().map(|&x| x as u32).collect();
        let tel = profile_telemetry();
        let thresh = dfly_conf_thresh();
        if self.weights.dfly.confidence.is_some() && (thresh > 0.0 || tel) {
            let mut probs = vec![0f32; count];
            self.scratch.dfly_conf.download_range(0, &mut probs).map_err(|e| e.to_string())?;
            if tel {
                if let Some(c) = self.dfly_conf.get_mut(slot) {
                    *c = probs.clone();
                }
            }
            let kept = gate_drafts(count, &probs, thresh);
            if thresh > 0.0 {
                self.accept.record_kept(slot, kept);
                proposed.truncate(kept);
            }
        }
        Ok(proposed)
    }

    /// Runs the DFly trunk of a propose through its shape's policy: eagerly (the first sighting of the shape, or the stage off), captured on
    /// this call (the second sighting), or replayed. A refused capture and a demoted replay run the trunk eagerly, once: nothing of it ran.
    fn run_trunk(&mut self, key: TrunkKey, min_pos: i32) -> Result<(), String> {
        let on = self.graphs.propose_enabled();
        match self.graphs.trunk.mode(key, on) {
            Mode::Eager => self.propose_trunk_gpu(key, min_pos),
            Mode::Replay => match self.graphs.trunk.replay_with(key, |g| g.launch(&self.stream), &mut self.graphs.stats) {
                Ok(()) => Ok(()),
                Err(fault) if fault.is_fatal() => Err(format!("HY4 propose trunk replay hit a device fault: {fault}")),
                Err(fault) => {
                    self.stream.sync().map_err(|e| e.to_string())?;
                    self.graphs.trunk.demote(key, format!("the trunk replay did not run: {fault}"), &mut self.graphs.stats);
                    self.propose_trunk_gpu(key, min_pos)
                }
            },
            Mode::Capture => {
                if self.graphs.trunk.needs_room() {
                    self.stream.sync().map_err(|e| e.to_string())?;
                    self.graphs.trunk.evict_one(&mut self.graphs.stats);
                }
                let started = Instant::now();
                match self.capture_with(|m| m.propose_trunk_gpu(key, min_pos)) {
                    Ok(graph) => match graph.launch(&self.stream) {
                        Ok(()) => {
                            let ms = started.elapsed().as_secs_f64() * 1e3;
                            self.graphs.trunk.install(key, graph, ms, &mut self.graphs.stats);
                            Ok(())
                        }
                        Err(e) if e.is_fatal() => Err(format!("HY4 propose trunk graph hit a device fault: {e}")),
                        Err(e) => {
                            self.graphs.trunk.refuse(
                                key,
                                format!("the first launch of the trunk was refused: {e}"),
                                &mut self.graphs.stats,
                            );
                            self.propose_trunk_gpu(key, min_pos)
                        }
                    },
                    Err(e) => match e.fatal() {
                        Some(fatal) => Err(format!("HY4 propose trunk capture hit a device fault: {fatal}")),
                        None => {
                            self.graphs.trunk.refuse(key, e.to_string(), &mut self.graphs.stats);
                            self.propose_trunk_gpu(key, min_pos)
                        }
                    },
                }
            }
        }
    }

    /// Runs the draft loop of a propose through its count's policy, as `run_trunk` runs the trunk.
    fn run_tail(&mut self, key: TailKey) -> Result<(), String> {
        let on = self.graphs.propose_enabled();
        match self.graphs.tail.mode(key, on) {
            Mode::Eager => self.propose_tail_gpu(key),
            Mode::Replay => match self.graphs.tail.replay_with(key, |g| g.launch(&self.stream), &mut self.graphs.stats) {
                Ok(()) => Ok(()),
                Err(fault) if fault.is_fatal() => Err(format!("HY4 propose tail replay hit a device fault: {fault}")),
                Err(fault) => {
                    self.stream.sync().map_err(|e| e.to_string())?;
                    self.graphs.tail.demote(key, format!("the tail replay did not run: {fault}"), &mut self.graphs.stats);
                    self.propose_tail_gpu(key)
                }
            },
            Mode::Capture => {
                if self.graphs.tail.needs_room() {
                    self.stream.sync().map_err(|e| e.to_string())?;
                    self.graphs.tail.evict_one(&mut self.graphs.stats);
                }
                let started = Instant::now();
                match self.capture_with(|m| m.propose_tail_gpu(key)) {
                    Ok(graph) => match graph.launch(&self.stream) {
                        Ok(()) => {
                            let ms = started.elapsed().as_secs_f64() * 1e3;
                            self.graphs.tail.install(key, graph, ms, &mut self.graphs.stats);
                            Ok(())
                        }
                        Err(e) if e.is_fatal() => Err(format!("HY4 propose tail graph hit a device fault: {e}")),
                        Err(e) => {
                            self.graphs.tail.refuse(
                                key,
                                format!("the first launch of the tail was refused: {e}"),
                                &mut self.graphs.stats,
                            );
                            self.propose_tail_gpu(key)
                        }
                    },
                    Err(e) => match e.fatal() {
                        Some(fatal) => Err(format!("HY4 propose tail capture hit a device fault: {fatal}")),
                        None => {
                            self.graphs.tail.refuse(key, e.to_string(), &mut self.graphs.stats);
                            self.propose_tail_gpu(key)
                        }
                    },
                }
            }
        }
    }

    /// The DFly trunk of a propose: the query rows embedded and fused with the target's hidden row `key.active_row` of `key.slot`, then five
    /// Sparse-MLA layers over their query rows, the final norm written to `dfly_h`. The launches read the query block and the carry from
    /// device buffers that the propose uploaded before it, and take from the host only the key's values and the split gate (`min_pos`,
    /// which `key.sparse_regime` carries). So the body captures as it stands (see the source guards in `graphs`).
    fn propose_trunk_gpu(&mut self, key: TrunkKey, min_pos: i32) -> Result<(), String> {
        let (slot, ar) = (key.slot, key.active_row);
        let h = self.cfg.hidden;
        let qrows = self.cfg.dfly.query_slots();
        debug_assert_eq!(key.sparse_regime, graphs::sparse_regime(qrows, min_pos));
        debug_assert_eq!(self.snapshots.active_row.get(slot).copied().unwrap_or(0), ar);
        let slots = vec![slot as i32; qrows];
        unsafe {
            hy4::embed_f16(
                self.weights.embed.ptr().cast(),
                self.scratch.ids.ptr().cast(),
                self.scratch.dfly_h.ptr().cast(),
                qrows as i32,
                h as i32,
                self.cfg.vocab as i32,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
            hy4::rmsnorm(
                self.scratch.dfly_h.ptr().cast(),
                self.weights.dfly.enorm.ptr().cast(),
                self.scratch.c.ptr().cast(),
                1,
                h as i32,
                1e-5,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
            let hidden_off = ar * h * 2;
            hy4::rmsnorm(
                self.snapshots.hidden[slot].ptr().cast::<u8>().add(hidden_off).cast(),
                self.weights.dfly.hnorm.ptr().cast(),
                self.scratch.c.ptr().add(h * 2).cast(),
                1,
                h as i32,
                1e-5,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
        }
        self.weights.dfly.eh.forward(
            &self.scratch.c,
            &mut self.scratch.dfly_f,
            1,
            2 * h,
            h,
            false,
            &mut self.scratch.ws,
            &self.stream,
        )?;
        unsafe {
            hy4::fusion(
                self.scratch.dfly_h.ptr().cast(),
                self.scratch.dfly_f.ptr().cast(),
                self.weights.dfly.fusion_gate.ptr().cast(),
                h as i32,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
        }
        // DFly2.1 fuse012: slot 1 and slot 2 also receive their own gate times the same fused row.
        if self.cfg.dfly.has_fuse012() {
            let (Some(g1), Some(g2)) = (self.weights.dfly.fusion_gate1.as_ref(), self.weights.dfly.fusion_gate2.as_ref()) else {
                return Err("HY4 fuse012 needs mtp_fusion.gate1 and gate2".into());
            };
            if qrows > 1 {
                unsafe {
                    hy4::fusion(
                        self.scratch.dfly_h.ptr().add(h * 2).cast(),
                        self.scratch.dfly_f.ptr().cast(),
                        g1.ptr().cast(),
                        h as i32,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            if qrows > 2 {
                unsafe {
                    hy4::fusion(
                        self.scratch.dfly_h.ptr().add(2 * h * 2).cast(),
                        self.scratch.dfly_f.ptr().cast(),
                        g2.ptr().cast(),
                        h as i32,
                        &self.stream,
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
        }
        for draft in 0..self.cfg.dfly.layers {
            let target_layer = self.cfg.dfly.target_kv_layers[draft];
            unsafe {
                hy4::add_f16(
                    self.scratch.dfly_h.ptr().cast(),
                    self.scratch.dfly_carry.ptr().cast(),
                    self.scratch.dfly_z.ptr().cast(),
                    qrows * h,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
                hy4::rmsnorm(
                    self.scratch.dfly_z.ptr().cast(),
                    self.weights.dfly.layers[draft].input_norm.ptr().cast(),
                    self.scratch.norm.ptr().cast(),
                    qrows as i32,
                    h as i32,
                    1e-5,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
            }
            let attn_w: *const AttentionWeights = &self.weights.dfly.layers[draft].attention;
            let attn_w = unsafe { &*attn_w };
            self.attention(target_layer, attn_w, qrows, &[], &slots, Some(draft), min_pos)?;
            unsafe {
                hy4::dfly_residual(
                    self.scratch.a.ptr().cast(),
                    self.scratch.dfly_z.ptr().cast(),
                    self.scratch.dfly_h.ptr().cast(),
                    self.scratch.dfly_carry.ptr().cast(),
                    qrows as i32,
                    h as i32,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
                hy4::rmsnorm(
                    self.scratch.dfly_carry.ptr().cast(),
                    self.weights.dfly.layers[draft].post_norm.ptr().cast(),
                    self.scratch.norm.ptr().cast(),
                    qrows as i32,
                    h as i32,
                    1e-5,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
            }
            let mlp_w: *const GatedMlp = &self.weights.dfly.layers[draft].mlp;
            let mlp_w = unsafe { &*mlp_w };
            self.gated(mlp_w, qrows, false)?;
            self.scratch.dfly_h.copy_from_at(0, &self.scratch.a, 0, qrows * h * 2, &self.stream).map_err(|e| e.to_string())?;
        }
        unsafe {
            hy4::add_f16(
                self.scratch.dfly_h.ptr().cast(),
                self.scratch.dfly_carry.ptr().cast(),
                self.scratch.dfly_z.ptr().cast(),
                qrows * h,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
            hy4::rmsnorm(
                self.scratch.dfly_z.ptr().cast(),
                self.weights.dfly.final_norm.ptr().cast(),
                self.scratch.dfly_h.ptr().cast(),
                qrows as i32,
                h as i32,
                1e-5,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// The draft loop of a propose: for each `j` in `1..=key.count`, one correction of query row `j` and the shared
    /// `lm_head` with the argmax into `draft_ids[j - 1]`. The hidden correction of DFly2.0 writes its corrected hidden row,
    /// while the logit correction of DFly2.1 scales the low-rank vector on the device, adds `out_proj(low)` to the logits
    /// on the device and argmaxes the sum on the device. The drafts stay on the device, and the caller reads them after
    /// the drain. The launches take nothing from the host but the loop bound, and every pointer is a persistent scratch
    /// or weight buffer, so both tails capture as they stand (see the source guards in `graphs`).
    fn propose_tail_gpu(&mut self, key: TailKey) -> Result<(), String> {
        let h = self.cfg.hidden;
        let vocab = self.cfg.vocab;
        let slot_offset = if self.cfg.dfly.sample_from_anchor { 0 } else { 1 };
        let tel = profile_telemetry();
        let thresh = dfly_conf_thresh();
        let conf_rows = self.weights.dfly.confidence.is_some() && (thresh > 0.0 || tel);
        match &self.weights.dfly.correction {
            DraftCorrection::Hidden { hidden_norm, embed_norm, correction } => {
                for s in 0..key.count {
                    let row = slot_offset + s;
                    unsafe {
                        if s == 0 {
                            hy4::embed_f16(
                                self.weights.embed.ptr().cast(),
                                self.scratch.ids.ptr().cast(),
                                self.scratch.dfly_e.ptr().cast(),
                                1,
                                h as i32,
                                vocab as i32,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        } else {
                            hy4::embed_f16(
                                self.weights.embed.ptr().cast(),
                                self.scratch.draft_ids.ptr_at((s - 1) * 4).cast(),
                                self.scratch.dfly_e.ptr().cast(),
                                1,
                                h as i32,
                                vocab as i32,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                        hy4::rmsnorm(
                            self.scratch.dfly_h.ptr().add(row * h * 2).cast(),
                            hidden_norm.ptr().cast(),
                            self.scratch.c.ptr().cast(),
                            1,
                            h as i32,
                            1e-5,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                        hy4::rmsnorm(
                            self.scratch.dfly_e.ptr().cast(),
                            embed_norm.ptr().cast(),
                            self.scratch.c.ptr().add(h * 2).cast(),
                            1,
                            h as i32,
                            1e-5,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    {
                        let sc = &mut self.scratch;
                        let inter = correction.intermediate;
                        correction.gate.forward(&sc.c, &mut sc.a, 1, 2 * h, inter, false, &mut sc.ws, &self.stream)?;
                        correction.up.forward(&sc.c, &mut sc.b, 1, 2 * h, inter, false, &mut sc.ws, &self.stream)?;
                        unsafe {
                            hy4::swiglu(sc.a.ptr().cast(), sc.b.ptr().cast(), sc.dfly_f.ptr().cast(), inter, &self.stream)
                                .map_err(|e| e.to_string())?;
                        }
                        correction.down.forward(&sc.dfly_f, &mut sc.a, 1, inter, h, false, &mut sc.ws, &self.stream)?;
                        unsafe {
                            hy4::add_f16(
                                sc.dfly_h.ptr().add(row * h * 2).cast(),
                                sc.a.ptr().cast(),
                                sc.norm.ptr().cast(),
                                h,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                        self.weights.lm_head.forward(&sc.norm, &mut sc.logits, 1, h, vocab, true, &mut sc.ws, &self.stream)?;
                        unsafe {
                            hy4::argmax_f32(
                                sc.logits.ptr().cast(),
                                sc.argmax_vals.ptr().cast(),
                                sc.argmax_ids.ptr().cast(),
                                sc.draft_ids.ptr_at(s * 4).cast(),
                                vocab as i32,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                    }
                }
            }
            DraftCorrection::Logit {
                hidden_norm,
                embed_norm,
                gate_proj,
                up_proj,
                down_proj,
                out_proj,
                slot_scale,
                rank,
                intermediate,
                num_slots,
            } => {
                let (rank, intermediate, num_slots) = (*rank, *intermediate, *num_slots);
                if key.count > num_slots {
                    return Err(format!("HY4 logit-correction propose asks {} drafts for {num_slots} slots", key.count));
                }
                let conf_width = if self.cfg.dfly.confidence_head_with_lc { h + rank } else { h };
                // Device-predicated early stop: always on when a confidence gate runs without telemetry (which needs
                // every probability); the per-draft conditional gate is the only confidence-gate mode.
                let early_stop = self.weights.dfly.confidence.is_some()
                    && thresh > 0.0
                    && matches!(
                        (gate_proj, up_proj, down_proj, out_proj),
                        (Linear::Bf16(_), Linear::Bf16(_), Linear::Bf16(_), Linear::Bf16(_))
                    )
                    && !tel;
                const CUM_MODE_OFF: i32 = 0; // 0 = conditional per-draft gate (devices only implements Cond)
                let k_lc = 2 * h;
                let fuse_gate_up = k_lc % 8 == 0 && intermediate % 4 == 0 && k_lc / 8 >= 16 && intermediate <= 3072;
                if early_stop {
                    unsafe {
                        hy4::dfly_gate_init(self.scratch.dfly_gate.ptr().cast(), &self.stream).map_err(|e| e.to_string())?;
                    }
                }
                // DFly2.1 base logits depend only on the trunk rows (`dfly_h[slot_offset..slot_offset+count]`), never on
                // earlier draft tokens. Computing `lm_head` once for all `key.count` rows reads the EXL3 head once instead
                // of `key.count` times (7x less head bandwidth on GB10 LPDDR5X) and fits inside `head_norm`/`logits`
                // (`DECODE_MOE_ROWS = 16 >= 7`, zero extra scratch).
                {
                    let sc = &mut self.scratch;
                    sc.head_norm
                        .copy_from_at(0, &sc.dfly_h, slot_offset * h * 2, key.count * h * 2, &self.stream)
                        .map_err(|e| e.to_string())?;
                    self.weights.lm_head.forward(
                        &sc.head_norm,
                        &mut sc.logits,
                        key.count,
                        h,
                        vocab,
                        true,
                        &mut sc.ws,
                        &self.stream,
                    )?;
                }
                for s in 0..key.count {
                    let row = slot_offset + s;
                    let row_off = row * h * 2;
                    let gate_ptr: *const u8 =
                        if early_stop { self.scratch.dfly_gate.ptr() as *const u8 } else { std::ptr::null() };
                    unsafe {
                        if s == 0 {
                            hy4::embed_f16_gated(
                                self.weights.embed.ptr().cast(),
                                self.scratch.ids.ptr().cast(),
                                self.scratch.dfly_e.ptr().cast(),
                                1,
                                h as i32,
                                vocab as i32,
                                gate_ptr,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        } else {
                            hy4::embed_f16_gated(
                                self.weights.embed.ptr().cast(),
                                self.scratch.draft_ids.ptr_at((s - 1) * 4).cast(),
                                self.scratch.dfly_e.ptr().cast(),
                                1,
                                h as i32,
                                vocab as i32,
                                gate_ptr,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                        hy4::rmsnorm(
                            self.scratch.dfly_h.ptr().add(row_off).cast(),
                            hidden_norm.ptr().cast(),
                            self.scratch.c.ptr().cast(),
                            1,
                            h as i32,
                            1e-5,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                        hy4::rmsnorm(
                            self.scratch.dfly_e.ptr().cast(),
                            embed_norm.ptr().cast(),
                            self.scratch.c.ptr().add(h * 2).cast(),
                            1,
                            h as i32,
                            1e-5,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    {
                        let sc = &mut self.scratch;
                        match (gate_proj, up_proj) {
                            (Linear::Bf16(wg), Linear::Bf16(wu)) if fuse_gate_up => {
                                gb_cuda::bf16_linear::forward_gate_up_swiglu_gated(
                                    &sc.c,
                                    wg,
                                    wu,
                                    &mut sc.lc_act,
                                    1,
                                    k_lc,
                                    intermediate,
                                    gate_ptr,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                            }
                            _ => {
                                gate_proj.forward(&sc.c, &mut sc.a, 1, 2 * h, intermediate, false, &mut sc.ws, &self.stream)?;
                                up_proj.forward(&sc.c, &mut sc.b, 1, 2 * h, intermediate, false, &mut sc.ws, &self.stream)?;
                                unsafe {
                                    hy4::swiglu(
                                        sc.a.ptr().cast(),
                                        sc.b.ptr().cast(),
                                        sc.lc_act.ptr().cast(),
                                        intermediate,
                                        &self.stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                }
                            }
                        }
                        match down_proj {
                            Linear::Bf16(wd) => {
                                gb_cuda::bf16_linear::forward_gemv_gated(
                                    &sc.lc_act,
                                    wd,
                                    &mut sc.lc_low,
                                    1,
                                    intermediate,
                                    rank,
                                    false,
                                    gate_ptr,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                            }
                            _ => {
                                down_proj.forward(
                                    &sc.lc_act,
                                    &mut sc.lc_low,
                                    1,
                                    intermediate,
                                    rank,
                                    false,
                                    &mut sc.ws,
                                    &self.stream,
                                )?;
                            }
                        }
                        unsafe {
                            hy4::scale_bf16_by_slot(
                                sc.lc_low.ptr().cast(),
                                slot_scale.ptr().cast(),
                                sc.lc_low_scaled.ptr().cast(),
                                rank as i32,
                                s as i32,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                        // Compute confidence and update the device early-stop gate BEFORE out_proj (30.93 MB) and
                        // add_argmax: dfly_conf depends only on dfly_h[row_off] and lc_low_scaled, so when step s >= 1
                        // trips the gate we skip out_proj + argmax on the failing step itself as well as steps > s.
                        if conf_rows {
                            sc.lc_conf_in.copy_from_at(0, &sc.dfly_h, row_off, h * 2, &self.stream).map_err(|e| e.to_string())?;
                            if self.cfg.dfly.confidence_head_with_lc {
                                sc.lc_conf_in
                                    .copy_from_at(h * 2, &sc.lc_low_scaled, 0, rank * 2, &self.stream)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(head) = self.weights.dfly.confidence.as_ref() {
                                unsafe {
                                    hy4::dfly_conf(
                                        sc.lc_conf_in.ptr().cast(),
                                        head.weight.ptr().cast(),
                                        head.bias.ptr().cast(),
                                        sc.dfly_conf.ptr_at(s * 4).cast(),
                                        1,
                                        conf_width as i32,
                                        &self.stream,
                                    )
                                    .map_err(|e| e.to_string())?;
                                }
                            }
                        }
                        if early_stop {
                            unsafe {
                                hy4::dfly_gate_step(
                                    sc.dfly_conf.ptr().cast(),
                                    s as i32,
                                    thresh,
                                    CUM_MODE_OFF,
                                    sc.dfly_gate.ptr().cast(),
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                            }
                        }
                        match out_proj {
                            Linear::Bf16(wo) => {
                                gb_cuda::bf16_linear::forward_gemv_gated(
                                    &sc.lc_low_scaled,
                                    wo,
                                    &mut sc.lc_logits,
                                    1,
                                    rank,
                                    vocab,
                                    true,
                                    gate_ptr,
                                    &self.stream,
                                )
                                .map_err(|e| e.to_string())?;
                            }
                            _ => {
                                out_proj.forward(
                                    &sc.lc_low_scaled,
                                    &mut sc.lc_logits,
                                    1,
                                    rank,
                                    vocab,
                                    true,
                                    &mut sc.ws,
                                    &self.stream,
                                )?;
                            }
                        }
                        unsafe {
                            // Fused add_f32 + argmax_f32 on the device, gated by the same word (no delta write-back).
                            hy4::add_argmax_f32_gated(
                                sc.logits.ptr_at(s * vocab * 4).cast(),
                                sc.lc_logits.ptr().cast(),
                                sc.argmax_vals.ptr().cast(),
                                sc.argmax_ids.ptr().cast(),
                                sc.draft_ids.ptr_at(s * 4).cast(),
                                vocab as i32,
                                gate_ptr,
                                &self.stream,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::hy_v4_flash::engram::{
        EngramStore, ENGRAM_CACHE_ROW_RAM_BYTES, ENGRAM_CACHE_SHARDS, ENGRAM_CACHE_WEIGHTS,
    };
    use std::io::Write;
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    fn sidecar(path: &std::path::Path, layers: &[usize], rows: usize) {
        let mut header = String::from("{");
        let mut payload = Vec::new();
        for (i, layer) in layers.iter().enumerate() {
            let base = format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight");
            if i > 0 {
                header.push(',');
            }
            let q_start = payload.len();
            payload.extend((0..rows * 96).map(|j| ((j + layer) % 0x70) as u8));
            header.push_str(&format!(
                "\"{base}\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{rows},96],\"data_offsets\":[{q_start},{}]}},",
                payload.len()
            ));
            let s_start = payload.len();
            payload.extend((0..rows).flat_map(|_| 0x3f80u16.to_le_bytes()));
            header.push_str(&format!(
                "\"{base}.scale_bf16\":{{\"dtype\":\"BF16\",\"shape\":[{rows},1],\"data_offsets\":[{s_start},{}]}}",
                payload.len()
            ));
        }
        header.push('}');
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.write_all(&payload).unwrap();
    }

    #[test]
    fn telemetry_events_are_json_and_count_distinct_routed_experts() {
        // two rows x four picks: a repeat, and an empty pick (-1) that must not count
        assert_eq!(unique_routed_experts(&[7, 511, 7, 3, 0, 3, 511, -1]), 4);
        assert_eq!(unique_routed_experts(&[512, -5]), 0);
        let c: serde_json::Value = serde_json::from_str(&commit_event(1, 40, 6, 2, 0.5, &[])).unwrap();
        assert_eq!((c["ev"].as_str(), c["slot"].as_u64(), c["pos"].as_u64()), (Some("commit"), Some(1), Some(40)));
        assert_eq!((c["rows"].as_u64(), c["keep"].as_u64(), c["accepted"].as_u64()), (Some(6), Some(2), Some(1)));
        assert!((c["accept_ewma"].as_f64().unwrap() - 0.5).abs() < 1e-4);
        assert!(c.get("conf").is_none(), "no confidence key without a head");
        let cc: serde_json::Value = serde_json::from_str(&commit_event(1, 40, 6, 3, 0.5, &[0.9, 0.25])).unwrap();
        assert_eq!((cc["accepted"].as_u64(), cc["conf"].as_array().map(|a| a.len())), (Some(2), Some(2)));
        assert!((cc["conf"][1].as_f64().unwrap() - 0.25).abs() < 1e-4);
        let nan: serde_json::Value = serde_json::from_str(&commit_event(1, 40, 6, 3, 0.5, &[f32::NAN, 0.25])).unwrap();
        assert!(
            nan["conf"][0].is_null() && (nan["conf"][1].as_f64().unwrap() - 0.25).abs() < 1e-4,
            "a NaN confidence prints null"
        );
        let v: serde_json::Value = serde_json::from_str(&verify_experts_event(6, &[(1, 88), (20, 40), (40, 16)])).unwrap();
        assert_eq!(
            (v["unique_experts_l1"].as_u64(), v["unique_experts_l20"].as_u64(), v["unique_experts_l40"].as_u64()),
            (Some(88), Some(40), Some(16))
        );
        let g: serde_json::Value = serde_json::from_str(&engram_gather_event(11, 64, 12, 340)).unwrap();
        assert_eq!((g["ev"].as_str(), g["layer"].as_u64(), g["join_us"].as_u64()), (Some("engram_gather"), Some(11), Some(340)));
    }

    #[test]
    fn mla_split_decode_gate_takes_every_short_sparse_decode_at_every_position() {
        assert!(mla_split_decode_eligible(true, 1, 0), "pos 0 takes the split flash too");
        assert!(mla_split_decode_eligible(true, 1, 511));
        assert!(mla_split_decode_eligible(true, MLA_SPLIT_MAX_ROWS, 4095));
        assert!(!mla_split_decode_eligible(true, 0, 4095));
        assert!(!mla_split_decode_eligible(true, MLA_SPLIT_MAX_ROWS + 1, 4095), "the split scratch holds 8 rows");
        assert!(!mla_split_decode_eligible(false, 1, 4095), "an SWA layer keeps its flash path");
    }

    #[test]
    fn swa_flash_eligibility_needs_an_swa_layer_whole_head_groups_and_a_fitting_window() {
        // An SWA layer of the 4.84 bpw pack: no q4 cache, no selection list, 64 heads, window 512 on a 1024-slot ring.
        assert!(swa_flash_eligible(true, true, 64, 512, 1024, 1));
        assert!(!swa_flash_eligible(false, true, 64, 512, 1024, 1), "a q4 (sparse) layer keeps hy4_mla_attn");
        assert!(!swa_flash_eligible(true, false, 64, 512, 1024, 1), "a selection list keeps hy4_mla_attn");
        assert!(!swa_flash_eligible(true, true, 40, 512, 1024, 1), "heads must fill whole 16-head groups");
        assert!(!swa_flash_eligible(true, true, 0, 512, 1024, 1));
        assert!(!swa_flash_eligible(true, true, 64, 513, 1024, 1), "the window must fit the kernel's shared memory");
        assert!(!swa_flash_eligible(true, true, 64, 0, 1024, 1));
        assert!(!swa_flash_eligible(true, true, 64, 512, 511, 1), "the ring must hold the window");
    }

    #[test]
    fn swa_flash_ring_must_also_hold_the_batch_rows() {
        // A 128-row chunk writes 128 positions before its attention: the ring needs window + 127 slots.
        assert!(swa_flash_eligible(true, true, 64, 512, 1024, 128), "1024 >= 512 + 127");
        assert!(swa_flash_eligible(true, true, 64, 512, 639, 128), "the exact bound admits");
        assert!(
            !swa_flash_eligible(true, true, 64, 512, 638, 128),
            "one slot short refuses: row 0 would read an overwritten key"
        );
        assert!(!swa_flash_eligible(true, true, 64, 512, 512, 2), "two rows need window + 1");
    }

    #[test]
    fn hy41_draft_budget_caps_at_seven_and_scales_the_adaptive_count() {
        assert_eq!(draft_budget_for(9, None, 7), 7);
        assert_eq!(draft_budget_for(9, Some(3), 7), 3);
        assert_eq!(draft_budget_for(2, Some(7), 7), 2);
        assert_eq!(adaptive_draft_count_for(0.10, 7), 3);
        assert_eq!(adaptive_draft_count_for(0.35, 7), 5);
        assert_eq!(adaptive_draft_count_for(0.90, 7), 7);
        // Hy4.0 keeps the 2/3/5 ladder.
        assert_eq!(adaptive_draft_count_for(0.10, 5), 2);
        assert_eq!(adaptive_draft_count_for(0.35, 5), 3);
        assert_eq!(adaptive_draft_count_for(0.90, 5), 5);
    }

    /// One speculative round as `forward_ext` and `commit` run it: a forward verifies `k` drafts, the engine keeps the anchor
    /// plus `accepted` of them.
    fn run_round(acc: &mut DraftAcceptance, slot: usize, k: usize, accepted: usize) {
        acc.clear_pending();
        acc.set_pending(slot, speculative_drafts(1 + k));
        acc.commit(slot, accepted + 1);
    }

    /// Drives `slot` through `rounds` rounds at a fixed accept fraction `alpha`, the way `propose` then `commit` do: the count
    /// comes from the slot's estimate, and a deterministic accumulator accepts `alpha * k` drafts a round on average, so the
    /// long-run `accepted / k` is `alpha` at every draft count. Returns each round's draft count and the estimate after it.
    fn simulate_trace(acc: &mut DraftAcceptance, slot: usize, alpha: f32, rounds: usize) -> Vec<(usize, f32)> {
        let mut carry = 0f32;
        (0..rounds)
            .map(|_| {
                let k = draft_budget(5, Some(acc.draft_count(slot)));
                carry += alpha * k as f32;
                let accepted = (carry.floor() as usize).min(k);
                carry -= accepted as f32;
                run_round(acc, slot, k, accepted);
                (k, acc.ewma(slot))
            })
            .collect()
    }

    /// The draft count each round of `simulate_trace` drafted.
    fn simulate_stream(acc: &mut DraftAcceptance, slot: usize, alpha: f32, rounds: usize) -> Vec<usize> {
        simulate_trace(acc, slot, alpha, rounds).into_iter().map(|(k, _)| k).collect()
    }

    #[test]
    fn adaptive_draft_count_steps_at_0_28_and_0_42() {
        assert_eq!(adaptive_draft_count(0.0), 2);
        assert_eq!(adaptive_draft_count(0.2799), 2);
        assert_eq!(adaptive_draft_count(0.28), 3, "0.28 is the first value of the three-draft band");
        assert_eq!(adaptive_draft_count(0.4199), 3);
        assert_eq!(adaptive_draft_count(0.42), 5, "0.42 is the first value of the five-draft band");
        assert_eq!(adaptive_draft_count(0.5499), 5, "wave 5 moved the edge below the old 0.55");
        assert_eq!(adaptive_draft_count(1.0), 5);
    }

    #[test]
    fn adaptive_bands_default_to_0_28_and_0_42_and_parse_overrides() {
        assert_eq!(parse_adaptive_k_bands(None, None), (0.28, 0.42));
        assert_eq!(parse_adaptive_k_bands(Some("0.3"), Some(" 0.5 ")), (0.3, 0.5));
        assert_eq!(parse_adaptive_k_bands(Some("junk"), Some("0.5")), (0.28, 0.5), "an unparsable edge takes its default");
        assert_eq!(parse_adaptive_k_bands(Some("nan"), None), (0.28, 0.42), "NaN is not an edge");
        assert_eq!(parse_adaptive_k_bands(Some("1.5"), None), (0.28, 0.42), "an edge outside 0..=1 takes its default");
        assert_eq!(parse_adaptive_k_bands(Some("0.4"), Some("0.2")), (0.28, 0.42), "an out-of-order pair takes both defaults");
        assert_eq!(
            parse_adaptive_k_bands(None, Some("0.2")),
            (0.28, 0.42),
            "a high edge under the low default takes both defaults"
        );
        assert_eq!(adaptive_draft_count_with(0.35, 0.3, 0.4), 3);
        assert_eq!(adaptive_draft_count_with(0.3, 0.3, 0.4), 3, "the low edge is inclusive of the three-draft band");
        assert_eq!(adaptive_draft_count_with(0.4, 0.3, 0.4), 5, "the high edge is inclusive of the five-draft band");
    }

    #[test]
    fn dfly_conf_thresh_override_defaults_to_075_and_takes_0_to_1() {
        assert_eq!(dfly_conf_thresh_from(None), DFLY_CONF_THRESH_DEFAULT);
        assert_eq!(DFLY_CONF_THRESH_DEFAULT, 0.75);
        assert_eq!(dfly_conf_thresh_from(Some(" 0.65 ")), 0.65);
        assert_eq!(dfly_conf_thresh_from(Some("0")), 0.0, "0 disables the gate");
        assert_eq!(dfly_conf_thresh_from(Some("1")), 1.0);
        assert_eq!(dfly_conf_thresh_from(Some("1.5")), DFLY_CONF_THRESH_DEFAULT);
        assert_eq!(dfly_conf_thresh_from(Some("nan")), DFLY_CONF_THRESH_DEFAULT);
        assert_eq!(dfly_conf_thresh_from(Some("junk")), DFLY_CONF_THRESH_DEFAULT);
        assert_eq!(dfly_conf_thresh(), DFLY_CONF_THRESH_DEFAULT, "unset env keeps the default");
    }

    #[test]
    fn dfly_conf_thresh_defaults_off_and_takes_0_to_1() {
        assert_eq!(parse_dfly_conf_thresh(None), 0.0, "off until calibrated");
        assert_eq!(parse_dfly_conf_thresh(Some(" 0.25 ")), 0.25);
        assert_eq!(parse_dfly_conf_thresh(Some("-1")), 0.0);
        assert_eq!(parse_dfly_conf_thresh(Some("1.5")), 0.0);
        assert_eq!(parse_dfly_conf_thresh(Some("nan")), 0.0);
        assert_eq!(parse_dfly_conf_thresh(Some("abc")), 0.0);
    }

    #[test]
    fn the_confidence_gate_stops_before_the_first_low_draft_from_two_on() {
        assert_eq!(gate_drafts(5, &[0.9, 0.3, 0.9, 0.1, 0.9], 0.0), 5, "a zero threshold keeps the count");
        assert_eq!(gate_drafts(5, &[0.9, 0.3, 0.9, 0.1, 0.9], 0.5), 1, "draft 2 is below 0.5: keep draft 1 only");
        assert_eq!(gate_drafts(5, &[0.9, 0.9, 0.2, 0.1, 0.9], 0.5), 2, "draft 3 is the first low one");
        assert_eq!(gate_drafts(5, &[0.1, 0.9, 0.9, 0.9, 0.9], 0.5), 5, "draft 1 is never gated");
        assert_eq!(gate_drafts(3, &[0.9, 0.9, 0.9, 0.9, 0.9], 0.5), 3, "all above the threshold keeps the count");
        assert_eq!(gate_drafts(3, &[0.9, 0.9], 0.5), 3, "a count past the probabilities is not gated past them");
        assert_eq!(gate_drafts(1, &[0.0; 5], 0.5), 1);
    }

    #[test]
    fn the_gated_keep_estimate_is_telemetry_only_and_never_caps_the_requested_count() {
        // Wave 13: the old kept-EWMA cap was a self-confirming ratchet (feeding an already-truncated count back into the
        // estimate trapped decode in rows 3..4). The kept estimate is still tracked, but propose always asks for the
        // full count (all seven DFly2.1 slots).
        let mut acc = DraftAcceptance::new(1);
        for _ in 0..12 {
            acc.record_kept(0, 2);
        }
        assert!(acc.kept_estimate_for_telemetry(0) < 3.0, "kept EMA still tracks the gate's keep");
        acc.reset(0);
        assert_eq!(acc.kept_estimate_for_telemetry(0), KEPT_EWMA_INIT, "a new request resets the kept estimate");
    }

    #[test]
    fn draft_budget_caps_max_at_five_and_at_the_adaptive_count() {
        assert_eq!(draft_budget(9, None), 5, "no adaptive count: the DFly block's five predictions");
        assert_eq!(draft_budget(9, Some(2)), 2);
        assert_eq!(draft_budget(9, Some(3)), 3);
        assert_eq!(draft_budget(4, Some(5)), 4, "the engine's own cap still binds");
        assert_eq!(draft_budget(1, Some(3)), 1);
        assert_eq!(draft_budget(0, Some(5)), 0);
    }

    #[test]
    fn every_slot_starts_optimistic_at_five_drafts() {
        assert_eq!(ACCEPT_EWMA_INIT, 0.80);
        let acc = DraftAcceptance::new(3);
        for slot in 0..3 {
            assert_eq!(acc.ewma(slot), 0.80);
            assert_eq!(acc.draft_count(slot), 5);
        }
        assert_eq!(acc.ewma(3), 0.80, "a slot past the table reads the start value");
    }

    #[test]
    fn an_observed_round_moves_the_ewma_by_the_spec_update() {
        let mut acc = DraftAcceptance::new(1);
        run_round(&mut acc, 0, 5, 1); // 1 of 5 accepted: alpha 0.2
        assert!((acc.ewma(0) - (0.75 * 0.80 + 0.25 * 0.2)).abs() < 1e-6, "got {}", acc.ewma(0));
        run_round(&mut acc, 0, 5, 0); // 0 of 5: alpha 0
        assert!((acc.ewma(0) - 0.4875).abs() < 1e-6, "got {}", acc.ewma(0));
        assert_eq!(acc.draft_count(0), 5, "0.4875 clears the 0.42 edge: five drafts");
    }

    #[test]
    fn only_verified_drafts_count_and_a_settled_verify_is_not_settled_twice() {
        let mut acc = DraftAcceptance::new(1);
        // Rows 3 means two drafts were verified: both accepted, so alpha is 1 whatever the draft budget asked for.
        acc.clear_pending();
        acc.set_pending(0, speculative_drafts(3));
        acc.commit(0, 3);
        assert!((acc.ewma(0) - 0.85).abs() < 1e-6, "got {}", acc.ewma(0));
        acc.commit(0, 3);
        assert!((acc.ewma(0) - 0.85).abs() < 1e-6, "a second commit with nothing pending changes nothing");
    }

    #[test]
    fn a_keep_past_the_verified_rows_is_clamped_to_them() {
        let mut acc = DraftAcceptance::new(1);
        acc.clear_pending();
        acc.set_pending(0, 2);
        acc.commit(0, 9);
        assert!((acc.ewma(0) - 0.85).abs() < 1e-6, "alpha is 2 of 2, not 8 of 2: got {}", acc.ewma(0));
    }

    #[test]
    fn rounds_without_drafts_leave_the_estimate_alone() {
        let mut acc = DraftAcceptance::new(1);
        acc.clear_pending(); // a prefill forward, or a one-row decode: nothing verified
        acc.commit(0, 1);
        assert_eq!(acc.ewma(0), 0.80);
        assert_eq!(speculative_drafts(1), 0);
        assert_eq!(speculative_drafts(2), 1);
        assert_eq!(speculative_drafts(6), 5);
        assert_eq!(speculative_drafts(16), 15);
        assert_eq!(speculative_drafts(17), 0, "past DECODE_MOE_ROWS it is not a speculative verify");
    }

    #[test]
    fn a_reset_drops_the_estimate_and_any_pending_verify() {
        let mut acc = DraftAcceptance::new(2);
        run_round(&mut acc, 0, 5, 0);
        acc.set_pending(0, 5);
        acc.reset(0);
        assert_eq!((acc.ewma(0), acc.draft_count(0)), (0.80, 5));
        acc.commit(0, 6);
        assert_eq!(acc.ewma(0), 0.80, "the reset cleared the pending verify");
    }

    #[test]
    fn the_ewma_converges_to_the_observed_accept_rate() {
        // One round moves the estimate a quarter of the way to that round's 0 or 0.5, so single samples wander; the mean of
        // the last 200 of 300 rounds is what tracks the observed rate.
        let mut acc = DraftAcceptance::new(1);
        let trace = simulate_trace(&mut acc, 0, 0.19, 300);
        let tail = &trace[100..];
        let mean = tail.iter().map(|&(_, e)| e).sum::<f32>() / tail.len() as f32;
        assert!((mean - 0.19).abs() < 0.03, "ewma mean over the tail {mean} should track 0.19");
    }

    #[test]
    fn telemetry_rates_pick_two_three_and_five_drafts_and_settle_there() {
        // (accept fraction, the draft count it must settle at): the telemetry's prose, think, code and count streams.
        let streams = [(0.193f32, 2usize), (0.307, 3), (0.758, 5), (0.982, 5)];
        for (alpha, want) in streams {
            let mut acc = DraftAcceptance::new(1);
            let ks = simulate_stream(&mut acc, 0, alpha, 300);
            let tail = &ks[ks.len() - 100..];
            let at_want = tail.iter().filter(|&&k| k == want).count();
            assert!(at_want >= 80, "alpha {alpha}: {at_want}/100 of the last rounds drafted {want}, ewma {}", acc.ewma(0));
            assert_eq!(acc.draft_count(0), want, "alpha {alpha}: ewma {} picks {want}", acc.ewma(0));
        }
    }

    #[test]
    fn prose_walks_five_to_three_to_two_from_a_fresh_request() {
        let mut acc = DraftAcceptance::new(1);
        let ks = simulate_stream(&mut acc, 0, 0.193, 60);
        assert_eq!(ks[0], 5, "a new request starts at five drafts");
        let first_three = ks.iter().position(|&k| k == 3).expect("prose must reach three drafts");
        let first_two = ks.iter().position(|&k| k == 2).expect("prose must reach two drafts");
        assert!(first_three < first_two, "the walk goes 5 -> 3 -> 2");
        assert!(ks[..first_three].iter().all(|&k| k == 5));
    }

    #[test]
    fn a_new_request_restarts_at_five_after_a_low_accept_one() {
        let mut acc = DraftAcceptance::new(1);
        simulate_stream(&mut acc, 0, 0.193, 120); // prose ends at two drafts
        assert_eq!(acc.draft_count(0), 2);
        acc.reset(0); // the slot's next prefill begins at position 0
        let ks = simulate_stream(&mut acc, 0, 0.982, 40); // then a count request
        assert_eq!(ks[0], 5, "the prose request does not penalise the next one");
        assert!(ks.iter().all(|&k| k == 5), "count stays at five: {ks:?}");
    }

    #[test]
    fn slots_learn_their_own_rates() {
        let mut acc = DraftAcceptance::new(2);
        simulate_stream(&mut acc, 0, 0.193, 200);
        simulate_stream(&mut acc, 1, 0.758, 200);
        assert_eq!((acc.draft_count(0), acc.draft_count(1)), (2, 5));
    }

    #[test]
    fn configured_real_configs_parse_both_dfly_versions() {
        let hy4: serde_json::Value = serde_json::from_str(include_str!("testdata/config.json")).unwrap();
        let c0 = HyV4FlashConfig::from_json(&hy4).unwrap();
        assert_eq!((c0.moe.top_k, c0.moe.n_group, c0.moe.topk_group), (16, 1, 1));
        assert!((c0.moe.scaling - 3.998).abs() < 1e-9);
        assert_eq!(c0.dfly.mask_token_id, 120009);
        assert_eq!(c0.dfly.query_slots(), 6);
        let hy41: serde_json::Value = serde_json::from_str(include_str!("testdata/config_hy41.json")).unwrap();
        let c1 = HyV4FlashConfig::from_json(&hy41).unwrap();
        assert_eq!(c1.dfly.mask_token_id, 120009);
        assert_eq!(c1.dfly.query_slots(), 7);
        assert_eq!(c1.dfly.max_draft_tokens(), 7);
    }

    #[test]
    fn staged_join_points_follow_engram_layers() {
        let layers = [1usize, 11, 21, 31];
        let joins: Vec<(usize, usize)> = (0..43).filter_map(|l| engram_table_at_layer(&layers, l).map(|t| (l, t))).collect();
        assert_eq!(joins, [(1, 0), (11, 1), (21, 2), (31, 3)]);
    }

    #[test]
    fn l01_prefetch_precedes_embed_and_l00_and_joins_before_l01() {
        let dir = std::env::temp_dir().join(format!("hy4-prefetch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        sidecar(&dir.join("engram-00001-of-00002.safetensors"), &[1, 11], 16);
        sidecar(&dir.join("engram-00002-of-00002.safetensors"), &[21, 31], 16);
        let budget = 64usize << 20;
        let store = Arc::new(EngramStore::open_with_rows(&dir, [16; 4], budget).unwrap());
        let liveness = store.worker_liveness();
        let table_rows = |w: usize| (budget / 100 * w / ENGRAM_CACHE_SHARDS / ENGRAM_CACHE_ROW_RAM_BYTES) * ENGRAM_CACHE_SHARDS;
        assert_eq!(store.cache_capacity(), ENGRAM_CACHE_WEIGHTS.iter().map(|&w| table_rows(w)).sum::<usize>());
        let rows = vec![vec![1, 2, 3], vec![4, 5], vec![6], vec![7, 8, 9]];
        let trace = run_admission_through_l01(&store, rows, || {}, || {}, |gathered| assert_eq!(gathered.len(), 3 * 96)).unwrap();
        assert_eq!(
            trace,
            [StepEvent::L01PrefetchStarted, StepEvent::Embed, StepEvent::L00, StepEvent::L01PrefetchJoined, StepEvent::L01,]
        );
        drop(store);
        assert_eq!(liveness.load(Ordering::SeqCst), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
