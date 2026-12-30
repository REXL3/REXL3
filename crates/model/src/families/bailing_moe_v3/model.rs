//! The Bailing Moe V3 GPU forward: the serial 72-layer trunk (63 KDA + 9 Gated MLA, dense SwiGLU then 512-expert MoE) and
//! the `L72` NextN MTP drafter. Hidden states are bf16 end to end; every kernel on the path is row-invariant, so a row's
//! logits do not depend on the other rows of the call, their number, or their position in it.
//!
//! Two modes, one arithmetic. A *window* (decode, or a verify window of drafts) runs the rows of one or several sequences
//! through the trunk and leaves each KDA layer's record behind; `commit(slot, keep)` later keeps the first `keep` rows of a
//! sequence's window (the KDA state flips to the buffer the window already wrote when every row is kept, and replays the
//! accepted prefix from the pre-window state when only some are; the MLA latents need nothing: a rejected row is overwritten by
//! the next window before anyone reads it). A *prefill chunk* is the same forward on up to `PREFILL_ROWS` consecutive rows of
//! one sequence followed, layer by layer, by a full-accept commit (so every KDA layer of a chunk shares one record, `prefill_rec`).
//!
//! Every per-step input (token ids, positions, sequence starts and slots, keep counts, the page table) is written in the order of
//! the model's non-blocking stream ([`HostStage`]), never with a pageable `cudaMemcpy` on the legacy stream.
//!
//! The MTP drafter keeps the last `CAP_TAPS` trunk hidden rows of each slot; a draft call runs `L72` over the newly committed
//! rows (absorb), then chains draft tokens through the layer, proposing `argmax` tokens. A prompt longer than the ring leaves the
//! `L72` cache without entries for its first rows (their taps are gone): the drafter's attention is windowed to the entries that exist
//! ([`l72_window`], `MtpSlot::valid_from`) instead of reading what the pages held before.

use super::alloc::{self, WINDOW_ROWS};
use super::config::{BailingConfig, Variant};
use super::contract::{self, PrefillContract};
use super::device::{BailingDevice, FfnDevice, Lin, MixerDevice, MlaQ};
use super::load::EmbeddingSidecar;
use super::spill::{SpillMeta, SpillStore};
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::graph_cache::{GraphLru, GRAPH_CACHE_CAP};
use gb_cuda::attention::{BlockTable, RowIndex};
use gb_cuda::exl3_linear::Dtype;
use gb_cuda::glm_glue;
use gb_cuda::graph::{is_sticky, CaptureError, Graph};
use gb_cuda::kda::{self, Params};
use gb_cuda::ling_kda_proj_fused::TOPK_COUNTER_BYTES;
use gb_cuda::ling_mla_attn;
use gb_cuda::mla_gated::{self, MlaGatedCache};
use gb_cuda::rt::{CudaError, DevBuf, HostStage, Stream};
use gb_cuda::{fmoe, glue, ling_fmoe};
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

/// Rows of the widest decode/verify window.
pub const ROWS: usize = WINDOW_ROWS;
/// Rows the fused decode/verify profile covers: the `ling_kda_proj_fused` (pair / triple / single, norm+rot-in, fused
/// epilogues), `ling_mla_attn` and `ling_csa` kernels all run their plain (non-fragment) layout up to 16 rows, so the
/// fused prerot / deferred-norm / dense-rot paths stay active for windows of up to 16 rows.
const FAST_DECODE_ROWS: usize = 16;
/// Rows the `ling_kda_fused` full decode kernel takes per call (`prep_beta_fgg_window_norm_fused` validates
/// `rows <= 32` in `ling_kda_fused.cu`, tiling each sequence in 8-row shared-memory tiles): a `C = 4` verify window
/// (`4` sequences x up to `8` tokens = `24..32` rows) stays on the single fused KDA launch instead of the separate
/// gate/prep + window + norm launches. The 4-CTA fallback still only covers `rows <= 16`, so `trunk_kernels` also
/// requires every sequence to be at most [`KDA_FUSED_SEQ_ROWS`] rows.
const KDA_FUSED_ROWS: usize = 32;
/// Widest per-sequence length for the full fused KDA decode kernel (the `C = 4` decode window has 6-7 rows per
/// sequence; longer single-sequence windows keep the separate launches).
const KDA_FUSED_SEQ_ROWS: usize = 16;
/// Rows the dense shared-expert decode arm covers (`fused_decode_pair` + the SwiGLU/down epilogue, both up to 64 rows
/// with the 16-row fragment layout above 16): a `C = 4` verify window (`24` rows) keeps the full-48-SM dense shared
/// expert, so `moe_fused_router` (whose `ling_fmoe` fused-router path validates `t <= 32` in `ling_fmoe.cu`) is the
/// only MoE stage that stays at `FAST_DECODE_ROWS` when its fused post-MoE epilogue is attached.
const FUSED_DENSE_ROWS: usize = 32;
/// Rows the `ling_fmoe` fused-router launch accepts (`gb_ling_fmoe_forward_with_router` validates `T <= 32`). A `C = 4`
/// verify window (`17..28` rows) routes on `ling_router_gemv_v2_kernel` instead of the `ling_bf16_linear_f32` GEMV; its
/// fused post-MoE epilogue stays at [`FAST_DECODE_ROWS`] (the plain-layout `xh` outputs are 16-row only).
const FUSED_ROUTER_ROWS: usize = 32;
/// Rows the `prep_gate_fused` (`gb_ling_kda_prep_beta_fgg`) launch still accepts: its C launcher validates `rows <= 8`;
/// wider windows take the separate `gate_from_full_fg` + `prep` launches unless the full fused kernel runs.
const KDA_PREP_FUSED_ROWS: usize = 8;
/// The pair angles of one row of a rope table (32: the 64-wide rope's frequency pairs) and its bytes (f32).
const ROPE_STRIDE: usize = mla_gated::ROPE_DIM / 2;
const ROPE_ROW_BYTES: usize = ROPE_STRIDE * 4;

/// How the head's logits rows sit in `Scratch::logits`: fp16, `vocab` wide, every column the vocabulary (the top-k reads
/// `cfg.vocab` columns of a `cfg.vocab` stride).
pub fn head_layout(cfg: &BailingConfig) -> crate::full_row::RowLayout {
    crate::full_row::RowLayout { dtype: crate::full_row::RowDtype::F16, stride: cfg.vocab, valid: cfg.vocab }
}
/// The prefill chunk the engine was built for is carried at run time: `BailingModel::prefill_rows` (from the engine's
/// memory options, `alloc::prefill_chunk_for`), with `alloc::DEFAULT_PREFILL_CHUNK` (2,048) the default. 2,048 rows
/// amortize the MoE weight reads (every routed expert tile runs many tokens per pass) and the EXL3 prefill GEMMs (the
/// pinned prefill path is a real batching GEMM, unlike the 8-row decode GEMV slicing). The ONE shared prefill KDA record
/// (instead of one per KDA layer) is what makes the wider slices fit; `fmoe::prefill`, `kda::Record`, `kda::Workspace`,
/// `exl3_linear` and `mla_gated` all take the width, and both prefill and verify paths are row-invariant, so any chunking
/// gives identical bits.
pub const DEFAULT_PREFILL_ROWS: usize = alloc::DEFAULT_PREFILL_CHUNK;
/// Compatibility name for the family's default chunk; a built model may use a smaller aligned `prefill_rows` value.
pub const PREFILL_ROWS: usize = DEFAULT_PREFILL_ROWS;
const _: () = assert!(PREFILL_ROWS == alloc::MAX_PREFILL_CHUNK && PREFILL_ROWS % alloc::PREFILL_ALIGN == 0);
/// Committed trunk hidden rows kept per slot for MTP drafting (ring).
pub use super::alloc::CAP_TAPS;

/// One trunk decode/verify window's launch shape: every kernel of `forward_trunk(b, false)` + `queue_topk` reads only
/// fixed device buffers (`self.s.*`, weights, pools, caches) — the batch arrays ride in `self.s` — so `(rows, n_seq,
/// count)` plus the KDA fused-path flag uniquely determines the whole launch graph (the KDA/MLA row positions and the
/// page table live on the device). The per-sequence split only matters when the window misses the full fused KDA launch
/// (`kda_fused_full` requires every sequence at most [`KDA_FUSED_SEQ_ROWS`]); when the fused path runs, every kernel
/// depends only on `(rows, n_seq)`, so the split collapses to 0 and all fused windows of a shape share one graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WindowGraphKey {
    pub rows: usize,
    pub n_seq: usize,
    pub count: usize,
    /// Longest sequence length in the window when the full fused KDA decode is NOT taken; `0` whenever
    /// [`kda_fused_full_eligible`] holds, so a window shape promoted to the fused path never thrashes the graph cache
    /// across different per-sequence splits of the same `(rows, n_seq)`.
    pub kda_fused_tail_max_seq: usize,
}

/// Whether a decode/verify window of `(rows, n_seq)` with longest sequence `max_seq_len` runs the FULL fused KDA
/// decode launch (`prep_beta_fgg_window_norm_fused`): rows within [`KDA_FUSED_ROWS`], every sequence within
/// [`KDA_FUSED_SEQ_ROWS`], and the `(seq, head)` counters inside `kda_head_cnt` (`n_seq * heads <= bytes / 4`).
pub fn kda_fused_full_eligible(rows: usize, max_seq_len: usize, n_seq: usize, heads: usize, head_cnt_bytes: usize) -> bool {
    rows <= KDA_FUSED_ROWS && max_seq_len <= KDA_FUSED_SEQ_ROWS && n_seq * heads <= head_cnt_bytes / 4
}

/// Build the graph key for a decode/verify window, collapsing the per-sequence max length to `0` when the full fused
/// KDA path is taken (the only kernel decision that reads it). Pure form for tests.
pub fn window_graph_key(rows: usize, n_seq: usize, count: usize, max_seq_len: usize, kda_fused_full: bool) -> WindowGraphKey {
    WindowGraphKey { rows, n_seq, count, kda_fused_tail_max_seq: if kda_fused_full { 0 } else { max_seq_len } }
}

const RMS_EPS: f32 = 1e-6;
const KDA_LOWER: f32 = -5.0;
/// bf16 bits of 30.0: `sigmoid(30) == 1.0` exactly in fp32, the shared expert's unweighted add.
const SHARED_GATE_ONE: u16 = 0x41F0;
/// FrostMoE K chunks at hidden 4096 (32 x 128 blocks; 8 and 16 are the valid counts, 8 stages 4 blocks/chunk).

/// Which rows of an `L72` absorb go on past the cache write. An absorbed row's KV entry depends only on its own input
/// (`eh_proj`, `input_layernorm`, `kv_a`, the latent norm and RoPE); its Q side, attention, `o_proj`, gate, router and
/// MoE matter only where something reads that row's L72 output, and of an absorb's rows only the last is read (`head_in`,
/// the draft chain's start). Every kernel of those stages is row-invariant (a row's bits do not depend on the other rows
/// of the call, as the whole family's forward is), so running them over the read rows alone changes no bit of the cache
/// or of that row — and skips the full Gated-MLA + 512-expert MoE block over the whole prompt prefix.
/// (The analogous `nemotron_h_omni::mtp::Tail::KvOnly`.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    /// Every row: the chain steps (one row each) and any whole-block forward.
    All,
    /// Only the last row runs the Q/attention/MoE half; every row writes its KV cache entry. The absorbed prompt prefix
    /// of `mtp_propose` / `mtp_absorb_up_to`: up to 8,191 rows of KV-only work instead of a full `L72` per row.
    Last,
}

/// Where an `L72` absorb up to `limit` starts, from the slot's `absorbed` count: `absorbed` itself, or the oldest row the tap ring still holds
/// (`limit - (CAP_TAPS - 1)`) when `absorbed` is older. In that second case the rows between have no entry and never will, and the second
/// value is the slot's new [`MtpSlot::valid_from`]: where the written entries start.
pub fn absorb_start(absorbed: usize, limit: usize) -> (usize, Option<usize>) {
    let absorbed = absorbed.min(limit);
    let first_tapped = limit.saturating_sub(CAP_TAPS - 1);
    if absorbed < first_tapped {
        (first_tapped, Some(first_tapped))
    } else {
        (absorbed, None)
    }
}

/// Pure toggle for the dense E4M3 prefill arm: an explicit `REXL3_LING_PREFILL_FP8=1`/`=0` wins; when unset the arm is
/// default-ON only for a CSA pack (Ling-3.3), so the non-CSA siblings (Ling-3.1-Flash, Ling-3.2-Flash, Ling-3.2-Air)
/// keep their pre-PR BF16 prefill bit-for-bit.
pub fn parse_prefill_fp8_toggle(raw: Option<&str>, csa: bool) -> bool {
    match raw.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => csa,
    }
}

/// Env switch `REXL3_LING_PREFILL_FP8` for the dense EXL3 prefill projections: default ON for a CSA pack (`csa`, i.e.
/// Ling-3.3) when this device's `cublasLt` takes the E4M3 GEMM arm ([`gb_cuda::exl3_linear::prefill_fp8_ok`]); OFF for the
/// non-CSA siblings unless `REXL3_LING_PREFILL_FP8=1` opts in; `=0` reverts every dense prefill projection to the P2 BF16
/// `gemm_kernel` arm for a live A/B. Cached per process, never per chunk.
pub fn ling_prefill_fp8_enabled_for(csa: bool) -> bool {
    static RAW: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let raw = RAW.get_or_init(|| std::env::var("REXL3_LING_PREFILL_FP8").ok());
    parse_prefill_fp8_toggle(raw.as_deref(), csa) && gb_cuda::exl3_linear::prefill_fp8_ok()
}

/// Env switch `REXL3_LING_KDA_FUSE_ROTOUT` for the fused KDA prefill `rot_out` path: default ON; `=0` / `off` / `false` /
/// `no` rolls back to the unfused `forward` + `rot_out_wide` + `prep_gate_fgg` chain. Pure parser so a test can pin the
/// toggle without touching the process environment.
pub fn parse_fuse_rotout(raw: Option<&str>) -> bool {
    !matches!(raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("0" | "off" | "false" | "no" | "none"))
}

/// Whether the fused KDA prefill `rot_out` path is enabled at this moment (`REXL3_LING_KDA_FUSE_ROTOUT`, default ON).
pub fn ling_kda_fuse_rotout_enabled() -> bool {
    parse_fuse_rotout(std::env::var("REXL3_LING_KDA_FUSE_ROTOUT").ok().as_deref())
}

/// Whether a KDA prefill chunk may take the fused `rot_out` path (`forward_fp8_raw_out` + `prefill_prep_gate_fgg_rot`):
/// the env switch, `rows >= 256` (the raw_out launcher pads any row count up to whole 16-row tiles itself), BF16 `x`, an
/// EXL3 KDA projection with no bias, `k` / `n` multiples of 128, an even `k2` in `2..=16` (the C ABI's `bits` is
/// `k2 / 2`), and the Mul1 codebook (`codebook == 2`). Mirrors both launchers' validation, so an ineligible shape never
/// reaches the device. The caller still guards the padded (`align16(rows)`) output extents against the scratch buffers.
#[allow(clippy::too_many_arguments)]
pub fn kda_rotout_eligible(
    fuse_on: bool,
    rows: usize,
    x_bf16: bool,
    k: usize,
    n: usize,
    k2: usize,
    codebook: i32,
    has_bias: bool,
) -> bool {
    fuse_on
        && x_bf16
        && !has_bias
        && rows >= 256
        && k > 0
        && k % 128 == 0
        && k <= gb_cuda::exl3_linear::MAX_FP8_K
        && n > 0
        && n % 128 == 0
        && k2 >= 2
        && k2 <= 16
        && k2 % 2 == 0
        && codebook == 2
}

/// Whether the E4M3 prefill arm can run `w` over `rows` rows in `scratch` (the idle `self.s.moe_pws` workspace): the
/// switch is on, `rows >= 64` (below that the existing P2 arm is cheaper), the shape and width are ones the E4M3 unpack
/// covers, and the scratch holds [`gb_cuda::exl3_linear::prefill_fp8_scratch_bytes`]`(rows, k, n)`. The guards mirror
/// `gb_exl3_prefill_pinned_fp8`'s own validation so a call never fails on the device.
fn ling_prefill_fp8_ready(rows: usize, w: &super::device::Lin, scratch: &DevBuf, csa: bool) -> bool {
    if !ling_prefill_fp8_enabled_for(csa) || rows < 64 || w.k > gb_cuda::exl3_linear::MAX_FP8_K {
        return false;
    }
    if w.k % 128 != 0 || w.n % 128 != 0 {
        return false;
    }
    let k2_ok =
        if w.k2 % 2 == 0 { (2..=16).contains(&w.k2) } else { matches!(w.k2, 3 | 5 | 7) && w.codebook == gb_exl3::Codebook::Mul1 };
    if !k2_ok {
        return false;
    }
    let need = gb_cuda::exl3_linear::prefill_fp8_scratch_bytes(rows, w.k, w.n);
    need > 0 && scratch.bytes() >= need
}

/// Run `y [rows, n] = w(x [rows, k])` on the E4M3 `cublasLt` prefill arm with `scratch` (`self.s.moe_pws`, idle
/// outside the MoE FFN). Returns `Ok(true)` when it ran and `Ok(false)` when the caller must keep its P2 BF16 path
/// ([`ling_prefill_fp8_ready`] false, or a stored trellis the view does not express). The input is the unrotated `x`
/// (the arm performs the input rotation into E4M3 internally).
#[allow(clippy::too_many_arguments)]
fn ling_prefill_fp8(
    rows: usize,
    w: &super::device::Lin,
    x: &DevBuf,
    y: &mut DevBuf,
    x_dtype: Dtype,
    y_dtype: Dtype,
    scratch: &mut DevBuf,
    st: &Stream,
    csa: bool,
) -> Result<bool, ModelError> {
    if !ling_prefill_fp8_ready(rows, w, scratch, csa) {
        return Ok(false);
    }
    let Ok(weights) = gb_cuda::exl3_linear::Exl3Weights::from_dims_k2(
        w.k,
        w.n,
        w.k2,
        w.codebook,
        w.trellis.subview(0, w.trellis.bytes()),
        w.suh.subview(0, w.suh.bytes()),
        w.svh.subview(0, w.svh.bytes()),
        None,
    ) else {
        return Ok(false);
    };
    Ok(weights.forward_prefill_pinned_fp8_io(x, y, rows, x_dtype, y_dtype, scratch, st).is_ok())
}

/// Env switch `REXL3_LING_PF_ROTOUT_ADD_NORM`: fuse prefill `attn.o` (`kda.o` + `csa.o`) `rot_out_wide` +
/// residual add + `post_norm` into one `rot_out_wide_add_rmsnorm` launch (`forward_fp8_raw_out` ->
/// `rot_out_wide_add_rmsnorm`, deleting ~252 MB/layer of DRAM traffic at 4K). Default OFF (`ab32` live A/B: `=0`
/// passed `'ORBITAL-7492-SIGMA'` cleanly and beat `=1` by -6 ms, `3.559 s` vs `3.565 s`); `=1` opts in.
fn parse_pf_rotout_add_norm(raw: Option<&str>) -> bool {
    matches!(raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("1" | "on" | "true" | "yes"))
}

fn pf_rotout_add_norm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_pf_rotout_add_norm(std::env::var("REXL3_LING_PF_ROTOUT_ADD_NORM").ok().as_deref()))
}

/// Fused prefill `attn.o` projection + residual add + post-attention RMSNorm (`forward_prefill_pinned_fp8_add_rmsnorm`
/// using exact per-row `rs` and `wscale / 448.f` NVFP4/E4M3 scaling -> `rot_out_wide_add_rmsnorm` directly into
/// `hidden` & `norm_out`, zero intermediate `attn_out` round-trip). Returns `Ok(true)` when fused, `Ok(false)` when
/// ineligible so the caller runs the unfused path untouched.
#[allow(clippy::too_many_arguments)]
fn ling_prefill_fp8_add_rmsnorm(
    rows: usize,
    w: &super::device::Lin,
    x: &DevBuf,
    x_dtype: Dtype,
    _raw_buf: &mut DevBuf,
    hidden: &mut DevBuf,
    norm_w: &DevBuf,
    norm_out: &mut DevBuf,
    eps: f32,
    scratch: &mut DevBuf,
    st: &Stream,
    csa: bool,
) -> Result<bool, ModelError> {
    if !pf_rotout_add_norm_enabled() || w.n != 4096 || !ling_prefill_fp8_ready(rows, w, scratch, csa) {
        return Ok(false);
    }
    let Ok(weights) = gb_cuda::exl3_linear::Exl3Weights::from_dims_k2(
        w.k,
        w.n,
        w.k2,
        w.codebook,
        w.trellis.subview(0, w.trellis.bytes()),
        w.suh.subview(0, w.suh.bytes()),
        w.svh.subview(0, w.svh.bytes()),
        None,
    ) else {
        return Ok(false);
    };
    let mut hid_v = hidden.subview(0, rows * w.n * 2);
    let mut nrm_v = norm_out.subview(0, rows * w.n * 2);
    Ok(weights.forward_prefill_pinned_fp8_add_rmsnorm(x, x_dtype, &mut hid_v, norm_w, &mut nrm_v, rows, eps, scratch, st).is_ok())
}

/// Env switch `REXL3_LING_SHARED_DENSE_FP8` for the MoE shared expert on the dense E4M3 `cublasLt` prefill arm:
/// default ON; `=0` keeps the shared expert inside `ling_fmoe` (entry `NE`). Cached per process, never per chunk.
fn shared_dense_fp8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("REXL3_LING_SHARED_DENSE_FP8").ok().as_deref() != Some("0"))
}

/// Whether `ling_fmoe::prefill_with_epilogue`'s launcher accepts a null `shared_gate` (a routed-only call), probed
/// on the first dense-shared MoE prefill. `None` until probed: the C launcher validates its arguments before any
/// launch, so a refusal (`cudaErrorInvalidValue`) leaves the device untouched and the caller can restore the
/// residual and fall back to the fused shared-entry call.
fn ling_fmoe_null_shared() -> &'static std::sync::OnceLock<bool> {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    &OK
}

/// Env switch `REXL3_LING_SHARED_DENSE_DECODE`: pull the MoE shared expert out of the decode `ling_fmoe` call
/// (the `K2 = 10/12` shared entry `NE` runs as one grouped expert on a handful of SMs — the decode straggler) onto
/// the full-48-SM dense decode kernels (the exact `FfnDevice::Dense` arm: `ling_kda_proj_fused`'s pair + its fused
/// swiglu/down/add/rmsnorm epilogue). Default ON; `=0` keeps the shared expert inside `ling_fmoe`. Cached per
/// process, never per call. Pure selector so the rollback is testable without touching the process environment.
fn shared_dense_decode_selected(v: Option<&str>) -> bool {
    v != Some("0")
}

fn shared_dense_decode_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| shared_dense_decode_selected(std::env::var("REXL3_LING_SHARED_DENSE_DECODE").ok().as_deref()))
}

/// Whether the MoE shared expert can run on the Dense decode kernels for `rows` rows out of `scratch`: `w` is the
/// shared slot's `[gate, up, down]` EXL3 linears, run as `fused_decode_pair` (`gate`+`up`, one launch, all 48 SMs)
/// then `silu_mul_linear_add_rmsnorm_ext` (`swiglu(gate, up)` + `down` + residual add + next input norm + next
/// consumer's rotation, one launch) — the exact `FfnDevice::Dense` decode arm, zero extra VRAM. Mirrors the C
/// launchers' own validation (`pair_supported` / `single_supported` widths, 128-column strip alignment, `n <= 4096`,
/// `rows <= 16` for the plain rotation layout) and the buffer extents, so `true` never fails on the device. Clamped
/// shared layers (`limit_s > 0`) run the clamped dense SwiGLU kernel (`silu_mul_clamp_linear_add_rmsnorm_ext`), so
/// every MoE layer's shared expert can take the dense decode arm.
fn shared_dense_decode_ready(scratch: &Scratch, rows: usize, h: usize, i: usize, eps: f32, w: &[Lin; 3]) -> bool {
    if rows == 0
        || rows > FUSED_DENSE_ROWS
        || eps <= 0.0
        || h == 0
        || i == 0
        || h % 128 != 0
        || i % 128 != 0
        || h % 8 != 0
        || h > 4096
    {
        return false;
    }
    let [gate, up, down] = w;
    if gate.k != h || gate.n != i || up.k != h || up.n != i || down.k != i || down.n != h {
        return false;
    }
    if gate.codebook != gb_exl3::Codebook::Mul1 || up.codebook != gate.codebook || down.codebook != gate.codebook {
        return false;
    }
    if gate.k2 != up.k2
        || !(2..=16).contains(&gate.k2)
        || !(2..=16).contains(&down.k2)
        || !gb_cuda::ling_kda_proj_fused::pair_supported(gate.k2, gate.codebook as i32)
        || !gb_cuda::ling_kda_proj_fused::single_supported(down.k2, down.codebook as i32)
    {
        return false;
    }
    let rh = rows * h * 2;
    let ri = rows * i * 2;
    scratch.g.bytes() >= ri
        && scratch.u.bytes() >= ri
        && scratch.hidden.bytes() >= rh
        && scratch.norm.bytes() >= rh
        && scratch.final_normed.bytes() >= rh
        && scratch.moe_out.bytes() >= rh
        && scratch.prerot_ws.bytes() >= 3 * ROWS * h * 2 + 512 + 132
        && scratch.ws.bytes() >= gb_cuda::ling_kda_proj_fused::pair_workspace_bytes(rows, h, i, i)
        && scratch.ws.bytes() >= gb_cuda::exl3_linear::linear_workspace_bytes(rows, i, h, down.k2 / 2)
        // the fused single plan's own workspace (SK = 5 for the shared down_proj on Ling-3.3 needs
        // 5 * rows * h * 4 bytes of split partials, more than the exl3 plan's 2-way split)
        && scratch.ws.bytes() >= gb_cuda::ling_kda_proj_fused::ling_linear_workspace_bytes(rows, i, h)
}

/// A zero-copy `DevBuf` view over `bytes` at the raw device address `ptr` inside one of `regions`' buffers. The
/// shared expert's parts are addressed only by the `MoeDevice` pointer tables; the regions outlive the model.
fn region_view_at(regions: &super::load::Regions, ptr: u64, bytes: usize) -> Option<DevBuf> {
    if ptr == 0 || bytes == 0 {
        return None;
    }
    let target = ptr as usize;
    for b in regions.bufs.values() {
        let base = b.ptr() as usize;
        let Some(off) = target.checked_sub(base) else { continue };
        if off.checked_add(bytes).is_some_and(|end| end <= b.bytes()) {
            return Some(DevBuf::view(b.block()?, off, bytes));
        }
    }
    None
}

/// The shared expert's three EXL3 linears (`gate`, `up`, `down`) per layer, as zero-copy views over the layer's
/// `MoeDevice` pointer tables (the shared slot is entry `routed_experts`) and `dev.regions`. `None` for a dense
/// layer or any layer whose tables/regions do not line up, in which case the caller keeps the shared expert inside
/// `ling_fmoe`. Ling packs use the MUL1 codebook only (the `ling_fmoe` decode/prefill kernels hardcode it).
fn shared_expert_lins(cfg: &BailingConfig, dev: &BailingDevice) -> Vec<Option<[Lin; 3]>> {
    let ne = cfg.ffn.routed_experts;
    let h = cfg.hidden;
    let i = cfg.ffn.moe_intermediate;
    let mut out = Vec::with_capacity(dev.layers.len());
    for layer in &dev.layers {
        let FfnDevice::Moe(m) = &layer.ffn else {
            out.push(None);
            continue;
        };
        let one = || -> Option<[Lin; 3]> {
            let table_ok = |t: &DevBuf| t.bytes() >= (ne + 1) * 8;
            if m.ktab.bytes() < (ne * 3 + 3) * 4
                || !(table_ok(&m.g_t)
                    && table_ok(&m.g_su)
                    && table_ok(&m.g_sv)
                    && table_ok(&m.u_t)
                    && table_ok(&m.u_su)
                    && table_ok(&m.u_sv)
                    && table_ok(&m.d_t)
                    && table_ok(&m.d_su)
                    && table_ok(&m.d_sv))
            {
                return None;
            }
            // the shared slot's K2 widths (bits twice) for gate, up, down
            let mut kk = [0i32; 3];
            m.ktab.download_range(ne * 3 * 4, &mut kk).ok()?;
            let ptr_at = |t: &DevBuf| -> Option<u64> {
                let mut v = 0u64;
                t.download_range(ne * 8, std::slice::from_mut(&mut v)).ok()?;
                Some(v)
            };
            let mk = |j: usize, k: usize, n: usize| -> Option<Lin> {
                let (tt, ts, tv) = match j {
                    0 => (&m.g_t, &m.g_su, &m.g_sv),
                    1 => (&m.u_t, &m.u_su, &m.u_sv),
                    _ => (&m.d_t, &m.d_su, &m.d_sv),
                };
                let k2 = usize::try_from(kk[j]).ok()?;
                if k == 0 || n == 0 || k % 128 != 0 || n % 128 != 0 || !(2..=16).contains(&k2) {
                    return None;
                }
                let trellis = region_view_at(&dev.regions, ptr_at(tt)?, (k / 16) * (n / 16) * 16 * k2)?;
                let suh = region_view_at(&dev.regions, ptr_at(ts)?, k * 2)?;
                let svh = region_view_at(&dev.regions, ptr_at(tv)?, n * 2)?;
                Some(Lin { k, n, k2, codebook: gb_exl3::Codebook::Mul1, trellis, suh, svh })
            };
            Some([mk(0, h, i)?, mk(1, h, i)?, mk(2, i, h)?])
        };
        out.push(one());
    }
    out
}

/// Whether a prefill P2 layer's first mixer projection consumes the rotated input in `prefill_ws` (so the preceding
/// norm epilogue's `norm_rot_in_single` is worth running): the KDA qkv triple and the LoRA MLA pair read it, a Direct
/// MLA query ignores the query rotation, and the E4M3 FP8 prefill arm reads the unrotated norm. When this is false the
/// caller runs a plain rmsnorm / add_rmsnorm instead of wasting an FWHT128 rotation into `prefill_ws`.
fn prefill_first_proj_prerot(rows: usize, mixer: &MixerDevice, scratch: &DevBuf, csa: bool) -> bool {
    match mixer {
        MixerDevice::Kda(k) => !ling_prefill_fp8_ready(rows, &k.qkv, scratch, csa),
        MixerDevice::Mla(m) => !m.is_direct() && !ling_prefill_fp8_ready(rows, m.first_proj(), scratch, csa),
    }
}

/// The window of `L72` cache entries a draft query at `pos` attends, for a slot whose entries start at `valid_from`
/// ([`MtpSlot::valid_from`]): `(first_block, window_pos)`, the first page of the window and the query's position counted from that page's
/// first position. `None` while every position has its entry (`valid_from == 0`): the whole cache, as ever. The window starts at the first
/// page boundary at or after `valid_from` (a page is the unit of the block table), so it holds only written entries and drops at most 255
/// of them; it never starts past the query's own page.
pub fn l72_window(valid_from: usize, pos: usize) -> Option<(usize, i32)> {
    let page = mla_gated::BLOCK_TOKENS;
    let first_block = valid_from.div_ceil(page).min(pos / page);
    (first_block > 0).then(|| (first_block, (pos - first_block * page) as i32))
}

fn env_on(key: &str) -> bool {
    std::env::var(key).map(|v| v != "0").unwrap_or(true)
}

/// `MemAvailable` against the bytes a prefix snapshot needs ([`BailingModel::snapshot_headroom`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotHeadroom {
    pub avail: u64,
    pub needed: u64,
}

pub struct MtpSlot {
    /// How many committed tokens have been fed through `L72` (positions `< absorbed` are in the L72 cache).
    pub absorbed: usize,
    /// The last absorbed row's L72 output (`[hidden]` bf16), the chain's start.
    pub last_out: Option<Vec<u16>>,
    /// The GPU `head_in` register is stale (a slot begin/end or a prefix restore moved the state without re-absorbing).
    pub head_dirty: bool,
    /// The first position whose L72 cache entry was written, with every entry from there to `absorbed` contiguous. The drafter absorbs a
    /// prompt from its tap ring, which keeps the last `CAP_TAPS` rows, so a prompt past that has no entries below `valid_from` (the cache is
    /// not zeroed: those positions hold whatever the page held). Draft attention is windowed to start here ([`l72_window`]). 0 while every
    /// position has its entry.
    pub valid_from: usize,
}

/// The drafter's own copy of a subset of the trunk `lm_head`'s columns (whole 128-column strips, bit-identical to the full
/// head's): the draft head scores only those columns, so a draft step reads that share of the 483 MiB head. The trunk's full
/// head still verifies every token, so restricting the draft head cannot change a single output bit — it only bounds which
/// tokens can be *proposed* (a draft outside the set is simply rejected at verify).
pub struct MtpSubHead {
    /// The restricted head (`select_strips` of the full `lm_head`).
    w: gb_cuda::exl3_linear::Exl3Weights,
    /// The decode k2 of `w` (2 * bits): the same k2 path the trunk's full head runs.
    k2: usize,
    /// `[cols]`: the full-vocab token id of each kept column (host side; the top-k ids land on the host anyway).
    map: Vec<i32>,
    /// fp16 `[cols]` (one head row per call).
    logits: DevBuf,
    /// The decode workspace for `w`.
    ws: DevBuf,
    /// Kept columns (a strip count of 128).
    cols: usize,
}

/// Confidence-gating thresholds of the MTP drafter (env-overridable for tuning; see `MtpTune::read`).
#[derive(Clone, Copy, Debug)]
pub struct MtpTune {
    /// Minimum top-1 vs top-2 logit margin of `d0` to attempt an N-gram prompt-lookup continuation (0 = always).
    pub pld_margin: f32,
    /// Minimum margin to spend another `L72` chain step: `[0]` after draft 1, `[1]` for later drafts.
    pub chain_gate: [f32; 2],
    /// Minimum margin to *accept* a chained draft (push it into the draft window). A low-margin head output
    /// is near-uniform; verifying it costs a full trunk round, so it is dropped instead.
    pub accept_gate: f32,
}

impl MtpTune {
    pub fn read() -> Self {
        // Tuned on the GB10 (Oct 2026) across story/code/math/reasoning + a 3,607-token prompt: chain gate
        // 1.5/1.5 (logit margin), accept gate 1.0, PLD off. Verified byte-identical greedy parity.
        MtpTune { pld_margin: 9999.0, chain_gate: [1.5, 1.5], accept_gate: 1.0 }
    }
}

pub struct MtpState {
    pub slots: Vec<MtpSlot>,
    /// The restricted draft head, when built (`--spec mtp`).
    pub sub: Option<MtpSubHead>,
    /// Confidence-gating thresholds (tunable via env).
    pub tune: MtpTune,
}

/// One KDA layer's per-slot recurrent state at a committed prefix (both state buffers, parity, conv history).
pub struct KdaSlotSnap {
    pub s: Vec<f32>,
    pub parity: i32,
    pub conv: Vec<u16>,
}

/// One MLA cache's pages of a slot at a committed prefix: the page contents in logical page order.
pub struct MlaCacheSnap {
    pub data: Vec<u8>,
}

/// The MTP drafter's per-slot host state at a committed prefix.
pub struct MtpSnap {
    pub taps: Vec<u16>,
    pub absorbed: usize,
    pub last_out: Option<Vec<u16>>,
    /// [`MtpSlot::valid_from`] at the cut: the restored pages carry the same unwritten head.
    pub valid_from: usize,
}

/// A full prefix snapshot of one slot at a committed length.
pub struct BailingSnapshot {
    pub len: usize,
    pub kda: Vec<KdaSlotSnap>,
    pub mla: Vec<MlaCacheSnap>,
    pub pages: Vec<u32>,
    pub mtp: Option<MtpSnap>,
}

/// A snapshot stored as one file under the spill store's namespace directory.
pub struct SpillEntry {
    pub len: usize,
    pub n_pages: usize,
    pub file: PathBuf,
}

/// A stored prefix snapshot: host RAM (`BailingSnapshot`) or a spill file.
pub enum StoredSnapshot {
    Ram(BailingSnapshot),
    Spill(SpillEntry),
}

/// Host-RAM snapshot slots (one per `--prefix-cache` entry).
pub struct SnapPool {
    pub slots: Vec<Option<StoredSnapshot>>,
    pub free: Vec<u32>,
}

/// Everything a forward scratches, sized for `prefill_rows` rows (a prefill chunk, the widest call; the head, the top-k and
/// the EXL3 decode workspace stay window-sized because only decode/verify windows and single rows run them).
/// The LoRA query rank of the Ling-3.1 forward. Only the LoRA query path calls this: a Direct query is refused at build.
fn lora_rank(cfg: &BailingConfig) -> usize {
    cfg.mla.q_lora_rank.expect("the LoRA query path runs only for a LoRA pack (a Direct query is refused at build)")
}

/// The trunk layer whose SwiGLU limits the MTP layer reads. Ling-3.1 keeps its last trunk layer (71). Ling-3.2's MTP layer is
/// layer `num_trunk_layers` (42), which has no limit-list entry and so runs unclamped (Track Q `forward_mtp_layer`).
fn mtp_swiglu_layer(cfg: &BailingConfig) -> usize {
    if cfg.post_silu_swiglu_clamp {
        cfg.layers.len()
    } else {
        cfg.layers.len().saturating_sub(1)
    }
}

/// The shared prefill arena of a CSA pack is laid out by `alloc::prefill_arena_layout` (one source of truth for the
/// memory plan and the runtime allocation): the output region (KDA/MLA/dense-FFN outputs) and the scratch region
/// (`moe_pws`, the `exl3` prefill workspace, the capped `CsaWork` + indexer scratch, the KDA prefill record, the decode
/// split workspace) are two strictly disjoint regions whose buffers alias only against sides that are never live at the
/// same time.

pub struct Scratch {
    /// Rows the buffer set was sized for (a prefill chunk).
    pub rows: usize,
    pub ids: DevBuf,
    pub row_slot: DevBuf,
    pub row_pos: DevBuf,
    pub seq_start: DevBuf,
    pub seq_slot: DevBuf,
    pub keep: DevBuf,
    /// hidden (bf16 `[rows, hidden]`).
    pub hidden: DevBuf,
    /// normed layer input (bf16 `[rows, hidden]`).
    pub norm: DevBuf,
    /// KDA qkv (bf16 `[rows, 3 * channels]`): decode writes it f32, prefill writes bf16 directly (the pinned EXL3 prefill GEMM
    /// emits bf16 and `kda::prep_prefill_bf16` reads it in place, skipping the all-rows raw copy into the record). The buffer is
    /// sized for the wider f32 decode layout so both fit.
    pub qkv: DevBuf,
    /// KDA f/g projections (f16 `[rows, channels]` each).
    pub f_out: DevBuf,
    pub g_out: DevBuf,
    /// MLA q_a (bf16 `[rows, q_lora_rank]`, normed in place).
    pub q_a: DevBuf,
    /// MLA q (f16 `[rows, heads * qk_head_dim]`) and kv (f16 `[rows, kv_a_group_n]`).
    pub q: DevBuf,
    pub kv: DevBuf,
    /// MLA intermediates (f16).
    pub q_lat: DevBuf,
    pub q_rot: DevBuf,
    pub o_lat: DevBuf,
    pub mla_out: DevBuf,
    pub gated: DevBuf,
    /// the dense MLP's gate, up and SwiGLU outputs (bf16 `[rows, intermediate]` each); `a` also holds the mixers' outputs and `g`
    /// the down projection's (bf16 `[rows, hidden]`).
    pub g: DevBuf,
    pub u: DevBuf,
    pub a: DevBuf,
    /// MoE routing (logits **fp32** `[rows, experts]` — Ling's `router_dtype = "fp32"`; shared gate bf16 `[rows]`,
    /// window/prefill fmoe workspaces, out bf16 `[rows, hidden]`).
    pub moe_logits: DevBuf,
    pub moe_shared_gate: DevBuf,
    pub moe_ws: DevBuf,
    pub moe_pws: DevBuf,
    pub moe_out: DevBuf,
    /// Head: final-normed (bf16), logits (f16), top-k.
    pub final_normed: DevBuf,
    pub logits: DevBuf,
    pub topk_ids: DevBuf,
    pub topk_vals: DevBuf,
    pub topk_ws: DevBuf,
    /// The EXL3 decode workspace.
    pub ws: DevBuf,
    /// The next sub-layer's rotated inputs (f16 `[rows, hidden]` each, up to three) fused into the linear
    /// epilogues (`ling_rot_out_add_rmsnorm_k`): the fused `rot_in_{pair,triple}` of the dense FFN gate/up pair
    /// and of the next layer's qkv/f/g (or q_a/kv_a) triple/pair. Separate from `ws` so the epilogue's own
    /// split-partial reads never race the writes.
    pub prerot_ws: DevBuf,
    /// The direct-to-MMA prefill workspace a prefill chunk needs (LP3): the rotated fp16 input of the widest
    /// linear (`glm_p2::workspace_bytes(rows, k)`), no `W_q` reconstruction buffer. On a CSA pack it is carved from the
    /// shared prefill arena's scratch region, aliasing `moe_pws`.
    pub prefill_ws: DevBuf,
    /// The split-key decode attention's fp32 partials (`ling_mla_attn::SPLIT_WS_BYTES`, fixed size): every decode / verify / draft
    /// Gated-MLA call of a step reuses it in turn.
    pub attn_ws: DevBuf,
    /// MTP: the token embedding rows (bf16 `[rows, h]`).
    pub e_next: DevBuf,
    /// The MTP head's input row (bf16 `[1, hidden]`): the L72 output row the head runs on, kept on the GPU across proposes.
    pub head_in: DevBuf,
    /// The MTP chain's working register (bf16 `[1, hidden]`): the chain's previous L72 output, kept on the GPU.
    pub chain_in: DevBuf,
    /// Shared prefill arena of a CSA pack (`alloc::prefill_arena_layout`): one `DevBuf` backing the output region
    /// (KDA `qkv`/`f_out`/`g_out`, MLA `q_a`/`q`/`kv` and Gated-MLA intermediates, dense-FFN `g`/`u`/`a`) and the
    /// scratch region (`moe_pws`, the `exl3` prefill workspace, the capped `CsaWork` + indexer scratch, the KDA prefill
    /// record, the decode split workspace), whose buffers alias only across mutually exclusive kernel phases. `None`
    /// for a pack without CSA layers, whose buffers are standalone allocations.
    prefill_arena: Option<DevBuf>,
}

/// The byte size of every buffer `Scratch::new` allocates (one source of truth for the allocation and the memory plan's
/// parity test). Carved buffers take their size from the `prefill_arena_layout` slots on a CSA pack.
#[allow(dead_code)]
struct ScratchBufSizes {
    layout: Option<alloc::PrefillArenaLayout>,
    arena: usize,
    ids: usize,
    row_slot: usize,
    row_pos: usize,
    seq_start: usize,
    seq_slot: usize,
    keep: usize,
    hidden: usize,
    norm: usize,
    gated: usize,
    moe_logits: usize,
    moe_shared_gate: usize,
    moe_ws: usize,
    moe_out: usize,
    final_normed: usize,
    logits: usize,
    topk_ids: usize,
    topk_vals: usize,
    topk_ws: usize,
    ws: usize,
    prerot_ws: usize,
    prefill_ws: usize,
    e_next: usize,
    head_in: usize,
    chain_in: usize,
    qkv: usize,
    f_out: usize,
    g_out: usize,
    q_a: usize,
    q: usize,
    kv: usize,
    q_lat: usize,
    q_rot: usize,
    o_lat: usize,
    mla_out: usize,
    g: usize,
    u: usize,
    a: usize,
    moe_pws: usize,
    attn_ws: usize,
}

impl ScratchBufSizes {
    #[allow(dead_code)]
    fn new(cfg: &BailingConfig, prefill_rows: usize) -> Self {
        let r = prefill_rows.max(1);
        let rw = ROWS;
        let h = cfg.hidden;
        let ch = cfg.kda.channels();
        let m = &cfg.mla;
        let ffn = &cfg.ffn;
        let e = ffn.routed_experts;
        let topk = ffn.experts_per_token;
        let layout = alloc::prefill_arena_layout(cfg, r);
        let arena = layout.as_ref().map_or(0, |l| l.total_bytes);
        let mla_gated_rows = if cfg.is_csa() && !cfg.has_mtp() { 0 } else { r };
        let slot = |n: &str| layout.as_ref().map_or(0, |l| l.slot(n).1);
        let csa = layout.is_some();
        let (qkv, f_out, g_out, q_a, q, kv, q_lat, q_rot, o_lat, mla_out, g, u, a, moe_pws, attn_ws, prefill_ws) = if csa {
            (
                slot("qkv"),
                slot("f_out"),
                slot("g_out"),
                slot("q_a"),
                slot("q"),
                slot("kv"),
                slot("q_lat"),
                slot("q_rot"),
                slot("o_lat"),
                slot("mla_out"),
                slot("g"),
                slot("u"),
                slot("a"),
                slot("moe_pws"),
                slot("attn_ws"),
                slot("prefill_ws"),
            )
        } else {
            let dense = r * ffn.dense_intermediate.max(h) * 2;
            (
                alloc::kda_qkv_prefill_bytes(cfg, r),
                r * ch * 2,
                r * ch * 2,
                r * m.q_lora_rank.unwrap_or(0) * 2,
                r * m.heads * m.qk_head_dim() * 2,
                r * m.kv_a_group_n() * 2,
                mla_gated_rows * m.heads * m.kv_lora_rank * 2,
                mla_gated_rows * m.heads * m.qk_rope_head_dim * 2,
                mla_gated_rows * m.heads * m.kv_lora_rank * 2,
                mla_gated_rows * m.heads * m.v_head_dim * 2,
                dense,
                dense,
                dense,
                alloc::moe_prefill_workspace_bytes(cfg, r),
                ling_mla_attn::SPLIT_WS_BYTES,
                prefill_ws_bytes(cfg, r),
            )
        };
        Self {
            layout,
            arena,
            ids: r * 4,
            row_slot: r * 4,
            row_pos: r * 4,
            seq_start: (r + 1) * 4,
            seq_slot: r * 4,
            keep: r * 4,
            hidden: r * h * 2,
            norm: r * h * 2,
            gated: r * (m.heads * m.v_head_dim).max(ch) * 2,
            moe_logits: r * e * 4,
            moe_shared_gate: r * 2,
            moe_ws: fmoe::workspace_bytes(rw, topk, h, ffn.moe_intermediate, alloc::moe_kc(cfg.hidden)),
            moe_out: r * h * 2,
            final_normed: r * h * 2,
            logits: ROWS * cfg.vocab * 2,
            topk_ids: ROWS * 64 * 4,
            topk_vals: ROWS * 64 * 4,
            topk_ws: gb_cuda::ling_kda_proj_fused::topk_workspace_bytes(ROWS, cfg.vocab, 64),
            ws: exl3_ws_bytes(cfg, ROWS),
            prerot_ws: 3 * ROWS * h * 2 + 1024,
            prefill_ws,
            e_next: if cfg.has_mtp() { r * h * 2 } else { 0 },
            head_in: h * 2,
            chain_in: h * 2,
            qkv,
            f_out,
            g_out,
            q_a,
            q,
            kv,
            q_lat,
            q_rot,
            o_lat,
            mla_out,
            g,
            u,
            a,
            moe_pws,
            attn_ws,
        }
    }

    /// Total device bytes of the buffer set this layout allocates (the shared arena counted once, the standalone
    /// buffers individually). Equals `Scratch::allocated_bytes` on a real device.
    #[allow(dead_code)]
    fn total(&self) -> u64 {
        let standalone = self.ids as u64
            + self.row_slot as u64
            + self.row_pos as u64
            + self.seq_start as u64
            + self.seq_slot as u64
            + self.keep as u64
            + self.hidden as u64
            + self.norm as u64
            + self.gated as u64
            + self.moe_logits as u64
            + self.moe_shared_gate as u64
            + self.moe_ws as u64
            + self.moe_out as u64
            + self.final_normed as u64
            + self.logits as u64
            + self.topk_ids as u64
            + self.topk_vals as u64
            + self.topk_ws as u64
            + self.ws as u64
            + self.prerot_ws as u64
            + self.e_next as u64
            + self.head_in as u64
            + self.chain_in as u64;
        let carved = if self.arena > 0 {
            self.arena as u64
        } else {
            (self.qkv
                + self.f_out
                + self.g_out
                + self.q_a
                + self.q
                + self.kv
                + self.q_lat
                + self.q_rot
                + self.o_lat
                + self.mla_out
                + self.g
                + self.u
                + self.a
                + self.moe_pws
                + self.attn_ws
                + self.prefill_ws) as u64
        };
        standalone + carved
    }
}

impl Scratch {
    pub(crate) fn new(cfg: &BailingConfig, prefill_rows: usize) -> Result<Self, ModelError> {
        // The scratch is sized for the widest call, a prefill chunk; the FrostMoE window workspace is sized for the
        // widest decode/verify window (`fmoe::forward` caps `T` at 64 rows, `fmoe::prefill` does not).
        let sizes = ScratchBufSizes::new(cfg, prefill_rows);
        let r = prefill_rows.max(1);
        let zeroed = |bytes: usize| DevBuf::zeroed_view(bytes).map_err(|e| ModelError::Config(format!("scratch alloc: {e}")));
        // A CSA pack shares one prefill arena (`alloc::prefill_arena_layout`): the output region (KDA/MLA/dense-FFN
        // outputs) and the scratch region (`moe_pws`, the `exl3` prefill workspace, the capped `CsaWork` + indexer
        // scratch, the KDA prefill record and the decode split workspace) are two disjoint blocks whose buffers alias
        // only across mutually exclusive phases.
        let pref_arena = match &sizes.layout {
            Some(l) => Some(zeroed(l.total_bytes)?),
            None => None,
        };
        let (qkv, f_out, g_out, q_a, q, kv, q_lat, q_rot, o_lat, mla_out, g, u, a, moe_pws, attn_ws, prefill_ws) =
            match (&pref_arena, &sizes.layout) {
                (Some(a), Some(l)) => {
                    let v = |name: &str| {
                        let (off, len) = l.slot(name);
                        a.subview(off, len)
                    };
                    (
                        v("qkv"),
                        v("f_out"),
                        v("g_out"),
                        v("q_a"),
                        v("q"),
                        v("kv"),
                        v("q_lat"),
                        v("q_rot"),
                        v("o_lat"),
                        v("mla_out"),
                        v("g"),
                        v("u"),
                        v("a"),
                        v("moe_pws"),
                        v("attn_ws"),
                        v("prefill_ws"),
                    )
                }
                _ => (
                    zeroed(sizes.qkv)?,
                    zeroed(sizes.f_out)?,
                    zeroed(sizes.g_out)?,
                    zeroed(sizes.q_a)?,
                    zeroed(sizes.q)?,
                    zeroed(sizes.kv)?,
                    zeroed(sizes.q_lat)?,
                    zeroed(sizes.q_rot)?,
                    zeroed(sizes.o_lat)?,
                    zeroed(sizes.mla_out)?,
                    zeroed(sizes.g)?,
                    zeroed(sizes.u)?,
                    zeroed(sizes.a)?,
                    zeroed(sizes.moe_pws)?,
                    zeroed(sizes.attn_ws)?,
                    zeroed(sizes.prefill_ws)?,
                ),
            };
        Ok(Self {
            rows: r,
            ids: zeroed(sizes.ids)?,
            row_slot: zeroed(sizes.row_slot)?,
            row_pos: zeroed(sizes.row_pos)?,
            seq_start: zeroed(sizes.seq_start)?,
            seq_slot: zeroed(sizes.seq_slot)?,
            keep: zeroed(sizes.keep)?,
            hidden: zeroed(sizes.hidden)?,
            norm: zeroed(sizes.norm)?,
            qkv,
            f_out,
            g_out,
            q_a,
            q,
            kv,
            q_lat,
            q_rot,
            o_lat,
            mla_out,
            gated: zeroed(sizes.gated)?,
            g,
            u,
            a,
            moe_logits: zeroed(sizes.moe_logits)?,
            // the shared gate is a per-row constant; fill it once
            moe_shared_gate: DevBuf::from_slice(&vec![SHARED_GATE_ONE; r])
                .map_err(|e| ModelError::Config(format!("shared gate: {e}")))?,
            moe_ws: zeroed(sizes.moe_ws)?,
            moe_pws,
            moe_out: zeroed(sizes.moe_out)?,
            final_normed: zeroed(sizes.final_normed)?,
            // the head (lm_head + top-k) only runs on decode/verify windows (<= ROWS rows) and on single rows
            // (prefill chunks' last row, the MTP head), so `ROWS` rows suffice for all of them
            logits: zeroed(sizes.logits)?,
            topk_ids: zeroed(sizes.topk_ids)?,
            topk_vals: zeroed(sizes.topk_vals)?,
            topk_ws: zeroed(sizes.topk_ws)?,
            ws: zeroed(sizes.ws)?,
            prerot_ws: zeroed(sizes.prerot_ws)?,
            prefill_ws,
            attn_ws,
            e_next: zeroed(sizes.e_next)?,
            head_in: zeroed(sizes.head_in)?,
            chain_in: zeroed(sizes.chain_in)?,
            prefill_arena: pref_arena,
        })
    }
    /// The device bytes this buffer set actually holds (the `DevBuf` extents; every row-extent buffer is
    /// `self.rows` rows, the head/top-k/decode-workspace ones are window-sized). Equals `ScratchBufSizes::total` and
    /// `alloc::AllocPlan::scratch_items_with` (minus the external KDA workspace / non-arena record) byte for byte.
    pub fn allocated_bytes(&self) -> u64 {
        let mut b: Vec<&DevBuf> = vec![
            &self.ids,
            &self.row_slot,
            &self.row_pos,
            &self.seq_start,
            &self.seq_slot,
            &self.keep,
            &self.hidden,
            &self.norm,
            &self.gated,
            &self.moe_logits,
            &self.moe_shared_gate,
            &self.moe_ws,
            &self.moe_out,
            &self.final_normed,
            &self.logits,
            &self.topk_ids,
            &self.topk_vals,
            &self.topk_ws,
            &self.ws,
            &self.prerot_ws,
            &self.e_next,
            &self.head_in,
            &self.chain_in,
        ];
        if self.prefill_arena.is_none() {
            // A non-CSA pack holds its KDA/MLA/dense buffers, `moe_pws` and `attn_ws` as standalone allocations; a CSA
            // pack holds them all inside the shared `prefill_arena` block, counted once below instead of through views.
            b.extend([
                &self.qkv,
                &self.f_out,
                &self.g_out,
                &self.q_a,
                &self.q,
                &self.kv,
                &self.q_lat,
                &self.q_rot,
                &self.o_lat,
                &self.mla_out,
                &self.g,
                &self.u,
                &self.a,
                &self.moe_pws,
                &self.attn_ws,
                &self.prefill_ws,
            ]);
        }
        let sum: u64 = b.iter().map(|d| d.bytes() as u64).sum();
        sum + self.prefill_arena.as_ref().map_or(0, |a| a.bytes() as u64)
    }

    /// The prefill KDA record carved out of the shared prefill arena of a CSA pack (`None` for a non-CSA pack, whose
    /// record is a standalone `kda::Record::alloc`).
    fn kda_prefill_record(&self, cfg: &BailingConfig, dims: kda::Dims, rows: usize) -> Option<kda::Record> {
        let l = alloc::prefill_arena_layout(cfg, self.rows)?;
        let a = self.prefill_arena.as_ref()?;
        let (off, _) = l.slot("kda_rec");
        let qkv = rows * dims.conv_dim() * 2;
        let g = rows * dims.v_dim() * 4;
        let beta = rows * dims.heads * 4;
        Some(kda::Record {
            dims,
            rows,
            qkv: a.subview(off, qkv),
            g: a.subview(off + qkv, g),
            beta: a.subview(off + qkv + g, beta),
        })
    }

    /// `CsaWork` carved out of the shared prefill arena of a CSA pack (`None` for a non-CSA pack).
    fn csa_work(&self, cfg: &BailingConfig) -> Option<gb_cuda::ling_csa::CsaWork> {
        let l = alloc::prefill_arena_layout(cfg, self.rows)?;
        let a = self.prefill_arena.as_ref()?;
        let v = |i: usize| {
            let name = [
                "csa.q_nope",
                "csa.q_rot",
                "csa.idx_q",
                "csa.wk_x",
                "csa.wkg_x",
                "csa.w_buf",
                "csa.q_lat",
                "csa.ctx",
                "csa.gate",
            ][i];
            let (off, len) = l.slot(name);
            a.subview(off, len)
        };
        Some(gb_cuda::ling_csa::CsaWork {
            q_nope: v(0),
            q_rot: v(1),
            idx_q: v(2),
            wk_x: v(3),
            wkg_x: v(4),
            w_buf: v(5),
            q_lat: v(6),
            ctx: v(7),
            gate: v(8),
            max_rows: alloc::csa_prefill_slice(self.rows),
        })
    }

    /// The CSA indexer `Scratch` carved out of the shared prefill arena of a CSA pack (`None` when the carved score
    /// rows are narrower than `max_context`'s stride, or for a non-CSA pack).
    fn csa_scratch(&self, cfg: &BailingConfig, max_context: usize) -> Option<gb_cuda::ling_csa::Scratch> {
        let l = alloc::prefill_arena_layout(cfg, self.rows)?;
        let a = self.prefill_arena.as_ref()?;
        let s_stride = gb_cuda::ling_csa::score_stride(max_context);
        if s_stride > alloc::csa_arena_score_stride(cfg) {
            return None;
        }
        let v = |name: &str| {
            let (off, len) = l.slot(name);
            a.subview(off, len)
        };
        Some(gb_cuda::ling_csa::Scratch {
            scores: v("csa.scores"),
            indices: v("csa.indices"),
            meta: v("csa.meta"),
            s_stride,
            max_context,
        })
    }
}

/// The EXL3 decode workspace a forward needs: the largest of every linear the forward runs. The shapes live in
/// `alloc::AllocPlan::exl3_ws_bytes` so the plan and the runtime agree by construction.
pub fn exl3_ws_bytes(cfg: &BailingConfig, rows: usize) -> usize {
    alloc::AllocPlan::exl3_ws_bytes(cfg, rows)
}

/// The direct-to-MMA prefill workspace a prefill chunk needs (LP3): the rotated fp16 input of the widest linear
/// the prefill forward runs (`glm_p2::workspace_bytes` = `rows * k * 2`), NOT the old pinned path's
/// `align(m*k*2) + align(k*n*2) + align(m*n*4)`: the trellis is decoded straight into the MMA's B fragments and no
/// fp16 `W_q` or fp32 `c` is materialized. The head stays on the decode kernels (`exl3_ws_bytes`). With the E4M3
/// prefill arm on, only the `< 64`-row P2 fallback needs it, so `alloc::exl3_prefill_workspace_bytes` caps it at 64 rows.
pub fn prefill_ws_bytes(cfg: &BailingConfig, rows: usize) -> usize {
    alloc::exl3_prefill_workspace_bytes(cfg, rows)
}

/// Device bytes of the KDA records and workspace the runtime allocates: one small record per KDA layer for decode/verify
/// windows, ONE shared prefill record and ONE shared workspace, both `prefill_rows` rows. Same items as
/// `alloc::AllocPlan::kda_items`.
pub fn kda_alloc_bytes(cfg: &BailingConfig, prefill_rows: usize) -> u64 {
    alloc::AllocPlan::kda_items(cfg, prefill_rows).iter().map(|i| i.bytes).sum()
}

/// `dst[..v.len()] = v` in the order of `st` (every per-step input of the model goes through here): a kernel launched on `st`
/// after this call reads the new bytes, and one launched before it (still queued, or still running) has read the old ones. The
/// bytes are copied into `stage`, which keeps them until the model's next [`BailingModel::sync`], so `v` may be a temporary.
/// `DevBuf::upload` would not do: it is a pageable `cudaMemcpy` on the legacy default stream, which the model's non-blocking
/// stream does not wait for, and it may return before its DMA lands.
/// The fused top-k's workspace past its per-row counters ([`TOPK_COUNTER_BYTES`]): the scratch another top-k may use on this buffer.
/// A non-owning view: it must not outlive `ws`.
fn topk_pools(ws: &DevBuf) -> core::mem::ManuallyDrop<DevBuf> {
    ws.slice(TOPK_COUNTER_BYTES, ws.bytes() - TOPK_COUNTER_BYTES)
}

fn put<T: Copy>(stage: &mut HostStage, dst: &mut DevBuf, v: &[T], st: &Stream, what: &str) -> Result<(), ModelError> {
    stage.upload(dst, v, st).map_err(|e: CudaError| ModelError::Config(format!("{what} upload: {e}")))
}

/// The two per-call rope row tables of a VL pack, `cos` and `sin` (`prefill_rows` rows of [`ROPE_ROW_BYTES`] each, written by
/// `stage_rope_rows` before every call). Each is a view of a block of its own, as every scratch buffer is: a call cuts its rows
/// out of them with `DevBuf::subview` (see [`rope_row_views`]), and `subview` only accepts a block-backed buffer.
fn rope_row_tables(prefill_rows: usize) -> Result<(DevBuf, DevBuf), ModelError> {
    let table = || DevBuf::zeroed_view(prefill_rows * ROPE_ROW_BYTES).map_err(|e| ModelError::Config(format!("rope rows: {e}")));
    Ok((table()?, table()?))
}

/// Rows `skip..skip + t` of the staged `cos` and `sin` tables, as owned views (so a caller can borrow them beside `&mut self.s`).
fn rope_row_views(cos: &DevBuf, sin: &DevBuf, skip: usize, t: usize) -> (DevBuf, DevBuf) {
    let (off, len) = (skip * ROPE_ROW_BYTES, t * ROPE_ROW_BYTES);
    (cos.subview(off, len), sin.subview(off, len))
}

/// Queue the image rows of one prefill call over the residual stream `hidden` (`images`: each run's call row and its bf16 rows, `h`
/// values a row). Queued on `st` after the embedding gather, so the features overwrite the rows the gather wrote for the placeholders.
fn stage_image_rows(
    stage: &mut HostStage,
    hidden: &DevBuf,
    st: &Stream,
    h: usize,
    call_rows: usize,
    images: &[(usize, &[u16])],
) -> Result<(), ModelError> {
    for &(row, feats) in images {
        let n = feats.len() / h.max(1);
        if h == 0 || n == 0 || feats.len() % h != 0 || row + n > call_rows {
            return Err(ModelError::Request(format!(
                "image rows {row}..{} of a {call_rows}-row call ({} values, {h} wide)",
                row + n,
                feats.len()
            )));
        }
        let mut dst = hidden.subview(row * h * 2, n * h * 2);
        stage.upload(&mut dst, feats, st).map_err(|e: CudaError| ModelError::Config(format!("image rows upload: {e}")))?;
    }
    Ok(())
}

/// Default rows of the 2-way set-associative host embedding row cache (`REXL3_LING_EMBED_CACHE_ROWS`): 16,384 rows
/// (8,192 sets x 2 ways), 128 MiB at `hidden = 4096`, zero GPU VRAM. Two ways per set stop even/odd or stride-8192
/// token-id collisions from thrashing the cache on a 4K prefill.
const DEFAULT_EMBED_CACHE_ROWS: usize = 16384;

/// Normalize a requested row count: `0` disables, anything else rounds up to a power of two `>= 2` (one full 2-way set).
fn normalize_embed_cache_rows(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        n.max(2).checked_next_power_of_two().unwrap_or(DEFAULT_EMBED_CACHE_ROWS)
    }
}

/// Parse `REXL3_LING_EMBED_CACHE_ROWS` (default [`DEFAULT_EMBED_CACHE_ROWS`], `0`/`off`/`false`/`no`/`none` = disabled; other
/// values rounded up to a power of two `>= 2` so the set mask is exact and the cache holds at least one 2-way set).
fn embed_cache_rows_from(raw: Option<&str>) -> usize {
    match raw {
        None => DEFAULT_EMBED_CACHE_ROWS,
        Some(v) => {
            let s = v.trim().to_ascii_lowercase();
            if matches!(s.as_str(), "0" | "off" | "false" | "no" | "none") {
                return 0;
            }
            let n = s.parse::<usize>().unwrap_or(DEFAULT_EMBED_CACHE_ROWS);
            normalize_embed_cache_rows(n)
        }
    }
}

/// `REXL3_LING_PF_TIMING`: when set (`1`/`on`/`true`/`yes`), print the host-side prefill phase wall times to stderr
/// (embedding gather/upload, trunk launch, post-chunk sync, head+top-k candidates, prefix snapshot) so a `pre+post_gpu`
/// CPU gap in the profile can be attributed to a phase without a new `nsys` run. Off by default: one `eprintln` per phase
/// per prefill chunk when set, nothing otherwise.
fn pf_timing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(std::env::var("REXL3_LING_PF_TIMING").ok().as_deref(), Some("1" | "on" | "ON" | "true" | "TRUE" | "yes" | "YES"))
    })
}

/// `REXL3_LING_EMBED_CACHE_ROWS`, read once per process.
fn embed_cache_rows_env() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        let raw = std::env::var("REXL3_LING_EMBED_CACHE_ROWS").ok();
        embed_cache_rows_from(raw.as_deref())
    })
}

/// A tiny 2-way set-associative host cache of bf16 embedding rows for a table read in place from its shard. On unified
/// memory the embedding table is file-backed (`EmbedBacking::Shard`) and its pages are reclaimable: under tight RAM the
/// kernel drops them and every `pread` of a token row stalls the whole GPU on cold NVMe I/O (`nsys`: ~4-6 ms per decode
/// round). A hit copies `row_bytes` bytes from host RAM; a miss reads the row once and stores it in its set. Two ways
/// per set mean a 2-way collision never evicts the other resident row, and a per-set one-bit LRU toggle picks the victim
/// so two repeatedly touched colliding ids both stay cached. Every byte returned is the table's byte, identical to the
/// uncached gather. Lazily allocated: nothing is reserved until the first shard lookup, so a device-copy table
/// (`EmbedBacking::Device`) pays zero bytes.
///
/// Any batch (`ids.len() >= EMBED_PREAD_MIN_IDS`) with an attached shard file scans the cache first, collects the
/// missing rows, deduplicates the missing token ids, and reads each unique missing row ONCE with sorted, parallel
/// `pread`s (`read_exact_at` on a shared `&File`, thread-safe and lock-free on Unix) directly into disjoint rows of the
/// host staging buffer, copying that row to any duplicate rows. Sorting turns the random token rows into near-sequential
/// file offsets and the threads overlap the cold NVMe reads; the cache is repopulated in request order so the final tags
/// and data match the serial gather exactly.
struct EmbedRowCache {
    /// Total rows (`sets * EMBED_CACHE_WAYS`); a power of two `>= 2`, `0` when disabled.
    cap: usize,
    row_bytes: usize,
    /// One tag per row slot (`u32::MAX` = empty; otherwise the token id stored in that row).
    tags: Vec<u32>,
    /// One bit per set: the way that is the next eviction victim (`0` or `1`).
    lru: Vec<u8>,
    /// `cap * row_bytes` bytes of cached rows, allocated on first lookup.
    data: Vec<u8>,
    /// The shard file the mapped table lives in (a `try_clone` of the sidecar's fd), for sorted parallel `pread` on
    /// multi-row batches; `None` falls back to the mapping (the serial gather).
    file: Option<std::sync::Arc<std::fs::File>>,
    /// Byte offset of the table's row 0 in `file` (`0` when no file is attached).
    table_offset: u64,
    /// Test-only: number of unique missing ids read in the last multi-row gather (proves batch deduplication).
    #[cfg(test)]
    last_unique_misses: usize,
}

/// Associativity of [`EmbedRowCache`]: two rows per set.
const EMBED_CACHE_WAYS: usize = 2;
/// Fewest ids in a gather that takes the scan-then-pread path (a 4-7 token cold decode round still benefits from
/// parallel NVMe reads, so this is 4 rather than 32).
const EMBED_PREAD_MIN_IDS: usize = 4;
/// Fewest unique cache misses that read in parallel instead of through the mapping.
const EMBED_PREAD_MIN_MISSES: usize = 4;
/// Cap on the pread worker threads of one gather.
const EMBED_PREAD_MAX_THREADS: usize = 8;

/// Sorted parallel `pread` of the missed rows directly into the disjoint rows of `out`: `misses` sorted by token id
/// ascending, each worker reading a contiguous tag range with `FileExt::read_exact_at` on the shared `&File`. Returns
/// the first I/O error; the caller then falls back to the mapping copy.
#[cfg(unix)]
fn embed_pread_rows_sorted(
    file: &std::fs::File,
    table_offset: u64,
    row_bytes: usize,
    misses: &[(usize, u32)],
    out: &mut [u8],
) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let threads = misses.len().clamp(1, EMBED_PREAD_MAX_THREADS);
    let per = misses.len().div_ceil(threads);
    let out_addr = out.as_mut_ptr() as usize;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for chunk in misses.chunks(per) {
            handles.push(scope.spawn(move || -> std::io::Result<()> {
                for &(row, tag) in chunk {
                    // SAFETY: every row index in `misses` is unique (one per id) and the chunks are disjoint, so each
                    // thread writes a disjoint `row_bytes` row of `out` for the whole call.
                    let dst = unsafe { std::slice::from_raw_parts_mut((out_addr as *mut u8).add(row * row_bytes), row_bytes) };
                    file.read_exact_at(dst, table_offset + tag as u64 * row_bytes as u64)?;
                }
                Ok(())
            }));
        }
        let mut first_err: Option<std::io::Error> = None;
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(std::io::Error::new(std::io::ErrorKind::Other, "embed pread worker thread panicked"));
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

impl EmbedRowCache {
    fn new(rows: usize, row_bytes: usize) -> Self {
        let cap = normalize_embed_cache_rows(rows);
        Self {
            cap,
            row_bytes,
            tags: Vec::new(),
            lru: Vec::new(),
            data: Vec::new(),
            file: None,
            table_offset: 0,
            #[cfg(test)]
            last_unique_misses: 0,
        }
    }

    /// Number of 2-way sets (`cap / 2`); `>= 1` whenever the cache is enabled.
    #[inline]
    fn n_sets(&self) -> usize {
        self.cap / EMBED_CACHE_WAYS
    }

    /// Set index for a token id: `id & (n_sets - 1)`.
    #[inline]
    fn set_of(&self, id: u32) -> usize {
        (id as usize) & (self.n_sets() - 1)
    }

    /// Look up `tag`: on a hit, mark its way most-recently-used and return the flat row slot; `None` on a miss.
    #[inline]
    fn lookup_hit(&mut self, tag: u32) -> Option<usize> {
        let base = self.set_of(tag) * EMBED_CACHE_WAYS;
        if self.tags[base] == tag {
            self.lru[base / EMBED_CACHE_WAYS] = 1;
            Some(base)
        } else if self.tags[base + 1] == tag {
            self.lru[base / EMBED_CACHE_WAYS] = 0;
            Some(base + 1)
        } else {
            None
        }
    }

    /// Store a row for `tag`: if the tag is already resident, overwrite it in place and mark it most-recently-used;
    /// otherwise replace the set's LRU victim way and flip the victim to the other way.
    fn store(&mut self, tag: u32, row: &[u8]) {
        let rb = self.row_bytes;
        let set = self.set_of(tag);
        let base = set * EMBED_CACHE_WAYS;
        let slot = if self.tags[base] == tag {
            self.lru[set] = 1;
            base
        } else if self.tags[base + 1] == tag {
            self.lru[set] = 0;
            base + 1
        } else {
            let way = (self.lru[set] & 1) as usize;
            self.lru[set] = (1 - way) as u8;
            base + way
        };
        let off = slot * rb;
        self.data[off..off + rb].copy_from_slice(row);
        self.tags[slot] = tag;
    }

    fn from_env(row_bytes: usize) -> Self {
        Self::new(embed_cache_rows_env(), row_bytes)
    }

    /// Attach the shard file the table is mapped from (the sidecar's fd clone + table byte offset), enabling the
    /// sorted parallel `pread` path on multi-row gathers. No-op when the clone fails (the mapping path still works).
    fn attach_shard_file(&mut self, file: &std::fs::File, table_offset: u64) {
        if let Ok(f) = file.try_clone() {
            self.file = Some(std::sync::Arc::new(f));
            self.table_offset = table_offset;
        }
    }

    #[cfg(test)]
    fn enabled(&self) -> bool {
        self.cap != 0
    }

    /// Whether lookups of `row_bytes`-wide rows go through this cache (enabled and shaped for the table).
    fn active(&self, row_bytes: usize) -> bool {
        self.cap != 0 && self.row_bytes == row_bytes
    }

    /// Host bytes currently reserved (0 until the first [`Self::gather`]).
    #[cfg(test)]
    fn allocated_bytes(&self) -> usize {
        self.tags.len() * std::mem::size_of::<u32>() + self.lru.len() + self.data.len()
    }

    fn ensure_allocated(&mut self) {
        if self.tags.is_empty() {
            self.tags = vec![u32::MAX; self.cap];
            self.lru = vec![0u8; self.n_sets()];
            self.data = vec![0u8; self.cap * self.row_bytes];
        }
    }

    /// Gather rows `ids` of the table at `base` into `out` through the cache (a hit copies the cached row, a miss reads the
    /// mapping and fills the set; ids outside `0..vocab` give a zero row and leave the cache untouched). Multi-row
    /// batches with an attached shard file read their misses with sorted parallel `pread`s instead of the mapping; the
    /// output bytes and cache state are bit-identical to the serial mapping gather.
    ///
    /// # Safety
    /// `base` must be readable for `vocab * row_bytes` bytes for the duration of the call.
    unsafe fn gather(&mut self, base: *const u8, vocab: usize, ids: &[i32], out: &mut [u8]) {
        assert_eq!(out.len(), ids.len() * self.row_bytes, "the output holds one row per id");
        self.ensure_allocated();
        let rb = self.row_bytes;
        if ids.len() >= EMBED_PREAD_MIN_IDS && self.file.is_some() {
            let file = self.file.clone().expect("checked above");
            self.gather_multi_row(base, vocab, ids, out, &file, self.table_offset);
            return;
        }
        for (dst, &id) in out.chunks_exact_mut(rb).zip(ids) {
            if id < 0 || id as usize >= vocab {
                dst.fill(0);
                continue;
            }
            let tag = id as u32;
            if let Some(slot) = self.lookup_hit(tag) {
                let off = slot * rb;
                dst.copy_from_slice(&self.data[off..off + rb]);
            } else {
                std::ptr::copy_nonoverlapping(base.add(id as usize * rb), dst.as_mut_ptr(), rb);
                self.store(tag, dst);
            }
        }
    }

    /// Scan-then-read path of [`Self::gather`] for a multi-row batch with the shard file attached.
    ///
    /// # Safety
    /// Same contract as [`Self::gather`].
    unsafe fn gather_multi_row(
        &mut self,
        base: *const u8,
        vocab: usize,
        ids: &[i32],
        out: &mut [u8],
        file: &std::fs::File,
        table_offset: u64,
    ) {
        let rb = self.row_bytes;
        // Scan the batch: copy hits straight from the cache, record misses in request order.
        let mut miss_rows: Vec<(usize, u32)> = Vec::new();
        for (row, &id) in ids.iter().enumerate() {
            let dst = &mut out[row * rb..(row + 1) * rb];
            if id < 0 || id as usize >= vocab {
                dst.fill(0);
                continue;
            }
            let tag = id as u32;
            if let Some(slot) = self.lookup_hit(tag) {
                let off = slot * rb;
                dst.copy_from_slice(&self.data[off..off + rb]);
            } else {
                miss_rows.push((row, tag));
            }
        }
        if miss_rows.is_empty() {
            return;
        }
        // Deduplicate the missing token ids: sort by (tag, row) ascending and keep the lowest row per tag, so each
        // unique missing row is read from the shard ONCE (a 260x repeated prompt reads its ~180 unique rows, not 4,629).
        // Sorted by tag ascending, the reads also walk the shard near-sequentially.
        let mut uniq: Vec<(usize, u32)> = miss_rows.clone();
        uniq.sort_unstable_by_key(|&(row, tag)| (tag, row));
        uniq.dedup_by_key(|e| e.1);
        #[cfg(test)]
        {
            self.last_unique_misses = uniq.len();
        }
        let mmap_unique = |uniq: &[(usize, u32)], out: &mut [u8]| {
            for &(row, tag) in uniq {
                let dst = &mut out[row * rb..(row + 1) * rb];
                std::ptr::copy_nonoverlapping(base.add(tag as usize * rb), dst.as_mut_ptr(), rb);
            }
        };
        #[cfg(unix)]
        {
            if uniq.len() >= EMBED_PREAD_MIN_MISSES {
                if embed_pread_rows_sorted(file, table_offset, rb, &uniq, out).is_err() {
                    // The mapping is the same shard bytes; fall back to it so an exotic I/O error never fails a step.
                    mmap_unique(&uniq, out);
                }
            } else {
                mmap_unique(&uniq, out);
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (file, table_offset);
            mmap_unique(&uniq, out);
        }
        // Copy each unique row into the duplicate miss rows of the same token id.
        let out_base = out.as_mut_ptr();
        for &(row, tag) in &miss_rows {
            let idx = uniq.binary_search_by_key(&tag, |&(_, t)| t).expect("every miss row's tag is in uniq");
            let first_row = uniq[idx].0;
            if first_row != row {
                // SAFETY: unique rows and duplicate rows are disjoint row indices of `out`.
                std::ptr::copy_nonoverlapping(out_base.add(first_row * rb), out_base.add(row * rb), rb);
            }
        }
        // Repopulate the cache in request order (a duplicate tag refreshes in place; the 2-way LRU picks the victim).
        for &(row, tag) in &miss_rows {
            self.store(tag, &out[row * rb..(row + 1) * rb]);
        }
    }
}

/// Rows `ids` of the embedding table into the start of `dst` (bf16 `[ids.len(), hidden]`), in the order of `st`, for a table the GPU
/// reads in place from its shard (`load::embed_in_place`): the rows are gathered on the host, from the shard's page cache, into the
/// scratch `host_rows`, and `stage` queues one `cudaMemcpyAsync` of them. The GPU never touches the mapping: a first read of a
/// file-backed page by a kernel is a GPU page fault, whatever the kernel: 0.1 to 0.15 ms per row measured on a warm page cache (a row
/// is 8 KiB, 2 or 3 pages), 10 us once the page is mapped, more for a page that must come off the disk, so 170 ms for a 2048-row
/// prefill chunk and 2 to 4 ms for the one new token of a decode round. The CPU maps the same page in under 1 us (2048 rows: 1 to 3 ms).
/// The recent rows are held in [`EmbedRowCache`], so a hit avoids re-reading (or re-page-faulting) the shard entirely.
/// Every output byte is the table's byte (an id outside `0..vocab` gives a zero row, as the `gb_embed` kernel does).
fn embed_rows_in_place(
    stage: &mut HostStage,
    host_rows: &mut Vec<u8>,
    cache: &mut EmbedRowCache,
    table: &DevBuf,
    vocab: usize,
    hidden: usize,
    ids: &[i32],
    dst: &mut DevBuf,
    st: &Stream,
) -> Result<(), ModelError> {
    let block = table.block().ok_or_else(|| ModelError::Config("the embedding table is not a view of a mapping".into()))?;
    let base = block.host_ptr_at(0).cast_const();
    let row_bytes = hidden * 2;
    host_rows.resize(ids.len() * row_bytes, 0);
    // SAFETY: `base` is the start of the read-only mapping of `vocab * hidden` bf16 values that `table` views, alive as long as `table`
    unsafe {
        if cache.active(row_bytes) {
            cache.gather(base, vocab, ids, host_rows);
        } else {
            super::load::gather_rows(base, vocab, row_bytes, ids, host_rows);
        }
    }
    stage.upload(dst, host_rows, st).map_err(|e: CudaError| ModelError::Config(format!("embedding rows upload: {e}")))
}

impl Scratch {
    /// Router logits `[rows, E]` **fp32** = `x @ router^T` (router bf16 `[E, H]`; Ling-3.1's `router_dtype = "fp32"`: the logit is NOT
    /// rounded through bf16). `tensor_core` (P2 prompt rows) runs the row-invariant MMA kernel (`mla_gated::router_rows_f32`) for
    /// narrow prompt chunks and the cuBLAS BF16 tensor-op GEMM (`mla_gated::bf16_router_f32`, `REXL3_LING_ROUTER_CUBLAS=1`,
    /// default OFF, for `rows >= 256`) for wide prefill chunks; every other call (P2 decode / verify windows, and every row under P1) runs
    /// the scalar `bf16_linear_f32` kernel. The decode/verify kernels are fixed-order reductions per (row, column) at every row
    /// count, so a row's logits do not depend on the call's row count and `cached == cold`. cuBLAS picks its algorithm by M, so
    /// the wide-chunk arm is NOT row-count invariant across the 256-row cut; that is why it is opt-in and the default MMA
    /// router stays row-count invariant (opting in trades the 4K-prefill 80.8 ms `gb_mlag_router_mma_f32` launch for the ~12 ms cuBLAS GEMM).
    fn moe_logits_f32(
        &mut self,
        stream: &Stream,
        router: &DevBuf,
        h: usize,
        e: usize,
        rows: usize,
        tensor_core: bool,
    ) -> Result<(), ModelError> {
        let mut y = self.moe_logits.subview(0, rows * e * 4);
        if tensor_core {
            // cuBLAS transpose mapping (verified in `router_cublas_transpose_tests`): row-major `y[rows, e] = x[rows, h] @ w[e, h]^T`
            // is column-major `C_cm[e, rows] = A_cm[h, e]^T @ B_cm[h, rows]`, where `A_cm` is `w`'s bytes (`lda = h`) and `B_cm`
            // is `x`'s bytes (`ldb = h`), so `cublasGemmEx(OP_T, OP_N, m = e, n = rows, k = h, lda = h, ldb = h, ldc = e)` writes
            // `y`'s bytes as fp32 (`mla_gated.cu::bf16_linear_cublas_`).
            if router_cublas_enabled(rows, h, e) {
                mla_gated::bf16_router_f32(&self.norm, router, &mut y, rows, h, e, stream)
            } else {
                mla_gated::router_rows_f32(&self.norm, router, &mut y, rows, h, e, stream)
            }
        } else {
            // the single-wave multi-row GEMV (bit-identical per (row, column) to the scalar kernel; ling_kda_proj_fused)
            gb_cuda::ling_kda_proj_fused::bf16_linear_f32(&self.norm, router, &mut y, rows, h, e, stream)
        }
        .map_err(|e| ModelError::Config(format!("router linear: {e}")))?;
        Ok(())
    }
}

/// Smallest prompt row count routed to the cuBLAS BF16->F32 router GEMM (`REXL3_LING_ROUTER_CUBLAS`). Narrower calls keep the
/// row-invariant MMA kernel (`mla_gated::router_rows_f32`), whose per-row cost is what the decode/verify windows and small
/// prefill tails need; the cuBLAS GEMM only wins on wide prefill chunks (4K rows: 80.8 ms -> ~12 ms).
const ROUTER_CUBLAS_MIN_ROWS: usize = 256;

/// Pure eligibility rule: `rows >= 256`, the flag on, and the shape cuBLAS accepts (`k % 256 == 0`, `n % 64 == 0` for
/// `gb_mlag_bf16_router_f32`). Split from the environment read so the threshold and the rollback are unit-tested without a device.
fn router_cublas_enabled_with(rows: usize, h: usize, e: usize, flag_on: bool) -> bool {
    flag_on && rows >= ROUTER_CUBLAS_MIN_ROWS && h % 256 == 0 && e % 64 == 0
}

/// Pure toggle for `REXL3_LING_ROUTER_CUBLAS`: unset is OFF (opt-in via `1`/`on`/`true`/`yes`).
fn parse_router_cublas_toggle(v: Option<&str>) -> bool {
    v.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `REXL3_LING_ROUTER_CUBLAS` (default OFF; `1`/`on`/`true`/`yes` = opt in to the cuBLAS wide-chunk GEMM), read once per
/// process. The cuBLAS GEMM picks its algorithm by M, so it is NOT row-count invariant across the 256-row cut; keeping the
/// row-invariant MMA router as the default preserves 100% row-count invariance and prefix-cache bit-identity for Ling-3.1,
/// Ling-3.2 and Ling-3.3.
fn router_cublas_env_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_router_cublas_toggle(std::env::var("REXL3_LING_ROUTER_CUBLAS").ok().as_deref()))
}

/// Whether `moe_logits_f32` routes a prompt of `rows` rows through the cuBLAS BF16->F32 GEMM.
fn router_cublas_enabled(rows: usize, h: usize, e: usize) -> bool {
    router_cublas_enabled_with(rows, h, e, router_cublas_env_on())
}

/// Whether a decode/verify window of `rows` rows may take the `ling_fmoe` fused-router launch
/// (`gb_ling_fmoe_forward_with_router`, which validates `T <= 32`): the Ling-3.1 MoE shape (H = 4096, NE = 512, group
/// routing) with rows within [`FUSED_ROUTER_ROWS`]. Pure form for tests.
pub fn fused_router_eligible(
    prefill: bool,
    rows: usize,
    h: usize,
    routed_experts: usize,
    n_group: usize,
    topk_group: usize,
) -> bool {
    !prefill && rows <= FUSED_ROUTER_ROWS && h == 4096 && routed_experts == 512 && n_group >= 2 && topk_group >= 1
}

/// One window's layout, until its commit is applied.
pub struct WindowRec {
    pub seq_slot: Vec<i32>,
    pub seq_len: Vec<usize>,
    pub rows: usize,
}

/// The active speculative-tree window metadata: the committed prefix ends at `base_pos`; `rows` nodes sit at
/// `base_pos + depth[r]` and are verified with the KDA/CSA tree kernels, then committed along the accepted path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveTree {
    pub slot: usize,
    pub base_pos: usize,
    pub rows: usize,
    /// Byte r = parent row of r (`0xFF` for the root).
    pub parents_u64: u64,
    /// Byte r = depth row of r.
    pub depths_u64: u64,
    /// Byte r = ancestor bitmask of r (inclusive: bits 0 and r always set, bit j set iff j is on root-to-r path).
    pub anc_mask: u64,
}

pub struct BailingModel {
    pub cfg: BailingConfig,
    pub dev: BailingDevice,
    pub embedding: EmbeddingSidecar,
    pub stream: Stream,
    /// Stream-ordered host->device staging (the batch arrays, the block table): no legacy-stream pageable `memcpy` races,
    /// no sync between an upload and the kernel that reads it (`HostStage`; see #192).
    pub stage: HostStage,
    pub slots: usize,
    pub max_context: usize,
    /// Rows of one prefill chunk: the widest trunk call. All prefill scratch, the shared prefill KDA record and the KDA
    /// workspace are sized for it (`alloc::prefill_chunk_for`, default `DEFAULT_PREFILL_ROWS`).
    pub prefill_rows: usize,
    /// KDA layer `l` -> ordinal among KDA layers.
    pub kda_ord: Vec<usize>,
    pub pools: Vec<kda::Pool>,
    /// One small record per KDA layer (`alloc::KDA_WINDOW_RECORD_ROWS` rows): decode/verify window replay/commit.
    pub recs: Vec<kda::Record>,
    /// ONE shared prefill record (`prefill_rows` rows): a prefill chunk commits each KDA layer before the next runs, so
    /// the layers do not need concurrent prefill-sized records (63 x 512 rows -> 63 window records + 1 prefill record).
    pub prefill_kda_rec: kda::Record,
    pub kda_ws: kda::Workspace,
    /// Per-`(seq, head)` window+norm last-block counters (`n_seq * heads` i32s, zeroed once; the fused kernel
    /// self-resets them on every call).
    pub kda_head_cnt: DevBuf,
    /// The batched commit-tail layer table for `kda::commit_tail_all` (`n_kda * 24` bytes: the raw record rows,
    /// conv pool and parity pointers of every KDA layer, fixed for the model's lifetime).
    pub kda_commit_layers: DevBuf,
    /// The batched tree-commit layer table for `ling_kda_fused::commit_tree_all` (`n_kda * 64` bytes: `TreeCommitLayer`
    /// descriptors for every KDA layer, fixed for the model's lifetime).
    pub kda_tree_commit_layers: DevBuf,
    pub kda_params: Params,
    /// MLA layer `l` (trunk only) -> ordinal among MLA layers.
    pub mla_ord: Vec<usize>,
    pub mla_caches: Vec<MlaGatedCache>,
    /// The MTP layer's cache ordinal (`mla_caches[mtp_mla_ord]`): the trunk MLA count of the pack (`BailingConfig::mtp_mla_ord`).
    pub mtp_mla_ord: usize,
    /// The flat pack's position-indexed RoPE tables (`[max_context][32]` f32, cos and sin). A VL pack's `cos` / `sin` are its per-call
    /// row tables (`[prefill_rows][32]`, see `rope_per_row`), written by `stage_rope_rows` before every call that reads them.
    pub cos: DevBuf,
    pub sin: DevBuf,
    /// `true` for a VL pack: its MLA calls read the row tables (each row its own (T, H, W) rotation); a flat pack reads the position tables.
    rope_per_row: bool,
    /// The RoPE inverse frequencies and attention factor of the pack (`rope::inv_freq`), from which the VL rows are built.
    rope_inv: Vec<f64>,
    rope_attention: f64,
    /// Per slot: the rope position minus the cache index of every later token (3-D M-RoPE after an image). Zero for text; the
    /// backend sets it with `set_rope_delta` after `vision::get_rope_index`, and an image prompt also records its per-row (T, H, W)
    /// triples in `mm_rope3`.
    rope_delta: Vec<i32>,
    /// Per slot, the (T, H, W) triple of every row of the last expanded image prompt (`prefill_piece_mm`'s `rope3`), flattened
    /// `[rows, 3]`. Empty for a text prompt. The MTP drafter's absorbed rows read it (`mtp_absorb`), so an image's rows keep their H
    /// and W and the text rows before or between images keep their own T, instead of every row taking `cache index + delta`.
    mm_rope3: Vec<Vec<i32>>,
    pub table: BlockTable,
    pub slot_pages: Vec<Vec<u32>>,
    pub free_blocks: Vec<u32>,
    pub s: Scratch,
    /// Zero-copy EXL3 views of every MoE layer's shared expert (`gate`, `up`, `down`), addressed through the
    /// layer's `MoeDevice` tables (the shared slot is entry `routed_experts`); `None` for dense layers or when the
    /// views cannot be built (the shared expert then stays inside `ling_fmoe`).
    shared_experts: Vec<Option<[Lin; 3]>>,
    pub pending: BTreeMap<usize, usize>,
    pub last_window: Option<WindowRec>,
    /// The speculative-tree window being forwarded right now (`None` for linear/prefill forwards).
    pub active_tree: Option<ActiveTree>,
    /// The last completed speculative-tree window, awaiting [`BailingModel::commit_tree_path`].
    pub last_tree: Option<ActiveTree>,
    /// 64-byte device metadata buffer (`uint64_t tree_meta[8]`) staged before each speculative-tree forward so the
    /// `_dev` KDA/CSA tree kernels capture cleanly in a CUDA graph.
    pub tree_meta: DevBuf,
    pub mtp: Option<MtpState>,
    /// The bf16 embedding table `[vocab, hidden]`: the shard's own bytes in place where the GPU reads pageable memory
    /// (`load::embed_in_place`), whose rows the host gathers (`embed_rows_in_place`), a device copy otherwise, whose rows `glue::embed` gathers.
    pub embed_dev: DevBuf,
    /// `embed_dev` is the shard's bytes in place (host memory), not a device copy.
    embed_in_place: bool,
    /// Host scratch the rows of a step are gathered into before their copy (up to `prefill_rows * hidden * 2` bytes, 16 MiB at the default
    /// chunk; empty until the first step).
    embed_host: Vec<u8>,
    /// Direct-mapped host cache of recent embedding rows (`REXL3_LING_EMBED_CACHE_ROWS`, default 8,192 slots = 64 MiB at
    /// `hidden = 4096`, lazily allocated on the first shard lookup; disabled by `0`; unused for a device-copy table).
    embed_cache: EmbedRowCache,
    /// Device-resident MTP tap rings (`bf16 [CAP_TAPS, hidden]` per slot): D2D copies only, host copies at snapshots.
    pub dev_taps: Vec<DevBuf>,
    /// The finished prompt's last logits row of each slot whose request reads full rows (`keep_head_row`, on the host): the engine
    /// samples a burst's prompts after the call that ran all their heads, and each head overwrote `s.logits` row 0.
    pub head_rows: crate::full_row::HostRows,
    /// CUDA graphs of the trunk decode/verify kernels, keyed by window shape.
    graphs: GraphLru<WindowGraphKey, Graph>,
    /// Shapes already run eagerly once (the second visit captures, later ones replay).
    seen_shapes: HashSet<WindowGraphKey>,
    /// Graph replay is on; a refused capture falls back to eager runs.
    use_graphs: bool,
    /// The prefix-cache snapshot slots (`None`: the cache is off).
    pub snaps: Option<SnapPool>,
    /// The NVMe spill store (`None`: the host-RAM cache), when a writable cache directory exists at boot.
    pub spill: Option<SpillStore>,
    /// The Gated-MLA arithmetic contract of this model (`contract.rs`): the process's at construction. P1
    /// runs the scalar `mla_gated` kernels; P2 the tensor-core `ling_mla_attn` kernels for prefill, verify,
    /// decode and L72 alike (the arithmetic is a property of the model, not of the call type).
    pub mla_contract: PrefillContract,
    /// The loaded Ling-3.3 DSpark drafter (`dspark_config` + draft index), when speculative drafting is enabled.
    pub dspark: Option<super::dspark::LingDsparkDrafter>,
    /// Host positions and slots of the current trunk call's rows (for DSpark tap capture at the target layers).
    /// Last window's per-row positions and slot ids (`last_positions` / `last_slots`), and its longest sequence
    /// length (`last_max_seq_len`, a graph-key input because it gates the full fused KDA decode launch).
    last_positions: Vec<i32>,
    last_slots: Vec<i32>,
    last_max_seq_len: usize,
    /// Ling-3.3 CSA indexer state (planes + scratch), one per CSA layer, when `cfg.is_csa()`.
    csa_planes: Vec<Option<gb_cuda::ling_csa::IndexerPlanes>>,
    csa_scratch: Option<gb_cuda::ling_csa::Scratch>,
    /// The shared device-resident CSA per-call working buffers (`q_nope`/`q_rot`/`idx_q`/`wk_x`/`wkg_x`/`w_buf`/`q_lat`/
    /// `ctx`/`gate`), allocated once at `prefill_rows` rows when `cfg.is_csa()` so the attention path never uploads or
    /// allocates per call.
    csa_work: Option<gb_cuda::ling_csa::CsaWork>,
    /// The row identities `0..MAX_ROWS` (i32) used to index a VL pack's staged per-row RoPE tables from the CSA query /
    /// indexer rope kernels (which otherwise index a position table by absolute cache position).
    csa_rope_pos: Option<DevBuf>,
    /// Small pre-allocated device rows for the DSpark draft's anchor/mask embeddings (`bf16 [1, hidden]` each).
    dspark_anchor: DevBuf,
    dspark_mask: DevBuf,
    /// One `WINDOW_ROWS * hidden * 2`-byte staging buffer per DSpark target tap layer: decode/verify targets copy
    /// `self.s.hidden` into these at a fixed offset inside the captured trunk graph, and `forward_trunk` then scatters the
    /// staged rows into the per-slot rings using the live batch positions (CUDA-graph-safe).
    dspark_tap_stage: Vec<DevBuf>,
}

/// One active slot's ask for the batched multi-slot DSpark drafter (`BailingModel::dspark_propose_batch`): the slot
/// index, its token history ending with the sampled anchor token (not yet through the trunk), and the draft cap.
pub struct DSparkAsk<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub max: usize,
}

impl BailingModel {
    pub fn new(
        cfg: BailingConfig,
        dev: BailingDevice,
        embedding: EmbeddingSidecar,
        slots: usize,
        kv_tokens: usize,
        with_mtp: bool,
        prefill_rows: usize,
    ) -> Result<Self, ModelError> {
        // A VL pack (`mrope_section`) runs the 3-axis M-RoPE: each of its MLA calls reads one row table per row, built from the
        // row's own (T, H, W) and staged before the call (`stage_rope_rows`). The YaRN tables are the same tables with the
        // attention factor folded in, built below.
        // YaRN with `mscale_all_dim` scales the MLA softmax by m^2; the attend kernels take a fixed 192^-1/2 scale, so refuse it by name.
        if let super::config::RopeScaling::Yarn(y) = cfg.mla.rope_scaling {
            if y.mscale_all_dim.is_some_and(|d| d != 0.0) {
                return Err(ModelError::NotBuilt(
                    "bailing_moe_v3: YaRN with mscale_all_dim scales the MLA softmax (m^2); the attend kernels take a fixed 192^-1/2 scale".into(),
                ));
            }
        }
        let prefill_rows = alloc::prefill_chunk_for(prefill_rows);
        let max_context = kv_tokens.max(256);
        let n_pages = max_context.div_ceil(256).max(1);
        // non-blocking: CUDA graph capture (`Graph::begin`) requires a stream that does not order with the legacy default
        // stream, so every per-step upload goes through `stage` (`put`), in the stream's order
        let stream = Stream::new_nonblocking().map_err(|e| ModelError::Config(format!("stream: {e}")))?;
        gb_cuda::exl3_linear::prefill_init().map_err(|e| ModelError::Config(format!("exl3 prefill init: {e}")))?;
        // Blackwell programmatic dependent launch (GB10/P1000): a launch may start while its predecessor still runs, only
        // reading the predecessor's writes after `pdl_wait` (exl3_linear.cu / pdl.cuh). Default all families (7); the
        // `REXL3_GLM_PDL` env (0..7) overrides.
        let pdl = std::env::var("REXL3_GLM_PDL").ok().and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(7) & 7;
        gb_cuda::exl3_linear::set_pdl_mask(pdl).map_err(|e| ModelError::Config(format!("pdl mask: {e}")))?;
        let kda_layers: Vec<usize> =
            (0..cfg.layers.len()).filter(|&l| cfg.layers[l].mixer == crate::family::Mixer::Kda).collect();
        let mla_layers: Vec<usize> =
            (0..cfg.layers.len()).filter(|&l| cfg.layers[l].mixer != crate::family::Mixer::Kda).collect();
        let n_mla = mla_layers.len() + usize::from(with_mtp);
        let mtp_mla_ord = cfg.mtp_mla_ord();
        let dims = kda::Dims { heads: cfg.kda.heads, hidden: cfg.hidden };
        let params = Params { lower: KDA_LOWER, eps: RMS_EPS, round: kda::Round::NearestEven, r_step: 8 };
        let mut pools = Vec::with_capacity(kda_layers.len());
        let mut recs = Vec::with_capacity(kda_layers.len());
        for _ in &kda_layers {
            pools.push(kda::Pool::new(dims, slots).map_err(|e| ModelError::Config(format!("kda pool: {e}")))?);
            recs.push(
                kda::Record::alloc(dims, alloc::KDA_WINDOW_RECORD_ROWS)
                    .map_err(|e| ModelError::Config(format!("kda record: {e}")))?,
            );
        }
        // one shared prefill record + one shared workspace, both prefill-chunk sized. On a CSA pack the record is carved
        // out of the shared mixer arena (`Scratch::kda_prefill_record`), where it shares bytes with the CSA/MLA-only
        // buffers; a non-CSA pack allocates it standalone.
        let s = Scratch::new(&cfg, prefill_rows)?;
        let prefill_kda_rec = match s.kda_prefill_record(&cfg, dims, prefill_rows) {
            Some(r) => r,
            None => kda::Record::alloc(dims, prefill_rows).map_err(|e| ModelError::Config(format!("kda prefill record: {e}")))?,
        };
        let kda_ws = kda::Workspace::alloc(dims, prefill_rows).map_err(|e| ModelError::Config(format!("kda workspace: {e}")))?;
        // the decode window's per-(seq, head) counters, and one more: the prefill commit's grid-wide counter at index `heads`
        // (`ling_kda_fused::chunk_norm_commit_fused`; every counter self-resets, and the kernels run in stream order)
        let kda_head_cnt =
            DevBuf::zeroed((slots.max(1) * dims.heads + 1) * 4).map_err(|e| ModelError::Config(format!("kda head cnt: {e}")))?;
        // the batched commit-tail layer table (raw record rows / conv pool / parity pointers of every KDA
        // layer): built once here; the device addresses are stable for the model's lifetime
        let mut commit_bytes = Vec::with_capacity(kda_layers.len() * 24);
        let mut tree_commit_bytes = Vec::with_capacity(kda_layers.len() * 64);
        for (ord, &l) in kda_layers.iter().enumerate() {
            commit_bytes.extend_from_slice(&(recs[ord].qkv.ptr() as usize as u64).to_le_bytes());
            commit_bytes.extend_from_slice(&(pools[ord].conv.ptr() as usize as u64).to_le_bytes());
            commit_bytes.extend_from_slice(&(pools[ord].parity.ptr() as usize as u64).to_le_bytes());
            let MixerDevice::Kda(k) = &dev.layers[l].mixer else {
                unreachable!("kda_layers contains only KDA layers");
            };
            let w = k.view(&dev.kda_dummies);
            let entry = gb_cuda::ling_kda_fused::tree_commit_layer_entry(
                recs[ord].qkv.ptr().cast_const(),
                w.conv_w.ptr().cast_const(),
                pools[ord].conv.ptr(),
                recs[ord].g.ptr() as *const f32,
                recs[ord].beta.ptr() as *const f32,
                pools[ord].s.ptr() as *mut f32,
                pools[ord].parity.ptr() as *mut i32,
            );
            tree_commit_bytes.extend_from_slice(&entry.to_bytes());
        }
        let kda_commit_layers =
            DevBuf::from_slice(&commit_bytes).map_err(|e| ModelError::Config(format!("kda commit layers: {e}")))?;
        let kda_tree_commit_layers =
            DevBuf::from_slice(&tree_commit_bytes).map_err(|e| ModelError::Config(format!("kda tree commit layers: {e}")))?;
        let mut mla_caches = Vec::with_capacity(n_mla);
        for _ in 0..n_mla {
            mla_caches.push(MlaGatedCache::new(n_pages, Dtype::BF16).map_err(|e| ModelError::Config(format!("mla cache: {e}")))?);
        }
        // The RoPE tables. A flat pack reads the position-indexed tables: the Ling-3.1 default through `mla_gated::rope_tables`
        // (unchanged bits), or YaRN with its attention factor folded in (`rope::position_tables`). A VL pack reads per call: its
        // `cos` / `sin` are the `[prefill_rows][32]` row tables that `stage_rope_rows` writes before each call, and it builds no
        // position table (no row reads one of its entries).
        let rope_per_row = cfg.mrope_section.is_some();
        let (rope_inv, rope_attention) =
            super::rope::inv_freq(cfg.mla.qk_rope_head_dim, cfg.mla.rope_theta, cfg.mla.rope_scaling);
        let (cos, sin) = if rope_per_row {
            rope_row_tables(prefill_rows)?
        } else {
            let (cos, sin) = match cfg.mla.rope_scaling {
                super::config::RopeScaling::Default => mla_gated::rope_tables(max_context, cfg.mla.rope_theta as f32),
                _ => super::rope::position_tables(max_context, &rope_inv, rope_attention),
            };
            (
                DevBuf::from_slice(&cos).map_err(|e| ModelError::Config(format!("rope cos: {e}")))?,
                DevBuf::from_slice(&sin).map_err(|e| ModelError::Config(format!("rope sin: {e}")))?,
            )
        };
        let table = BlockTable::from_host(&vec![Vec::new(); slots], n_pages)
            .map_err(|e| ModelError::Config(format!("block table: {e}")))?;
        let free_blocks: Vec<u32> = (0..n_pages as u32).rev().collect();
        let head_rows = crate::full_row::HostRows::new(slots, head_layout(&cfg));
        // the bf16 embedding table (1.20 GiB for Ling-3.1): where the GPU reads pageable memory (the GB10), the shard's own bytes in
        // place, so it takes no device memory and its pages stay reclaimable page cache, and the host gathers the rows a step needs
        // (`embed_rows_in_place`); elsewhere a device copy of the same bytes, gathered by `glue::embed`. Either way a row is the same
        // bytes, so every output is the same.
        let embed_in_place = super::load::embed_in_place();
        let embed_dev = if embed_in_place {
            embedding.map_in_place()?
        } else {
            let all = embedding.read_all_bf16()?;
            DevBuf::from_slice(&all).map_err(|e| ModelError::Config(format!("embed table upload: {e}")))?
        };
        // device-resident tap rings: one `CAP_TAPS * hidden * 2`-byte ring per slot (64 MiB at 1 slot)
        let dev_taps = if with_mtp {
            let mut v = Vec::with_capacity(slots);
            for _ in 0..slots {
                v.push(
                    DevBuf::zeroed(CAP_TAPS * cfg.hidden * 2).map_err(|e| ModelError::Config(format!("dev taps alloc: {e}")))?,
                );
            }
            v
        } else {
            Vec::new()
        };
        let use_graphs = env_on("REXL3_GRAPHS");
        let mtp = if with_mtp {
            // The restricted draft head (`alloc::draft_head_strips`): ~45% of the head's columns, bit-identical to the full
            // head's, so a draft is the full head's whenever the full head's choice lies inside the set (the trunk's full head
            // still verifies every token).
            let sub = {
                let ranges = alloc::draft_head_strips(&cfg);
                // assemble the full head's `Exl3Weights` around the device `Lin`'s buffers (shared views), strip-copy the
                // kept columns (D2D), and keep the decomposed head as an `Exl3Weights` over its own buffers
                let lm = &dev.lm_head;
                let full = gb_cuda::exl3_linear::Exl3Weights::from_dims(
                    gb_cuda::exl3_linear::Exl3Dims { k: lm.k, n: lm.n, bits: lm.k2 / 2, codebook: lm.codebook },
                    lm.trellis.subview(0, lm.trellis.bytes()),
                    lm.suh.subview(0, lm.suh.bytes()),
                    lm.svh.subview(0, lm.svh.bytes()),
                    None,
                )
                .map_err(|e| ModelError::Config(format!("draft head assemble: {e}")))?;
                let w = full.select_strips(&ranges).map_err(|e| ModelError::Config(format!("draft head strips: {e}")))?;
                let k2 = w.bits * 2;
                let cols = w.n;
                let mut map = Vec::with_capacity(cols);
                for &(lo, hi) in &ranges {
                    map.extend((lo * 128..hi * 128).map(|id| id as i32));
                }
                let logits = DevBuf::zeroed(cols * 2).map_err(|e| ModelError::Config(format!("draft head logits: {e}")))?;
                let ws = DevBuf::zeroed(gb_cuda::exl3_linear::linear_workspace_bytes(1, cfg.hidden, cols, w.bits))
                    .map_err(|e| ModelError::Config(format!("draft head ws: {e}")))?;
                Some(MtpSubHead { w, k2, map, logits, ws, cols })
            };
            Some(MtpState {
                slots: (0..slots).map(|_| MtpSlot { absorbed: 0, last_out: None, head_dirty: true, valid_from: 0 }).collect(),
                sub,
                tune: MtpTune::read(),
            })
        } else {
            None
        };
        // Ling-3.3 CSA indexer state: one feature/pool plane per CSA layer, plus the shared score/selection scratch.
        // Sized from the KV pool's page count and the model's max context; allocated only for a CSA pack.
        let (csa_planes, csa_scratch) = if cfg.is_csa() {
            let pool_stride = gb_cuda::ling_csa::score_stride(max_context);
            let mut v = Vec::with_capacity(cfg.layers.len());
            for l in 0..cfg.layers.len() {
                if cfg.layers[l].mixer != crate::family::Mixer::Kda {
                    v.push(Some(
                        gb_cuda::ling_csa::IndexerPlanes::new(n_pages, slots, pool_stride)
                            .map_err(|e| ModelError::Config(format!("csa indexer planes: {e}")))?,
                    ));
                } else {
                    v.push(None);
                }
            }
            // The indexer's score/selection scratch comes out of the shared mixer arena when there is one (its carved
            // `scores` are sized by the pack's max_positions); otherwise allocate it standalone at `max_context`.
            let sc = match s.csa_scratch(&cfg, max_context) {
                Some(x) => x,
                None => gb_cuda::ling_csa::Scratch::new(max_context)
                    .map_err(|e| ModelError::Config(format!("csa indexer scratch: {e}")))?,
            };
            (v, Some(sc))
        } else {
            (Vec::new(), None)
        };
        // The shared CSA per-call working buffers, sized to the widest call (a prefill chunk; decode/verify windows are
        // narrower), allocated once at build so the forward is fully device-resident (no per-call allocation or upload).
        // On a CSA pack they are carved out of the shared mixer arena, alongside the KDA-only prefill buffers.
        let csa_work = if cfg.is_csa() {
            Some(match s.csa_work(&cfg) {
                Some(w) => w,
                None => gb_cuda::ling_csa::CsaWork::new(alloc::csa_prefill_slice(prefill_rows))
                    .map_err(|e| ModelError::Config(format!("csa work: {e}")))?,
            })
        } else {
            None
        };
        let csa_rope_pos = if cfg.is_csa() {
            let ids: Vec<i32> = (0..gb_cuda::ling_csa::MAX_ROWS as i32).collect();
            Some(DevBuf::from_slice(&ids).map_err(|e| ModelError::Config(format!("csa rope pos: {e}")))?)
        } else {
            None
        };
        // DSpark's anchor/mask embedding rows (one hidden vector each), pre-allocated for the drafter's propose.
        let dspark_anchor = DevBuf::zeroed(cfg.hidden * 2).map_err(|e| ModelError::Config(format!("dspark anchor buf: {e}")))?;
        let dspark_mask = DevBuf::zeroed(cfg.hidden * 2).map_err(|e| ModelError::Config(format!("dspark mask buf: {e}")))?;
        // DSpark decode tap staging is allocated in `attach_dspark` (one `WINDOW_ROWS * hidden * 2` buffer per target
        // tap layer) so a non-speculating boot (`--spec none`) allocates zero tap-staging bytes and matches `AllocPlan`.
        let dspark_tap_stage = Vec::new();
        // 64-byte device metadata buffer (`uint64_t tree_meta[8]`, staged before each speculative-tree forward): allocated
        // here, before the sync below, so its legacy-stream zero fill is ordered ahead of the first `self.stream` use.
        let tree_meta = DevBuf::zeroed(gb_cuda::ling_kda_fused::TREE_META_BYTES)
            .map_err(|e| ModelError::Config(format!("tree_meta alloc: {e}")))?;
        let mut kda_ord = vec![usize::MAX; cfg.layers.len()];
        for (i, &l) in kda_layers.iter().enumerate() {
            kda_ord[l] = i;
        }
        let mut mla_ord = vec![usize::MAX; cfg.layers.len()];
        for (i, &l) in mla_layers.iter().enumerate() {
            mla_ord[l] = i;
        }
        // the zero fills above (`DevBuf::zeroed`) are asynchronous on the legacy stream, which `stream` does not wait for
        gb_cuda::rt::device_sync().map_err(|e| ModelError::Config(format!("device sync: {e}")))?;
        let shared_experts = shared_expert_lins(&cfg, &dev);
        let embed_row_bytes = cfg.hidden * 2;
        let mut embed_cache = EmbedRowCache::from_env(embed_row_bytes);
        if embed_in_place {
            embed_cache.attach_shard_file(&embedding.file, embedding.offset);
        }
        Ok(Self {
            cfg,
            dev,
            embedding,
            stream,
            stage: HostStage::new(),
            slots,
            max_context,
            prefill_rows,
            kda_ord,
            pools,
            recs,
            prefill_kda_rec,
            kda_ws,
            kda_head_cnt,
            kda_commit_layers,
            kda_tree_commit_layers,
            kda_params: params,
            mla_ord,
            mla_caches,
            mtp_mla_ord,
            cos,
            sin,
            rope_per_row,
            rope_inv,
            rope_attention,
            rope_delta: vec![0; slots],
            mm_rope3: vec![Vec::new(); slots],
            table,
            slot_pages: vec![Vec::new(); slots],
            free_blocks,
            s,
            shared_experts,
            pending: BTreeMap::new(),
            last_window: None,
            active_tree: None,
            last_tree: None,
            tree_meta,
            mtp,
            embed_dev,
            embed_in_place,
            embed_host: Vec::new(),
            embed_cache,
            dev_taps,
            head_rows,
            graphs: GraphLru::new(GRAPH_CACHE_CAP),
            seen_shapes: HashSet::new(),
            use_graphs,
            snaps: None,
            spill: None,
            mla_contract: contract::current(),
            dspark: None,
            last_positions: Vec::new(),
            last_slots: Vec::new(),
            last_max_seq_len: 0,
            csa_planes,
            csa_scratch,
            csa_work,
            csa_rope_pos,
            dspark_anchor,
            dspark_mask,
            dspark_tap_stage,
        })
    }

    /// Attach a loaded DSpark drafter (Ling-3.3 speculative drafting). Called by the engine when the pack ships a
    /// `dspark_config` and a draft index and `--spec` asks to draft.
    pub fn attach_dspark(&mut self, mut d: super::dspark::LingDsparkDrafter) -> Result<(), ModelError> {
        // Opt-in restricted-prefix head (`REXL3_DSPARK_SUBHEAD`): a contiguous prefix of `lm_head` (512 strips = 65,536
        // columns by default) scored instead of the full 157,184-column head whenever the anchor and >= 90% of the
        // slot's recent tokens lie inside it. Bit-identical per kept column; the trunk's full head still verifies.
        if let Some(strips) = super::dspark::subhead_strips_from_env(self.cfg.vocab) {
            match d.attach_sub_head(&self.dev.lm_head, strips) {
                Ok(cols) => eprintln!(
                    "rexl3 event=dspark_subhead strips={strips} cols={cols} bytes={} vocab={}",
                    d.sub_head.as_ref().map_or(0, |s| s.bytes()),
                    self.cfg.vocab
                ),
                Err(e) => eprintln!("rexl3 level=warn event=dspark_subhead_refused strips={strips} reason=\"{e}\""),
            }
        }
        // DSpark decode tap staging: one `WINDOW_ROWS * hidden * 2` buffer per target tap layer, written at fixed offset 0
        // inside the captured trunk graph and scattered after the graph launch. Allocated here rather than in `new` so
        // Ling-3.3 (`with_mtp == false`, no trunk NextN layer) still gets its stage under `--spec auto`, while `--spec none`
        // allocates zero tap-staging bytes.
        let bytes = WINDOW_ROWS * self.cfg.hidden * 2;
        let mut stage = Vec::with_capacity(d.weights.cfg.target_layer_ids.len());
        for _ in &d.weights.cfg.target_layer_ids {
            stage.push(DevBuf::zeroed_view(bytes).map_err(|e| ModelError::Config(format!("dspark tap stage alloc: {e}")))?);
        }
        // `DevBuf::zeroed_view` fills asynchronously on the legacy stream, which `self.stream` does not wait for.
        gb_cuda::rt::device_sync().map_err(|e| ModelError::Config(format!("dspark tap stage sync: {e}")))?;
        self.dspark_tap_stage = stage;
        self.dspark = Some(d);
        Ok(())
    }

    /// Speculate up to `max` tokens after `tokens` with the DSpark drafter (when one is attached). Returns `None` when no
    /// DSpark drafter is loaded; otherwise the drafted token ids (possibly empty when the draft cannot run on this host).
    pub fn dspark_propose(&mut self, slot: usize, tokens: &[u32], max: usize) -> Result<Option<Vec<u32>>, ModelError> {
        if self.dspark.is_none() {
            return Ok(None);
        }
        let Some(&prev) = tokens.last() else {
            return Ok(Some(Vec::new()));
        };
        let hidden = self.cfg.hidden;
        let mask = self.dspark.as_ref().expect("dspark checked above").weights.cfg.mask_token_id;
        // Gather the anchor (previous token) and mask token embeddings into the pre-allocated device rows. A pack whose
        // embedding table is read in place gathers the rows on the host (`embed_rows_in_place`); a device copy gathers them
        // with `glue::embed` (the ids are staged onto the stream first, as every per-step input is).
        if self.embed_in_place {
            let ids = [prev as i32];
            embed_rows_in_place(
                &mut self.stage,
                &mut self.embed_host,
                &mut self.embed_cache,
                &self.embed_dev,
                self.cfg.vocab,
                hidden,
                &ids,
                &mut self.dspark_anchor,
                &self.stream,
            )?;
            let mask_ids = [mask as i32];
            embed_rows_in_place(
                &mut self.stage,
                &mut self.embed_host,
                &mut self.embed_cache,
                &self.embed_dev,
                self.cfg.vocab,
                hidden,
                &mask_ids,
                &mut self.dspark_mask,
                &self.stream,
            )?;
        } else {
            let ids = [prev as i32];
            put(&mut self.stage, &mut self.s.ids, &ids, &self.stream, "dspark anchor id")?;
            unsafe {
                glue::embed(
                    self.embed_dev.ptr().cast_const(),
                    self.s.ids.ptr().cast_const(),
                    self.dspark_anchor.ptr(),
                    1,
                    hidden,
                    self.cfg.vocab,
                    &self.stream,
                )?;
            }
            let mask_ids = [mask as i32];
            put(&mut self.stage, &mut self.s.ids, &mask_ids, &self.stream, "dspark mask id")?;
            unsafe {
                glue::embed(
                    self.embed_dev.ptr().cast_const(),
                    self.s.ids.ptr().cast_const(),
                    self.dspark_mask.ptr(),
                    1,
                    hidden,
                    self.cfg.vocab,
                    &self.stream,
                )?;
            }
        }
        let mut out = Vec::new();
        // `tokens` ends with the last sampled anchor token (which has not run through the trunk yet): the positions
        // that have target taps are `0..tokens.len() - 1`, matching `mtp_propose`'s `limit = n - 1`.
        let committed = tokens.len().saturating_sub(1);
        // The eligibility window for the opt-in restricted head: the last SUBHEAD_WINDOW committed tokens (the anchor is
        // the last entry; `tokens` ends with the sampled anchor, which has not run through the trunk yet).
        let recent_from = tokens.len().saturating_sub(super::dspark::SUBHEAD_WINDOW);
        let embed_in_place = self.embed_in_place;
        let Self {
            dspark,
            stage,
            embed_host,
            embed_cache,
            embed_dev,
            s,
            dev,
            cfg,
            cos,
            sin,
            stream,
            dspark_anchor,
            dspark_mask,
            ..
        } = self;
        let (vocab, hidden_cfg) = (cfg.vocab, cfg.hidden);
        let st_ref: &Stream = stream;
        let dr = dspark.as_mut().expect("dspark checked above");
        // Adaptive block promotion (`REXL3_DSPARK_ADAPT_BLOCK`, default ON, off when `REXL3_DSPARK_BLOCK` is set):
        // after two consecutive full-accept rounds the slot drafts `effective + 1` tokens (5 -> 6 on Ling-3.3, still
        // well inside the 16-row fused verify profile), and drops back to the effective block on any rejection.
        let block = dr.slot_adapt_block(slot, max);
        let eff = dr.block_size();
        let n_req = if block > eff { max.max(block) } else { max };
        // Chained Block 2 (`REXL3_DSPARK_CHAIN=1`) needs its anchor token's embedding row: gather it with the same
        // embedding path the per-step anchor/mask rows use (the 64 MiB `EmbedRowCache` when the table is read in place).
        let mut embed_row = |id: u32, dst: &mut DevBuf| -> Result<(), CudaError> {
            let ids = [id as i32];
            if embed_in_place {
                embed_rows_in_place(stage, embed_host, embed_cache, embed_dev, vocab, hidden_cfg, &ids, dst, st_ref)
                    .map_err(|_| CudaError(1))
            } else {
                put(stage, &mut s.ids, &ids, st_ref, "dspark chain anchor id").map_err(|_| CudaError(1))?;
                unsafe {
                    glue::embed(embed_dev.ptr().cast_const(), s.ids.ptr().cast_const(), dst.ptr(), 1, hidden_cfg, vocab, st_ref)
                }
            }
        };
        let n = dr
            .propose_with_target_embed(
                slot,
                committed,
                prev,
                &tokens[recent_from..],
                dspark_anchor,
                dspark_mask,
                &dev.lm_head,
                cos,
                sin,
                &mut out,
                n_req,
                block,
                &mut embed_row,
                st_ref,
            )
            .map_err(|e| ModelError::Config(format!("dspark propose: {e}")))?;
        if out.len() > n {
            out.truncate(n);
        }
        dr.record_drafted(slot, out.len());
        Ok(Some(out))
    }

    /// DSpark speculative TREE proposal (`REXL3_DSPARK_TREE`, mode `1` = zero-extra-pass multi-fork depth-1, mode `2`
    /// = deep 2-branch with one extra 3-row DSpark pass when `pb_1 >= 0.15`). Runs the same block forward as
    /// [`Self::dspark_propose`], takes the top-2 `(token, prob)` pair per drafted position from the SAME `lm_head`
    /// logits (no extra head read) and builds a `SpecTree` of at most [`super::dspark::SPEC_TREE_MAX_NODES`] = 8 nodes.
    /// Returns `Ok(None)` when the tree mode is off (`0`), no drafter is attached, or the host has no CUDA kernels;
    /// the caller then keeps the exact linear path.
    pub fn dspark_propose_tree(
        &mut self,
        slot: usize,
        tokens: &[u32],
        max: usize,
    ) -> Result<Option<super::dspark::SpecTree>, ModelError> {
        Ok(self.dspark_propose_tree_parts(slot, tokens, max)?.map(|(tree, _, _)| tree))
    }

    fn dspark_propose_tree_parts(
        &mut self,
        slot: usize,
        tokens: &[u32],
        max: usize,
    ) -> Result<Option<(super::dspark::SpecTree, super::dspark::Top2Proposal, Vec<u32>)>, ModelError> {
        let mode = super::dspark::dspark_tree_mode();
        if mode == 0 || self.dspark.is_none() || !gb_cuda::rt::kernels_built() {
            return Ok(None);
        }
        let Some(&prev) = tokens.last() else {
            return Ok(None);
        };
        let hidden = self.cfg.hidden;
        let mask = self.dspark.as_ref().expect("dspark checked above").weights.cfg.mask_token_id;
        if self.embed_in_place {
            let ids = [prev as i32];
            embed_rows_in_place(
                &mut self.stage,
                &mut self.embed_host,
                &mut self.embed_cache,
                &self.embed_dev,
                self.cfg.vocab,
                hidden,
                &ids,
                &mut self.dspark_anchor,
                &self.stream,
            )?;
            let mask_ids = [mask as i32];
            embed_rows_in_place(
                &mut self.stage,
                &mut self.embed_host,
                &mut self.embed_cache,
                &self.embed_dev,
                self.cfg.vocab,
                hidden,
                &mask_ids,
                &mut self.dspark_mask,
                &self.stream,
            )?;
        } else {
            let ids = [prev as i32];
            put(&mut self.stage, &mut self.s.ids, &ids, &self.stream, "dspark tree anchor id")?;
            unsafe {
                glue::embed(
                    self.embed_dev.ptr().cast_const(),
                    self.s.ids.ptr().cast_const(),
                    self.dspark_anchor.ptr(),
                    1,
                    hidden,
                    self.cfg.vocab,
                    &self.stream,
                )?;
            }
            let mask_ids = [mask as i32];
            put(&mut self.stage, &mut self.s.ids, &mask_ids, &self.stream, "dspark tree mask id")?;
            unsafe {
                glue::embed(
                    self.embed_dev.ptr().cast_const(),
                    self.s.ids.ptr().cast_const(),
                    self.dspark_mask.ptr(),
                    1,
                    hidden,
                    self.cfg.vocab,
                    &self.stream,
                )?;
            }
        }
        let committed = tokens.len().saturating_sub(1);
        let recent_from = tokens.len().saturating_sub(super::dspark::SUBHEAD_WINDOW);
        let embed_in_place = self.embed_in_place;
        let Self {
            dspark,
            stage,
            embed_host,
            embed_cache,
            embed_dev,
            s,
            dev,
            cfg,
            cos,
            sin,
            stream,
            dspark_anchor,
            dspark_mask,
            ..
        } = self;
        let (vocab, hidden_cfg) = (cfg.vocab, cfg.hidden);
        let st_ref: &Stream = stream;
        let dr = dspark.as_mut().expect("dspark checked above");
        let block = dr.slot_adapt_block(slot, max);
        let mut embed_row = |id: u32, dst: &mut DevBuf| -> Result<(), CudaError> {
            let ids = [id as i32];
            if embed_in_place {
                embed_rows_in_place(stage, embed_host, embed_cache, embed_dev, vocab, hidden_cfg, &ids, dst, st_ref)
                    .map_err(|_| CudaError(1))
            } else {
                put(stage, &mut s.ids, &ids, st_ref, "dspark tree anchor id").map_err(|_| CudaError(1))?;
                unsafe {
                    glue::embed(embed_dev.ptr().cast_const(), s.ids.ptr().cast_const(), dst.ptr(), 1, hidden_cfg, vocab, st_ref)
                }
            }
        };
        let mut out = Vec::new();
        let mut top2 = super::dspark::Top2Proposal::default();
        dr.propose_tree_with_target_embed(
            slot,
            committed,
            prev,
            &tokens[recent_from..],
            dspark_anchor,
            dspark_mask,
            &dev.lm_head,
            cos,
            sin,
            &mut out,
            max.max(block),
            block,
            &mut embed_row,
            &mut top2,
            st_ref,
        )
        .map_err(|e| ModelError::Config(format!("dspark tree propose: {e}")))?;
        // Mode 2: one extra in-distribution 3-row DSpark pass on `[b1, M, M]` for the deep branch, only when the
        // first position is uncertain (`p_a0 < deep_gate`) and the second choice is plausible (`pb_1 >= SPEC_TREE_DEEP_MIN`).
        // The pass reuses the existing DSpark scratch and SWA rings (zero extra VRAM); `b1` is its anchor, and the
        // resulting `[b1, b1_2, b1_3]` continuation is injected directly into `top2.lattice`'s edge table.
        let mut deep = None;
        let pa0 = top2.a.first().map_or(1.0, |&(_, p)| p);
        let pb1 = top2.b.first().map_or(0.0, |&(_, p)| p);
        if mode >= 2
            && top2.lattice.is_some()
            && pa0 < super::dspark::dspark_tree_deep_gate()
            && pb1 >= super::dspark::SPEC_TREE_DEEP_MIN
        {
            if let Some(&(b1, _)) = top2.b.first() {
                let mut out2 = Vec::new();
                let mut top2b = super::dspark::Top2Proposal::default();
                if embed_row(b1, dspark_anchor).is_ok()
                    && dr
                        .propose_tree_deep_branch(
                            slot,
                            committed + 1,
                            b1,
                            &tokens[recent_from..],
                            dspark_anchor,
                            dspark_mask,
                            &dev.lm_head,
                            cos,
                            sin,
                            &mut out2,
                            3,
                            3,
                            &mut embed_row,
                            &mut top2b,
                            st_ref,
                        )
                        .is_ok()
                    && !out2.is_empty()
                {
                    let b1_2 = out2[0];
                    let b1_3 = out2.get(1).copied().unwrap_or(b1_2);
                    let d = [b1, b1_2, b1_3];
                    let deep_conf = super::dspark::deep_conf_from_top2(&top2b);
                    if let Some(lat) = top2.lattice.as_mut() {
                        super::dspark::inject_deep_branch_into_lattice(lat, d, deep_conf, out.len(), pb1);
                    }
                    deep = Some(d);
                }
            }
        }
        let gate = super::dspark::dspark_tree_gate();
        let tree = super::dspark::propose_spec_tree(prev, &top2, block, mode, gate, deep);
        // Track the linear trunk length (not total tree nodes) so adaptive block sizing stays tuned for THINK/CODE.
        dr.record_drafted(slot, out.len());
        Ok(Some((tree, top2, out)))
    }

    /// DSpark single-slot proposal with the top-4 candidate lattice for `Engine::with_trees`: the drafted tokens,
    /// the per-pick confidence (the trunk's top-1 probability read from the same `lm_head` logits) and the
    /// `gb_spec::tree::Lattice` built from the SAME `lm_head` readout (0 extra head cost). `None` when the tree mode
    /// is off, no drafter is attached, or the readout could not form a lattice.
    pub fn dspark_propose_lattice(
        &mut self,
        slot: usize,
        tokens: &[u32],
        max: usize,
    ) -> Result<Option<(Vec<u32>, Vec<f32>, Option<gb_spec::tree::Lattice>)>, ModelError> {
        let Some((_tree, top2, out)) = self.dspark_propose_tree_parts(slot, tokens, max)? else {
            return Ok(None);
        };
        if out.is_empty() {
            return Ok(None);
        }
        let accept: Vec<f32> = (0..out.len()).map(|i| top2.a.get(i).map_or(1.0, |&(_, p)| p)).collect();
        Ok(Some((out, accept, top2.lattice)))
    }

    /// Batched multi-slot DSpark proposal (`REXL3_DSPARK_BATCH_HEAD=1`, default ON): when two or more active slots
    /// want drafts, every slot runs its 3-layer block (captured per-slot pre-head graph) and then all slots share
    /// ONE target `lm_head` read (`count * block` rows, e.g. C = 2 -> 10, C = 3 -> 15, C = 4 -> 20 rows) instead of
    /// re-reading the 483 MiB head once per slot (`-2.15 ms/rd` at C = 2, `-4.3 to -6.45 ms/rd` at C = 4). Bit-identical
    /// per slot to `dspark_propose` on that slot alone (the EXL3 decode head is row-invariant).
    ///
    /// Zero new device allocations: the batched rows are carved from the target's existing `Scratch::logits`
    /// (64 x vocab, already on the GPU), `Scratch::prerot_ws` (raw / normed / anchor hidden rows) and `Scratch::ws`
    /// (the head's decode workspace). Every other case — one active slot, `REXL3_DSPARK_BATCH_HEAD=0`, the chain or
    /// restricted sub-head, or a geometry that does not fit those buffers — runs the exact single-slot
    /// `dspark_propose` path (zero overhead on single-user rounds).
    pub fn dspark_propose_batch(&mut self, asks: &[DSparkAsk<'_>]) -> Result<Vec<Option<Vec<u32>>>, ModelError> {
        if self.dspark.is_none() {
            return Ok(vec![None; asks.len()]);
        }
        if asks.is_empty() {
            return Ok(Vec::new());
        }
        // One active slot: the exact 100%-captured single-slot path (`0.00 ms` overhead).
        if asks.len() == 1 {
            let a = &asks[0];
            return Ok(vec![self.dspark_propose(a.slot, a.tokens, a.max)?]);
        }
        // Per-slot adaptive block (`REXL3_DSPARK_ADAPT_BLOCK`): a slot whose full-accept streak is hot drafts
        // `effective + 1` rows (5 -> 6); slots that are not yet hot stay on the effective block (zero prose
        // regression). Slots are grouped by block width so each group still shares ONE batched 3-layer block + head.
        let (blocks, caps): (Vec<usize>, Vec<usize>) = {
            let Some(dr) = self.dspark.as_ref() else {
                return Ok(vec![None; asks.len()]);
            };
            let eff = dr.block_size();
            let mut blocks = Vec::with_capacity(asks.len());
            let mut caps = Vec::with_capacity(asks.len());
            for a in asks {
                let block = dr.slot_adapt_block(a.slot, a.max);
                blocks.push(block);
                caps.push(if block > eff { a.max.max(block) } else { a.max });
            }
            (blocks, caps)
        };
        let mut grouped: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
        for (i, &b) in blocks.iter().enumerate() {
            grouped.entry(b).or_default().push(i);
        }
        let mut out: Vec<Option<Vec<u32>>> = vec![None; asks.len()];
        for (block, idxs) in grouped {
            if idxs.len() == 1 {
                let i = idxs[0];
                let a = &asks[i];
                out[i] = self.dspark_propose(a.slot, a.tokens, a.max)?;
                continue;
            }
            let sub_asks: Vec<DSparkAsk<'_>> =
                idxs.iter().map(|&i| DSparkAsk { slot: asks[i].slot, tokens: asks[i].tokens, max: asks[i].max }).collect();
            let sub_caps: Vec<usize> = idxs.iter().map(|&i| caps[i]).collect();
            let mut cleared = self.dspark_propose_batch_group(&sub_asks, block, &sub_caps)?;
            for (k, &i) in idxs.iter().enumerate() {
                out[i] = cleared[k].take();
            }
        }
        Ok(out)
    }

    /// Batched multi-slot DSpark proposal for one uniform-block group of `asks` (`count >= 2`), sharing ONE target
    /// `lm_head` read and (with `REXL3_DSPARK_BATCH_BLOCK`) one batched 3-layer block pass. `drafted_caps[k]` is the
    /// draft cap for `asks[k]` (the requested max, extended to the promoted block for a hot slot). Falls back to the
    /// exact per-slot `dspark_propose` when the geometry does not fit the target's existing scratch.
    fn dspark_propose_batch_group(
        &mut self,
        asks: &[DSparkAsk<'_>],
        block: usize,
        drafted_caps: &[usize],
    ) -> Result<Vec<Option<Vec<u32>>>, ModelError> {
        let hidden = self.cfg.hidden;
        let vocab = self.cfg.vocab;
        let count = asks.len();
        // Batched-head gate: flag on, no 2-block chain, no restricted sub-head, every ask has a draft, and the
        // `count * block` geometry fits the target's existing scratch (the zero-extra-VRAM capacity guard).
        let plan = {
            let Some(dr) = self.dspark.as_ref() else {
                return Ok(vec![None; asks.len()]);
            };
            let eligible = super::dspark::dspark_batch_head_enabled()
                && !super::dspark::dspark_chain_enabled()
                && dr.sub_head.is_none()
                && asks.iter().all(|a| a.max > 0 && !a.tokens.is_empty());
            if eligible {
                super::dspark::plan_dspark_batch(
                    count,
                    block,
                    hidden,
                    vocab,
                    self.s.logits.bytes(),
                    self.s.prerot_ws.bytes(),
                    self.s.ws.bytes(),
                    dr.scratch.chain_anchor.bytes(),
                )
            } else {
                None
            }
        };
        let Some(plan) = plan else {
            let mut out = Vec::with_capacity(count);
            for a in asks {
                out.push(self.dspark_propose(a.slot, a.tokens, a.max)?);
            }
            return Ok(out);
        };
        // Batched multi-slot 3-layer block scratch: packed into idle target scratch buffers (hidden / norm /
        // final_normed / moe_out / gated / prefill_ws), with the target MoE workspace / router logits / shared-gate table
        // reused for the draft's MoE. Zero new device bytes: `None` (or `REXL3_DSPARK_BATCH_BLOCK=0`) keeps the exact
        // Wave-20 per-slot pre-head graph + shared batched `lm_head`.
        let block_batch = if super::dspark::dspark_batch_block_enabled() {
            match self.dspark.as_ref() {
                Some(dr) => {
                    let max_m = super::dspark::dspark_block_max_chunk_rows(count, block);
                    let pools: [&DevBuf; 6] =
                        [&self.s.norm, &self.s.hidden, &self.s.final_normed, &self.s.moe_out, &self.s.gated, &self.s.prefill_ws];
                    let aux_ok = max_m > 0
                        && super::dspark::dspark_block_aux_fits(
                            &dr.weights.cfg,
                            max_m,
                            self.s.moe_logits.bytes(),
                            self.s.moe_ws.bytes(),
                            self.s.moe_shared_gate.bytes(),
                            self.s.ws.bytes(),
                            dr.weights.workspace_bytes(max_m),
                        );
                    if aux_ok {
                        super::dspark::carve_dspark_block(&dr.weights.cfg, max_m, &pools).map(|bufs| (bufs, max_m))
                    } else {
                        None
                    }
                }
                None => None,
            }
        } else {
            None
        };
        let embed_in_place = self.embed_in_place;
        let Self { dspark, stage, embed_host, embed_cache, embed_dev, s, dev, cfg, stream, dspark_mask, .. } = self;
        let (vocab, hidden_cfg) = (cfg.vocab, cfg.hidden);
        let st_ref: &Stream = stream;
        let dr = dspark.as_mut().expect("dspark checked above");
        let total = plan.total_rows;
        // Carve the batch rows out of the target's existing scratch (zero extra device bytes).
        let mut x_rows = s.prerot_ws.subview(plan.x_off, total * hidden_cfg * 2);
        let mut normed_rows = s.prerot_ws.subview(plan.normed_off, total * hidden_cfg * 2);
        let anchor_rows = s.prerot_ws.subview(plan.anchor_off, count * hidden_cfg * 2);
        let mut logits = s.logits.subview(0, total * vocab * 2);
        // Gather each ask's anchor embedding row into its own row of `anchor_rows` (distinct destinations, so the
        // stream-ordered uploads never race) and the constant mask token row once.
        let mut gather = |ids: &[i32], dst: &mut DevBuf| -> Result<(), ModelError> {
            if embed_in_place {
                embed_rows_in_place(stage, embed_host, embed_cache, embed_dev, vocab, hidden_cfg, ids, dst, st_ref)
            } else {
                put(stage, &mut s.ids, ids, st_ref, "dspark batch embed id")?;
                unsafe {
                    glue::embed(
                        embed_dev.ptr().cast_const(),
                        s.ids.ptr().cast_const(),
                        dst.ptr(),
                        ids.len(),
                        hidden_cfg,
                        vocab,
                        st_ref,
                    )?;
                }
                Ok(())
            }
        };
        for (i, a) in asks.iter().enumerate() {
            let prev = *a.tokens.last().expect("asks filtered non-empty");
            let mut dst = anchor_rows.subview(i * hidden_cfg * 2, hidden_cfg * 2);
            gather(&[prev as i32], &mut dst)?;
        }
        let mask = dr.weights.cfg.mask_token_id;
        gather(&[mask as i32], &mut *dspark_mask)?;
        let anchor_svs: Vec<DevBuf> = (0..count).map(|i| anchor_rows.subview(i * hidden_cfg * 2, hidden_cfg * 2)).collect();
        let items: Vec<super::dspark::DSparkBatchItem<'_>> = asks
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let prev = *a.tokens.last().expect("asks filtered non-empty");
                let committed = a.tokens.len().saturating_sub(1);
                let recent_from = a.tokens.len().saturating_sub(super::dspark::SUBHEAD_WINDOW);
                super::dspark::DSparkBatchItem {
                    slot: a.slot,
                    committed,
                    anchor_token: prev,
                    recent: &a.tokens[recent_from..],
                    anchor_embed: &anchor_svs[i],
                    mask_embed: dspark_mask,
                    max_drafts: drafted_caps.get(i).copied().unwrap_or(a.max),
                }
            })
            .collect();
        let block_scratch = block_batch.map(|(bufs, max_m)| super::dspark::DSparkBlockBatch {
            bufs,
            moe_logits_pad: s.moe_logits.subview(0, super::dspark::dspark_block_logits_bytes(max_m)),
            moe_ws: s.moe_ws.subview(0, s.moe_ws.bytes()),
            moe_shared_gate: s.moe_shared_gate.subview(0, max_m * 2),
        });
        let mut batch = super::dspark::DSparkBatchScratch {
            x_rows: &mut x_rows,
            normed_rows: &mut normed_rows,
            logits: &mut logits,
            ws: &mut s.ws,
            block: block_scratch,
        };
        let results = dr
            .propose_batch(&items, &dev.lm_head, &mut batch, block, st_ref)
            .map_err(|e| ModelError::Config(format!("dspark batch propose: {e}")))?;
        let mut out = Vec::with_capacity(count);
        for (k, (ids, _accepted)) in results.into_iter().enumerate() {
            dr.record_drafted(asks[k].slot, ids.len());
            out.push(Some(ids));
        }
        Ok(out)
    }

    /// Copy the residual stream (`self.s.hidden`, bf16 `[rows][hidden]`) after trunk layer `l` into each row's DSpark
    /// target-tap ring when `l` is one of the draft's `target_layer_ids` (`[55, 63, 71]`).
    ///
    /// Prefill scatters directly to each row's `position % CAP_TAPS` ring slot (prefill is never graph-captured and its
    /// `rows` can exceed `WINDOW_ROWS`). Decode/verify instead copies `0..rows` into the fixed `stage[tap_ord]` buffer at
    /// offset 0: the captured trunk graph must see only fixed pointers and graph-key-fixed sizes, so the live-position
    /// scatter runs on the host after the graph launch (`scatter_dspark_taps`).
    #[allow(clippy::too_many_arguments)]
    fn capture_dspark_tap(
        dr: Option<&mut super::dspark::LingDsparkDrafter>,
        stage: &mut [DevBuf],
        hidden: usize,
        hidden_buf: &DevBuf,
        last_positions: &[i32],
        last_slots: &[i32],
        l: usize,
        rows: usize,
        prefill: bool,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let Some(dr) = dr else { return Ok(()) };
        let Some(tap_ord) = dr.target_layer_ids().iter().position(|&t| t == l) else {
            return Ok(());
        };
        let row_bytes = hidden * 2;
        if prefill {
            if last_positions.len() < rows || last_slots.len() < rows {
                return Ok(());
            }
            // Coalesce maximal runs of rows that land contiguously in one slot's ring (same slot, consecutive
            // positions, no ring wrap) into ONE D2D copy per run: a 1,024-token chunk on slot 0 collapses from
            // 1,024 per-row copies (12,492 across a 4K prompt x 3 tap layers) to 1 or 2 copies per layer.
            let cap = super::dspark::CAP_TAPS;
            let mut r = 0usize;
            while r < rows {
                let slot = last_slots[r].max(0) as usize;
                let pos0 = last_positions[r].max(0) as usize;
                let Some(s) = dr.state.slots.get_mut(slot) else {
                    r += 1;
                    continue;
                };
                let ring = &mut s.taps[tap_ord];
                // rows until the ring wraps or the batch stops being this slot's consecutive positions
                let wrap_room = cap - (pos0 % cap);
                let mut end = r + 1;
                while end < rows && end - r < wrap_room {
                    if last_slots[end].max(0) as usize != slot || last_positions[end].max(0) as usize != pos0 + (end - r) {
                        break;
                    }
                    end += 1;
                }
                let bytes = (end - r) * row_bytes;
                let at = (pos0 % cap) * row_bytes;
                let src = hidden_buf.subview(r * row_bytes, bytes);
                let mut dst = ring.subview(at, bytes);
                dst.copy_from_at(0, &src, 0, bytes, st).map_err(|e| ModelError::Config(format!("dspark tap copy: {e}")))?;
                r = end;
            }
        } else {
            let Some(buf) = stage.get_mut(tap_ord) else {
                return Err(ModelError::Config(format!("dspark tap stage missing tap layer {tap_ord}")));
            };
            let bytes = rows * row_bytes;
            let src = hidden_buf.subview(0, bytes);
            buf.copy_from_at(0, &src, 0, bytes, st).map_err(|e| ModelError::Config(format!("dspark tap stage copy: {e}")))?;
        }
        Ok(())
    }

    /// Decode/verify half of DSpark tap capture: scatter the rows staged by the captured trunk graph (fixed offset 0 in
    /// `dspark_tap_stage[tap_ord]`) into each live row's per-slot ring slot via one fused GPU kernel per active slot
    /// (replacing 3 * rows per-row D2D copies). Runs on `self.stream` right after the graph launch.
    fn scatter_dspark_taps(&mut self, b: &crate::rows::RowBatch, rows: usize) -> Result<(), ModelError> {
        let hidden = self.cfg.hidden;
        let Some(dr) = self.dspark.as_mut() else { return Ok(()) };
        let stage = &self.dspark_tap_stage;
        if rows == 0 || stage.len() < 3 || b.row_slot.len() < rows || b.positions.len() < rows {
            return Ok(());
        }
        // Collect distinct active slots in this window (normally 1 slot during single-stream decode).
        let mut seen = [false; 64];
        for &raw_slot in &b.row_slot[..rows] {
            if raw_slot < 0 {
                continue;
            }
            let slot = raw_slot as usize;
            if slot < seen.len() {
                if seen[slot] {
                    continue;
                }
                seen[slot] = true;
            }
            let Some(s) = dr.state.slots.get_mut(slot) else { continue };
            if s.taps.len() < 3 {
                continue;
            }
            let (t0, rest) = s.taps.split_at_mut(1);
            let (t1, t2) = rest.split_at_mut(1);
            gb_cuda::ling_dspark_swa::scatter_taps_slot(
                &stage[0],
                &stage[1],
                &stage[2],
                &self.s.row_slot,
                &self.s.row_pos,
                rows,
                slot,
                super::dspark::CAP_TAPS,
                hidden,
                &mut t0[0],
                &mut t1[0],
                &mut t2[0],
                &self.stream,
            )
            .map_err(|e| ModelError::Config(format!("dspark tap scatter: {e}")))?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------ memory

    /// The device allocations of the backend after the plan (the pack's regions aside), under the names of `alloc::AllocPlan`: each
    /// is the sum of the real buffers' bytes.
    pub fn allocations(&self) -> Vec<(&'static str, u64)> {
        let b = |x: &DevBuf| x.bytes() as u64;
        let sum = |v: &[&DevBuf]| v.iter().map(|x| x.bytes() as u64).sum::<u64>();
        let rec = |r: &kda::Record| sum(&[&r.qkv, &r.g, &r.beta]);
        let s = &self.s;
        // On a CSA pack the prefill scratch lives in `s.prefill_arena` (one block for the output and scratch regions);
        // `alloc::prefill_arena_items` prices each item's contribution over the sides that share bytes with it.
        let shared = s.prefill_arena.is_some();
        let arena = alloc::prefill_arena_items(&self.cfg, s.rows);
        let dims = kda::Dims { heads: self.cfg.kda.heads, hidden: self.cfg.hidden };
        let moe_tables = |f: &FfnDevice| match f {
            FfnDevice::Moe(m) => sum(&[&m.g_t, &m.g_su, &m.g_sv, &m.u_t, &m.u_su, &m.u_sv, &m.d_t, &m.d_su, &m.d_sv, &m.ktab]),
            FfnDevice::Dense(_) => 0,
        };
        let d = &self.dev.kda_dummies;
        let mut v = vec![
            ("kda_pools", self.pools.iter().map(|p| sum(&[&p.s, &p.parity, &p.conv])).sum()),
            ("mla_cache", self.mla_caches.iter().map(|c| b(&c.buf)).sum()),
            ("kda_window_records", self.recs.iter().map(rec).sum()),
            ("kda_prefill_record", if shared { arena.kda_record } else { rec(&self.prefill_kda_rec) }),
            ("kda_workspace", kda::Workspace::bytes_per_row(dims) as u64 * self.kda_ws.rows as u64),
            ("row_arrays", sum(&[&s.ids, &s.row_slot, &s.row_pos, &s.seq_start, &s.seq_slot, &s.keep])),
            ("hidden", sum(&[&s.hidden, &s.norm, &s.final_normed])),
            ("kda_qkv", if shared { arena.kda_qkv } else { b(&s.qkv) }),
            ("kda_fg", if shared { arena.kda_fg } else { sum(&[&s.f_out, &s.g_out]) }),
            (
                "mla_acts",
                if shared {
                    arena.mla_excl + b(&s.gated)
                } else {
                    sum(&[&s.q_a, &s.q, &s.kv, &s.q_lat, &s.o_lat, &s.q_rot, &s.mla_out, &s.gated])
                },
            ),
            ("dense_mlp", if shared { arena.dense_mlp } else { sum(&[&s.g, &s.u, &s.a]) }),
            ("moe_acts", sum(&[&s.moe_logits, &s.moe_shared_gate, &s.moe_out])),
            ("moe_window_workspace", b(&s.moe_ws)),
            ("moe_prefill_workspace", if shared { arena.moe_prefill } else { b(&s.moe_pws) }),
            ("logits", b(&s.logits)),
            ("topk", sum(&[&s.topk_ids, &s.topk_vals, &s.topk_ws])),
            ("exl3_workspace", b(&s.ws)),
            ("prerot_workspace", b(&s.prerot_ws)),
            ("exl3_prefill_workspace", b(&s.prefill_ws)),
            ("mla_split_workspace", if shared { arena.mla_split } else { b(&s.attn_ws) }),
            ("mtp_acts", sum(&[&s.e_next, &s.head_in, &s.chain_in])),
            ("embedding_table", if self.embed_in_place { 0 } else { b(&self.embed_dev) }),
            ("rope_tables", if self.rope_per_row { 0 } else { sum(&[&self.cos, &self.sin]) }),
            ("rope_rows", if self.rope_per_row { sum(&[&self.cos, &self.sin]) } else { 0 }),
            ("block_table", b(&self.table.buf)),
            ("kda_dummies", sum(&[&d.f_a, &d.g_a, &d.f_b, &d.g_b])),
            (
                "expert_tables",
                self.dev.layers.iter().map(|l| moe_tables(&l.ffn)).sum::<u64>()
                    + self.dev.mtp.as_ref().map_or(0, |m| moe_tables(&m.layer.ffn)),
            ),
        ];
        if let Some(m) = &self.mtp {
            v.push(("mtp_tap_rings", self.dev_taps.iter().map(b).sum()));
            let head = m
                .sub
                .as_ref()
                .map_or(0, |h| h.w.buffers().iter().map(|(_, x)| x.bytes() as u64).sum::<u64>() + b(&h.logits) + b(&h.ws));
            v.push(("mtp_draft_head", head));
        }
        // the Ling-3.3 CSA workspace (both carved from the shared prefill arena on a CSA pack)
        if let Some(w) = &self.csa_work {
            let ws = [&w.q_nope, &w.q_rot, &w.idx_q, &w.wk_x, &w.wkg_x, &w.w_buf, &w.q_lat, &w.ctx, &w.gate];
            v.push(("csa_work_scratch", if shared { arena.csa_work } else { sum(&ws) }));
        }
        if let Some(sc) = &self.csa_scratch {
            v.push(("csa_indexer_workspace", if shared { arena.csa_indexer } else { sum(&[&sc.scores, &sc.indices, &sc.meta]) }));
        }
        if self.cfg.is_csa() {
            // the indexer's two paged feature planes (`wk` / `wkg`), one pair per CSA layer (slots-independent)
            let feature: u64 = self.csa_planes.iter().flatten().map(|p| b(&p.wk) + b(&p.wkg)).sum();
            v.push(("csa_indexer_feature_planes", feature));
            let weights: u64 = self
                .dev
                .layers
                .iter()
                .filter_map(|l| match &l.mixer {
                    MixerDevice::Mla(m) => m.csa.as_ref(),
                    _ => None,
                })
                .map(|c| {
                    sum(&[&c.indexer_weights.ln_w, &c.indexer_weights.ln_b, &c.indexer_weights.ape, &c.indexer_weights.inv_freq])
                })
                .sum();
            v.push(("csa_indexer_weights", weights));
            // `csa_indexer_pool_slots` is the slots-scaled pooled-key excess over the one shared plane the KV profile
            // prices: zero (and the plan omits it) at one slot, so report it only when it is priced.
            let pool: u64 = self.csa_planes.iter().flatten().map(|p| b(&p.pool)).sum();
            let priced = self.max_context as u64 * alloc::csa_indexer_kv_bytes_per_token(&self.cfg);
            let excess = pool.saturating_sub(priced);
            if excess > 0 {
                v.push(("csa_indexer_pool_slots", excess));
            }
        }
        if let Some(dr) = &self.dspark {
            v.push(("dspark_state", dr.state.slots.iter().map(|s| s.bytes()).sum::<u64>()));
            v.push(("dspark_post_scratch", b(&dr.state.block_scratch)));
            v.push(("dspark_tap_stage", self.dspark_tap_stage.iter().map(b).sum()));
            // the opt-in restricted-prefix head of the draft (`REXL3_DSPARK_SUBHEAD`), zero when not built
            v.push(("dspark_subhead", dr.sub_head.as_ref().map_or(0, |s| s.bytes())));
        }
        v
    }

    /// The model's allocations equal `plan`'s totals for `params` (both ways: every allocation is planned, every planned item is
    /// allocated), or the list of the items that differ.
    pub fn check_allocations(&self, plan: &alloc::AllocPlan, params: &alloc::AllocParams) -> Result<(), String> {
        let got = self.allocations();
        let want = plan.totals(params);
        let mut bad = Vec::new();
        for (name, g) in &got {
            match want.iter().find(|(n, _)| n == name) {
                Some((_, w)) if w == g => {}
                Some((_, w)) => bad.push(format!("{name}: allocated {g} B, planned {w} B")),
                None => bad.push(format!("{name}: allocated {g} B, not planned")),
            }
        }
        for (name, w) in &want {
            if !got.iter().any(|(n, _)| n == name) {
                bad.push(format!("{name}: planned {w} B, not allocated"));
            }
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(bad.join("; "))
        }
    }

    /// The rows of the widest prefill chunk (the scratch's).
    pub fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    // ------------------------------------------------------------------------------------------------ page management

    fn ensure_pages(&mut self, slot: usize, max_pos: usize) -> Result<(), ModelError> {
        let need = (max_pos + 1).div_ceil(256);
        let pages = &mut self.slot_pages[slot];
        let before = pages.len();
        while pages.len() < need {
            let b = self.free_blocks.pop().ok_or_else(|| ModelError::Request("no free KV page".into()))?;
            pages.push(b);
        }
        // the page table is uploaded only when this slot's page count grew: a decode step that needs no new page does not
        // re-upload the table (one less device write per step; the table is already current from the last growth)
        if pages.len() > before {
            self.table
                .upload_on(&self.slot_pages, &mut self.stage, &self.stream)
                .map_err(|e| ModelError::Config(format!("table upload: {e}")))?;
        }
        Ok(())
    }

    fn release_pages(&mut self, slot: usize) {
        let pages = std::mem::take(&mut self.slot_pages[slot]);
        for b in pages {
            self.free_blocks.push(b);
        }
    }

    /// Drop the scratch's batch arrays after a slot begin / prefix restore, so the next window (a full prefix hit
    /// resumes with a one-row window step) cannot replay a graph whose KDA batch is the previous call's: a graph key is
    /// only `(rows, n_seq, count)`, and the replay reads these arrays, not the key. One 0-byte write each on the stream,
    /// which also orders the invalidation before the next staged uploads.
    fn invalidate_batch(&mut self) {
        for b in [&mut self.s.ids, &mut self.s.row_slot, &mut self.s.row_pos, &mut self.s.seq_start, &mut self.s.seq_slot] {
            let _ = b.memset_async(0, &self.stream);
        }
    }

    // ------------------------------------------------------------------------------------------------ prefix snapshots

    /// Enable the prefix cache with `snapshot_slots` host-RAM snapshot entries.
    pub fn enable_prefix_cache(&mut self, snapshot_slots: usize) {
        self.snaps = Some(SnapPool {
            slots: (0..snapshot_slots).map(|_| None).collect(),
            free: (0..snapshot_slots as u32).rev().collect(),
        });
    }

    pub fn prefix_free_snapshots(&self) -> usize {
        self.snaps.as_ref().map_or(0, |s| s.free.len())
    }

    /// Switch the snapshot store to the NVMe spill store (`Some`): captures write files, restores read them back with
    /// checksum verification; `None` keeps the host-RAM cache.
    pub fn set_spill_store(&mut self, spill: Option<SpillStore>) {
        self.spill = spill;
    }

    /// True when the host has enough headroom above a fixed floor to hold a snapshot of `len` tokens in RAM
    /// (the 63 KDA slot states dominate: ~8 MiB per layer, constant). A decline is not an error (a skipped capture is a cold
    /// prefill) but it is counted by the caller (`counters::note_skipped_low_memory`, `rexl3_ling31_snapshot_skipped_total`):
    /// see [`Self::snapshot_headroom`].
    pub fn can_snapshot_prefix(&self, len: usize) -> bool {
        if len == 0 || len > self.max_context || self.snaps.as_ref().is_none_or(|s| s.free.is_empty()) {
            return false;
        }
        if self.spill.is_some() {
            // the spill store costs only its staging buffer: a free slot is the whole guard
            return true;
        }
        self.snapshot_headroom(len).is_none_or(|h| h.avail >= h.needed)
    }

    /// What the guard of [`Self::can_snapshot_prefix`] compares for a snapshot of `len` tokens: `MemAvailable` now and the bytes the
    /// snapshot needs (its KDA state, its MLA copies and 1 GiB). `None` where the host reports no `MemAvailable` (the guard then
    /// passes).
    pub fn snapshot_headroom(&self, len: usize) -> Option<SnapshotHeadroom> {
        let kda_bytes: u64 = self.pools.len() as u64 * self.pools.first().map_or(0, |p| p.dims.slot_bytes()) as u64;
        let mla_bytes: u64 = self.mla_caches.len() as u64 * (len as u64) * (mla_gated::CACHE_TOKEN_ELEMS as u64) * 2;
        let needed = kda_bytes + mla_bytes + (1u64 << 30);
        #[cfg(target_os = "linux")]
        {
            if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
                if let Some(avail_kib) = meminfo
                    .lines()
                    .find(|l| l.starts_with("MemAvailable:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<u64>().ok())
                {
                    return Some(SnapshotHeadroom { avail: avail_kib * 1024, needed });
                }
            }
        }
        let _ = needed;
        None
    }

    pub fn alloc_snapshot(&mut self) -> Option<u32> {
        self.snaps.as_mut()?.free.pop()
    }

    pub fn release_prefix(&mut self, snap: u32) {
        if let Some(p) = self.snaps.as_mut() {
            if let Some(sl) = p.slots.get_mut(snap as usize) {
                if let Some(StoredSnapshot::Spill(e)) = sl.take() {
                    if let Some(st) = self.spill.as_mut() {
                        let _ = st.delete(&e.file);
                    }
                }
                if !p.free.contains(&snap) {
                    p.free.push(snap);
                }
            }
        }
    }

    /// Snapshot `slot`'s state at committed prefix length `len` (`0 < len <= max_context`) into snapshot slot `snap`.
    pub fn prefix_snapshot(&mut self, slot: usize, snap: u32, len: usize) -> Result<(), ModelError> {
        let n_snaps = self.snaps.as_ref().map_or(0, |p| p.slots.len());
        if self.snaps.is_none() || slot >= self.slots || len == 0 || len > self.max_context || (snap as usize) >= n_snaps {
            return Err(ModelError::Request(format!(
                "invalid prefix snapshot (slot {slot}/{}, snap {snap}/{}, len {len}/{})",
                self.slots, n_snaps, self.max_context
            )));
        }
        let t0 = std::time::Instant::now();
        self.flush()?;
        self.sync()?;
        let t_sync = t0.elapsed();
        if self.spill.is_some() {
            let mut store = self.spill.take().unwrap();
            let r = self.prefix_snapshot_spill(&mut store, slot, snap, len);
            if r.is_err() {
                // Downloads and device snapshots can fail between the store's write calls; do not leave a partial
                // writer behind to reject every later capture.
                store.abort_write();
            }
            self.spill = Some(store);
            if r.is_ok() && pf_timing_enabled() {
                eprintln!(
                    "rexl3 level=info event=ling_pf_snapshot kind=spill len={len} sync_ms={:.2} total_ms={:.2}",
                    t_sync.as_secs_f64() * 1e3,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            return r;
        }
        let t_dl = std::time::Instant::now();
        let mut kda = Vec::with_capacity(self.pools.len());
        for p in &self.pools {
            let (s, parity, conv) = p.slot_snapshot(slot).map_err(|e| ModelError::Config(format!("kda snapshot: {e}")))?;
            kda.push(KdaSlotSnap { s, parity, conv });
        }
        let t_kda = t_dl.elapsed();
        let t_mla = std::time::Instant::now();
        let pages = self.slot_pages[slot].clone();
        let mut mla = Vec::with_capacity(self.mla_caches.len());
        for c in &self.mla_caches {
            let bb = MlaGatedCache::block_bytes(c.dtype);
            let mut data = vec![0u8; pages.len() * bb];
            // Coalesce runs of consecutive page ids into one range download (a prompt's pages come off the free list
            // in ascending order, so this collapses ~37 per-page sync copies per MLA cache into 1-2). Same bytes into
            // the same offsets: bit-identical to the per-page loop.
            let mut i = 0usize;
            while i < pages.len() {
                let p0 = pages[i] as usize;
                let mut j = i + 1;
                while j < pages.len() && pages[j] as usize == p0 + (j - i) {
                    j += 1;
                }
                c.buf
                    .download_range(p0 * bb, &mut data[i * bb..j * bb])
                    .map_err(|e| ModelError::Config(format!("mla snapshot: {e}")))?;
                i = j;
            }
            mla.push(MlaCacheSnap { data });
        }
        let t_mla_el = t_mla.elapsed();
        let t_mtp = std::time::Instant::now();
        let mtp = if let Some(m) = &self.mtp {
            // the live tap ring is on the device; the snapshot keeps a host copy (the stream is idle: synced above)
            let mut taps = vec![0u16; CAP_TAPS * self.cfg.hidden];
            self.dev_taps[slot].download(&mut taps).map_err(|e| ModelError::Config(format!("taps download: {e}")))?;
            Some(MtpSnap {
                taps,
                absorbed: m.slots[slot].absorbed,
                last_out: m.slots[slot].last_out.clone(),
                valid_from: m.slots[slot].valid_from,
            })
        } else {
            None
        };
        if let Some(pool) = self.snaps.as_mut() {
            pool.slots[snap as usize] = Some(StoredSnapshot::Ram(BailingSnapshot { len, kda, mla, pages, mtp }));
        }
        if pf_timing_enabled() {
            eprintln!(
                "rexl3 level=info event=ling_pf_snapshot kind=ram len={len} layers={} mla_caches={} sync_ms={:.2} kda_ms={:.2} mla_ms={:.2} mtp_ms={:.2} total_ms={:.2}",
                self.pools.len(),
                self.mla_caches.len(),
                t_sync.as_secs_f64() * 1e3,
                t_kda.as_secs_f64() * 1e3,
                t_mla_el.as_secs_f64() * 1e3,
                t_mtp.elapsed().as_secs_f64() * 1e3,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// The spill-write half of [`Self::prefix_snapshot`]: stream the snapshot to one file under the store's namespace
    /// directory (MLA pages, then each KDA layer's state, then the MTP tap ring and metadata), verifying nothing but the
    /// store's own block checksums on the way. The snapshot slot holds a [`SpillEntry`] handle.
    fn prefix_snapshot_spill(&mut self, store: &mut SpillStore, slot: usize, snap: u32, len: usize) -> Result<(), ModelError> {
        let pages = self.slot_pages[slot].clone();
        let n_pages = pages.len() as u64;
        let n_kda = self.pools.len() as u64;
        let mtp = self.mtp.is_some();
        let n_mla = self.mla_caches.len() as u64;
        let bb = if self.mla_caches.is_empty() { 0 } else { MlaGatedCache::block_bytes(Dtype::BF16) as u64 };
        // an upper bound of the payload (the header is rewritten with the exact byte count and checksums at finish): pages,
        // per KDA layer s/parity/conv, and the MTP tap ring + metadata
        let mut payload_len = n_pages * n_mla * bb;
        for p in &self.pools {
            let e = p.dims.s_buf_elems() as u64;
            let conv = p.dims.conv_slot_elems() as u64;
            payload_len += 8 + 2 * e * 4 + 4 + 8 + conv * 2;
        }
        if mtp {
            payload_len += 8 + (CAP_TAPS as u64) * (self.cfg.hidden as u64) * 2 + 8 + 8 + 1 + 8 + (self.cfg.hidden as u64) * 2;
        }
        let meta = SpillMeta {
            namespace: 0,
            len_tokens: len as u64,
            n_pages,
            n_kda_layers: n_kda,
            mtp,
            n_mla_caches: n_mla,
            page_block_bytes: bb,
        };
        store
            .start_write(snap as u64, meta, payload_len)
            .map_err(|e| ModelError::Config(format!("spill snapshot begin: {e}")))?;
        // MLA pages, per cache, page by page
        let mut page = Vec::new();
        for c in &self.mla_caches {
            let cbb = MlaGatedCache::block_bytes(c.dtype) as usize;
            if page.len() < cbb {
                page.resize(cbb, 0);
            }
            for &p in &pages {
                c.buf
                    .download_range((p as usize) * cbb, &mut page[..cbb])
                    .map_err(|e| ModelError::Config(format!("mla spill download: {e}")))?;
                store.push_bytes(&page[..cbb]).map_err(|e| ModelError::Config(format!("mla spill write: {e}")))?;
            }
        }
        // KDA states, one layer at a time (peak host state = one layer, not the whole 63)
        for p in &self.pools {
            let (s, parity, conv) = p.slot_snapshot(slot).map_err(|e| ModelError::Config(format!("kda snapshot: {e}")))?;
            let mut blob = Vec::with_capacity(8 + s.len() * 4 + 4 + 8 + conv.len() * 2);
            blob.extend_from_slice(&(s.len() as u64).to_le_bytes());
            for v in &s {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            blob.extend_from_slice(&parity.to_le_bytes());
            blob.extend_from_slice(&(conv.len() as u64).to_le_bytes());
            for v in &conv {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            store.push_bytes(&blob).map_err(|e| ModelError::Config(format!("kda spill write: {e}")))?;
        }
        // MTP tap ring and metadata
        if let Some(m) = &self.mtp {
            let mut taps = vec![0u16; CAP_TAPS * self.cfg.hidden];
            self.dev_taps[slot].download(&mut taps).map_err(|e| ModelError::Config(format!("taps download: {e}")))?;
            let mut blob = Vec::with_capacity(8 + taps.len() * 2 + 25);
            blob.extend_from_slice(&(taps.len() as u64).to_le_bytes());
            for v in &taps {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            let slot_m = &m.slots[slot];
            blob.extend_from_slice(&(slot_m.absorbed as u64).to_le_bytes());
            blob.extend_from_slice(&(slot_m.valid_from as u64).to_le_bytes());
            match &slot_m.last_out {
                Some(last) => {
                    blob.push(1);
                    blob.extend_from_slice(&(last.len() as u64).to_le_bytes());
                    for v in last {
                        blob.extend_from_slice(&v.to_le_bytes());
                    }
                }
                None => {
                    blob.push(0);
                    blob.extend_from_slice(&0u64.to_le_bytes());
                }
            }
            store.push_bytes(&blob).map_err(|e| ModelError::Config(format!("taps spill write: {e}")))?;
        }
        store.finish_write().map_err(|e| ModelError::Config(format!("spill snapshot finish: {e}")))?;
        let file = store.last_path().to_path_buf();
        if let Some(pool) = self.snaps.as_mut() {
            pool.slots[snap as usize] = Some(StoredSnapshot::Spill(SpillEntry { len, n_pages: n_pages as usize, file }));
        }
        Ok(())
    }

    /// The spill-read half of [`Self::restore_prefix`]: stream the file back, verifying every block checksum; any missing or
    /// corrupted file is an error the engine turns into a cache miss (cold prefill), never silent corruption.
    fn restore_prefix_spill(&mut self, e: &SpillEntry, slot: usize, len: usize) -> Result<(), ModelError> {
        let Some(mut store) = self.spill.take() else {
            return Err(ModelError::Request("spill store gone".into()));
        };
        let result = (|| -> Result<(), ModelError> {
            let mtp = self.mtp.is_some();
            let n_mla = self.mla_caches.len() as u64;
            let bb = if self.mla_caches.is_empty() { 0 } else { MlaGatedCache::block_bytes(Dtype::BF16) as u64 };
            let expect = SpillMeta {
                namespace: 0,
                len_tokens: len as u64,
                n_pages: e.n_pages as u64,
                n_kda_layers: self.pools.len() as u64,
                mtp,
                n_mla_caches: n_mla,
                page_block_bytes: bb,
            };
            store.begin_read(&e.file, expect).map_err(|err| ModelError::Request(format!("spill restore open: {err}")))?;
            // fresh pages for `len`, then copy the stored contents in logical order (the same contents the RAM restore copies)
            self.ensure_pages(slot, len.saturating_sub(1))?;
            let np = self.slot_pages[slot].len();
            for c in &self.mla_caches {
                let cbb = MlaGatedCache::block_bytes(c.dtype) as usize;
                let mut page = vec![0u8; cbb];
                for i in 0..np {
                    store.read_exact_into(&mut page).map_err(|err| ModelError::Request(format!("spill restore pages: {err}")))?;
                    let p = self.slot_pages[slot][i] as usize;
                    unsafe {
                        self.stream
                            .memcpy_h2d_async(c.buf.ptr_at(p * cbb), page.as_ptr(), cbb)
                            .map_err(|e| ModelError::Config(format!("mla spill restore: {e}")))?;
                    }
                }
            }
            // KDA states, in the pools' order
            for ord in 0..self.pools.len() {
                let mut len_buf = [0u8; 8];
                store
                    .read_exact_into(&mut len_buf)
                    .map_err(|err| ModelError::Request(format!("spill restore kda len: {err}")))?;
                let slen = u64::from_le_bytes(len_buf) as usize;
                let mut raw = vec![0u8; slen * 4];
                store.read_exact_into(&mut raw).map_err(|err| ModelError::Request(format!("spill restore kda s: {err}")))?;
                let s: Vec<f32> = raw.chunks_exact(4).map(|ch| f32::from_le_bytes(ch.try_into().unwrap())).collect();
                let mut parity_buf = [0u8; 4];
                store
                    .read_exact_into(&mut parity_buf)
                    .map_err(|err| ModelError::Request(format!("spill restore kda parity: {err}")))?;
                let parity = i32::from_le_bytes(parity_buf);
                let mut clen_buf = [0u8; 8];
                store
                    .read_exact_into(&mut clen_buf)
                    .map_err(|err| ModelError::Request(format!("spill restore kda conv len: {err}")))?;
                let clen = u64::from_le_bytes(clen_buf) as usize;
                let mut craw = vec![0u8; clen * 2];
                store.read_exact_into(&mut craw).map_err(|err| ModelError::Request(format!("spill restore kda conv: {err}")))?;
                let conv: Vec<u16> = craw.chunks_exact(2).map(|ch| u16::from_le_bytes(ch.try_into().unwrap())).collect();
                self.pools[ord]
                    .restore_slot_state(slot, &s, parity, &conv, &self.stream)
                    .map_err(|e| ModelError::Config(format!("kda spill restore: {e}")))?;
            }
            // MTP tap ring and metadata
            if let Some(m) = self.mtp.as_mut() {
                let mut tlen_buf = [0u8; 8];
                store
                    .read_exact_into(&mut tlen_buf)
                    .map_err(|err| ModelError::Request(format!("spill restore taps len: {err}")))?;
                let tlen = u64::from_le_bytes(tlen_buf) as usize;
                let bytes = tlen * 2;
                if bytes > self.dev_taps[slot].bytes() {
                    return Err(ModelError::Request(format!("spill restore taps of {bytes} B exceed the ring")));
                }
                let mut traw = vec![0u8; bytes];
                store.read_exact_into(&mut traw).map_err(|err| ModelError::Request(format!("spill restore taps: {err}")))?;
                let taps: Vec<u16> = traw.chunks_exact(2).map(|ch| u16::from_le_bytes(ch.try_into().unwrap())).collect();
                unsafe {
                    self.stream
                        .memcpy_h2d_async(self.dev_taps[slot].ptr(), taps.as_ptr() as *const u8, bytes)
                        .map_err(|e| ModelError::Config(format!("taps spill upload: {e}")))?;
                }
                let mut abuf = [0u8; 8];
                store.read_exact_into(&mut abuf).map_err(|err| ModelError::Request(format!("spill restore absorbed: {err}")))?;
                let absorbed = u64::from_le_bytes(abuf) as usize;
                let mut vbuf = [0u8; 8];
                store
                    .read_exact_into(&mut vbuf)
                    .map_err(|err| ModelError::Request(format!("spill restore valid_from: {err}")))?;
                let valid_from = u64::from_le_bytes(vbuf) as usize;
                let mut pbuf = [0u8; 1];
                store
                    .read_exact_into(&mut pbuf)
                    .map_err(|err| ModelError::Request(format!("spill restore last_out flag: {err}")))?;
                let mut lbuf = [0u8; 8];
                store
                    .read_exact_into(&mut lbuf)
                    .map_err(|err| ModelError::Request(format!("spill restore last_out len: {err}")))?;
                let llen = u64::from_le_bytes(lbuf) as usize;
                let last_out = if pbuf[0] == 1 {
                    let mut lraw = vec![0u8; llen * 2];
                    store
                        .read_exact_into(&mut lraw)
                        .map_err(|err| ModelError::Request(format!("spill restore last_out: {err}")))?;
                    Some(lraw.chunks_exact(2).map(|ch| u16::from_le_bytes(ch.try_into().unwrap())).collect())
                } else {
                    None
                };
                m.slots[slot].absorbed = absorbed;
                m.slots[slot].valid_from = valid_from;
                m.slots[slot].last_out = last_out;
                m.slots[slot].head_dirty = true;
            }
            store.finish_read().map_err(|err| ModelError::Request(format!("spill restore finish: {err}")))?;
            self.sync()?;
            Ok(())
        })();
        if result.is_err() {
            // Covers errors outside read_exact_into/finish_read too (page admission, device restore and upload).
            store.abort_read();
        }
        self.spill = Some(store);
        result
    }

    /// Restore `slot` to the exact state of snapshot `snap` at prefix length `len`.
    pub fn restore_prefix(&mut self, slot: usize, snap: u32, _pages: &[u32], len: usize) -> Result<(), ModelError> {
        let n_snaps = self.snaps.as_ref().map_or(0, |p| p.slots.len());
        if self.snaps.is_none() || slot >= self.slots || len == 0 || len > self.max_context || (snap as usize) >= n_snaps {
            return Err(ModelError::Request(format!("invalid prefix restore target (slot {slot}, len {len})")));
        }
        // validate the entry before touching the slot, so a mismatch cannot disturb it
        {
            let entry = self.snaps.as_ref().unwrap().slots[snap as usize].as_ref();
            match entry {
                Some(StoredSnapshot::Ram(e)) if e.len == len => {}
                Some(StoredSnapshot::Spill(e)) if e.len == len => {}
                _ => {
                    let got = entry.map_or(0, |e| match e {
                        StoredSnapshot::Ram(r) => r.len,
                        StoredSnapshot::Spill(s) => s.len,
                    });
                    return Err(ModelError::Request(format!("snapshot {snap} holds length {got} not {len}")));
                }
            }
        }
        self.begin_slot(slot)?;
        self.invalidate_batch();
        // take ownership of the entry for the restore, so field methods can borrow `self` freely; put it back
        // either way (a failed restore leaves the snapshot intact for another try)
        let entry = self.snaps.as_mut().unwrap().slots[snap as usize].take().unwrap();
        let (result, back) = match entry {
            StoredSnapshot::Ram(snapshot) => {
                let result = (|| -> Result<(), ModelError> {
                    for (ord, k) in snapshot.kda.iter().enumerate() {
                        self.pools[ord]
                            .restore_slot_state(slot, &k.s, k.parity, &k.conv, &self.stream)
                            .map_err(|e| ModelError::Config(format!("kda restore: {e}")))?;
                    }
                    // allocate fresh pages for `len` and copy the snapshot's page contents in logical order (the snapshot's
                    // physical pages may be owned by other live slots by now, so the contents move, never the pages)
                    self.ensure_pages(slot, len.saturating_sub(1))?;
                    let np = self.slot_pages[slot].len();
                    for (ord, cs) in snapshot.mla.iter().enumerate() {
                        let c = &self.mla_caches[ord];
                        let bb = MlaGatedCache::block_bytes(c.dtype);
                        for i in 0..np {
                            let data = &cs.data[i * bb..(i + 1) * bb];
                            let p = self.slot_pages[slot][i] as usize;
                            unsafe {
                                self.stream
                                    .memcpy_h2d_async(c.buf.ptr_at(p * bb), data.as_ptr(), bb)
                                    .map_err(|e| ModelError::Config(format!("mla restore: {e}")))?;
                            }
                        }
                    }
                    if let Some(m) = self.mtp.as_mut() {
                        if let Some(mt) = &snapshot.mtp {
                            // in the stream's order (after `begin_slot`'s zero fill of the ring), straight from the entry, which outlives
                            // the copy: it goes back into its slot only after the sync below (or, on an error, unchanged)
                            let bytes = mt.taps.len() * 2;
                            if bytes > self.dev_taps[slot].bytes() {
                                return Err(ModelError::Config(format!("snapshot taps of {bytes} B exceed the ring")));
                            }
                            unsafe {
                                self.stream
                                    .memcpy_h2d_async(self.dev_taps[slot].ptr(), mt.taps.as_ptr() as *const u8, bytes)
                                    .map_err(|e| ModelError::Config(format!("taps upload: {e}")))?;
                            }
                            m.slots[slot].absorbed = mt.absorbed;
                            m.slots[slot].valid_from = mt.valid_from;
                            m.slots[slot].last_out = mt.last_out.clone();
                            m.slots[slot].head_dirty = true;
                        }
                    }
                    self.sync()?;
                    Ok(())
                })();
                (result, StoredSnapshot::Ram(snapshot))
            }
            StoredSnapshot::Spill(e) => {
                let result = self.restore_prefix_spill(&e, slot, len);
                (result, StoredSnapshot::Spill(e))
            }
        };
        if let Some(pool) = self.snaps.as_mut() {
            pool.slots[snap as usize] = Some(back);
        }
        result
    }

    // ------------------------------------------------------------------------------------------------------ the trunk

    /// Upload the batch's row arrays.
    fn upload_batch(&mut self, b: &crate::rows::RowBatch) -> Result<(), ModelError> {
        if b.rows == 0 || b.rows > self.prefill_rows {
            return Err(ModelError::Request(format!("a forward takes 1..={} rows, got {}", self.prefill_rows, b.rows)));
        }
        let (stage, st) = (&mut self.stage, &self.stream);
        put(stage, &mut self.s.ids, &b.ids, st, "ids")?;
        let t_embed = pf_timing_enabled().then(std::time::Instant::now);
        if self.embed_in_place {
            embed_rows_in_place(
                stage,
                &mut self.embed_host,
                &mut self.embed_cache,
                &self.embed_dev,
                self.cfg.vocab,
                self.cfg.hidden,
                &b.ids,
                &mut self.s.hidden,
                st,
            )?;
        }
        if let Some(t) = t_embed {
            eprintln!(
                "rexl3 level=info event=ling_pf_embed rows={} bytes={} in_place={} ms={:.2}",
                b.rows,
                b.rows * self.cfg.hidden * 2,
                self.embed_in_place,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        put(stage, &mut self.s.row_slot, &b.row_slot, st, "row_slot")?;
        put(stage, &mut self.s.row_pos, &b.positions, st, "positions")?;
        let n_seq = b.n_seq();
        let mut start = vec![0i32; n_seq + 1];
        for (i, s) in b.seq_start.iter().enumerate() {
            start[i] = *s;
        }
        start[n_seq] = b.rows as i32;
        put(stage, &mut self.s.seq_start, &start, st, "seq_start")?;
        put(stage, &mut self.s.seq_slot, &b.seq_slot, st, "seq_slot")?;
        self.stage_rope_rows(&b.positions, &b.row_slot, b.rope3.as_deref())?;
        Ok(())
    }

    /// Wait for the stream; the host bytes of the uploads queued on it are free for reuse from here on.
    fn sync(&mut self) -> Result<(), ModelError> {
        self.stage.sync(&self.stream).map_err(|e| ModelError::Config(format!("sync: {e}")))
    }

    fn row_index(&self, rows: usize) -> RowIndex {
        RowIndex { slot: self.s.row_slot.subview(0, rows * 4), pos: self.s.row_pos.subview(0, rows * 4), rows }
    }

    /// The last `t` of a call's `rows` rows: the sub-index the Q/attention side of a `Tail::Last` absorb runs on (only
    /// those rows' L72 outputs are read; the KV write used the whole index).
    fn tail_row_index(&self, rows: usize, t: usize) -> RowIndex {
        let skip = rows - t;
        RowIndex { slot: self.s.row_slot.subview(skip * 4, t * 4), pos: self.s.row_pos.subview(skip * 4, t * 4), rows: t }
    }

    /// The per-call rope rows of a VL pack (`stage_rope_rows`): row `r` of the staged tables belongs to row `r` of the call, so a call
    /// over rows `skip..skip + t` of the staged batch reads the views of those rows. Owned views, so a caller can borrow them beside
    /// `&mut self.s`. `None` for a flat pack, whose calls read the position tables.
    fn rope_rows_view(&self, skip: usize, t: usize) -> Option<(DevBuf, DevBuf)> {
        self.rope_per_row.then(|| rope_row_views(&self.cos, &self.sin, skip, t))
    }

    /// Stage the rope rows of a call whose rows sit at `positions` of `slots` (a VL pack; a flat pack stages nothing). Row `r` rotates
    /// with its own (T, H, W): the batch's triple when it carries one (`rope3`), else its cache position plus its slot's rope delta on
    /// every axis (`rope::row_positions`). `rope::rows` computes the angles in the same f64 and f32 steps as the position tables.
    fn stage_rope_rows(&mut self, positions: &[i32], slots: &[i32], rope3: Option<&[i32]>) -> Result<(), ModelError> {
        if !self.rope_per_row {
            return Ok(());
        }
        let triples = super::rope::row_positions(positions, slots, &self.rope_delta, rope3).map_err(ModelError::Request)?;
        if triples.len() > self.prefill_rows {
            return Err(ModelError::Request(format!(
                "a call of {} rows exceeds the prefill chunk of {} rows",
                triples.len(),
                self.prefill_rows
            )));
        }
        let section = self.cfg.mrope_section.expect("a VL pack has its three-axis section");
        let (cos, sin) = super::rope::rows(&triples, Some(section), &self.rope_inv, self.rope_attention);
        let (stage, st) = (&mut self.stage, &self.stream);
        put(stage, &mut self.cos, &cos, st, "rope cos")?;
        put(stage, &mut self.sin, &sin, st, "rope sin")
    }

    /// One Gated-MLA layer's attention math over `rows` rows under this model's contract: the scalar
    /// `mla_gated::mla_gated_rows` under P1, the tensor-core `ling_mla_attn::mla_gated_rows_tc` under P2.
    /// Both consume the same `q`, `kv`, cache, packed weights and scratch; the selection is by contract,
    /// not by call type (prefill / verify / decode / L72 all dispatch here). The `x` layer input feeds the
    /// sigmoid `g_proj` output gate (fused into the expand under P2).
    ///
    /// Free function (not `&mut self`) so the caller can hold `&self.s.norm` / `&self.s.q` / `&self.s.kv`
    /// while passing `&mut self.mla_caches[ord]` and the `&mut self.s.*` scratch — disjoint fields.
    #[allow(clippy::too_many_arguments)]
    fn mla_attention_rows(
        contract: PrefillContract,
        x: &DevBuf,
        q: &DevBuf,
        kv: &DevBuf,
        norm_w: &DevBuf,
        cos: &DevBuf,
        sin: &DevBuf,
        rope: Option<mla_gated::RowRope<'_>>,
        w: &mla_gated::MlaGatedWeights,
        cache: &mut MlaGatedCache,
        table: &BlockTable,
        ri: &RowIndex,
        rows: usize,
        q_lat: &mut DevBuf,
        q_rot: &mut DevBuf,
        o_lat: &mut DevBuf,
        out: &mut DevBuf,
        gated: &mut DevBuf,
        pair: bool,
        split_ws: Option<&mut DevBuf>,
        dense_suh: Option<&DevBuf>,
        dense_xh: Option<&mut DevBuf>,
        st: &Stream,
    ) -> Result<(), ModelError> {
        match contract {
            PrefillContract::P1 => mla_gated::mla_gated_rows_rope(
                x, q, kv, norm_w, cos, sin, rope, w, cache, table, ri, rows, q_lat, q_rot, o_lat, out, gated, st,
            ),
            // a decode / verify call (`split_ws` is its partials buffer) runs the split-key attention; prefill keeps the walk kernels
            PrefillContract::P2 => match split_ws {
                Some(ws) => ling_mla_attn::mla_gated_rows_tc_split_rope(
                    x, q, kv, norm_w, cos, sin, rope, w, cache, table, ri, rows, q_lat, q_rot, o_lat, gated, ws, dense_suh,
                    dense_xh, st,
                ),
                None => ling_mla_attn::mla_gated_rows_tc_prerot_rope(
                    x, q, kv, norm_w, cos, sin, rope, w, cache, table, ri, rows, q_lat, q_rot, o_lat, gated, pair, dense_suh,
                    dense_xh, st,
                ),
            },
        }
        .map_err(|e| ModelError::Config(format!("mla rows m={rows} contract={}: {e}", contract.id())))
    }

    /// Run the Ling-3.3 CSA attention over `rows` rows: write the absorbed latent+rope cache row (`kv_prep_rope`), split
    /// and rotate the query (`split_q_rope`, both `q_nope` and `q_rot`), pool the compress-4 indexer keys and select the
    /// top-512 blocks, absorb the query through `w_kc`, attend the sparse rows, expand through `w_vc` with the head-wise
    /// `g_proj` sigmoid gate, into `out` (`[rows, heads * v_head_dim]`). Entirely device-resident: every intermediate lives
    /// in the pre-allocated `CsaWork` and `indexer_weights` was built at load time — no per-call download, upload or
    /// allocation.
    #[allow(clippy::too_many_arguments)]
    fn csa_attention_rows(
        csa: &super::device::CsaDevice,
        hidden: usize,
        q_rank: usize,
        x: &DevBuf,
        q: &DevBuf,
        q_a_latent: &DevBuf,
        kv: &DevBuf,
        kv_a_norm: &DevBuf,
        g_proj: &DevBuf,
        cos: &DevBuf,
        sin: &DevBuf,
        rope: Option<mla_gated::RowRope<'_>>,
        table: &BlockTable,
        ri: &RowIndex,
        rope_pos: &DevBuf,
        planes: &mut gb_cuda::ling_csa::IndexerPlanes,
        scratch: &mut gb_cuda::ling_csa::Scratch,
        work: &mut gb_cuda::ling_csa::CsaWork,
        cache: &mut MlaGatedCache,
        rows: usize,
        out: &mut DevBuf,
        tree_meta: Option<(&DevBuf, bool)>,
        st: &Stream,
    ) -> Result<(), ModelError> {
        use gb_cuda::ling_csa;
        use gb_cuda::ling_csa::{D, HEADS, IH, QDIM, V};
        use gb_cuda::mla_gated::KV_A_STRIDE;
        if rows == 0 {
            return Ok(());
        }
        // The indexer kernels (and `CsaWork`/`Scratch`) take at most `MAX_ROWS` (512) rows per launch; a prefill chunk is
        // wider, so run the layer over slices of `work.max_rows` rows in order (cache writes and pool appends are
        // sequential per row, and every kernel is row-invariant). `work.max_rows` is the prefill slice
        // (`alloc::csa_work_rows`: 512 for chunk >= 2048, 128 for narrow/multi-slot chunks, `REXL3_LING_CSA_PREFILL_SLICE`
        // override clamped to `128..=slice`). Decode/verify windows are one slice.
        let max_rows = work.max_rows.max(1);
        let q_row = HEADS * QDIM * 2;
        let kv_row = KV_A_STRIDE * 2;
        let x_row = hidden * 2;
        let qa_row = q_rank * 2;
        let out_row = HEADS * V * 2;
        for start in (0..rows).step_by(max_rows) {
            let t = (rows - start).min(max_rows);
            let ri_s = RowIndex { slot: ri.slot.subview(start * 4, t * 4), pos: ri.pos.subview(start * 4, t * 4), rows: t };
            let q_s = q.subview(start * q_row, t * q_row);
            let kv_s = kv.subview(start * kv_row, t * kv_row);
            let x_s = x.subview(start * x_row, t * x_row);
            let qa_s = q_a_latent.subview(start * qa_row, t * qa_row);
            let mut out_s = out.subview(start * out_row, t * out_row);
            let rope_stride = rope.map(|r| r.stride);
            let rope_s = rope.map(|r| {
                let cb = start * r.stride * 4;
                let tb = t * r.stride * 4;
                (r.cos.subview(cb, tb), r.sin.subview(cb, tb))
            });
            let rope_s = rope_s.as_ref().map(|(c, s)| mla_gated::RowRope { cos: c, sin: s, stride: rope_stride.unwrap_or(0) });
            // RoPE table selection for the query / indexer kernels. A VL pack (`rope` is `Some`) stages a per-row
            // table (row r = the call's row r, indexed by row identity); a flat pack reads the position-indexed table at
            // the absolute position. The row-table slice is the call's rows `start..start+t`, indexed 0..t.
            let row_cos_sin = rope.map(|_| {
                let cb = start * ROPE_ROW_BYTES;
                let tb = t * ROPE_ROW_BYTES;
                (cos.subview(cb, tb), sin.subview(cb, tb))
            });
            let (rope_cos, rope_sin): (&DevBuf, &DevBuf) = match &row_cos_sin {
                Some((c, s)) => (c, s),
                None => (cos, sin),
            };
            let rope_ri = RowIndex { slot: ri_s.slot.subview(0, t * 4), pos: rope_pos.subview(0, t * 4), rows: t };
            let rope_ri = if rope.is_some() { &rope_ri } else { &ri_s };

            // 1. Write the absorbed latent+rope cache row for every row (same layout as the legacy MLA cache).
            if let Some((tm, _sparse)) = tree_meta {
                // speculative-tree window: graph-safe `_dev` kernel reads slot, base_pos, depths from `tree_meta`
                let rope_per_row = rope.is_some();
                let (cos_t, sin_t) = if rope_per_row { (rope_cos, rope_sin) } else { (cos, sin) };
                ling_csa::append_tree_dev(&kv_s, kv_a_norm, cos_t, sin_t, table, t, rope_per_row, tm, &mut cache.buf, st)
                    .map_err(|e| ModelError::Config(format!("csa append_tree_dev m={rows}: {e}")))?;
            } else {
                mla_gated::kv_prep_rope(&kv_s, kv_a_norm, cos, sin, rope_s, &ri_s, table, cache, t, st)
                    .map_err(|e| ModelError::Config(format!("csa kv_prep m={rows}: {e}")))?;
            }
            // Split the query into its nope (128-wide) and rope (64-wide) halves and rotate `q_rot` on the device (the old
            // path downloaded `q`, dropped RoPE on `q_rot`, and re-uploaded both halves every call).
            ling_csa::split_q_rope(&q_s, rope_cos, rope_sin, rope_ri, t, &mut work.q_nope, &mut work.q_rot, st)
                .map_err(|e| ModelError::Config(format!("csa split_q_rope m={rows}: {e}")))?;

            // 2. Indexer query: wq_b (q_rank -> 32 x 128), rotated from the table into `work.idx_q`.
            mla_gated::bf16_linear(&qa_s, &csa.indexer.wq_b, &mut work.idx_q, t, q_rank, IH * D, st)
                .map_err(|e| ModelError::Config(format!("csa wq_b m={rows}: {e}")))?;
            ling_csa::rope_from_table(&mut work.idx_q, rope_cos, rope_sin, rope_ri, t, IH, D, st)
                .map_err(|e| ModelError::Config(format!("csa idx rope: {e}")))?;

            // 3. Indexer key feature planes (wk / wk_gate of the normed input) and per-head weights.
            mla_gated::bf16_linear(&x_s, &csa.indexer.wk, &mut work.wk_x, t, hidden, D, st)
                .map_err(|e| ModelError::Config(format!("csa wk m={rows}: {e}")))?;
            mla_gated::bf16_linear(&x_s, &csa.indexer.wk_gate, &mut work.wkg_x, t, hidden, D, st)
                .map_err(|e| ModelError::Config(format!("csa wk_gate m={rows}: {e}")))?;
            mla_gated::bf16_linear_f32(&x_s, &csa.indexer.weights_proj, &mut work.w_buf, t, hidden, IH, st)
                .map_err(|e| ModelError::Config(format!("csa weights_proj m={rows}: {e}")))?;

            // 4. Append the feature planes, pool, score, select the top-512 blocks.
            if let Some((tm, _sparse)) = tree_meta {
                // tree nodes write raw feature rows only; committed pools stay untouched until commit
                ling_csa::append_indexer_tree_raw_dev(planes, &work.wk_x, &work.wkg_x, table, t, tm, st)
                    .map_err(|e| ModelError::Config(format!("csa indexer append_tree_raw_dev: {e}")))?;
            } else {
                ling_csa::append(&csa.indexer_weights, planes, &work.wk_x, &work.wkg_x, &ri_s, t, table, st)
                    .map_err(|e| ModelError::Config(format!("csa indexer append: {e}")))?;
            }
            if let Some((tm, sparse)) = tree_meta {
                if sparse {
                    let s_stride = scratch.s_stride;
                    ling_csa::score(planes, scratch, &work.idx_q, &work.w_buf, &ri_s, t, s_stride, st)
                        .map_err(|e| ModelError::Config(format!("csa tree indexer score: {e}")))?;
                    let gb_cuda::ling_csa::Scratch { scores, indices, meta, .. } = scratch;
                    ling_csa::select_tree_dev(scores, s_stride, t, tm, indices, meta, st)
                        .map_err(|e| ModelError::Config(format!("csa tree indexer select_dev: {e}")))?;
                }
            } else {
                let n_pools = scratch.s_stride;
                ling_csa::select(planes, scratch, &work.idx_q, &work.w_buf, &ri_s, t, n_pools, st)
                    .map_err(|e| ModelError::Config(format!("csa indexer select: {e}")))?;
            }

            // 5. Absorb the query, attend the selected sparse rows, expand + gate.
            ling_csa::absorb(&csa.w_kc, &work.q_nope, &mut work.q_lat, t, st)
                .map_err(|e| ModelError::Config(format!("csa absorb: {e}")))?;
            if let Some((tm, sparse)) = tree_meta {
                if sparse {
                    let sel = scratch.selection();
                    ling_csa::attend_tree_dev(
                        &cache.buf,
                        &work.q_lat,
                        &work.q_rot,
                        table,
                        t,
                        tm,
                        Some(&sel),
                        ling_csa::SCALE,
                        &mut work.ctx,
                        st,
                    )
                    .map_err(|e| ModelError::Config(format!("csa attend_tree_dev: {e}")))?;
                } else {
                    ling_csa::attend_tree_dev(
                        &cache.buf,
                        &work.q_lat,
                        &work.q_rot,
                        table,
                        t,
                        tm,
                        None,
                        ling_csa::SCALE,
                        &mut work.ctx,
                        st,
                    )
                    .map_err(|e| ModelError::Config(format!("csa attend_tree_dev: {e}")))?;
                }
            } else {
                let sel = scratch.selection();
                ling_csa::attend(&cache.buf, &work.q_lat, &work.q_rot, &ri_s, t, table, &sel, ling_csa::SCALE, &mut work.ctx, st)
                    .map_err(|e| ModelError::Config(format!("csa attend: {e}")))?;
            }
            mla_gated::bf16_linear_f32(&x_s, g_proj, &mut work.gate, t, hidden, HEADS, st)
                .map_err(|e| ModelError::Config(format!("csa g_proj m={rows}: {e}")))?;
            ling_csa::expand(&csa.w_vc, &work.ctx, Some(&work.gate), &mut out_s, t, st)
                .map_err(|e| ModelError::Config(format!("csa expand: {e}")))?;
        }
        Ok(())
    }

    /// Run the trunk kernels over `rows` rows whose batch arrays already sit in `self.s` (see [`Self::upload_batch`]).
    /// `prefill` commits each KDA layer's piece all-rows; a window leaves the records. Every kernel reads only fixed device
    /// buffers plus the scalar `(rows, n_seq)` — a window's entire launch graph is determined by [`WindowGraphKey`].
    fn trunk_kernels(
        &mut self,
        rows: usize,
        n_seq: usize,
        first_seq_slot: i32,
        prefill: bool,
        images: &[(usize, &[u16])],
    ) -> Result<(), ModelError> {
        let st = &self.stream;
        let cfg = self.cfg.clone();
        let h = cfg.hidden;
        let eps = cfg.rms_eps as f32;
        let _ch = cfg.kda.channels();
        let heads = cfg.kda.heads;
        let dims = kda::Dims { heads: cfg.kda.heads, hidden: h };
        // P1: dense projections use the row-invariant decode path (Lin::forward / k2_forward) and fp32 KDA qkv.
        // P2: the fast LP3 direct-MMA prefill GEMM (forward_prefill_auto) and bf16 KDA qkv.
        let p1_dense = self.mla_contract == PrefillContract::P1;

        // the rows of a table read in place from its shard were gathered on the host by `upload_batch` (see `embed_rows_in_place`);
        // a device copy of the table is gathered here, by the kernel. On decode/verify windows whose layer 0 is a
        // KDA triple, the embed rows are fused into layer 0's fused norm+triple kernel instead (it writes `hidden`
        // and normalises straight off the table), so the standalone embed launch is skipped.
        let fuse_layer0_embed = !prefill
            && rows <= FAST_DECODE_ROWS
            && !self.embed_in_place
            && matches!(self.dev.layers[0].mixer, MixerDevice::Kda(_))
            && {
                if let MixerDevice::Kda(k0) = &self.dev.layers[0].mixer {
                    k0.qkv.k == k0.f.k
                        && k0.f.k == k0.g.k
                        && k0.qkv.codebook == k0.f.codebook
                        && k0.f.codebook == k0.g.codebook
                        && k0.qkv.n % 128 == 0
                        && k0.f.n % 128 == 0
                        && k0.g.n % 128 == 0
                } else {
                    false
                }
            };
        if !self.embed_in_place && !fuse_layer0_embed {
            unsafe {
                glue::embed(
                    self.embed_dev.ptr().cast_const(),
                    self.s.ids.ptr().cast_const(),
                    self.s.hidden.ptr(),
                    rows,
                    h,
                    cfg.vocab,
                    st,
                )?;
            }
        }

        if prefill && !images.is_empty() {
            // the placeholder rows take the encoder's features: queued after the gather on `st`, so they overwrite the rows it wrote
            stage_image_rows(&mut self.stage, &self.s.hidden, st, h, rows, images)?;
        }

        // layer 0's input norm; every later layer's input norm is fused into its predecessor's FFN residual.
        // Decode/verify windows defer it into layer 0's first fused projection launch (ling_kda_proj_fused)
        // and run the exact same rmsnorm math inside it (one fewer launch, same bits). P2 prefill instead
        // fuses the layer-0 input norm with the first mixer projection's input rotation into `prefill_ws`
        // (norm_rot_in_single runs the exact glue::rmsnorm math and the exact gb_glm_p2_rotate math), so that
        // projection's P2 GEMM below skips its rotate launch.
        let mut norm_pending: Option<bool> = None;
        let mut l0_prerot = false;
        if !prefill && rows <= FAST_DECODE_ROWS {
            norm_pending = Some(false);
        } else if prefill && !p1_dense {
            // Fuse the layer-0 input norm with the first mixer projection's rotation into `prefill_ws` only when that
            // projection will consume the pre-rotated input: the E4M3 FP8 prefill arm reads the unrotated `self.s.norm`,
            // and a Direct MLA query ignores the query prerot altogether, so both take a plain rmsnorm instead of a
            // wasted FWHT128 into `prefill_ws`.
            let first_prerot = prefill_first_proj_prerot(rows, &self.dev.layers[0].mixer, &self.s.moe_pws, self.cfg.is_csa());
            let first_suh = if first_prerot {
                match &self.dev.layers[0].mixer {
                    MixerDevice::Kda(k) => Some(&k.qkv.suh),
                    MixerDevice::Mla(m) => Some(&m.first_proj().suh),
                }
            } else {
                None
            };
            let ok = if let Some(suh) = first_suh {
                gb_cuda::ling_kda_proj_fused::norm_rot_in_single(
                    &self.s.hidden.subview(0, rows * h * 2),
                    None,
                    &self.dev.layers[0].input_norm,
                    None,
                    &mut self.s.norm.subview(0, rows * h * 2),
                    suh,
                    &mut self.s.prefill_ws.subview(0, rows * h * 2),
                    rows,
                    h,
                    eps,
                    st,
                )
                .is_ok()
            } else {
                false
            };
            if ok {
                l0_prerot = true;
            } else {
                unsafe {
                    glue::rmsnorm(self.s.hidden.ptr(), self.dev.layers[0].input_norm.ptr(), self.s.norm.ptr(), rows, h, eps, st)?;
                }
            }
        } else {
            unsafe {
                glue::rmsnorm(self.s.hidden.ptr(), self.dev.layers[0].input_norm.ptr(), self.s.norm.ptr(), rows, h, eps, st)?;
            }
        }
        // Prerot state: the previous dense FFN's fused down epilogue (and this layer's mixer epilogue) rotate
        // their own rmsnorm output into `prerot_ws` for the next consumer (the dense gate/up pair, or the next
        // layer's first fused projection), letting those consumers skip their `rot_in_{pair,triple}` launch.
        let mut prerot_next = false;
        let mut prerot_gate_up = false;
        // last-layer head prerot: the final residual add + final norm fused with the lm_head's input rotation
        // (norm_rot_in_single writes xh into `ws`, the shared-expert dense epilogue into `prerot_ws`), so the head
        // linear below skips its rot_in launch
        let mut head_prerot = false;
        // the shared-expert dense epilogue rotates the head input into `prerot_ws + 0` (never aliasing `ws`, its own
        // linear workspace), so the head primal reads it there instead of `ws`
        let mut head_prerot_in_prerot_ws = false;
        // P2 prefill: the previous layer's FFN epilogue (or the layer-0 input norm) rotated this layer's first
        // mixer projection input into `prefill_ws`, so that projection's P2 GEMM below skips its rotate launch
        let mut next_proj_prerot = false;
        // the active speculative-tree window (if any): routed to the per-node KDA/CSA tree kernels below
        let tree_ctx = self.active_tree;
        for l in 0..cfg.layers.len() {
            let layer = &self.dev.layers[l];
            // consume the previous layer's prerot (this layer's first mixer projection); layer 0's comes from
            // the fused input norm above
            let first_proj_prerot = if l == 0 { l0_prerot } else { next_proj_prerot };
            if l > 0 {
                next_proj_prerot = false;
            }
            // P2 prefill dense FFN prerots: the mixer's post-projection norm (gate) and the swiglu fusion (down)
            // write the rotated inputs into prefill_ws; the dense FFN below consumes them
            let mut gate_prerot = false;
            let mut down_prerot = false;
            match &layer.mixer {
                MixerDevice::Kda(k) => {
                    let ord = self.kda_ord[l];
                    let norm_fused = norm_pending.take();
                    // prefill: the ONE shared chunk-sized record (this layer is committed below, before the next runs);
                    // a decode/verify window: the layer's own small record, kept for the later commit
                    let rec = if prefill { &mut self.prefill_kda_rec } else { &mut self.recs[ord] };
                    let mut kda_rot_prep = false;
                    if prefill && !p1_dense {
                        // Fused rot_out KDA prefill (`REXL3_LING_KDA_FUSE_ROTOUT`, default ON; `=0` rolls back): the three
                        // EXL3 projections write their unrotated BF16 GEMM results (`forward_fp8_raw_out`) and one launch
                        // (`prefill_prep_gate_fgg_rot`) rotates them in registers and runs prep/beta/fgg, deleting the three
                        // `rot_out_wide_kernel` DRAM passes. Ineligible shape / a refused raw_out falls back to the chain below.
                        let fuse_on = ling_kda_fuse_rotout_enabled();
                        let shape_ok = |w: &super::device::Lin| {
                            kda_rotout_eligible(fuse_on, rows, true, w.k, w.n, w.k2, w.codebook as i32, false)
                        };
                        // `forward_fp8_raw_out` pads the GEMM to whole 16-row tiles (`m_pad = align16(rows)`) and
                        // writes `m_pad` bf16 rows into each output buffer. `self.s.rows` is a multiple of 32, so for
                        // every `rows <= self.s.rows` the padded view is in bounds with zero extra VRAM; guard each
                        // buffer's byte extent explicitly so an odd scratch shape falls back to the unfused chain.
                        let m_pad = (rows + 15) & !15;
                        let pad_fits = |buf: &DevBuf, n: usize| {
                            m_pad.checked_mul(n).and_then(|v| v.checked_mul(2)).is_some_and(|need| buf.bytes() >= need)
                        };
                        if shape_ok(&k.qkv)
                            && shape_ok(&k.f)
                            && shape_ok(&k.g)
                            && pad_fits(&self.s.qkv, k.qkv.n)
                            && pad_fits(&self.s.f_out, k.f.n)
                            && pad_fits(&self.s.g_out, k.g.n)
                            && ling_prefill_fp8_ready(rows, &k.qkv, &self.s.moe_pws, self.cfg.is_csa())
                            && ling_prefill_fp8_ready(rows, &k.f, &self.s.moe_pws, self.cfg.is_csa())
                            && ling_prefill_fp8_ready(rows, &k.g, &self.s.moe_pws, self.cfg.is_csa())
                        {
                            let raw_ok = (|| -> Result<(), CudaError> {
                                let mut qkv_pad = self.s.qkv.subview(0, m_pad * k.qkv.n * 2);
                                let mut f_pad = self.s.f_out.subview(0, m_pad * k.f.n * 2);
                                let mut g_pad = self.s.g_out.subview(0, m_pad * k.g.n * 2);
                                gb_cuda::exl3_linear::Exl3Weights::forward_fp8_raw_out(
                                    &self.s.norm,
                                    Dtype::BF16,
                                    &k.qkv.trellis,
                                    &k.qkv.suh,
                                    &mut qkv_pad,
                                    rows,
                                    k.qkv.k,
                                    k.qkv.n,
                                    k.qkv.k2,
                                    k.qkv.codebook as i32,
                                    &mut self.s.moe_pws,
                                    st,
                                )?;
                                gb_cuda::exl3_linear::Exl3Weights::forward_fp8_raw_out(
                                    &self.s.norm,
                                    Dtype::BF16,
                                    &k.f.trellis,
                                    &k.f.suh,
                                    &mut f_pad,
                                    rows,
                                    k.f.k,
                                    k.f.n,
                                    k.f.k2,
                                    k.f.codebook as i32,
                                    &mut self.s.moe_pws,
                                    st,
                                )?;
                                gb_cuda::exl3_linear::Exl3Weights::forward_fp8_raw_out(
                                    &self.s.norm,
                                    Dtype::BF16,
                                    &k.g.trellis,
                                    &k.g.suh,
                                    &mut g_pad,
                                    rows,
                                    k.g.k,
                                    k.g.n,
                                    k.g.k2,
                                    k.g.codebook as i32,
                                    &mut self.s.moe_pws,
                                    st,
                                )?;
                                Ok(())
                            })();
                            if raw_ok.is_ok() {
                                let w = k.view(&self.dev.kda_dummies);
                                let batch = kda::Batch { seq_start: &self.s.seq_start, slot: &self.s.seq_slot, n_seq, rows };
                                gb_cuda::ling_kda_fused::prefill_prep_gate_fgg_rot(
                                    st,
                                    dims,
                                    &w,
                                    &self.s.qkv,
                                    &self.s.f_out,
                                    &self.s.g_out,
                                    &k.qkv.svh,
                                    &k.f.svh,
                                    &k.g.svh,
                                    &self.s.norm,
                                    &k.b,
                                    &self.pools[ord],
                                    &batch,
                                    rec,
                                    &mut self.kda_ws,
                                    &k.a_log,
                                    &k.dt_bias,
                                    RMS_EPS,
                                    gb_cuda::ling_kda_fused::prefill_bf16_io(),
                                )
                                .map_err(|e| ModelError::Config(format!("kda fused rot+prep+gate L{l} m={rows}: {e}")))?;
                                kda_rot_prep = true;
                            }
                        }
                        if !kda_rot_prep {
                            // P2: the LP3 direct-MMA prefill GEMM, bf16 qkv; when the input norm (layer 0) or the
                            // previous layer's FFN epilogue already rotated this norm into prefill_ws (first_proj_prerot),
                            // run the GEMM directly on it (no rotate launch). The E4M3 cublasLt arm runs on the unrotated
                            // `self.s.norm` and does its own rotation into E4M3, so it takes precedence when eligible.
                            if !ling_prefill_fp8(
                                rows,
                                &k.qkv,
                                &self.s.norm,
                                &mut self.s.qkv,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )? {
                                if first_proj_prerot {
                                    gb_cuda::ling_kda_proj_fused::ling_p2_gemm_prerot(
                                        &self.s.prefill_ws.subview(0, rows * k.qkv.k * 2),
                                        &mut self.s.qkv,
                                        rows,
                                        Dtype::BF16,
                                        k.qkv.k,
                                        k.qkv.n,
                                        k.qkv.k2,
                                        k.qkv.codebook,
                                        &k.qkv.trellis,
                                        &k.qkv.svh,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Config(format!("kda qkv prefill L{l} m={rows}: {e}")))?;
                                } else {
                                    k.qkv
                                        .forward_prefill_auto(
                                            &self.s.norm,
                                            &mut self.s.qkv,
                                            rows,
                                            Dtype::BF16,
                                            Dtype::BF16,
                                            &mut self.s.prefill_ws,
                                            st,
                                        )
                                        .map_err(|e| ModelError::Config(format!("kda qkv prefill L{l} m={rows}: {e}")))?;
                                }
                            }
                            if !ling_prefill_fp8(
                                rows,
                                &k.f,
                                &self.s.norm,
                                &mut self.s.f_out,
                                Dtype::BF16,
                                Dtype::F16,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )? {
                                k.f.forward_prefill_auto(
                                    &self.s.norm,
                                    &mut self.s.f_out,
                                    rows,
                                    Dtype::BF16,
                                    Dtype::F16,
                                    &mut self.s.prefill_ws,
                                    st,
                                )
                                .map_err(|e| ModelError::Config(format!("kda f prefill L{l} m={rows}: {e}")))?;
                            }
                            if !ling_prefill_fp8(
                                rows,
                                &k.g,
                                &self.s.norm,
                                &mut self.s.g_out,
                                Dtype::BF16,
                                Dtype::F16,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )? {
                                k.g.forward_prefill_auto(
                                    &self.s.norm,
                                    &mut self.s.g_out,
                                    rows,
                                    Dtype::BF16,
                                    Dtype::F16,
                                    &mut self.s.prefill_ws,
                                    st,
                                )
                                .map_err(|e| ModelError::Config(format!("kda g prefill L{l} m={rows}: {e}")))?;
                            }
                        }
                    } else {
                        // P1 (and decode/verify): the row-invariant decode path, fp32 qkv
                        // qkv/f/g take the same x = norm: one fused triple launch with one rot_in per suh (bit-identical per
                        // element, ling_kda_proj_fused), when the three match (same k, codebook, 128-column n, K2 7/6);
                        // otherwise the separate launches (qkv, then the f/g pair or the two singles)
                        // the widths must be instantiated: an unlisted triple takes the separate launches below. A flat (Ling-3.1)
                        // pack reads the pre-#513 tables, so the Ling-3.2 widths and the extra SK = 1 guard are invisible to it.
                        let vl = cfg.variant == Variant::Vl;
                        let triple = k.qkv.k == k.f.k
                            && k.f.k == k.g.k
                            && k.qkv.codebook == k.f.codebook
                            && k.f.codebook == k.g.codebook
                            && k.qkv.n % 128 == 0
                            && k.f.n % 128 == 0
                            && k.g.n % 128 == 0
                            && if vl {
                                gb_cuda::ling_kda_proj_fused::triple_supported(k.qkv.k2, k.f.k2, k.g.k2, k.qkv.codebook as i32)
                                    // the triple's launch needs every projection unsplit (SK = 1): Ling-3.2-Air's 4096-channel f/g plan SK = 4
                                    && gb_cuda::ling_kda_proj_fused::triple_plan_ok(k.qkv.k, k.qkv.n, k.f.n, k.g.n)
                            } else {
                                gb_cuda::ling_kda_proj_fused::triple_supported_flat(k.qkv.k2, k.f.k2, k.qkv.codebook as i32)
                            };
                        if triple {
                            if let Some(has_res) = norm_fused {
                                // the deferred input norm (layer 0 or the previous MoE layer) runs inside the
                                // triple's rotation launch: exact rmsnorm/add_rmsnorm math + rot_in in one launch
                                let xh = self.s.hidden.subview(0, rows * h * 2);
                                let mut nh = self.s.norm.subview(0, rows * h * 2);
                                let (res_h, mut ho) = if has_res {
                                    (Some(self.s.moe_out.subview(0, rows * h * 2)), Some(self.s.hidden.subview(0, rows * h * 2)))
                                } else if l == 0 && fuse_layer0_embed {
                                    // the embed rows are fused into this norm launch: it writes them to `hidden`
                                    // (Layer 0's residual add reads them later) and normalises straight off the table
                                    (None, Some(self.s.hidden.subview(0, rows * h * 2)))
                                } else {
                                    (None, None)
                                };
                                let (emb_ids, emb_tab, emb_vocab) = if l == 0 && fuse_layer0_embed {
                                    (
                                        Some(self.s.ids.subview(0, rows * 4)),
                                        Some(self.embed_dev.subview(0, cfg.vocab * h * 2)),
                                        cfg.vocab,
                                    )
                                } else {
                                    (None, None, 0)
                                };
                                gb_cuda::ling_kda_proj_fused::norm_rot_in_triple_ext(
                                    &xh,
                                    res_h.as_ref(),
                                    &layer.input_norm,
                                    ho.as_mut(),
                                    &mut nh,
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.qkv.trellis,
                                        suh: &k.qkv.suh,
                                        svh: &k.qkv.svh,
                                        y: &mut self.s.qkv,
                                        k: k.qkv.k,
                                        n: k.qkv.n,
                                        k2: k.qkv.k2,
                                        codebook: k.qkv.codebook as i32,
                                    },
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.f.trellis,
                                        suh: &k.f.suh,
                                        svh: &k.f.svh,
                                        y: &mut self.s.f_out,
                                        k: k.f.k,
                                        n: k.f.n,
                                        k2: k.f.k2,
                                        codebook: k.f.codebook as i32,
                                    },
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.g.trellis,
                                        suh: &k.g.suh,
                                        svh: &k.g.svh,
                                        y: &mut self.s.g_out,
                                        k: k.g.k,
                                        n: k.g.n,
                                        k2: k.g.k2,
                                        codebook: k.g.codebook as i32,
                                    },
                                    rows,
                                    h,
                                    Dtype::F32,
                                    Dtype::F16,
                                    k.qkv.k2,
                                    k.f.k2,
                                    k.qkv.codebook as i32,
                                    eps,
                                    &mut self.s.ws,
                                    emb_ids.as_ref(),
                                    emb_tab.as_ref(),
                                    emb_vocab,
                                    st,
                                )
                                .map_err(|e| ModelError::Cuda(e))?;
                            } else if prerot_next && !prefill && rows <= FAST_DECODE_ROWS {
                                // the previous dense FFN's fused down epilogue already rotated this norm into
                                // prerot_ws: feed those directly (no rot_in_triple launch)
                                let rh = rows * h * 2;
                                let xh0 = self.s.prerot_ws.subview(0, rh);
                                let xh1 = self.s.prerot_ws.subview(rh, rh);
                                let xh2 = self.s.prerot_ws.subview(2 * rh, rh);
                                gb_cuda::ling_kda_proj_fused::fused_decode_triple(
                                    &self.s.norm,
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.qkv.trellis,
                                        suh: &k.qkv.suh,
                                        svh: &k.qkv.svh,
                                        y: &mut self.s.qkv,
                                        k: k.qkv.k,
                                        n: k.qkv.n,
                                        k2: k.qkv.k2,
                                        codebook: k.qkv.codebook as i32,
                                    },
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.f.trellis,
                                        suh: &k.f.suh,
                                        svh: &k.f.svh,
                                        y: &mut self.s.f_out,
                                        k: k.f.k,
                                        n: k.f.n,
                                        k2: k.f.k2,
                                        codebook: k.f.codebook as i32,
                                    },
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.g.trellis,
                                        suh: &k.g.suh,
                                        svh: &k.g.svh,
                                        y: &mut self.s.g_out,
                                        k: k.g.k,
                                        n: k.g.n,
                                        k2: k.g.k2,
                                        codebook: k.g.codebook as i32,
                                    },
                                    rows,
                                    Dtype::BF16,
                                    Dtype::F32,
                                    Dtype::F16,
                                    &mut self.s.ws,
                                    Some(&xh0),
                                    Some(&xh1),
                                    Some(&xh2),
                                    st,
                                )
                                .map_err(|e| ModelError::Cuda(e))?;
                            } else {
                                gb_cuda::ling_kda_proj_fused::fused_decode_triple(
                                    &self.s.norm,
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.qkv.trellis,
                                        suh: &k.qkv.suh,
                                        svh: &k.qkv.svh,
                                        y: &mut self.s.qkv,
                                        k: k.qkv.k,
                                        n: k.qkv.n,
                                        k2: k.qkv.k2,
                                        codebook: k.qkv.codebook as i32,
                                    },
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.f.trellis,
                                        suh: &k.f.suh,
                                        svh: &k.f.svh,
                                        y: &mut self.s.f_out,
                                        k: k.f.k,
                                        n: k.f.n,
                                        k2: k.f.k2,
                                        codebook: k.f.codebook as i32,
                                    },
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.g.trellis,
                                        suh: &k.g.suh,
                                        svh: &k.g.svh,
                                        y: &mut self.s.g_out,
                                        k: k.g.k,
                                        n: k.g.n,
                                        k2: k.g.k2,
                                        codebook: k.g.codebook as i32,
                                    },
                                    rows,
                                    Dtype::BF16,
                                    Dtype::F32,
                                    Dtype::F16,
                                    &mut self.s.ws,
                                    None,
                                    None,
                                    None,
                                    st,
                                )
                                .map_err(|e| ModelError::Cuda(e))?;
                            }
                        } else {
                            if let Some(has_res) = norm_fused {
                                // no fused launcher absorbs the deferred norm: emit it now, identically to its producer site
                                if has_res {
                                    unsafe {
                                        glue::add_rmsnorm(
                                            self.s.hidden.ptr().cast_const(),
                                            self.s.moe_out.ptr().cast_const(),
                                            layer.input_norm.ptr().cast_const(),
                                            self.s.hidden.ptr(),
                                            self.s.norm.ptr(),
                                            rows,
                                            h,
                                            eps,
                                            st,
                                        )?;
                                    }
                                } else {
                                    unsafe {
                                        glue::rmsnorm(
                                            self.s.hidden.ptr(),
                                            layer.input_norm.ptr(),
                                            self.s.norm.ptr(),
                                            rows,
                                            h,
                                            eps,
                                            st,
                                        )?;
                                    }
                                }
                            }
                            k.qkv.forward(&self.s.norm, &mut self.s.qkv, rows, Dtype::BF16, Dtype::F32, &mut self.s.ws, st)?;
                            // f/g take the same x = norm: one fused launch with one paired rot_in, a buffer per suh (bit-identical per
                            // element, ling_kda_proj_fused), when the pair matches; otherwise the two separate launches
                            let pair = k.f.k == k.g.k
                                && k.f.n == k.g.n
                                && k.f.k2 == k.g.k2
                                && k.f.codebook == k.g.codebook
                                && if vl {
                                    gb_cuda::ling_kda_proj_fused::pair_supported(k.f.k2, k.f.codebook as i32)
                                } else {
                                    gb_cuda::ling_kda_proj_fused::pair_supported_flat(k.f.k2, k.f.codebook as i32)
                                };
                            if pair {
                                gb_cuda::ling_kda_proj_fused::fused_decode_pair(
                                    &self.s.norm,
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.f.trellis,
                                        suh: &k.f.suh,
                                        svh: &k.f.svh,
                                        y: &mut self.s.f_out,
                                        k: k.f.k,
                                        n: k.f.n,
                                        k2: k.f.k2,
                                        codebook: k.f.codebook as i32,
                                    },
                                    gb_cuda::ling_kda_proj_fused::Proj {
                                        trellis: &k.g.trellis,
                                        suh: &k.g.suh,
                                        svh: &k.g.svh,
                                        y: &mut self.s.g_out,
                                        k: k.g.k,
                                        n: k.g.n,
                                        k2: k.g.k2,
                                        codebook: k.g.codebook as i32,
                                    },
                                    rows,
                                    Dtype::BF16,
                                    Dtype::F16,
                                    &mut self.s.ws,
                                    None,
                                    None,
                                    st,
                                )
                                .map_err(|e| ModelError::Cuda(e))?;
                            } else {
                                k.f.forward(&self.s.norm, &mut self.s.f_out, rows, Dtype::BF16, Dtype::F16, &mut self.s.ws, st)?;
                                k.g.forward(&self.s.norm, &mut self.s.g_out, rows, Dtype::BF16, Dtype::F16, &mut self.s.ws, st)?;
                            }
                        }
                    }
                    let w = k.view(&self.dev.kda_dummies);
                    // one batch per forward: `upload_batch` already filled `seq_start`/`seq_slot` (no per-layer
                    // `BatchBuf` alloc/free, no duplicate `gate_from_full_fg`)
                    let batch = kda::Batch { seq_start: &self.s.seq_start, slot: &self.s.seq_slot, n_seq, rows };
                    // decode/verify windows of up to 16 rows with n_seq within the counter buffer run the FULL fused
                    // prep + beta + fgg + window + norm launch (`prep_beta_fgg_window_norm_fused`); the separate
                    // gate+prep + window+norm pair below is skipped (its work is inside that one launch). The pure
                    // `prep_gate_fused` launch still caps at 8 rows, so it only serves the windows where the full
                    // fusion is unavailable (`n_seq * heads` past the counter buffer).
                    let kda_fused_full =
                        !prefill && kda_fused_full_eligible(rows, self.last_max_seq_len, n_seq, heads, self.kda_head_cnt.bytes());
                    let fused_gate_prep =
                        kda_rot_prep || kda_fused_full || (!prefill && rows <= KDA_PREP_FUSED_ROWS) || (prefill && !p1_dense);
                    if !fused_gate_prep {
                        kda::gate_from_full_fg(
                            st,
                            &self.s.f_out,
                            &self.s.g_out,
                            &self.s.norm,
                            &k.b,
                            &k.a_log,
                            &k.dt_bias,
                            KDA_LOWER,
                            rows,
                            h,
                            heads,
                            &mut rec.g,
                            self.kda_ws.z_mut(),
                            &mut rec.beta,
                        )
                        .map_err(|e| ModelError::Config(format!("kda gate L{l} m={rows}: {e}")))?;
                    }
                    if prefill && !p1_dense {
                        // P2: gate+prep in ONE fused launch (bit-identical per element to `gate_from_full_fg` +
                        // `prep_prefill_bf16`; see `gb_cuda::ling_kda_fused::prep_gate_fused_prefill`). bf16 qkv
                        // already holds the rounded raw rows: skip the all-rows copy into the record. Skipped when the
                        // fused rot+prep launch above already produced the gate/prep outputs (`kda_rot_prep`).
                        if !kda_rot_prep {
                            gb_cuda::ling_kda_fused::prep_gate_fused_prefill(
                                st,
                                dims,
                                &w,
                                &self.s.qkv,
                                &self.pools[ord],
                                &batch,
                                rec,
                                &mut self.kda_ws,
                                &self.s.f_out,
                                &self.s.g_out,
                                &self.s.norm,
                                &k.b,
                                &k.a_log,
                                &k.dt_bias,
                                KDA_LOWER,
                            )
                            .map_err(|e| ModelError::Config(format!("kda fused gate+prep L{l} m={rows}: {e}")))?;
                        }
                    } else if fused_gate_prep && !kda_fused_full {
                        // decode/verify: the fused gate+prep launch (bit-identical per element)
                        gb_cuda::ling_kda_fused::prep_gate_fused(
                            st,
                            dims,
                            &w,
                            &self.s.qkv,
                            &self.pools[ord],
                            &batch,
                            rec,
                            &mut self.kda_ws,
                            &self.s.f_out,
                            &self.s.g_out,
                            &self.s.norm,
                            &k.b,
                            &k.a_log,
                            &k.dt_bias,
                            KDA_LOWER,
                        )
                        .map_err(|e| ModelError::Config(format!("kda fused gate+prep L{l} m={rows}: {e}")))?;
                    } else if !kda_fused_full {
                        // P1: fp32 qkv through the standard prep path
                        kda::prep(st, dims, &w, &self.s.qkv, Dtype::F32, &mut self.pools[ord], &batch, rec, &mut self.kda_ws)
                            .map_err(|e| ModelError::Config(format!("kda prep L{l} m={rows}: {e}")))?;
                    }
                    // The k.o input rotation into `prefill_ws` is fused into the commit launch only when the following
                    // k.o GEMM will read `prefill_ws` (the E4M3 FP8 prefill arm reads the unrotated fp16 `gated`).
                    let ko_prerot = !ling_prefill_fp8_ready(rows, &k.o, &self.s.moe_pws, self.cfg.is_csa());
                    if prefill && !p1_dense {
                        // P2: chunk + gated norm + commit tail in ONE fused launch (bit-identical per element to
                        // `window_chunked` + `norm` + `commit_from`; see
                        // `gb_cuda::ling_kda_fused::chunk_norm_commit_fused`). The k.o input rotation into `prefill_ws`
                        // is fused into that launch only when the following k.o GEMM will read `prefill_ws`: the E4M3
                        // FP8 prefill arm reads the unrotated fp16 `gated` directly, so no rotation is produced then.
                        let mut ko_xh = if ko_prerot { Some(self.s.prefill_ws.subview(0, rows * k.o.k * 2)) } else { None };
                        // The fused rot+prep launch wrote the rotated bf16 qkv rows into `rec.qkv`; the unfused path's
                        // qkv buffer `self.s.qkv` already holds them.
                        // AUDIT (raw_out liveness): `rec.qkv` is LIVE — `chunk_norm_commit_fused` reads it as `raw`
                        // for every head's conv shift (`commit_tail_kernel`), so the 4096-row × 63-layer write cannot
                        // be skipped without breaking the KDA `conv_pool` state. Passing a null/redundant raw_out is
                        // unsound; keep writing `rec.qkv`.
                        let raw_qkv = if kda_rot_prep { rec.qkv.ptr() } else { self.s.qkv.ptr() };
                        gb_cuda::ling_kda_fused::chunk_norm_commit_fused(
                            st,
                            dims,
                            &self.kda_params,
                            &mut self.pools[ord],
                            first_seq_slot as usize,
                            rows,
                            rec,
                            &mut self.kda_ws,
                            &self.kda_head_cnt,
                            &w,
                            raw_qkv,
                            &mut self.s.gated,
                            if ko_prerot { Some(&k.o.suh) } else { None },
                            ko_xh.as_mut(),
                        )
                        .map_err(|e| ModelError::Config(format!("kda fused chunk+norm+commit L{l} m={rows}: {e}")))?;
                    } else if prefill {
                        // the 16-row parallel chunked recurrence over the whole chunk (`window_chunked`), single
                        // sequence of `rows` rows in `first_seq_slot`
                        kda::window_chunked(
                            st,
                            dims,
                            &self.kda_params,
                            &mut self.pools[ord],
                            first_seq_slot as usize,
                            rows,
                            rec,
                            &mut self.kda_ws,
                        )
                        .map_err(|e| ModelError::Config(format!("kda chunk L{l} m={rows}: {e}")))?;
                        kda::norm(st, dims, &w, &self.kda_params, rows, &self.kda_ws, &mut self.s.gated)
                            .map_err(|e| ModelError::Config(format!("kda norm L{l} m={rows}: {e}")))?;
                    } else if kda_fused_full {
                        // decode/verify: prep + beta + fgg + window + gated norm in ONE fused Ling launch
                        // (bit-identical per element to `prep_gate_fused` + `window_and_norm`; see
                        // `gb_cuda::ling_kda_fused::prep_beta_fgg_window_norm_fused`), for windows up to 32 rows with
                        // every sequence at most 16 rows (the 1-CTA/2-CTA kernels tile each sequence in 8-row chunks)
                        // and n_seq within the counter buffer. The KDA o_proj input rotation (rot_in with k.o.suh)
                        // is fused into the norm epilogue: the epilogue writes k.o rotated input into `ws` (offset
                        // 0, the linear xh slot), so k.o linear below skips its rot_in launch. That pre-rotated `xh`
                        // is only in the plain layout `linear_add_rmsnorm` reads for `rows <= 16`; wider (17..32)
                        // windows pass no `o_suh`/`o_xh` and let the k.o linear rotate `self.s.gated` itself
                        // (bit-identical, still one fused KDA epilogue).
                        let rot_o = rows <= FAST_DECODE_ROWS;
                        let mut o_xh = self.s.ws.subview(0, rows * k.o.k * 2);
                        if tree_ctx.is_some() {
                            gb_cuda::ling_kda_fused::prep_beta_fgg_window_norm_tree_dev(
                                st,
                                dims,
                                &self.kda_params,
                                &w,
                                &self.s.qkv,
                                &self.pools[ord],
                                &batch,
                                rec,
                                &mut self.kda_ws,
                                &self.kda_head_cnt,
                                &self.s.f_out,
                                &self.s.g_out,
                                &self.s.norm,
                                &k.b,
                                &k.a_log,
                                &k.dt_bias,
                                KDA_LOWER,
                                if rot_o { Some(&k.o.suh) } else { None },
                                if rot_o { Some(&mut o_xh) } else { None },
                                &mut self.s.gated,
                                &self.tree_meta,
                            )
                            .map_err(|e| {
                                ModelError::Config(format!("kda tree_dev prep+beta+fgg+window+norm L{l} m={rows}: {e}"))
                            })?;
                        } else {
                            gb_cuda::ling_kda_fused::prep_beta_fgg_window_norm_fused(
                                st,
                                dims,
                                &self.kda_params,
                                &w,
                                &self.s.qkv,
                                &self.pools[ord],
                                &batch,
                                rec,
                                &mut self.kda_ws,
                                &self.kda_head_cnt,
                                &self.s.f_out,
                                &self.s.g_out,
                                &self.s.norm,
                                &k.b,
                                &k.a_log,
                                &k.dt_bias,
                                KDA_LOWER,
                                if rot_o { Some(&k.o.suh) } else { None },
                                if rot_o { Some(&mut o_xh) } else { None },
                                &mut self.s.gated,
                            )
                            .map_err(|e| ModelError::Config(format!("kda fused prep+beta+fgg+window+norm L{l} m={rows}: {e}")))?;
                        }
                    } else {
                        kda::window(st, dims, &self.kda_params, &mut self.pools[ord], &batch, rec, &mut self.kda_ws, true)
                            .map_err(|e| ModelError::Config(format!("kda window L{l} m={rows}: {e}")))?;
                        kda::norm(st, dims, &w, &self.kda_params, rows, &self.kda_ws, &mut self.s.gated)
                            .map_err(|e| ModelError::Config(format!("kda norm L{l} m={rows}: {e}")))?;
                    }
                    if prefill && p1_dense {
                        // P1: kda::prep already copied the fp32 rows into the record; commit from it.
                        kda::commit(
                            st,
                            dims,
                            &w,
                            &self.kda_params,
                            &mut self.pools[ord],
                            &batch,
                            rec,
                            &mut self.kda_ws,
                            None,
                            true,
                        )
                        .map_err(|e| ModelError::Config(format!("kda commit L{l} m={rows}: {e}")))?;
                    }
                    if prefill && !p1_dense {
                        // P2: on MoE layers (no dense gate prerot), fuse `k.o` raw NVFP4 GEMM + `rot_out_wide` +
                        // residual add + `post_norm` into one `rot_out_wide_add_rmsnorm` epilogue (all 63 KDA layers).
                        let gate_suh = match &layer.ffn {
                            FfnDevice::Dense(d) if !ling_prefill_fp8_ready(rows, &d.gate, &self.s.moe_pws, self.cfg.is_csa()) => {
                                Some(&d.gate.suh)
                            }
                            _ => None,
                        };
                        let kda_o_fused = gate_suh.is_none()
                            && ling_prefill_fp8_add_rmsnorm(
                                rows,
                                &k.o,
                                &self.s.gated,
                                Dtype::F16,
                                &mut self.s.a,
                                &mut self.s.hidden,
                                &layer.post_norm,
                                &mut self.s.norm,
                                eps,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )?;
                        if !kda_o_fused {
                            if !ling_prefill_fp8(
                                rows,
                                &k.o,
                                &self.s.gated,
                                &mut self.s.a,
                                Dtype::F16,
                                Dtype::BF16,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )? && (!ko_prerot
                                || gb_cuda::ling_kda_proj_fused::ling_p2_gemm_prerot(
                                    &self.s.prefill_ws.subview(0, rows * k.o.k * 2),
                                    &mut self.s.a,
                                    rows,
                                    Dtype::BF16,
                                    k.o.k,
                                    k.o.n,
                                    k.o.k2,
                                    k.o.codebook,
                                    &k.o.trellis,
                                    &k.o.svh,
                                    st,
                                )
                                .is_err())
                            {
                                k.o.forward_prefill_auto(
                                    &self.s.gated,
                                    &mut self.s.a,
                                    rows,
                                    Dtype::F16,
                                    Dtype::BF16,
                                    &mut self.s.prefill_ws,
                                    st,
                                )
                                .map_err(|e| ModelError::Config(format!("kda o prefill L{l} m={rows}: {e}")))?;
                            }
                            if let Some(guh) = gate_suh {
                                let hid_in = self.s.hidden.subview(0, rows * h * 2);
                                let res_a = self.s.a.subview(0, rows * h * 2);
                                let mut hid_out = self.s.hidden.subview(0, rows * h * 2);
                                let mut nrm_out = self.s.norm.subview(0, rows * h * 2);
                                if gb_cuda::ling_kda_proj_fused::norm_rot_in_single(
                                    &hid_in,
                                    Some(&res_a),
                                    &layer.post_norm,
                                    Some(&mut hid_out),
                                    &mut nrm_out,
                                    guh,
                                    &mut self.s.prefill_ws.subview(0, rows * h * 2),
                                    rows,
                                    h,
                                    eps,
                                    st,
                                )
                                .is_ok()
                                {
                                    gate_prerot = true;
                                } else {
                                    unsafe {
                                        glue::add_rmsnorm(
                                            self.s.hidden.ptr().cast_const(),
                                            self.s.a.ptr().cast_const(),
                                            layer.post_norm.ptr().cast_const(),
                                            self.s.hidden.ptr(),
                                            self.s.norm.ptr(),
                                            rows,
                                            h,
                                            eps,
                                            st,
                                        )?;
                                    }
                                }
                            } else {
                                unsafe {
                                    glue::add_rmsnorm(
                                        self.s.hidden.ptr().cast_const(),
                                        self.s.a.ptr().cast_const(),
                                        layer.post_norm.ptr().cast_const(),
                                        self.s.hidden.ptr(),
                                        self.s.norm.ptr(),
                                        rows,
                                        h,
                                        eps,
                                        st,
                                    )?;
                                }
                            }
                        }
                    } else if prefill {
                        // P1 dense prefill: rows may exceed the decode ROWS, so keep the original projector
                        // + residual add + post-norm (the fused kernel is for decode/verify windows only)
                        k.o.forward(&self.s.gated, &mut self.s.a, rows, Dtype::F16, Dtype::BF16, &mut self.s.ws, st)?;
                        // hidden = bf16(hidden + a) and norm = rmsnorm(hidden; post_norm) in one kernel
                        unsafe {
                            glue::add_rmsnorm(
                                self.s.hidden.ptr().cast_const(),
                                self.s.a.ptr().cast_const(),
                                layer.post_norm.ptr().cast_const(),
                                self.s.hidden.ptr(),
                                self.s.norm.ptr(),
                                rows,
                                h,
                                eps,
                                st,
                            )?;
                        }
                    } else {
                        // fused k.o decode projection + residual add + post-norm in one launch per stage
                        // (bit-identical per element to k.o.forward + glue::add_rmsnorm; ling_kda_proj_fused)
                        let o_hidden = self.s.hidden.subview(0, rows * h * 2);
                        let mut o_out = self.s.hidden.subview(0, rows * h * 2);
                        let mut o_norm = self.s.norm.subview(0, rows * h * 2);
                        // The window+norm epilogue above already rotated `gated` with k.o.suh into `ws` when it
                        // ran (decode/verify, rows <= 16, n_seq within the counter buffer): skip k.o's rot_in then.
                        // When the dense gate/up pair follows, fuse its rot_in_pair into this epilogue (the pair
                        // consumes `prerot_ws`, so `prerot_gate_up` tells the FFN branch).
                        let skip_rot_in = kda_fused_full && rows <= FAST_DECODE_ROWS;
                        let rh = rows * h * 2;
                        let mut pr_xh0 = self.s.prerot_ws.subview(0, rh);
                        let mut pr_xh1 = self.s.prerot_ws.subview(rh, rh);
                        let prerot = if let FfnDevice::Dense(d) = &layer.ffn {
                            let pr = gb_cuda::ling_kda_proj_fused::Prerot::pair(&d.gate.suh, &d.up.suh, &mut pr_xh0, &mut pr_xh1);
                            prerot_gate_up = true;
                            pr
                        } else {
                            gb_cuda::ling_kda_proj_fused::Prerot::default()
                        };
                        let lin_cnt = self.s.prerot_ws.subview(3 * ROWS * h * 2 + 512, 132);
                        gb_cuda::ling_kda_proj_fused::linear_add_rmsnorm(
                            &self.s.gated,
                            Dtype::F16,
                            &k.o.trellis,
                            &k.o.suh,
                            &k.o.svh,
                            &o_hidden,
                            &layer.post_norm,
                            &mut o_out,
                            &mut o_norm,
                            rows,
                            k.o.k,
                            k.o.n,
                            k.o.k2,
                            k.o.codebook as i32,
                            h,
                            eps,
                            &mut self.s.ws,
                            skip_rot_in,
                            &prerot,
                            Some(&lin_cnt),
                            st,
                        )?;
                    }
                }
                MixerDevice::Mla(ml) => {
                    let ord = self.mla_ord[l];
                    let norm_fused = norm_pending.take();
                    // The fused MLA epilogue (q_a/kv_a split finishes + q_a norm + q_b rotation) rides the pair
                    // kernel's last CTA when this self-resetting grid counter is supplied (prerot_ws, the same slot
                    // the dense epilogues use for `lin_cnt`; zeroed at allocation, self-resetting).
                    let direct = ml.is_direct();
                    if direct {
                        // The Direct query (Ling-3.2-air `attention.q_proj`): q = q_proj(norm) and kv = kv_a(norm), two
                        // projections of the same normed input. The deferred input norm is materialized first, exactly as
                        // the LoRA path does it; no q_a/q_b pair, so no LoRA norm.
                        if let Some(has_res) = norm_fused {
                            unsafe {
                                if has_res {
                                    glue::add_rmsnorm(
                                        self.s.hidden.ptr().cast_const(),
                                        self.s.moe_out.ptr().cast_const(),
                                        layer.input_norm.ptr().cast_const(),
                                        self.s.hidden.ptr(),
                                        self.s.norm.ptr(),
                                        rows,
                                        h,
                                        eps,
                                        st,
                                    )?;
                                } else {
                                    glue::rmsnorm(
                                        self.s.hidden.ptr(),
                                        layer.input_norm.ptr(),
                                        self.s.norm.ptr(),
                                        rows,
                                        h,
                                        eps,
                                        st,
                                    )?;
                                }
                            }
                        }
                        if prefill && !p1_dense {
                            if !ling_prefill_fp8(
                                rows,
                                ml.q_proj(),
                                &self.s.norm,
                                &mut self.s.q,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )? {
                                ml.q_proj()
                                    .forward_prefill_auto(
                                        &self.s.norm,
                                        &mut self.s.q,
                                        rows,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.prefill_ws,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Config(format!("mla q_proj prefill L{l} m={rows}: {e}")))?;
                            }
                            if !ling_prefill_fp8(
                                rows,
                                &ml.kv_a,
                                &self.s.norm,
                                &mut self.s.kv,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )? {
                                ml.kv_a
                                    .forward_prefill_auto(
                                        &self.s.norm,
                                        &mut self.s.kv,
                                        rows,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.prefill_ws,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Config(format!("mla kv_a prefill L{l} m={rows}: {e}")))?;
                            }
                        } else {
                            ml.q_proj().forward(
                                &self.s.norm,
                                &mut self.s.q,
                                rows,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.ws,
                                st,
                            )?;
                            ml.kv_a.forward(&self.s.norm, &mut self.s.kv, rows, Dtype::BF16, Dtype::BF16, &mut self.s.ws, st)?;
                        }
                    } else {
                        let pair_cnt = self.s.prerot_ws.subview(3 * ROWS * h * 2 + 512, 132);
                        let mla_qkv_pair = ml.lora().0.k2 == ml.kv_a.k2
                            && ml.lora().0.codebook == ml.kv_a.codebook
                            && ml.lora().0.n % 128 == 0
                            && ml.kv_a.n % 128 == 0;
                        // q_a and kv_a take the same x = norm: one fused pair launch (bit-identical per element,
                        // ling_kda_proj_fused) with kv_a running on the SMs q_a's narrow grid leaves idle. The fused
                        // launch is the decode/P1 path (a window's ws), never the P2 prefill GEMMs.
                        let mla_qkv_fused = mla_qkv_pair && (!prefill || p1_dense);
                        // The full MLA qkv + q_b fusion (decode/verify windows): one call replaces the pair's two
                        // rot_out finishes + the q_b rmsnorm/rot_in launches. When it runs, the q_b block below is
                        // skipped.
                        let mut mla_qkv_qb_ok = false;
                        if mla_qkv_fused {
                            // `mla_qkv_qb_fused` validates m <= 8; wider windows (9..16) fall through to the pair +
                            // separate q_b path below, which covers up to 16 rows in the plain layout.
                            if !prefill && rows <= 8 {
                                let qb_bytes = rows * ml.lora().2.k * 2;
                                let mut qb_xh = self.s.prerot_ws.subview(0, qb_bytes);
                                let res = if let Some(has_res) = norm_fused {
                                    let xh = self.s.hidden.subview(0, rows * h * 2);
                                    let mut nh = self.s.norm.subview(0, rows * h * 2);
                                    let (res_h, mut ho) = if has_res {
                                        (
                                            Some(self.s.moe_out.subview(0, rows * h * 2)),
                                            Some(self.s.hidden.subview(0, rows * h * 2)),
                                        )
                                    } else {
                                        (None, None)
                                    };
                                    gb_cuda::ling_kda_proj_fused::mla_qkv_qb_fused(
                                        &xh,
                                        Dtype::BF16,
                                        res_h.as_ref(),
                                        Some(&layer.input_norm),
                                        ho.as_mut(),
                                        Some(&mut nh),
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.lora().0.trellis,
                                            suh: &ml.first_proj().suh,
                                            svh: &ml.lora().0.svh,
                                            y: &mut self.s.q_a,
                                            k: ml.lora().0.k,
                                            n: ml.lora().0.n,
                                            k2: ml.lora().0.k2,
                                            codebook: ml.lora().0.codebook as i32,
                                        },
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.kv_a.trellis,
                                            suh: &ml.kv_a.suh,
                                            svh: &ml.kv_a.svh,
                                            y: &mut self.s.kv,
                                            k: ml.kv_a.k,
                                            n: ml.kv_a.n,
                                            k2: ml.kv_a.k2,
                                            codebook: ml.kv_a.codebook as i32,
                                        },
                                        ml.lora().1,
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.lora().2.trellis,
                                            suh: &ml.lora().2.suh,
                                            svh: &ml.lora().2.svh,
                                            y: &mut self.s.q,
                                            k: ml.lora().2.k,
                                            n: ml.lora().2.n,
                                            k2: ml.lora().2.k2,
                                            codebook: ml.lora().2.codebook as i32,
                                        },
                                        rows,
                                        eps,
                                        &mut self.s.ws,
                                        None,
                                        None,
                                        &mut qb_xh,
                                        Some(&pair_cnt),
                                        st,
                                    )
                                } else if prerot_next {
                                    let rh = rows * h * 2;
                                    let xh0 = self.s.prerot_ws.subview(0, rh);
                                    let xh1 = self.s.prerot_ws.subview(rh, rh);
                                    gb_cuda::ling_kda_proj_fused::mla_qkv_qb_fused(
                                        &self.s.norm,
                                        Dtype::BF16,
                                        None,
                                        None,
                                        None,
                                        None,
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.lora().0.trellis,
                                            suh: &ml.first_proj().suh,
                                            svh: &ml.lora().0.svh,
                                            y: &mut self.s.q_a,
                                            k: ml.lora().0.k,
                                            n: ml.lora().0.n,
                                            k2: ml.lora().0.k2,
                                            codebook: ml.lora().0.codebook as i32,
                                        },
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.kv_a.trellis,
                                            suh: &ml.kv_a.suh,
                                            svh: &ml.kv_a.svh,
                                            y: &mut self.s.kv,
                                            k: ml.kv_a.k,
                                            n: ml.kv_a.n,
                                            k2: ml.kv_a.k2,
                                            codebook: ml.kv_a.codebook as i32,
                                        },
                                        ml.lora().1,
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.lora().2.trellis,
                                            suh: &ml.lora().2.suh,
                                            svh: &ml.lora().2.svh,
                                            y: &mut self.s.q,
                                            k: ml.lora().2.k,
                                            n: ml.lora().2.n,
                                            k2: ml.lora().2.k2,
                                            codebook: ml.lora().2.codebook as i32,
                                        },
                                        rows,
                                        eps,
                                        &mut self.s.ws,
                                        Some(&xh0),
                                        Some(&xh1),
                                        &mut qb_xh,
                                        Some(&pair_cnt),
                                        st,
                                    )
                                } else {
                                    gb_cuda::ling_kda_proj_fused::mla_qkv_qb_fused(
                                        &self.s.norm,
                                        Dtype::BF16,
                                        None,
                                        None,
                                        None,
                                        None,
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.lora().0.trellis,
                                            suh: &ml.first_proj().suh,
                                            svh: &ml.lora().0.svh,
                                            y: &mut self.s.q_a,
                                            k: ml.lora().0.k,
                                            n: ml.lora().0.n,
                                            k2: ml.lora().0.k2,
                                            codebook: ml.lora().0.codebook as i32,
                                        },
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.kv_a.trellis,
                                            suh: &ml.kv_a.suh,
                                            svh: &ml.kv_a.svh,
                                            y: &mut self.s.kv,
                                            k: ml.kv_a.k,
                                            n: ml.kv_a.n,
                                            k2: ml.kv_a.k2,
                                            codebook: ml.kv_a.codebook as i32,
                                        },
                                        ml.lora().1,
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.lora().2.trellis,
                                            suh: &ml.lora().2.suh,
                                            svh: &ml.lora().2.svh,
                                            y: &mut self.s.q,
                                            k: ml.lora().2.k,
                                            n: ml.lora().2.n,
                                            k2: ml.lora().2.k2,
                                            codebook: ml.lora().2.codebook as i32,
                                        },
                                        rows,
                                        eps,
                                        &mut self.s.ws,
                                        None,
                                        None,
                                        &mut qb_xh,
                                        Some(&pair_cnt),
                                        st,
                                    )
                                };
                                mla_qkv_qb_ok = res.is_ok();
                            }
                            if !mla_qkv_qb_ok {
                                if let Some(has_res) = norm_fused {
                                    let xh = self.s.hidden.subview(0, rows * h * 2);
                                    let mut nh = self.s.norm.subview(0, rows * h * 2);
                                    let (res_h, mut ho) = if has_res {
                                        (
                                            Some(self.s.moe_out.subview(0, rows * h * 2)),
                                            Some(self.s.hidden.subview(0, rows * h * 2)),
                                        )
                                    } else {
                                        (None, None)
                                    };
                                    gb_cuda::ling_kda_proj_fused::norm_rot_in_pair(
                                        &xh,
                                        res_h.as_ref(),
                                        &layer.input_norm,
                                        ho.as_mut(),
                                        &mut nh,
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.lora().0.trellis,
                                            suh: &ml.first_proj().suh,
                                            svh: &ml.lora().0.svh,
                                            y: &mut self.s.q_a,
                                            k: ml.lora().0.k,
                                            n: ml.lora().0.n,
                                            k2: ml.lora().0.k2,
                                            codebook: ml.lora().0.codebook as i32,
                                        },
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.kv_a.trellis,
                                            suh: &ml.kv_a.suh,
                                            svh: &ml.kv_a.svh,
                                            y: &mut self.s.kv,
                                            k: ml.kv_a.k,
                                            n: ml.kv_a.n,
                                            k2: ml.kv_a.k2,
                                            codebook: ml.kv_a.codebook as i32,
                                        },
                                        rows,
                                        h,
                                        Dtype::BF16,
                                        ml.lora().0.k2,
                                        ml.lora().0.codebook as i32,
                                        eps,
                                        &mut self.s.ws,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Cuda(e))?;
                                } else if prerot_next && !prefill && rows <= FAST_DECODE_ROWS {
                                    // the previous dense FFN's fused down epilogue already rotated this norm into
                                    // prerot_ws: feed those directly (no rot_in_pair launch)
                                    let rh = rows * h * 2;
                                    let xh0 = self.s.prerot_ws.subview(0, rh);
                                    let xh1 = self.s.prerot_ws.subview(rh, rh);
                                    gb_cuda::ling_kda_proj_fused::fused_decode_pair(
                                        &self.s.norm,
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.lora().0.trellis,
                                            suh: &ml.first_proj().suh,
                                            svh: &ml.lora().0.svh,
                                            y: &mut self.s.q_a,
                                            k: ml.lora().0.k,
                                            n: ml.lora().0.n,
                                            k2: ml.lora().0.k2,
                                            codebook: ml.lora().0.codebook as i32,
                                        },
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.kv_a.trellis,
                                            suh: &ml.kv_a.suh,
                                            svh: &ml.kv_a.svh,
                                            y: &mut self.s.kv,
                                            k: ml.kv_a.k,
                                            n: ml.kv_a.n,
                                            k2: ml.kv_a.k2,
                                            codebook: ml.kv_a.codebook as i32,
                                        },
                                        rows,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.ws,
                                        Some(&xh0),
                                        Some(&xh1),
                                        st,
                                    )
                                    .map_err(|e| ModelError::Cuda(e))?;
                                } else {
                                    gb_cuda::ling_kda_proj_fused::fused_decode_pair(
                                        &self.s.norm,
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.lora().0.trellis,
                                            suh: &ml.first_proj().suh,
                                            svh: &ml.lora().0.svh,
                                            y: &mut self.s.q_a,
                                            k: ml.lora().0.k,
                                            n: ml.lora().0.n,
                                            k2: ml.lora().0.k2,
                                            codebook: ml.lora().0.codebook as i32,
                                        },
                                        gb_cuda::ling_kda_proj_fused::Proj {
                                            trellis: &ml.kv_a.trellis,
                                            suh: &ml.kv_a.suh,
                                            svh: &ml.kv_a.svh,
                                            y: &mut self.s.kv,
                                            k: ml.kv_a.k,
                                            n: ml.kv_a.n,
                                            k2: ml.kv_a.k2,
                                            codebook: ml.kv_a.codebook as i32,
                                        },
                                        rows,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.ws,
                                        None,
                                        None,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Cuda(e))?;
                                }
                            }
                        } else if prefill && !p1_dense {
                            if let Some(has_res) = norm_fused {
                                if has_res {
                                    unsafe {
                                        glue::add_rmsnorm(
                                            self.s.hidden.ptr().cast_const(),
                                            self.s.moe_out.ptr().cast_const(),
                                            layer.input_norm.ptr().cast_const(),
                                            self.s.hidden.ptr(),
                                            self.s.norm.ptr(),
                                            rows,
                                            h,
                                            eps,
                                            st,
                                        )?;
                                    }
                                } else {
                                    unsafe {
                                        glue::rmsnorm(
                                            self.s.hidden.ptr(),
                                            layer.input_norm.ptr(),
                                            self.s.norm.ptr(),
                                            rows,
                                            h,
                                            eps,
                                            st,
                                        )?;
                                    }
                                }
                            }
                            if !ling_prefill_fp8(
                                rows,
                                ml.lora().0,
                                &self.s.norm,
                                &mut self.s.q_a,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )? {
                                if first_proj_prerot {
                                    gb_cuda::ling_kda_proj_fused::ling_p2_gemm_prerot(
                                        &self.s.prefill_ws.subview(0, rows * ml.lora().0.k * 2),
                                        &mut self.s.q_a,
                                        rows,
                                        Dtype::BF16,
                                        ml.lora().0.k,
                                        ml.lora().0.n,
                                        ml.lora().0.k2,
                                        ml.lora().0.codebook,
                                        &ml.lora().0.trellis,
                                        &ml.lora().0.svh,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Config(format!("mla q_a prefill L{l} m={rows}: {e}")))?;
                                } else {
                                    ml.lora()
                                        .0
                                        .forward_prefill_auto(
                                            &self.s.norm,
                                            &mut self.s.q_a,
                                            rows,
                                            Dtype::BF16,
                                            Dtype::BF16,
                                            &mut self.s.prefill_ws,
                                            st,
                                        )
                                        .map_err(|e| ModelError::Config(format!("mla q_a prefill L{l} m={rows}: {e}")))?;
                                }
                            }
                        } else {
                            if let Some(has_res) = norm_fused {
                                if has_res {
                                    unsafe {
                                        glue::add_rmsnorm(
                                            self.s.hidden.ptr().cast_const(),
                                            self.s.moe_out.ptr().cast_const(),
                                            layer.input_norm.ptr().cast_const(),
                                            self.s.hidden.ptr(),
                                            self.s.norm.ptr(),
                                            rows,
                                            h,
                                            eps,
                                            st,
                                        )?;
                                    }
                                } else {
                                    unsafe {
                                        glue::rmsnorm(
                                            self.s.hidden.ptr(),
                                            layer.input_norm.ptr(),
                                            self.s.norm.ptr(),
                                            rows,
                                            h,
                                            eps,
                                            st,
                                        )?;
                                    }
                                }
                            }
                            ml.lora().0.forward(
                                &self.s.norm,
                                &mut self.s.q_a,
                                rows,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.ws,
                                st,
                            )?;
                        }
                        if mla_qkv_qb_ok {
                            // q_b already ran inside the fused MLA call (with the pair's finishes and the norm)
                        } else if prefill && !p1_dense {
                            // The E4M3 cublasLt arm consumes the rmsnormed BF16 q_a directly (its own rotation into
                            // E4M3); otherwise P2: rmsnorm(q_a in place) + rotate by q_b.suh into prefill_ws in ONE
                            // launch (rmsnorm_rot_in runs the exact glue::rmsnorm and gb_glm_p2_rotate math), then the
                            // P2 GEMM on the rotated input (bit-identical per element to the separate launches).
                            let fp8_qb = ling_prefill_fp8_ready(rows, ml.lora().2, &self.s.moe_pws, self.cfg.is_csa());
                            if fp8_qb {
                                unsafe {
                                    glue::rmsnorm(
                                        self.s.q_a.ptr(),
                                        ml.lora().1.ptr(),
                                        self.s.q_a.ptr(),
                                        rows,
                                        lora_rank(&cfg),
                                        eps,
                                        st,
                                    )?;
                                }
                                if !ling_prefill_fp8(
                                    rows,
                                    ml.lora().2,
                                    &self.s.q_a,
                                    &mut self.s.q,
                                    Dtype::BF16,
                                    Dtype::BF16,
                                    &mut self.s.moe_pws,
                                    st,
                                    self.cfg.is_csa(),
                                )? {
                                    ml.lora()
                                        .2
                                        .forward_prefill_auto(
                                            &self.s.q_a,
                                            &mut self.s.q,
                                            rows,
                                            Dtype::BF16,
                                            Dtype::BF16,
                                            &mut self.s.prefill_ws,
                                            st,
                                        )
                                        .map_err(|e| ModelError::Config(format!("mla q_b prefill L{l} m={rows}: {e}")))?;
                                }
                            } else {
                                let qa_in = self.s.q_a.subview(0, rows * lora_rank(&cfg) * 2);
                                let mut qa_out = self.s.q_a.subview(0, rows * lora_rank(&cfg) * 2);
                                let mut qb_xh = self.s.prefill_ws.subview(0, rows * ml.lora().2.k * 2);
                                if gb_cuda::ling_kda_proj_fused::rmsnorm_rot_in(
                                    &qa_in,
                                    ml.lora().1,
                                    &mut qa_out,
                                    &ml.lora().2.suh,
                                    &mut qb_xh,
                                    rows,
                                    ml.lora().2.k,
                                    eps,
                                    st,
                                )
                                .is_ok()
                                {
                                    gb_cuda::ling_kda_proj_fused::ling_p2_gemm_prerot(
                                        &qb_xh,
                                        &mut self.s.q,
                                        rows,
                                        Dtype::BF16,
                                        ml.lora().2.k,
                                        ml.lora().2.n,
                                        ml.lora().2.k2,
                                        ml.lora().2.codebook,
                                        &ml.lora().2.trellis,
                                        &ml.lora().2.svh,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Config(format!("mla q_b prefill L{l} m={rows}: {e}")))?;
                                } else {
                                    unsafe {
                                        glue::rmsnorm(
                                            self.s.q_a.ptr(),
                                            ml.lora().1.ptr(),
                                            self.s.q_a.ptr(),
                                            rows,
                                            lora_rank(&cfg),
                                            eps,
                                            st,
                                        )?
                                    };
                                    ml.lora()
                                        .2
                                        .forward_prefill_auto(
                                            &self.s.q_a,
                                            &mut self.s.q,
                                            rows,
                                            Dtype::BF16,
                                            Dtype::BF16,
                                            &mut self.s.prefill_ws,
                                            st,
                                        )
                                        .map_err(|e| ModelError::Config(format!("mla q_b prefill L{l} m={rows}: {e}")))?;
                                }
                            }
                        } else if (cfg.variant == Variant::Vl || matches!(ml.lora().2.k2, 7 | 10))
                            && gb_cuda::ling_kda_proj_fused::rmsnorm_linear_bf16(
                                &mut self.s.q_a,
                                ml.lora().1,
                                &ml.lora().2.trellis,
                                &ml.lora().2.suh,
                                &ml.lora().2.svh,
                                &mut self.s.q,
                                rows,
                                ml.lora().2.k,
                                ml.lora().2.n,
                                ml.lora().2.k2,
                                ml.lora().2.codebook as i32,
                                eps,
                                &mut self.s.ws,
                                st,
                            )
                            .is_err()
                        {
                            // the fused rmsnorm + q_b projection does not cover this shape: separate launches
                            unsafe {
                                glue::rmsnorm(
                                    self.s.q_a.ptr(),
                                    ml.lora().1.ptr(),
                                    self.s.q_a.ptr(),
                                    rows,
                                    lora_rank(&cfg),
                                    eps,
                                    st,
                                )?
                            };
                            ml.lora().2.forward(
                                &self.s.q_a,
                                &mut self.s.q,
                                rows,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.ws,
                                st,
                            )?;
                        }
                        if mla_qkv_fused {
                            // kv_a already ran inside the fused launch
                        } else if prefill && !p1_dense {
                            if !ling_prefill_fp8(
                                rows,
                                &ml.kv_a,
                                &self.s.norm,
                                &mut self.s.kv,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )? {
                                ml.kv_a
                                    .forward_prefill_auto(
                                        &self.s.norm,
                                        &mut self.s.kv,
                                        rows,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.prefill_ws,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Config(format!("mla kv_a prefill L{l} m={rows}: {e}")))?;
                            }
                        } else {
                            ml.kv_a.forward(&self.s.norm, &mut self.s.kv, rows, Dtype::BF16, Dtype::BF16, &mut self.s.ws, st)?;
                        }
                    }
                    let ri = self.row_index(rows);
                    let mla_c = self.mla_contract;
                    // the rope rows of this call (a VL pack's staged tables; flat packs read the position tables)
                    let rope_views = self.rope_rows_view(0, rows);
                    let rope = rope_views.as_ref().map(|(c, s)| mla_gated::RowRope { cos: c, sin: s, stride: ROPE_STRIDE });
                    // pair the two query rows of a CTA (sharing staged key tiles) only when the whole call is
                    // one sequence: prefill chunks are; verify windows may span slots (each row then needs its
                    // own page table, so the paired kernel is not applicable).
                    let pair = prefill && n_seq <= 1;
                    // On decode/verify windows the expand+gate epilogue also rotates the dense projection's input
                    // into `ws` (the exact ling_rot_in_kernel math), so the dense linear below skips its rot_in.
                    // the expand+gate epilogue rotates the dense projection's input into prefill_ws (P2 prefill)
                    // or ws (decode/verify) with the exact ling_rot_in_kernel math, so the dense linear below skips
                    // its rot_in launch
                    let dense_rot = (!prefill && rows <= FAST_DECODE_ROWS || (prefill && !p1_dense)) && ml.csa.is_none();
                    let mut dense_xh = if dense_rot {
                        let ws = if prefill && !p1_dense { &self.s.prefill_ws } else { &self.s.ws };
                        Some(ws.subview(0, rows * ml.dense.k * 2))
                    } else {
                        None
                    };
                    if let Some(csa) = &ml.csa {
                        // Ling-3.3 CSA: pooled compress-4 indexer -> top-512 blocks -> absorbed w_kc/w_vc sparse
                        // attention -> head-wise sigmoid g_proj gate, producing `self.s.gated` for the shared dense.
                        let q_rank = cfg.mla.q_lora_rank.unwrap_or(cfg.mla.kv_lora_rank);
                        Self::csa_attention_rows(
                            csa,
                            cfg.hidden,
                            q_rank,
                            &self.s.norm,
                            &self.s.q,
                            &self.s.q_a,
                            &self.s.kv,
                            &ml.kv_a_norm,
                            &ml.w.g,
                            &self.cos,
                            &self.sin,
                            rope.clone(),
                            &self.table,
                            &ri,
                            self.csa_rope_pos
                                .as_ref()
                                .ok_or_else(|| ModelError::Config("csa: no rope row identities allocated".into()))?,
                            self.csa_planes[l]
                                .as_mut()
                                .ok_or_else(|| ModelError::Config(format!("csa layer {l}: no indexer planes allocated")))?,
                            self.csa_scratch
                                .as_mut()
                                .ok_or_else(|| ModelError::Config("csa: no indexer scratch allocated".into()))?,
                            self.csa_work
                                .as_mut()
                                .ok_or_else(|| ModelError::Config("csa: no indexer work buffers allocated".into()))?,
                            &mut self.mla_caches[ord],
                            rows,
                            &mut self.s.gated,
                            tree_ctx.map(|at| (&self.tree_meta, gb_cuda::ling_csa::tree_prefix_len(at.base_pos).1)),
                            st,
                        )?;
                    } else {
                        Self::mla_attention_rows(
                            mla_c,
                            &self.s.norm,
                            &self.s.q,
                            &self.s.kv,
                            &ml.kv_a_norm,
                            &self.cos,
                            &self.sin,
                            rope,
                            &ml.w,
                            &mut self.mla_caches[ord],
                            &self.table,
                            &ri,
                            rows,
                            &mut self.s.q_lat,
                            &mut self.s.q_rot,
                            &mut self.s.o_lat,
                            &mut self.s.mla_out,
                            &mut self.s.gated,
                            pair,
                            if prefill { None } else { Some(&mut self.s.attn_ws) },
                            if dense_rot { Some(&ml.dense.suh) } else { None },
                            dense_xh.as_mut(),
                            st,
                        )
                        .map_err(|e| ModelError::Config(format!("mla_gated_rows L{l} m={rows}: {e}")))?;
                    }
                    if prefill && !p1_dense {
                        // P2: the expand+gate epilogue rotated the gated row into prefill_ws (dense_rot); run the
                        // P2 GEMM directly on it. Falls back to the auto path (which re-rotates from gated). The
                        // E4M3 cublasLt arm takes the unrotated `self.s.gated` directly when eligible.
                        let csa_o_fused = ling_prefill_fp8_add_rmsnorm(
                            rows,
                            &ml.dense,
                            &self.s.gated,
                            Dtype::BF16,
                            &mut self.s.a,
                            &mut self.s.hidden,
                            &layer.post_norm,
                            &mut self.s.norm,
                            eps,
                            &mut self.s.moe_pws,
                            st,
                            self.cfg.is_csa(),
                        )?;
                        if !csa_o_fused {
                            if !ling_prefill_fp8(
                                rows,
                                &ml.dense,
                                &self.s.gated,
                                &mut self.s.a,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )? && (!dense_rot
                                || gb_cuda::ling_kda_proj_fused::ling_p2_gemm_prerot(
                                    &self.s.prefill_ws.subview(0, rows * ml.dense.k * 2),
                                    &mut self.s.a,
                                    rows,
                                    Dtype::BF16,
                                    ml.dense.k,
                                    ml.dense.n,
                                    ml.dense.k2,
                                    ml.dense.codebook,
                                    &ml.dense.trellis,
                                    &ml.dense.svh,
                                    st,
                                )
                                .is_err())
                            {
                                ml.dense
                                    .forward_prefill_auto(
                                        &self.s.gated,
                                        &mut self.s.a,
                                        rows,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.prefill_ws,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Config(format!("mla dense prefill L{l} m={rows}: {e}")))?;
                            }
                            unsafe {
                                glue::add_rmsnorm(
                                    self.s.hidden.ptr().cast_const(),
                                    self.s.a.ptr().cast_const(),
                                    layer.post_norm.ptr().cast_const(),
                                    self.s.hidden.ptr(),
                                    self.s.norm.ptr(),
                                    rows,
                                    h,
                                    eps,
                                    st,
                                )?;
                            }
                        }
                    } else if prefill {
                        // P1 dense prefill: rows may exceed the decode ROWS, so keep the original projector
                        // + residual add + post-norm (the fused kernel is for decode/verify windows only)
                        ml.dense.forward(&self.s.gated, &mut self.s.a, rows, Dtype::BF16, Dtype::BF16, &mut self.s.ws, st)?;
                        // hidden = bf16(hidden + a) and norm = rmsnorm(hidden; post_norm) in one kernel
                        unsafe {
                            glue::add_rmsnorm(
                                self.s.hidden.ptr().cast_const(),
                                self.s.a.ptr().cast_const(),
                                layer.post_norm.ptr().cast_const(),
                                self.s.hidden.ptr(),
                                self.s.norm.ptr(),
                                rows,
                                h,
                                eps,
                                st,
                            )?;
                        }
                    } else {
                        // fused MLA dense decode projection + residual add + post-norm in one launch per stage
                        // (bit-identical per element to ml.dense.forward + glue::add_rmsnorm; ling_kda_proj_fused)
                        let d_hidden = self.s.hidden.subview(0, rows * h * 2);
                        let mut d_out = self.s.hidden.subview(0, rows * h * 2);
                        let mut d_norm = self.s.norm.subview(0, rows * h * 2);
                        // When the dense gate/up pair follows, fuse its rot_in_pair into this epilogue (the pair
                        // consumes `prerot_ws`, so `prerot_gate_up` tells the FFN branch).
                        let rh = rows * h * 2;
                        let mut pr_xh0 = self.s.prerot_ws.subview(0, rh);
                        let mut pr_xh1 = self.s.prerot_ws.subview(rh, rh);
                        let prerot = if let FfnDevice::Dense(d) = &layer.ffn {
                            let pr = gb_cuda::ling_kda_proj_fused::Prerot::pair(&d.gate.suh, &d.up.suh, &mut pr_xh0, &mut pr_xh1);
                            prerot_gate_up = true;
                            pr
                        } else {
                            gb_cuda::ling_kda_proj_fused::Prerot::default()
                        };
                        let lin_cnt = self.s.prerot_ws.subview(3 * ROWS * h * 2 + 512, 132);
                        gb_cuda::ling_kda_proj_fused::linear_add_rmsnorm(
                            &self.s.gated,
                            Dtype::BF16,
                            &ml.dense.trellis,
                            &ml.dense.suh,
                            &ml.dense.svh,
                            &d_hidden,
                            &layer.post_norm,
                            &mut d_out,
                            &mut d_norm,
                            rows,
                            ml.dense.k,
                            ml.dense.n,
                            ml.dense.k2,
                            ml.dense.codebook as i32,
                            h,
                            eps,
                            &mut self.s.ws,
                            // the expand+gate epilogue already rotated the dense input into `ws`
                            // (`dense_rot`, decode/verify rows <= 16): skip the rot_in launch
                            dense_rot,
                            &prerot,
                            Some(&lin_cnt),
                            st,
                        )?;
                    }
                }
            }

            match &layer.ffn {
                FfnDevice::Dense(d) => {
                    // the dense FFN down_proj's input rotation (swiglu(g, u) with d.down.suh) is fused into the
                    // gate/up pair's epilogue on decode/verify windows: the second CTA of each 128-column block
                    // writes the rotated down input into `ws` (offset 0, the down linear's xh slot), so the
                    // standalone swiglu-rotation launch is skipped (the counter lives in a fixed 1024-byte
                    // region at the end of prerot_ws, zeroed at allocation). Prerot must have supplied the
                    // pair's rotated inputs (so the pair itself leaves `ws` untouched).
                    let fused_down_rot = !prefill
                        && rows <= FAST_DECODE_ROWS
                        && prerot_gate_up
                        && d.gate.k2 == d.up.k2
                        && d.gate.codebook == d.up.codebook
                        && d.gate.n % 128 == 0
                        && d.up.n % 128 == 0
                        // the pair's down epilogue runs on unsplit plans only (Ling-3.2-Air's 6144-wide gate/up split K); a flat
                        // pack keeps the pre-#513 behaviour of fusing it whenever the pair matches
                        && (cfg.variant != Variant::Vl
                            || gb_cuda::ling_kda_proj_fused::pair_down_fusion_ok(d.gate.k, d.gate.n, d.up.n));
                    if prefill && !p1_dense {
                        // P2: when the mixer's post-projection norm fused the gate rotation into prefill_ws
                        // (gate_prerot), run the gate P2 GEMM directly on it; otherwise the auto path (rotates).
                        // The E4M3 cublasLt arm takes the unrotated `self.s.norm` directly when eligible.
                        if !ling_prefill_fp8(
                            rows,
                            &d.gate,
                            &self.s.norm,
                            &mut self.s.g,
                            Dtype::BF16,
                            Dtype::BF16,
                            &mut self.s.moe_pws,
                            st,
                            self.cfg.is_csa(),
                        )? {
                            if gate_prerot {
                                gb_cuda::ling_kda_proj_fused::ling_p2_gemm_prerot(
                                    &self.s.prefill_ws.subview(0, rows * d.gate.k * 2),
                                    &mut self.s.g,
                                    rows,
                                    Dtype::BF16,
                                    d.gate.k,
                                    d.gate.n,
                                    d.gate.k2,
                                    d.gate.codebook,
                                    &d.gate.trellis,
                                    &d.gate.svh,
                                    st,
                                )
                                .map_err(|e| ModelError::Config(format!("dense gate prefill L{l} m={rows}: {e}")))?;
                            } else {
                                d.gate
                                    .forward_prefill_auto(
                                        &self.s.norm,
                                        &mut self.s.g,
                                        rows,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.prefill_ws,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Config(format!("dense gate prefill L{l} m={rows}: {e}")))?;
                            }
                        }
                        if !ling_prefill_fp8(
                            rows,
                            &d.up,
                            &self.s.norm,
                            &mut self.s.u,
                            Dtype::BF16,
                            Dtype::BF16,
                            &mut self.s.moe_pws,
                            st,
                            self.cfg.is_csa(),
                        )? {
                            d.up.forward_prefill_auto(
                                &self.s.norm,
                                &mut self.s.u,
                                rows,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.prefill_ws,
                                st,
                            )
                            .map_err(|e| ModelError::Config(format!("dense up prefill L{l} m={rows}: {e}")))?;
                        }
                    } else {
                        // gate and up take the same x = norm: one fused pair launch (bit-identical per element,
                        // ling_kda_proj_fused) when they share k2/codebook and both n are 128-column strips
                        let pair =
                            d.gate.k2 == d.up.k2 && d.gate.codebook == d.up.codebook && d.gate.n % 128 == 0 && d.up.n % 128 == 0;
                        if pair {
                            // the mixer's fused epilogue rotated this norm into prerot_ws (gate/up pair) when it
                            // ran: feed those directly (no rot_in_pair launch)
                            let (xh_pre0, xh_pre1) = if prerot_gate_up && !prefill && rows <= FAST_DECODE_ROWS {
                                let rh = rows * h * 2;
                                (Some(self.s.prerot_ws.subview(0, rh)), Some(self.s.prerot_ws.subview(rh, rh)))
                            } else {
                                (None, None)
                            };
                            let mut down_xh = self.s.ws.subview(0, rows * d.down.k * 2);
                            let col_cnt = self.s.prerot_ws.subview(3 * ROWS * h * 2, 1024);
                            gb_cuda::ling_kda_proj_fused::fused_decode_pair_ext(
                                &self.s.norm,
                                gb_cuda::ling_kda_proj_fused::Proj {
                                    trellis: &d.gate.trellis,
                                    suh: &d.gate.suh,
                                    svh: &d.gate.svh,
                                    y: &mut self.s.g,
                                    k: d.gate.k,
                                    n: d.gate.n,
                                    k2: d.gate.k2,
                                    codebook: d.gate.codebook as i32,
                                },
                                gb_cuda::ling_kda_proj_fused::Proj {
                                    trellis: &d.up.trellis,
                                    suh: &d.up.suh,
                                    svh: &d.up.svh,
                                    y: &mut self.s.u,
                                    k: d.up.k,
                                    n: d.up.n,
                                    k2: d.up.k2,
                                    codebook: d.up.codebook as i32,
                                },
                                rows,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.ws,
                                xh_pre0.as_ref(),
                                xh_pre1.as_ref(),
                                if fused_down_rot { Some(&d.down.suh) } else { None },
                                if fused_down_rot { Some(&mut down_xh) } else { None },
                                if fused_down_rot { Some(&col_cnt) } else { None },
                                st,
                            )
                            .map_err(|e| ModelError::Cuda(e))?;
                        } else {
                            d.gate.forward(&self.s.norm, &mut self.s.g, rows, Dtype::BF16, Dtype::BF16, &mut self.s.ws, st)?;
                            d.up.forward(&self.s.norm, &mut self.s.u, rows, Dtype::BF16, Dtype::BF16, &mut self.s.ws, st)?;
                        }
                    }
                    if prefill && !p1_dense {
                        // The E4M3 cublasLt arm consumes the BF16 SwiGLU(g, u) directly (its own rotation into
                        // E4M3). Otherwise P2: SwiGLU(g, u) fused with the down projection's input rotation into
                        // prefill_ws in ONE launch (silu_mul_rot_in runs the exact glue::swiglu and gb_glm_p2_rotate
                        // math), then the P2 GEMM on the rotated input. self.s.a is never read after d.down, so the
                        // separate swiglu launch and its output buffer are skipped entirely.
                        let fp8_down = ling_prefill_fp8_ready(rows, &d.down, &self.s.moe_pws, self.cfg.is_csa());
                        if fp8_down {
                            unsafe {
                                glue::swiglu(
                                    self.s.g.ptr(),
                                    self.s.u.ptr(),
                                    self.s.a.ptr(),
                                    rows * cfg.ffn.dense_intermediate,
                                    st,
                                )?;
                            };
                            if !ling_prefill_fp8(
                                rows,
                                &d.down,
                                &self.s.a,
                                &mut self.s.g,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.moe_pws,
                                st,
                                self.cfg.is_csa(),
                            )? {
                                d.down
                                    .forward_prefill_auto(
                                        &self.s.a,
                                        &mut self.s.g,
                                        rows,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.prefill_ws,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Config(format!("dense down prefill L{l} m={rows}: {e}")))?;
                            }
                        } else {
                            let g_in = self.s.g.subview(0, rows * cfg.ffn.dense_intermediate * 2);
                            let u_in = self.s.u.subview(0, rows * cfg.ffn.dense_intermediate * 2);
                            let mut down_xh = self.s.prefill_ws.subview(0, rows * d.down.k * 2);
                            if gb_cuda::ling_kda_proj_fused::silu_mul_rot_in(
                                &g_in,
                                &u_in,
                                &d.down.suh,
                                &mut down_xh,
                                rows,
                                d.down.k,
                                st,
                            )
                            .is_ok()
                            {
                                down_prerot = true;
                            } else {
                                unsafe {
                                    glue::swiglu(
                                        self.s.g.ptr(),
                                        self.s.u.ptr(),
                                        self.s.a.ptr(),
                                        rows * cfg.ffn.dense_intermediate,
                                        st,
                                    )?;
                                };
                            }
                            if down_prerot {
                                gb_cuda::ling_kda_proj_fused::ling_p2_gemm_prerot(
                                    &down_xh,
                                    &mut self.s.g,
                                    rows,
                                    Dtype::BF16,
                                    d.down.k,
                                    d.down.n,
                                    d.down.k2,
                                    d.down.codebook,
                                    &d.down.trellis,
                                    &d.down.svh,
                                    st,
                                )
                                .map_err(|e| ModelError::Config(format!("dense down prefill L{l} m={rows}: {e}")))?;
                            } else {
                                d.down
                                    .forward_prefill_auto(
                                        &self.s.a,
                                        &mut self.s.g,
                                        rows,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.prefill_ws,
                                        st,
                                    )
                                    .map_err(|e| ModelError::Config(format!("dense down prefill L{l} m={rows}: {e}")))?;
                            }
                        }
                        // hidden = bf16(hidden + g) fused with the next layer's input norm (or the final norm on the last layer);
                        // on a non-last layer the norm is fused with the next layer's first projection input rotation into
                        // prefill_ws (norm_rot_in_single runs the exact glue::add_rmsnorm math), so the next layer's first P2
                        // GEMM skips its rotate launch
                        let (next_w, mut next_dst) = if l + 1 < cfg.layers.len() {
                            (&self.dev.layers[l + 1].input_norm, self.s.norm.subview(0, rows * h * 2))
                        } else {
                            (&self.dev.final_norm, self.s.final_normed.subview(0, rows * h * 2))
                        };
                        let mut fused_next_norm = false;
                        if l + 1 < cfg.layers.len()
                            && prefill_first_proj_prerot(rows, &self.dev.layers[l + 1].mixer, &self.s.moe_pws, self.cfg.is_csa())
                        {
                            if let Some(nuh) = match &self.dev.layers[l + 1].mixer {
                                MixerDevice::Kda(k) => Some(&k.qkv.suh),
                                MixerDevice::Mla(m) => Some(&m.first_proj().suh),
                            } {
                                let hid_in = self.s.hidden.subview(0, rows * h * 2);
                                let res_g = self.s.g.subview(0, rows * h * 2);
                                let mut hid_out = self.s.hidden.subview(0, rows * h * 2);
                                if gb_cuda::ling_kda_proj_fused::norm_rot_in_single(
                                    &hid_in,
                                    Some(&res_g),
                                    next_w,
                                    Some(&mut hid_out),
                                    &mut next_dst,
                                    nuh,
                                    &mut self.s.prefill_ws.subview(0, rows * h * 2),
                                    rows,
                                    h,
                                    eps,
                                    st,
                                )
                                .is_ok()
                                {
                                    fused_next_norm = true;
                                }
                            }
                        }
                        if fused_next_norm {
                            next_proj_prerot = true;
                        } else {
                            unsafe {
                                glue::add_rmsnorm(
                                    self.s.hidden.ptr().cast_const(),
                                    self.s.g.ptr().cast_const(),
                                    next_w.ptr().cast_const(),
                                    self.s.hidden.ptr(),
                                    next_dst.ptr(),
                                    rows,
                                    h,
                                    eps,
                                    st,
                                )?;
                            }
                        }
                    } else if prefill {
                        unsafe {
                            glue::swiglu(self.s.g.ptr(), self.s.u.ptr(), self.s.a.ptr(), rows * cfg.ffn.dense_intermediate, st)?
                        };
                        // P1 dense prefill: rows may exceed the decode ROWS, so keep the original projector
                        // + residual add + next input norm (the fused kernel is for decode/verify windows only)
                        d.down.forward(&self.s.a, &mut self.s.g, rows, Dtype::BF16, Dtype::BF16, &mut self.s.ws, st)?;
                        // hidden = bf16(hidden + g) fused with the next layer's input norm (or the final norm on the last layer)
                        let (next_w, next_dst) = if l + 1 < cfg.layers.len() {
                            (&self.dev.layers[l + 1].input_norm, &mut self.s.norm)
                        } else {
                            (&self.dev.final_norm, &mut self.s.final_normed)
                        };
                        unsafe {
                            glue::add_rmsnorm(
                                self.s.hidden.ptr().cast_const(),
                                self.s.g.ptr().cast_const(),
                                next_w.ptr().cast_const(),
                                self.s.hidden.ptr(),
                                next_dst.ptr(),
                                rows,
                                h,
                                eps,
                                st,
                            )?;
                        }
                    } else {
                        // fused dense swiglu + down_proj decode projection + residual add + next input norm
                        // (bit-identical per element to glue::swiglu + d.down.forward + glue::add_rmsnorm; ling_kda_proj_fused)
                        let (next_w, next_dst) = if l + 1 < cfg.layers.len() {
                            (&self.dev.layers[l + 1].input_norm, &mut self.s.norm)
                        } else {
                            (&self.dev.final_norm, &mut self.s.final_normed)
                        };
                        let dn_hidden = self.s.hidden.subview(0, rows * h * 2);
                        let mut dn_out = self.s.hidden.subview(0, rows * h * 2);
                        let mut dn_norm = next_dst.subview(0, rows * h * 2);
                        // The next layer's first fused projection consumes this norm (qkv/f/g on a KDA layer, q_a/
                        // kv_a on an MLA one): fuse its rot_in_{triple,pair} into this epilogue (prerot_ws), so the
                        // next mixer skips its rotation launch.
                        let rh = rows * h * 2;
                        let mut pr_xh0 = self.s.prerot_ws.subview(0, rh);
                        let mut pr_xh1 = self.s.prerot_ws.subview(rh, rh);
                        let mut pr_xh2 = self.s.prerot_ws.subview(2 * rh, rh);
                        let prerot = if l + 1 < cfg.layers.len() {
                            let pr = match &self.dev.layers[l + 1].mixer {
                                MixerDevice::Kda(k) => {
                                    let pr = gb_cuda::ling_kda_proj_fused::Prerot::triple(
                                        &k.qkv.suh,
                                        &k.f.suh,
                                        &k.g.suh,
                                        &mut pr_xh0,
                                        &mut pr_xh1,
                                        &mut pr_xh2,
                                    );
                                    prerot_next = true;
                                    pr
                                }
                                MixerDevice::Mla(ml) => {
                                    let pr = gb_cuda::ling_kda_proj_fused::Prerot::pair(
                                        &ml.first_proj().suh,
                                        &ml.kv_a.suh,
                                        &mut pr_xh0,
                                        &mut pr_xh1,
                                    );
                                    prerot_next = true;
                                    pr
                                }
                            };
                            pr
                        } else {
                            gb_cuda::ling_kda_proj_fused::Prerot::default()
                        };
                        let lin_cnt = self.s.prerot_ws.subview(3 * ROWS * h * 2 + 512, 132);
                        gb_cuda::ling_kda_proj_fused::silu_mul_linear_add_rmsnorm_ext(
                            &self.s.g,
                            &self.s.u,
                            &d.down.trellis,
                            &d.down.suh,
                            &d.down.svh,
                            &dn_hidden,
                            next_w,
                            &mut dn_out,
                            &mut dn_norm,
                            rows,
                            d.down.k,
                            d.down.n,
                            d.down.k2,
                            d.down.codebook as i32,
                            h,
                            eps,
                            &mut self.s.ws,
                            &prerot,
                            fused_down_rot,
                            Some(&lin_cnt),
                            st,
                        )?;
                    }
                }
                FfnDevice::Moe(moe) => {
                    let router = &moe.router;
                    let limit_r = cfg.routed_swiglu_limit(l);
                    let limit_s = cfg.shared_swiglu_limit(l);
                    let shape = fmoe::Shape {
                        t: rows,
                        ne: cfg.ffn.routed_experts,
                        top_k: cfg.ffn.experts_per_token,
                        h,
                        i: cfg.ffn.moe_intermediate,
                        kc: alloc::moe_kc(cfg.hidden),
                        max_tokens: if prefill { self.prefill_rows } else { ROWS },
                    };
                    let gr = Some(fmoe::GroupRoute {
                        expert_bias: Some(&moe.expert_bias),
                        n_group: cfg.ffn.n_group,
                        topk_group: cfg.ffn.topk_group,
                        scale: cfg.ffn.routed_scaling_factor as f32,
                    });
                    let limits = fmoe::SwigluLimit { routed: limit_r, shared: limit_s };
                    // The fused-router decode shape (see ling_fmoe::forward_with_router): the router GEMV AND the
                    // post-MoE residual add + next input norm + next consumer's rotation ride the same fused launch.
                    // The `ling_fmoe` fused-router path validates `t <= 32` (`ling_fmoe.cu`), so the 17..32-row C = 4
                    // verify window routes on `ling_router_gemv_v2_kernel` instead of the slower `ling_bf16_linear_f32`
                    // GEMV; the fused post-MoE epilogue (plain-layout xh) stays at the 16-row `FAST_DECODE_ROWS`.
                    let moe_fused_router =
                        fused_router_eligible(prefill, rows, h, cfg.ffn.routed_experts, cfg.ffn.n_group, cfg.ffn.topk_group);
                    let moe_fused_epilogue = moe_fused_router && rows <= FAST_DECODE_ROWS;
                    let mut prefill_epi_ok = false;
                    let mut moe_epi_done = false;
                    if prefill {
                        // P1 keeps the scalar router at every row count (its documented arithmetic); P2 gives prompt rows the tensor-core router
                        self.s.moe_logits_f32(&self.stream, router, h, cfg.ffn.routed_experts, rows, !p1_dense)?;
                        // sorted-token grouped MoE: every expert's tile decodes once per 64 routed tokens (no split-K
                        // decode groups), row-invariant across chunkings. The post-MoE residual add + next input norm
                        // ride the combine launch (ling_fmoe::prefill_with_epilogue, exact glue::add_rmsnorm math);
                        // fall back to the separate launches when the fused path is unavailable.
                        let mut hid = self.s.hidden.subview(0, rows * h * 2);
                        let mut next_dst = if l + 1 < cfg.layers.len() {
                            self.s.norm.subview(0, rows * h * 2)
                        } else {
                            self.s.final_normed.subview(0, rows * h * 2)
                        };
                        let next_w =
                            if l + 1 < cfg.layers.len() { &self.dev.layers[l + 1].input_norm } else { &self.dev.final_norm };
                        // on a non-last layer the combine epilogue also rotates the next layer's first projection
                        // input into prefill_ws (the exact gb_glm_p2_rotate math on the normed row), so the next
                        // layer's first P2 GEMM skips its rotate launch. On a CSA pack `prefill_ws` is carved into
                        // the prefill arena's scratch region and aliases `moe_pws`, and the combine+epilogue launch
                        // reads `moe_pws`' `y` rows while writing `next_xh`, so the fused rotation stays off there
                        // (the next layer's P2 GEMM rotates the normed row into `prefill_ws` itself instead).
                        let next_suh = if l + 1 < cfg.layers.len()
                            && self.s.prefill_arena.is_none()
                            && prefill_first_proj_prerot(rows, &self.dev.layers[l + 1].mixer, &self.s.moe_pws, self.cfg.is_csa())
                        {
                            match &self.dev.layers[l + 1].mixer {
                                MixerDevice::Kda(k) => Some(&k.qkv.suh),
                                MixerDevice::Mla(m) => Some(&m.first_proj().suh),
                            }
                        } else {
                            None
                        };
                        let mut next_xh =
                            if next_suh.is_some() { Some(self.s.prefill_ws.subview(0, rows * h * 2)) } else { None };
                        let has_next = next_xh.is_some();
                        // Dense shared expert (`REXL3_LING_SHARED_DENSE_FP8`): pull the shared expert out of the
                        // 52-tile `ling_fmoe` prefill (it re-dequantizes its weights once per 80-token tile) onto
                        // the dense E4M3 cuBLASLt arm using the idle dense-MLP scratch (`g`/`u`/`a`) and `moe_out`,
                        // fold its output into the residual, then run `ling_fmoe` over the routed experts only.
                        // Clamped shared layers (`limit_s > 0`) run the clamped bf16 SwiGLU kernel
                        // (`ling_kda_proj_fused::swiglu_clamp_bf16`, ling_fmoe.cu's post-/pre-SiLU limit math), so
                        // every MoE layer qualifies when the scratch/arm is large enough and the C launcher accepts
                        // a null shared gate (probed once below, then cached).
                        let i_inter = cfg.ffn.moe_intermediate;
                        let shared_lins = self.shared_experts.get(l).and_then(|o| o.as_ref());
                        let mut shared_dense_ran = false;
                        let shared_dense = prefill
                            && !p1_dense
                            && shared_dense_fp8_enabled()
                            && rows >= 512
                            && !ling_fmoe_null_shared().get().is_some_and(|ok| !*ok)
                            && shared_lins.is_some()
                            && self.s.g.bytes() >= rows * i_inter * 2
                            && self.s.u.bytes() >= rows * i_inter * 2
                            && self.s.a.bytes() >= rows * h.max(i_inter) * 2
                            && self.s.moe_out.bytes() >= rows * h * 2;
                        if let (true, Some(w)) = (shared_dense, shared_lins) {
                            if [&w[0], &w[1], &w[2]]
                                .iter()
                                .all(|x| ling_prefill_fp8_ready(rows, x, &self.s.moe_pws, self.cfg.is_csa()))
                            {
                                let mut g_buf = self.s.g.subview(0, rows * i_inter * 2);
                                let mut u_buf = self.s.u.subview(0, rows * i_inter * 2);
                                let mut a_buf = self.s.a.subview(0, rows * i_inter * 2);
                                let mut s_out = self.s.moe_out.subview(0, rows * h * 2);
                                let g_ok = ling_prefill_fp8(
                                    rows,
                                    &w[0],
                                    &self.s.norm,
                                    &mut g_buf,
                                    Dtype::BF16,
                                    Dtype::BF16,
                                    &mut self.s.moe_pws,
                                    st,
                                    self.cfg.is_csa(),
                                )?;
                                let u_ok = g_ok
                                    && ling_prefill_fp8(
                                        rows,
                                        &w[1],
                                        &self.s.norm,
                                        &mut u_buf,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.moe_pws,
                                        st,
                                        self.cfg.is_csa(),
                                    )?;
                                if u_ok {
                                    // the shared expert's SwiGLU: exact `glue::swiglu` when unclamped, else the
                                    // clamped bf16 kernel (ling_fmoe.cu's post-/pre-SiLU limit math)
                                    if limit_s > 0.0 {
                                        gb_cuda::ling_kda_proj_fused::swiglu_clamp_bf16(
                                            &g_buf,
                                            &u_buf,
                                            &mut a_buf,
                                            rows * i_inter,
                                            limit_s,
                                            cfg.post_silu_swiglu_clamp,
                                            st,
                                        )?;
                                    } else {
                                        unsafe {
                                            glue::swiglu(g_buf.ptr(), u_buf.ptr(), a_buf.ptr(), rows * i_inter, st)?;
                                        }
                                    }
                                    shared_dense_ran = ling_prefill_fp8(
                                        rows,
                                        &w[2],
                                        &a_buf,
                                        &mut s_out,
                                        Dtype::BF16,
                                        Dtype::BF16,
                                        &mut self.s.moe_pws,
                                        st,
                                        self.cfg.is_csa(),
                                    )?;
                                    if shared_dense_ran {
                                        // fold the shared expert into the residual; on the probe attempt keep a copy
                                        // of the residual so a refused null-gate call can be undone
                                        if ling_fmoe_null_shared().get().is_none() {
                                            let mut backup = self.s.a.subview(0, rows * h * 2);
                                            backup.copy_from(&hid, rows * h * 2, st)?;
                                        }
                                        unsafe { glue::add(hid.ptr(), self.s.moe_out.ptr(), hid.ptr(), rows * h, st)? };
                                    }
                                }
                            }
                        }
                        let mut try_dense = shared_dense_ran;
                        let probe = try_dense && ling_fmoe_null_shared().get().is_none();
                        loop {
                            let gate_arg = if try_dense { None } else { Some(&self.s.moe_shared_gate) };
                            let r = ling_fmoe::prefill_with_epilogue(
                                &self.s.norm,
                                &self.s.moe_logits,
                                fmoe::LogitsDtype::F32,
                                gate_arg,
                                &moe.tables(),
                                &mut self.s.moe_out,
                                shape,
                                gr,
                                limits,
                                cfg.post_silu_swiglu_clamp,
                                &mut self.s.moe_pws,
                                st,
                                Some(ling_fmoe::PrefillEpilogue {
                                    hidden: &hid,
                                    norm_w: next_w,
                                    norm_out: &mut next_dst,
                                    eps,
                                    next_suh,
                                    next_xh: next_xh.as_mut(),
                                }),
                            );
                            match r {
                                Ok(()) => {
                                    prefill_epi_ok = true;
                                    if has_next {
                                        next_proj_prerot = true;
                                    }
                                    if try_dense {
                                        let _ = ling_fmoe_null_shared().set(true);
                                    }
                                    break;
                                }
                                Err(e) if try_dense && probe && e.0 == 1 => {
                                    // The C launcher refused the null shared gate before launching anything:
                                    // restore the residual, remember the refusal, and run the fused shared-entry call.
                                    let backup = self.s.a.subview(0, rows * h * 2);
                                    hid.copy_from(&backup, rows * h * 2, st)?;
                                    let _ = ling_fmoe_null_shared().set(false);
                                    try_dense = false;
                                    continue;
                                }
                                Err(e) if try_dense && probe => {
                                    let backup = self.s.a.subview(0, rows * h * 2);
                                    hid.copy_from(&backup, rows * h * 2, st)?;
                                    let _ = ling_fmoe_null_shared().set(false);
                                    if cfg.post_silu_swiglu_clamp {
                                        return Err(ModelError::Config(format!("ling prefill MoE (post-SiLU): {e:?}")));
                                    }
                                    let ws_need =
                                        fmoe::prefill_workspace_bytes(shape.max_tokens, shape.top_k, shape.ne, shape.h, shape.i);
                                    if self.s.moe_pws.bytes() < ws_need {
                                        return Err(ModelError::Config(format!(
                                            "ling prefill MoE fallback needs {ws_need} B of workspace, have {}: {e:?}",
                                            self.s.moe_pws.bytes()
                                        )));
                                    }
                                    fmoe::prefill(
                                        &self.s.norm,
                                        &self.s.moe_logits,
                                        fmoe::LogitsDtype::F32,
                                        &self.s.moe_shared_gate,
                                        &moe.tables(),
                                        &mut self.s.moe_out,
                                        shape,
                                        gr,
                                        limits,
                                        &mut self.s.moe_pws,
                                        st,
                                    )?;
                                    break;
                                }
                                Err(e) if try_dense => {
                                    // capability already known true, yet the routed-only call failed with the
                                    // shared expert folded into the residual (no backup kept): propagate.
                                    return Err(ModelError::Cuda(e));
                                }
                                Err(e) if cfg.post_silu_swiglu_clamp => {
                                    return Err(ModelError::Config(format!("ling prefill MoE (post-SiLU): {e:?}")));
                                }
                                Err(e) => {
                                    let ws_need =
                                        fmoe::prefill_workspace_bytes(shape.max_tokens, shape.top_k, shape.ne, shape.h, shape.i);
                                    if self.s.moe_pws.bytes() < ws_need {
                                        return Err(ModelError::Config(format!(
                                            "ling prefill MoE fallback needs {ws_need} B of workspace, have {}: {e:?}",
                                            self.s.moe_pws.bytes()
                                        )));
                                    }
                                    fmoe::prefill(
                                        &self.s.norm,
                                        &self.s.moe_logits,
                                        fmoe::LogitsDtype::F32,
                                        &self.s.moe_shared_gate,
                                        &moe.tables(),
                                        &mut self.s.moe_out,
                                        shape,
                                        gr,
                                        limits,
                                        &mut self.s.moe_pws,
                                        st,
                                    )?;
                                    break;
                                }
                            }
                        }
                    } else {
                        // decode: the router GEMV is fused into the route launch on the Ling-3.1 shape (fused, or the
                        // two-launch fallback; both bit-identical to the separate logits + forward calls). When the
                        // fused-router shape holds, the post-MoE residual add + next input norm + the next consumer's
                        // rotation ride the down kernel's last finishing warp instead of a separate
                        // `norm_rot_in_{triple,pair,single}` launch.
                        let rh = rows * h * 2;
                        let hid = self.s.hidden.subview(0, rh);
                        let mut pr_xh0 = self.s.prerot_ws.subview(0, rh);
                        let mut pr_xh1 = self.s.prerot_ws.subview(rh, rh);
                        let mut pr_xh2 = self.s.prerot_ws.subview(2 * rh, rh);
                        let mut no_next = self.s.norm.subview(0, rh);
                        let mut no_final = self.s.final_normed.subview(0, rh);
                        let mut ws_xh = self.s.ws.subview(0, rh);
                        let nw_next = if l + 1 < cfg.layers.len() {
                            Some(self.dev.layers[l + 1].input_norm.subview(0, h * 4))
                        } else {
                            None
                        };
                        let nw_final = self.dev.final_norm.subview(0, h * 4);
                        // Shared-expert-out-of-`ling_fmoe` decode (`REXL3_LING_SHARED_DENSE_DECODE`, default ON):
                        // the `K2 = 10/12` shared entry (`NE`) is one grouped expert on a handful of SMs — the
                        // decode straggler on every layer — so run it on the full-48-SM dense decode kernels
                        // (exactly the `FfnDevice::Dense` arm: pair gate+up, then the fused swiglu+down+add+rmsnorm
                        // epilogue writing `hidden`, the next input norm and its prerot) and queue `ling_fmoe`
                        // routed-only (`shared_gate = None`, `KT = top_k`). Clamped shared layers (`limit_s > 0`)
                        // run the clamped SwiGLU epilogue (`silu_mul_clamp_linear_add_rmsnorm_ext`), so all layers
                        // qualify when the dense arm covers the shape; otherwise the fused shared-entry path is
                        // kept. Zero extra VRAM (g/u/ws/prerot_ws already exist).
                        let i_inter = cfg.ffn.moe_intermediate;
                        let shared_lins = self.shared_experts.get(l).and_then(|o| o.as_ref());
                        let shared_dense_decode = shared_dense_decode_enabled()
                            && shared_lins.is_some_and(|w| shared_dense_decode_ready(&self.s, rows, h, i_inter, eps, w));
                        if let (true, Some(w)) = (shared_dense_decode, shared_lins) {
                            // routed experts only (`shared_gate = None`): `ling_fmoe` writes `moe_out` (no fused
                            // epilogue here); the router GEMV still rides the fused route launch on the Ling-3.1
                            // shape and the two-launch fallback covers any other shape.
                            ling_fmoe::forward_with_router_opt(
                                &self.s.norm,
                                router,
                                &mut self.s.moe_logits,
                                fmoe::LogitsDtype::F32,
                                None,
                                &moe.tables(),
                                &mut self.s.moe_out,
                                shape,
                                gr,
                                limits,
                                cfg.post_silu_swiglu_clamp,
                                &mut self.s.moe_ws,
                                st,
                                None,
                            )?;
                            // hidden += routed_out before the shared expert's epilogue adds itself
                            unsafe {
                                glue::add(
                                    self.s.hidden.ptr().cast_const(),
                                    self.s.moe_out.ptr().cast_const(),
                                    self.s.hidden.ptr(),
                                    rows * h,
                                    st,
                                )?;
                            }
                            // shared expert gate+up on the full-48-SM fused pair (the dense decode arm)
                            let mut g_buf = self.s.g.subview(0, rows * i_inter * 2);
                            let mut u_buf = self.s.u.subview(0, rows * i_inter * 2);
                            gb_cuda::ling_kda_proj_fused::fused_decode_pair(
                                &self.s.norm,
                                gb_cuda::ling_kda_proj_fused::Proj {
                                    trellis: &w[0].trellis,
                                    suh: &w[0].suh,
                                    svh: &w[0].svh,
                                    y: &mut g_buf,
                                    k: w[0].k,
                                    n: w[0].n,
                                    k2: w[0].k2,
                                    codebook: w[0].codebook as i32,
                                },
                                gb_cuda::ling_kda_proj_fused::Proj {
                                    trellis: &w[1].trellis,
                                    suh: &w[1].suh,
                                    svh: &w[1].svh,
                                    y: &mut u_buf,
                                    k: w[1].k,
                                    n: w[1].n,
                                    k2: w[1].k2,
                                    codebook: w[1].codebook as i32,
                                },
                                rows,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.ws,
                                None,
                                None,
                                st,
                            )
                            .map_err(ModelError::Cuda)?;
                            // shared swiglu(gate, up) + down + residual add + next input norm + next consumer's
                            // rotation in one launch (the exact dense decode epilogue contract:
                            // `hidden = bf16(hidden + shared_down)`, `next_norm_out = rmsnorm(hidden; next_w)`),
                            // rotating into `prerot_ws`. The last layer writes `final_normed` with no head prerot:
                            // this epilogue reuses `ws` as its linear workspace (unlike the fused `ling_fmoe`
                            // down epilogue, which rotates the head input into `ws`).
                            let prerot = if rows <= FAST_DECODE_ROWS {
                                if l + 1 < cfg.layers.len() {
                                    match &self.dev.layers[l + 1].mixer {
                                        MixerDevice::Kda(k) => {
                                            let pr = gb_cuda::ling_kda_proj_fused::Prerot::triple(
                                                &k.qkv.suh,
                                                &k.f.suh,
                                                &k.g.suh,
                                                &mut pr_xh0,
                                                &mut pr_xh1,
                                                &mut pr_xh2,
                                            );
                                            prerot_next = true;
                                            pr
                                        }
                                        MixerDevice::Mla(m2) => {
                                            let pr = gb_cuda::ling_kda_proj_fused::Prerot::pair(
                                                &m2.first_proj().suh,
                                                &m2.kv_a.suh,
                                                &mut pr_xh0,
                                                &mut pr_xh1,
                                            );
                                            prerot_next = true;
                                            pr
                                        }
                                    }
                                } else {
                                    // last layer: fuse the final residual add + final norm with the lm_head's input
                                    // rotation into `prerot_ws + 0` (NOT `ws + 0`: this epilogue uses `ws` as its own
                                    // linear workspace, so aliasing them would clobber the head input). The head then
                                    // runs `linear_prerot` on the pre-rotated row (`head_prerot`), staying on the fast
                                    // `ling_single_linear_kernel` instead of falling back to `linear_kernel`.
                                    let pr = gb_cuda::ling_kda_proj_fused::Prerot::single(&self.dev.lm_head.suh, &mut pr_xh0);
                                    head_prerot = true;
                                    head_prerot_in_prerot_ws = true;
                                    pr
                                }
                            } else {
                                // 17..32 rows: the pre-rotated `xh` outputs are written in the plain row layout only,
                                // so no next-layer/head prerot is attached; the next layer's fused projection rotates
                                // its input itself and the head runs `lm_head.forward` on `final_normed`.
                                gb_cuda::ling_kda_proj_fused::Prerot::default()
                            };
                            let (next_w, mut next_dst) = if l + 1 < cfg.layers.len() {
                                (&self.dev.layers[l + 1].input_norm, self.s.norm.subview(0, rh))
                            } else {
                                (&self.dev.final_norm, self.s.final_normed.subview(0, rh))
                            };
                            let dn_hidden = self.s.hidden.subview(0, rh);
                            let mut dn_out = self.s.hidden.subview(0, rh);
                            let lin_cnt = self.s.prerot_ws.subview(3 * ROWS * h * 2 + 512, 132);
                            // skip_rot_in = true matches the dense FFN arm: the shared down kernel computes the
                            // SwiGLU+had128 input rotation itself from g/u/suh (zero-split), and the SK = 5
                            // rollback re-rotates from the same operands, so no separate rot_in launch is needed.
                            gb_cuda::ling_kda_proj_fused::silu_mul_clamp_linear_add_rmsnorm_ext(
                                &g_buf,
                                &u_buf,
                                &w[2].trellis,
                                &w[2].suh,
                                &w[2].svh,
                                &dn_hidden,
                                next_w,
                                &mut dn_out,
                                &mut next_dst,
                                rows,
                                w[2].k,
                                w[2].n,
                                w[2].k2,
                                w[2].codebook as i32,
                                h,
                                eps,
                                &mut self.s.ws,
                                &prerot,
                                // the shared down kernel computes the SwiGLU+had128 input rotation itself from g/u/suh;
                                // above 16 rows the fragment-layout rotation launch runs inside the same epilogue
                                rows <= FAST_DECODE_ROWS,
                                Some(&lin_cnt),
                                limit_s,
                                cfg.post_silu_swiglu_clamp,
                                st,
                            )
                            .map_err(ModelError::Cuda)?;
                            moe_epi_done = true;
                        } else {
                            let epilogue = if moe_fused_epilogue {
                                if l + 1 < cfg.layers.len() {
                                    let nw = nw_next.as_ref().unwrap();
                                    let prerot = match &self.dev.layers[l + 1].mixer {
                                        MixerDevice::Kda(k) => {
                                            let pr = gb_cuda::ling_kda_proj_fused::Prerot::triple(
                                                &k.qkv.suh,
                                                &k.f.suh,
                                                &k.g.suh,
                                                &mut pr_xh0,
                                                &mut pr_xh1,
                                                &mut pr_xh2,
                                            );
                                            prerot_next = true;
                                            pr
                                        }
                                        MixerDevice::Mla(m2) => {
                                            let pr = gb_cuda::ling_kda_proj_fused::Prerot::pair(
                                                &m2.first_proj().suh,
                                                &m2.kv_a.suh,
                                                &mut pr_xh0,
                                                &mut pr_xh1,
                                            );
                                            prerot_next = true;
                                            pr
                                        }
                                    };
                                    Some(ling_fmoe::FmoeEpilogue {
                                        hidden: &hid,
                                        norm_w: nw,
                                        norm_out: &mut no_next,
                                        eps,
                                        prerot,
                                    })
                                } else {
                                    // last layer: fuse the residual add + final norm with the lm_head's input rotation
                                    // into the down epilogue (writes `hidden`/`final_normed` exactly like
                                    // glue::add_rmsnorm / norm_rot_in_single and rotates the normed row into `ws + 0`
                                    // = xh, the head linear's pre-rotated input)
                                    let prerot = gb_cuda::ling_kda_proj_fused::Prerot::single(&self.dev.lm_head.suh, &mut ws_xh);
                                    head_prerot = true;
                                    Some(ling_fmoe::FmoeEpilogue {
                                        hidden: &hid,
                                        norm_w: &nw_final,
                                        norm_out: &mut no_final,
                                        eps,
                                        prerot,
                                    })
                                }
                            } else {
                                None
                            };
                            ling_fmoe::forward_with_router(
                                &self.s.norm,
                                router,
                                &mut self.s.moe_logits,
                                fmoe::LogitsDtype::F32,
                                &self.s.moe_shared_gate,
                                &moe.tables(),
                                &mut self.s.moe_out,
                                shape,
                                gr,
                                limits,
                                cfg.post_silu_swiglu_clamp,
                                &mut self.s.moe_ws,
                                st,
                                epilogue,
                            )?;
                            moe_epi_done = moe_fused_epilogue;
                        }
                    }
                    let is_dspark_tap = self.dspark.as_ref().is_some_and(|d| d.target_layer_ids().contains(&l));
                    if moe_epi_done {
                        // the down kernel's (or the shared-dense epilogue's) fused epilogue already ran the residual
                        // add + next input norm + the next consumer's rotation (norm_pending stays None;
                        // prerot_next / head_prerot were set above)
                    } else if !prefill && rows <= FAST_DECODE_ROWS && l + 1 < cfg.layers.len() && !is_dspark_tap {
                        // defer the residual add + next input norm into layer l+1's first fused projection launch
                        // (exact add_rmsnorm math inside ling_kda_proj_fused): one fewer launch, same bits.
                        // Never defer across a DSpark target tap layer so `self.s.hidden` holds the post-FFN residual.
                        norm_pending = Some(true);
                    } else if !prefill && rows <= FAST_DECODE_ROWS && l + 1 == cfg.layers.len() {
                        // last layer (fallback when the fused-router shape did not hold): fuse the residual add +
                        // final norm with the lm_head's input rotation into ONE launch (norm_rot_in_single writes
                        // `hidden`/`final_normed` exactly like glue::add_rmsnorm and rotates the normed row into
                        // `ws + 0` = xh); the head linear below then runs on the pre-rotated input (no rot_in
                        // launch). Falls back to the separate launches when the fused path is unavailable.
                        let mut xh = self.s.ws.subview(0, rows * h * 2);
                        let mut fnrm = self.s.final_normed.subview(0, rows * h * 2);
                        let res_h = self.s.moe_out.subview(0, rows * h * 2);
                        let mut hid_out = self.s.hidden.subview(0, rows * h * 2);
                        match gb_cuda::ling_kda_proj_fused::norm_rot_in_single(
                            &self.s.hidden.subview(0, rows * h * 2),
                            Some(&res_h),
                            &self.dev.final_norm,
                            Some(&mut hid_out),
                            &mut fnrm,
                            &self.dev.lm_head.suh,
                            &mut xh,
                            rows,
                            h,
                            eps,
                            st,
                        ) {
                            Ok(()) => head_prerot = true,
                            Err(_) => unsafe {
                                glue::add_rmsnorm(
                                    self.s.hidden.ptr().cast_const(),
                                    self.s.moe_out.ptr().cast_const(),
                                    self.dev.final_norm.ptr().cast_const(),
                                    self.s.hidden.ptr(),
                                    self.s.final_normed.ptr(),
                                    rows,
                                    h,
                                    eps,
                                    st,
                                )?;
                            },
                        }
                    } else if prefill && prefill_epi_ok {
                        // the fused prefill epilogue already ran the residual add + next input norm (exact
                        // glue::add_rmsnorm math inside ling_fmoe::prefill_with_epilogue)
                    } else {
                        let (next_w, next_dst) = if l + 1 < cfg.layers.len() {
                            (&self.dev.layers[l + 1].input_norm, &mut self.s.norm)
                        } else {
                            (&self.dev.final_norm, &mut self.s.final_normed)
                        };
                        unsafe {
                            glue::add_rmsnorm(
                                self.s.hidden.ptr().cast_const(),
                                self.s.moe_out.ptr().cast_const(),
                                next_w.ptr().cast_const(),
                                self.s.hidden.ptr(),
                                next_dst.ptr(),
                                rows,
                                h,
                                eps,
                                st,
                            )?;
                        }
                    }
                }
            }
            // Ling-3.3 DSpark: after each target layer's block the residual stream (`self.s.hidden`) is the tap this
            // layer contributes; copy it into the drafter's per-slot tap ring at the row's absolute position.
            if self.dspark.is_some() {
                Self::capture_dspark_tap(
                    self.dspark.as_mut(),
                    &mut self.dspark_tap_stage,
                    self.cfg.hidden,
                    &self.s.hidden,
                    &self.last_positions,
                    &self.last_slots,
                    l,
                    rows,
                    prefill,
                    st,
                )?;
            }
        }

        // head: the last layer's FFN residual fused its norm into `final_normed`, so only the logits remain.
        // Prefill chunks need no logits (the requested chunk's last row runs the head once in `prefill_chunk`).
        // Decode/verify windows of <= 8 rows with a prerot (the final norm fused the lm_head's rotation into `ws`)
        // run the head linear directly on the pre-rotated input (no rot_in launch).
        if !prefill {
            if head_prerot {
                let lm = &self.dev.lm_head;
                // the shared-expert dense epilogue rotated the head input into `prerot_ws + 0`; every other
                // head-prerot site writes it into `ws + 0`
                let xh = if head_prerot_in_prerot_ws {
                    self.s.prerot_ws.subview(0, rows * h * 2)
                } else {
                    self.s.ws.subview(0, rows * h * 2)
                };
                if gb_cuda::ling_kda_proj_fused::linear_prerot(
                    &lm.trellis,
                    &lm.svh,
                    None,
                    &mut self.s.logits,
                    Dtype::F16,
                    rows,
                    lm.k,
                    lm.n,
                    lm.k2,
                    lm.codebook as i32,
                    &xh,
                    &mut self.s.ws,
                    st,
                )
                .is_err()
                {
                    self.dev.lm_head.forward(
                        &self.s.final_normed,
                        &mut self.s.logits,
                        rows,
                        Dtype::BF16,
                        Dtype::F16,
                        &mut self.s.ws,
                        st,
                    )?;
                }
            } else {
                self.dev.lm_head.forward(
                    &self.s.final_normed,
                    &mut self.s.logits,
                    rows,
                    Dtype::BF16,
                    Dtype::F16,
                    &mut self.s.ws,
                    st,
                )?;
            }
        }
        Ok(())
    }

    /// The decode/verify kernel body: the trunk plus the LM head and the top-k queue (the part [`WindowGraphKey`] captures).
    fn trunk_decode_kernels(&mut self, rows: usize, n_seq: usize, count: usize) -> Result<(), ModelError> {
        self.trunk_kernels(rows, n_seq, 0, false, &[])?;
        self.queue_topk(rows, count)
    }

    /// Upload the batch and run the trunk. `count` is the top-k depth the decode/verify path queues (unused when `prefill`). `images`
    /// are the image rows of a prefill call (see [`Self::prefill_piece_mm`]); a decode window has none.
    fn forward_trunk(
        &mut self,
        b: &crate::rows::RowBatch,
        prefill: bool,
        count: usize,
        images: &[(usize, &[u16])],
    ) -> Result<(), ModelError> {
        let rows = b.rows;
        if !prefill && rows > ROWS {
            return Err(ModelError::Request(format!("a decode/verify window takes 1..={ROWS} rows, got {rows}")));
        }
        self.upload_batch(b)?;
        self.last_positions = b.positions.clone();
        self.last_slots = b.row_slot.clone();
        let max_seq_len = (0..b.n_seq()).map(|i| b.seq_rows(i).count()).max().unwrap_or(rows);
        self.last_max_seq_len = if prefill { rows } else { max_seq_len };
        if prefill {
            self.trunk_kernels(rows, b.n_seq(), b.seq_slot[0], true, images)?;
            if self.mtp.is_some() {
                // prefill keeps the tap ring synchronously (the sync is amortized over a chunk); decode/verify
                // defer the device copies to `window_candidates`, which shares the top-k's sync
                self.store_taps(b, rows)?;
            }
        } else {
            let n_seq = b.n_seq();
            if let Some(at) = self.active_tree {
                // speculative-tree window: dynamic per-round topology/position rides in `self.tree_meta`, so the
                // `_dev` KDA/CSA tree kernels capture cleanly in the window CUDA graph keyed by `(rows, count, sparse)`.
                let (_prefix_n, sparse) = gb_cuda::ling_csa::tree_prefix_len(at.base_pos);
                let key = WindowGraphKey {
                    rows,
                    n_seq,
                    count,
                    kda_fused_tail_max_seq: if sparse { usize::MAX } else { usize::MAX - 1 },
                };
                self.run_window_graph(key, |m| m.trunk_decode_kernels(rows, n_seq, count))?;
            } else {
                let kda_fused_full =
                    kda_fused_full_eligible(rows, self.last_max_seq_len, n_seq, self.cfg.kda.heads, self.kda_head_cnt.bytes());
                let key = window_graph_key(rows, n_seq, count, self.last_max_seq_len, kda_fused_full);
                self.run_window_graph(key, |m| m.trunk_decode_kernels(rows, n_seq, count))?;
            }
            if self.dspark.is_some() && self.active_tree.is_none() {
                self.scatter_dspark_taps(b, rows)?;
            }
        }
        Ok(())
    }

    /// What the window graph cache has done: replays, captures, evictions (the engine's `GraphCounters`).
    pub fn graph_counters(&self) -> gb_engine::GraphCounters {
        self.graphs.graph_counters()
    }

    /// Run `body` (the trunk decode/verify kernel launches) for a window shape: eagerly on first sight (so lazy kernel
    /// initialization happens outside capture), captured into a [`Graph`] on the second sight and replayed from then on.
    /// A refused capture silently falls back to eager runs.
    fn run_window_graph(
        &mut self,
        key: WindowGraphKey,
        body: impl Fn(&mut Self) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        if !self.use_graphs {
            return body(self);
        }
        if let Some(g) = self.graphs.get(&key) {
            g.launch(&self.stream)?;
            return Ok(());
        }
        if !self.seen_shapes.contains(&key) {
            body(self)?;
            self.seen_shapes.insert(key);
            return Ok(());
        }
        let mut map = self.graphs.take();
        let r = self.capture_and_launch(&mut map, key, body);
        self.graphs = map;
        r
    }

    // not `entry()`: a capture the runtime refuses must leave the map untouched and run the work eagerly instead
    #[allow(clippy::map_entry)]
    fn capture_and_launch(
        &mut self,
        map: &mut GraphLru<WindowGraphKey, Graph>,
        key: WindowGraphKey,
        body: impl Fn(&mut Self) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        let cap = match Graph::begin(&self.stream) {
            Ok(c) => c,
            Err(e) if begin_refusal_is_fatal(&e) => return Err(ModelError::Cuda(e)),
            Err(e) => {
                eprintln!("rexl3 level=warn ling31 graph capture refused ({e}): running decode windows eagerly");
                self.use_graphs = false;
                return body(self);
            }
        };
        let ran = body(self);
        match cap.finish(ran) {
            Ok(g) => {
                // the victims' launches are done before they are destroyed: `make_room` waits for the stream first
                map.make_room(|| self.stream.sync()).map_err(ModelError::Cuda)?;
                map.insert(key, g);
            }
            Err(CaptureError::Closure(e)) => return Err(e),
            Err(e) => {
                if let Some(f) = e.fatal() {
                    return Err(ModelError::Cuda(gb_cuda::CudaError(f.0)));
                }
                eprintln!("rexl3 level=warn ling31 {e}: running decode windows eagerly");
                self.use_graphs = false;
                return body(self);
            }
        }
        // always launch the instantiated graph on the capture round too
        map.peek(&key).expect("a graph resident after its capture").launch(&self.stream)?;
        Ok(())
    }

    /// Keep the trunk hidden rows of the batch (after the final norm, `final_normed` — the reference applies
    /// `norm(hidden_states)` before the MTP layers, so the taps are the NORMED trunk hidden) per (slot, position), in the
    /// device rings. No pre-copy sync: the copies are queued on the same stream that produced `final_normed`, so they are
    /// ordered after the forward and after the staged batch uploads. Prefill's cost is now the copies alone (amortized
    /// over a chunk); decode/verify calls this from `window_candidates`, whose top-k sync then covers them.
    fn store_taps(&mut self, b: &crate::rows::RowBatch, rows: usize) -> Result<(), ModelError> {
        self.record_taps(b, rows)
    }

    /// Copy the last `rows` normed trunk hidden rows into the device tap rings (D2D, on the stream). No host round-trip.
    /// Rows of one sequence are contiguous in `final_normed` and land on consecutive ring positions, so each sequence is
    /// ONE contiguous range copy (two across the ring wrap), not one tiny copy per row.
    fn record_taps(&mut self, b: &crate::rows::RowBatch, rows: usize) -> Result<(), ModelError> {
        let h = self.cfg.hidden;
        let row_bytes = h * 2;
        let n_seq = b.n_seq();
        for i in 0..n_seq {
            let lo = b.seq_start[i] as usize;
            let hi = if i + 1 < n_seq { b.seq_start[i + 1] as usize } else { rows };
            let slot = b.seq_slot[i] as usize;
            let mut src = lo;
            let mut p = b.positions[lo] as usize;
            while src < hi {
                let len = hi - src;
                let idx = p % CAP_TAPS;
                let take = len.min(CAP_TAPS - idx);
                self.dev_taps[slot]
                    .copy_from_at(idx * row_bytes, &self.s.final_normed, src * row_bytes, take * row_bytes, &self.stream)
                    .map_err(|e| ModelError::Config(format!("taps d2d: {e}")))?;
                src += take;
                p += take;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------------ commits

    pub fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.flush()?;
        if self.last_tree.as_ref().is_some_and(|at| at.slot == slot) {
            self.last_tree = None;
        }
        self.head_rows.forget(slot);
        self.invalidate_batch();
        self.rope_delta[slot] = 0;
        self.mm_rope3[slot].clear();
        let st = &self.stream;
        for p in &mut self.pools {
            p.reset_slot(slot, st).map_err(|e| ModelError::Config(format!("kda reset: {e}")))?;
        }
        self.release_pages(slot);
        if let Some(m) = self.mtp.as_mut() {
            m.slots[slot].absorbed = 0;
            m.slots[slot].valid_from = 0;
            m.slots[slot].last_out = None;
            m.slots[slot].head_dirty = true;
            self.dev_taps[slot].memset_async(0, &self.stream).map_err(|e| ModelError::Config(format!("taps zero: {e}")))?;
        }
        if let Some(dr) = self.dspark.as_mut() {
            dr.reset_slot(slot, &self.stream).map_err(|e| ModelError::Config(format!("dspark reset: {e}")))?;
        }
        Ok(())
    }

    pub fn end_slot(&mut self, slot: usize) {
        self.pending.remove(&slot);
        if self.last_tree.as_ref().is_some_and(|at| at.slot == slot) {
            self.last_tree = None;
        }
        self.rope_delta[slot] = 0;
        self.mm_rope3[slot].clear();
        self.head_rows.forget(slot);
        self.release_pages(slot);
        if let Some(m) = self.mtp.as_mut() {
            m.slots[slot].absorbed = 0;
            m.slots[slot].valid_from = 0;
            m.slots[slot].last_out = None;
            m.slots[slot].head_dirty = true;
        }
        if let Some(dr) = self.dspark.as_mut() {
            let _ = dr.reset_slot(slot, &self.stream);
        }
    }

    pub fn commit(&mut self, slot: usize, keep: usize) {
        if let Some(dr) = self.dspark.as_mut() {
            dr.note_commit(slot, keep);
        }
        self.pending.insert(slot, keep);
    }

    /// Apply the pending commits: per KDA layer, flip or replay the state of every sequence of the last window by its keep count.
    pub fn flush(&mut self) -> Result<(), ModelError> {
        if self.pending.is_empty() {
            self.last_tree = None;
            return Ok(());
        }
        let Some(w) = self.last_window.take() else {
            self.pending.clear();
            self.last_tree = None;
            return Ok(());
        };
        let n_seq = w.seq_slot.len();
        let mut keep = vec![0i32; n_seq];
        for (i, &sl) in w.seq_slot.iter().enumerate() {
            if let Some(&k) = self.pending.get(&(sl as usize)) {
                keep[i] = k.min(w.seq_len[i]) as i32;
            }
        }
        self.pending.clear();
        if keep.iter().all(|&k| k == 0) {
            return Ok(());
        }
        // a full accept of every sequence needs no per-row keep list: `keep = None` skips the prep_raw/replay pair (126
        // launches a step: 189 -> 63) and commits the window's already-written final state directly, with the same bits
        // (`kda::commit` documents the null-keep fast path)
        let keep_all = keep.iter().zip(&w.seq_len).all(|(&k, &l)| k == l as i32);
        let mut start = vec![0i32; n_seq + 1];
        for i in 0..n_seq {
            start[i + 1] = start[i] + w.seq_len[i] as i32;
        }
        let (stage, st) = (&mut self.stage, &self.stream);
        put(stage, &mut self.s.keep, &keep, st, "keep")?;
        put(stage, &mut self.s.seq_start, &start, st, "seq_start")?;
        put(stage, &mut self.s.seq_slot, &w.seq_slot, st, "seq_slot")?;
        let dims = kda::Dims { heads: self.cfg.kda.heads, hidden: self.cfg.hidden };
        let batch = kda::Batch { seq_start: &self.s.seq_start, slot: &self.s.seq_slot, n_seq, rows: w.rows };
        let n_kda = self.kda_ord.iter().filter(|&&o| o != usize::MAX).count();
        if keep_all {
            // a full accept of every sequence: one batched tail launch for ALL KDA layers, replacing the per-layer
            // `gb_kda_commit_tail` launches of `kda::commit` (same bits per layer). No stream sync here: every commit kernel
            // runs on `self.stream`, and the next window's launch is queued on the same stream after them, so stream order
            // already publishes the committed state. The sync used to stall the host after the tail kernel and before the
            // next verify window's upload/launch (part of the ~9.5 ms/round wall-vs-JSON gap); the partial-accept replay
            // path below keeps its barrier (the multi-draft partial-accept race it was added for).
            gb_cuda::ling_kda_fused::commit_tail_all(&self.stream, dims, &self.kda_commit_layers, n_kda, &batch, None, true)?;
        } else {
            // partial accept: replay each layer's accepted prefix (prep_raw + gb_kda_replay), then ONE batched
            // tail launch for all layers
            for l in 0..self.cfg.layers.len() {
                let ord = self.kda_ord[l];
                if ord == usize::MAX {
                    continue;
                }
                let MixerDevice::Kda(k) = &self.dev.layers[l].mixer else { continue };
                let wv = k.view(&self.dev.kda_dummies);
                gb_cuda::ling_kda_fused::replay(
                    &self.stream,
                    dims,
                    &wv,
                    &self.kda_params,
                    &self.pools[ord],
                    &batch,
                    &self.recs[ord],
                    &mut self.kda_ws,
                    Some(&self.s.keep),
                    true,
                )?;
            }
            gb_cuda::ling_kda_fused::commit_tail_all(
                &self.stream,
                dims,
                &self.kda_commit_layers,
                n_kda,
                &batch,
                Some(&self.s.keep),
                true,
            )?;
            // The partial-accept replay publishes the recurrent state the next window consumes; force completion here
            // (without the barrier, multi-draft windows with `keep < len` could observe a not-yet-settled state, which
            // showed up as run-to-run nondeterministic divergence at the first post-prefill draft round). The full-accept
            // branch above needs no host barrier: its single batched tail kernel is stream-ordered before the next window.
            self.sync()?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------------ candidates

    pub fn candidates_of(&mut self, rows: usize, count: usize) -> Result<Candidates, ModelError> {
        if count == 0 || count > 64 {
            return Err(ModelError::Request("candidate count must be 1..=64".into()));
        }
        self.queue_topk(rows, count)?;
        self.finish_topk(rows, count)
    }

    /// Queue the top-k over `logits` for `rows` rows (the kernels run on `self.stream`; nothing is downloaded yet).
    fn queue_topk(&mut self, rows: usize, count: usize) -> Result<(), ModelError> {
        // The fused single-launch top-k covers every shape the engine queues (rows <= ROWS, count <= 64,
        // vocab-wide columns) and returns `cudaErrorInvalidValue` for a shape it does not cover; fall back
        // to the two-launch glm top-k (bit-identical ids/vals) then. The glm top-k uses its workspace from the first byte, so it
        // gets the part past the fused top-k's self-resetting counters (`TOPK_COUNTER_BYTES`), which it would otherwise clobber.
        match gb_cuda::ling_kda_proj_fused::topk_f16(
            &self.s.logits,
            rows,
            self.cfg.vocab,
            self.cfg.vocab,
            count,
            &mut self.s.topk_ids,
            &mut self.s.topk_vals,
            &mut self.s.topk_ws,
            &self.stream,
        ) {
            Ok(()) => Ok(()),
            Err(gb_cuda::rt::CudaError(1)) => glm_glue::topk_f16(
                &self.s.logits,
                rows,
                self.cfg.vocab,
                self.cfg.vocab,
                count,
                &mut self.s.topk_ids,
                &mut self.s.topk_vals,
                &mut topk_pools(&self.s.topk_ws),
                &self.stream,
            )
            .map_err(|e| ModelError::Config(format!("topk: {e}"))),
            Err(e) => Err(ModelError::Config(format!("topk: {e}"))),
        }
    }

    /// Sync the stream (which also releases the staged host uploads, `HostStage::sync`) and download the queued top-k
    /// ids/values. The sync also makes the already-queued forward's outputs readable, so callers that need them (e.g.
    /// `window_candidates`' MTP taps) must download after this.
    fn finish_topk(&mut self, rows: usize, count: usize) -> Result<Candidates, ModelError> {
        self.sync()?;
        let mut ids = vec![0i32; rows * count];
        let mut vals = vec![0f32; rows * count];
        self.s.topk_ids.download(&mut ids).map_err(|e| ModelError::Config(format!("topk ids: {e}")))?;
        self.s.topk_vals.download(&mut vals).map_err(|e| ModelError::Config(format!("topk vals: {e}")))?;
        Ok(Candidates { rows, count, ids, vals })
    }

    /// Candidates for every row of a window step.
    pub fn window_candidates(&mut self, b: &crate::rows::RowBatch, count: usize) -> Result<Candidates, ModelError> {
        self.flush()?;
        // each slot's pages cover its own rows only: the batch-wide highest position gave every short sequence the pages of the
        // longest one beside it, which its admission never reserved, so a shared pool ran out under running sequences (X140)
        for (sl, max_pos) in b.slot_max_positions() {
            self.ensure_pages(sl, max_pos)?;
        }
        self.forward_trunk(b, false, count, &[])?;
        let mut seq_len = Vec::with_capacity(b.n_seq());
        for i in 0..b.n_seq() {
            let next = if i + 1 < b.n_seq() { b.seq_start[i + 1] } else { b.rows as i32 };
            seq_len.push((next - b.seq_start[i]) as usize);
        }
        self.last_window = Some(WindowRec { seq_slot: b.seq_slot.clone(), seq_len, rows: b.rows });
        // the top-k was queued inside the trunk body (graph or eager), before any sync: one `cudaStreamSynchronize`
        // covers both downloads below (the MTP taps are copied from the same finished forward's `final_normed`)
        let c = self.finish_topk(b.rows, count)?;
        if self.mtp.is_some() {
            self.record_taps(b, b.rows)?;
        }
        Ok(c)
    }

    // --------------------------------------------------------------------------------------------- speculative trees

    /// Candidates for ONE speculative-tree window (`req` is a [`gb_engine::TreeRequest`]; a chain delegates to
    /// [`Self::window_candidates`] 100% graphed). A branching tree (`<= 8` rows) runs eagerly with the exact per-node
    /// KDA (`prep_beta_fgg_window_norm_tree`) and CSA (`append_tree` / `append_indexer_tree_raw` / `select_tree` /
    /// `attend_tree`) tree kernels; the accepted path is committed by [`Self::commit_tree_path`].
    pub fn tree_window_candidates(&mut self, req: &gb_engine::TreeRequest, count: usize) -> Result<Candidates, ModelError> {
        if req.is_chain() {
            let b = crate::rows::RowBatch::from_requests(&[gb_engine::RowRequest {
                slot: req.slot,
                tokens: req.tokens.clone(),
                first_position: req.first_position,
            }]);
            return self.window_candidates(&b, count);
        }
        if !self.tree_kernels_ready() {
            return Err(ModelError::Config(
                "speculative tree kernels are not linked (prep_beta_fgg_window_norm_tree / ling_csa tree)".into(),
            ));
        }
        let rows = req.tokens.len();
        if !(2..=8).contains(&rows) {
            return Err(ModelError::Request(format!("a tree window takes 2..=8 rows, got {rows}")));
        }
        if req.parents.len() != rows || req.parents[0] != -1 {
            return Err(ModelError::Request(format!("a tree window needs parents[0] == -1, got {:?}", req.parents)));
        }
        let mut depths = vec![0u8; rows];
        let mut parents_u64 = 0u64;
        let mut depths_u64 = 0u64;
        let mut anc_mask = 0u64;
        for r in 0..rows {
            if r > 0 {
                let p = req.parents[r];
                if p < 0 || p as usize >= r {
                    return Err(ModelError::Request(format!("tree parent {p} of row {r} is not an earlier row")));
                }
                depths[r] = depths[p as usize] + 1;
            }
            parents_u64 |= ((req.parents[r] as u8) as u64) << (8 * r);
            depths_u64 |= (depths[r] as u64) << (8 * r);
            let anc = if r == 0 {
                1u8
            } else {
                let p = req.parents[r] as usize;
                let pm = ((anc_mask >> (8 * p)) & 0xFF) as u8;
                pm | (1u8 << r)
            };
            anc_mask |= (anc as u64) << (8 * r);
        }
        let base_pos = req.first_position as usize;
        self.flush()?;
        self.ensure_pages(req.slot, base_pos + rows - 1)?;
        let b = crate::rows::RowBatch::from_trees(&[req.clone()]);
        for r in 0..rows {
            let want = base_pos as i32 + depths[r] as i32;
            if b.positions.get(r) != Some(&want) {
                return Err(ModelError::Config(format!(
                    "tree row {r} position {:?} != base_pos + depth ({want})",
                    b.positions.get(r)
                )));
            }
        }
        let at = ActiveTree { slot: req.slot, base_pos, rows, parents_u64, depths_u64, anc_mask };
        let (prefix_n, prefix_sparse) = gb_cuda::ling_csa::tree_prefix_len(base_pos);
        let meta = gb_cuda::ling_kda_fused::pack_tree_meta(
            parents_u64,
            depths_u64,
            anc_mask,
            req.slot,
            base_pos,
            prefix_n,
            prefix_sparse,
            rows,
        );
        put(&mut self.stage, &mut self.tree_meta, &meta, &self.stream, "tree_meta")?;
        self.active_tree = Some(at);
        let res = self.forward_trunk(&b, false, count, &[]);
        self.active_tree = None;
        res?;
        self.last_tree = Some(at);
        self.last_window = None;
        let c = self.finish_topk(rows, count)?;
        if self.mtp.is_some() {
            self.record_taps(&b, rows)?;
        }
        Ok(c)
    }

    /// Commit the accepted PATH `path` (window row indices, root first) of the last speculative-tree window on
    /// `slot`: each KDA layer replays the path with `commit_tree_layer`; each CSA layer compacts its latent KV and
    /// indexer feature planes with `compact_tree_kv`. When no tree window is pending, this is the linear
    /// [`Self::commit`] of `path.len()` rows.
    pub fn commit_tree_path(&mut self, slot: usize, path: &[usize]) -> Result<(), ModelError> {
        let Some(at) = self.last_tree else {
            self.commit(slot, path.len());
            return Ok(());
        };
        if at.slot != slot {
            return Err(ModelError::Config(format!(
                "a tree path commit for slot {slot} while the pending tree window is slot {}",
                at.slot
            )));
        }
        self.last_tree = None;
        if path.is_empty() || path[0] != 0 {
            return Err(ModelError::Config(format!("a tree path must start at the root, got {path:?}")));
        }
        if path.len() > at.rows {
            return Err(ModelError::Config(format!("tree path {path:?} is longer than the {} verified rows", at.rows)));
        }
        if path.windows(2).any(|w| w[1] <= w[0]) || path.iter().any(|&r| r >= at.rows) {
            return Err(ModelError::Config(format!("tree path {path:?} is not an ascending window path")));
        }
        let win_len = path.len();
        let win_u64 = gb_cuda::ling_kda_fused::encode_win_path(path);
        let dims = kda::Dims { heads: self.cfg.kda.heads, hidden: self.cfg.hidden };
        let n_kda = self.pools.len();
        if n_kda > 0 {
            gb_cuda::ling_kda_fused::commit_tree_all(
                &self.stream,
                dims,
                &self.kda_tree_commit_layers,
                n_kda,
                slot,
                win_u64,
                win_len,
            )
            .map_err(|e| ModelError::Config(format!("kda commit_tree_all: {e}")))?;
        }
        for l in 0..self.cfg.layers.len() {
            let mord = self.mla_ord[l];
            if mord == usize::MAX {
                continue;
            }
            let MixerDevice::Mla(m) = &self.dev.layers[l].mixer else { continue };
            let Some(csa) = m.csa.as_ref() else { continue };
            let planes = self.csa_planes[l]
                .as_mut()
                .ok_or_else(|| ModelError::Config(format!("csa layer {l}: no indexer planes allocated")))?;
            gb_cuda::ling_csa::compact_tree_kv(
                &mut self.mla_caches[mord].buf,
                &self.table,
                slot,
                at.base_pos,
                at.rows,
                win_len,
                win_u64,
                Some((&csa.indexer_weights, planes)),
                &self.stream,
            )
            .map_err(|e| ModelError::Config(format!("csa compact_tree_kv L{l}: {e}")))?;
        }
        if let Some(dr) = self.dspark.as_mut() {
            let row_bytes = self.cfg.hidden * 2;
            if let Some(s) = dr.state.slots.get_mut(slot) {
                let n_taps = s.taps.len().min(self.dspark_tap_stage.len());
                for t in 0..n_taps {
                    for (i, &row) in path.iter().enumerate() {
                        let dst_idx = (at.base_pos + i) % super::dspark::CAP_TAPS;
                        s.taps[t]
                            .copy_from_at(
                                dst_idx * row_bytes,
                                &self.dspark_tap_stage[t],
                                row * row_bytes,
                                row_bytes,
                                &self.stream,
                            )
                            .map_err(|e| ModelError::Config(format!("dspark tree tap copy: {e}")))?;
                    }
                }
            }
            dr.note_commit(slot, win_len);
        }
        self.sync()?;
        Ok(())
    }

    /// `// HOOK(tree_kda)` — whether the KDA tree kernels (Minion 2's `ling_kda_fused::forward_tree_window` /
    /// `commit_tree_path`) are linked. `false` until the Parent swaps in the 15-line FFI hook below; a branching tree
    /// is then refused (`forward_tree_window` errors, the engine keeps the linear path), so no inexact forward can
    /// ever run. A linear `SpecTree` (`!is_branching()`) is the ordinary chain and runs the plain kernels unchanged.
    fn tree_kda_ready(&self) -> bool {
        true
    }

    /// `// HOOK(tree_csa)` — whether the CSA tree kernels (Minion 3's `ling_csa::forward_tree_window` /
    /// `commit_tree_path`) are linked. `false` until the Parent swaps in the 15-line FFI hook below.
    fn tree_csa_ready(&self) -> bool {
        true
    }

    /// Whether this model can verify a branching speculative tree right now: both the KDA and CSA tree kernel hooks
    /// must be linked. The engine only takes the tree round when this is true.
    pub fn tree_kernels_ready(&self) -> bool {
        self.tree_kda_ready() && self.tree_csa_ready()
    }

    /// Forward ONE speculative tree window on `slot` starting at root position `base_pos`: every node `r` runs at
    /// `positions = base_pos + tree.depths[r]` (its logical position, NOT its row index) with all EXL3 / FMoE / norm /
    /// head layers row-invariant. Returns the greedy argmax token of every row (`argmax[r]`), which
    /// [`super::dspark::accept_spec_tree`] walks.
    ///
    /// * A linear tree (`!tree.is_branching()`) is the ordinary chain window, bit-identical to the existing path.
    /// * A branching tree needs the KDA + CSA tree kernels: after the block forward below, the exact per-layer call
    ///   sites are isolated in `tree_kda_forward` (`// HOOK(tree_kda)`) and `tree_csa_forward` (`// HOOK(tree_csa)`).
    ///   Until both hooks return `true`, a branching tree returns `ModelError::Config` and the engine keeps the linear
    ///   proposed chain (so no wrong token can ever be committed).
    pub fn forward_tree_window(
        &mut self,
        slot: usize,
        base_pos: usize,
        tree: &super::dspark::SpecTree,
    ) -> Result<Vec<u32>, ModelError> {
        if tree.is_branching() && !self.tree_kernels_ready() {
            return Err(ModelError::Config("speculative tree kernels are not linked (HOOK(tree_kda) / HOOK(tree_csa))".into()));
        }
        let req = tree.to_tree_request(slot, base_pos as u64);
        // HOOK(tree_kda): the KDA layers branch per-node here (`gb_cuda::ling_kda_fused::forward_tree_window`, rows at
        // `positions = base_pos + depths[r]`, node-indexed state slots). HOOK(tree_csa): likewise for the CSA layers
        // (`gb_cuda::ling_csa::forward_tree_window`). Those two calls are the whole swap; every other layer kind
        // (EXL3 linears, FMoE, norms, lm_head, the top-k) is row-invariant and already runs below unchanged.
        let c = self.tree_window_candidates(&req, 1)?;
        if c.rows < tree.len() || c.count < 1 {
            return Err(ModelError::Config(format!("tree window returned {} rows for a {}-node tree", c.rows, tree.len())));
        }
        Ok((0..tree.len()).map(|r| c.ids[r * c.count] as u32).collect())
    }

    /// Commit the ACCEPTED PATH `win_path` (window row indices, root first) of the last tree window on `slot`.
    /// A prefix path (`win_path[i] == i`, i.e. a plain chain) commits through the existing `commit(slot, len)` path
    /// unchanged. A branching path needs the tree kernels' path commit (`// HOOK(tree_kda)` / `// HOOK(tree_csa)`),
    /// which writes the path's K/V rows to the paged cache and replays the path's KDA/CSA state; until those hooks
    /// are linked it is refused (`ModelError::Config`), so a partial path never leaves state out of step.
    pub fn commit_tree_window(&mut self, slot: usize, base_pos: usize, win_path: &[usize]) -> Result<(), ModelError> {
        if win_path.is_empty() || win_path[0] != 0 {
            return Err(ModelError::Config(format!("a tree path must start at the root, got {win_path:?}")));
        }
        let prefix = win_path.iter().enumerate().all(|(i, &r)| r == i);
        if self.last_tree.as_ref().is_some_and(|at| at.slot == slot) {
            return self.commit_tree_path(slot, win_path);
        }
        if prefix {
            self.commit(slot, win_path.len());
            return Ok(());
        }
        if !self.tree_kernels_ready() {
            return Err(ModelError::Config(format!(
                "speculative tree path commit {win_path:?} at {base_pos} needs HOOK(tree_kda) / HOOK(tree_csa)"
            )));
        }
        // HOOK(tree_kda)/HOOK(tree_csa): `commit_tree_path(slot, base_pos, pack_win_path(win_path))` writes the
        // accepted path's rows (`base_pos .. base_pos + win_path.len() - 1`) and replays the path into the state.
        let _ = (slot, base_pos, super::dspark::pack_win_path(win_path));
        Err(ModelError::Config("tree path commit hook returned without committing".into()))
    }

    /// Prefill `tokens` (positions `start..start + tokens.len()`) of one sequence; with `want`, the candidates of the last row.
    pub fn prefill_chunk(
        &mut self,
        slot: usize,
        start: usize,
        tokens: &[u32],
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        self.flush()?;
        let n = tokens.len();
        let h = self.cfg.hidden;
        let mut at = 0;
        let mut last_rows = 0;
        while at < n {
            let end = (at + self.prefill_rows).min(n);
            last_rows = end - at;
            self.ensure_pages(slot, start + end - 1)?;
            let b = crate::rows::RowBatch::from_requests(&[gb_engine::RowRequest {
                slot,
                tokens: tokens[at..end].to_vec(),
                first_position: (start + at) as u64,
            }]);
            let t_chunk = pf_timing_enabled().then(std::time::Instant::now);
            self.forward_trunk(&b, true, 0, &[])?;
            let t_trunk = t_chunk.map(|t| t.elapsed());
            // Recycle the six staged uploads (including the multi-MiB gathered embedding rows) before the
            // next chunk instead of retaining one set for every chunk in a long prompt.
            self.sync()?;
            if let (Some(trunk), Some(t)) = (t_trunk, t_chunk) {
                eprintln!(
                    "rexl3 level=info event=ling_pf_chunk rows={} trunk_ms={:.2} sync_ms={:.2} chunk_total_ms={:.2}",
                    end - at,
                    trunk.as_secs_f64() * 1e3,
                    t.elapsed().saturating_sub(trunk).as_secs_f64() * 1e3,
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
            at = end;
        }
        // every KDA chunk is committed inside `forward_trunk` (prefill), so there is no window to flush later
        self.last_window = None;
        match want {
            None => Ok(None),
            Some(count) => {
                if n == 0 {
                    return Ok(None);
                }
                let t_head = pf_timing_enabled().then(std::time::Instant::now);
                // only the single last row's logits (intermediate chunks need none; `forward_trunk` skips the head then)
                let last = self.s.final_normed.subview((last_rows - 1) * h * 2, h * 2);
                self.dev.lm_head.forward(&last, &mut self.s.logits, 1, Dtype::BF16, Dtype::F16, &mut self.s.ws, &self.stream)?;
                let c = self.candidates_of(1, count)?;
                if let Some(t) = t_head {
                    eprintln!("rexl3 level=info event=ling_pf_head ms={:.2}", t.elapsed().as_secs_f64() * 1e3);
                }
                Ok(Some(c))
            }
        }
    }

    /// One prefill call over a prompt that carries images: `tokens` at positions `start..` (at most `prefill_rows` of them), with the
    /// image rows `images` (each run's call row and its bf16 `[rows, hidden]` features) written over the placeholder rows, and `rope3`
    /// the `[tokens, 3]` (T, H, W) positions every row rotates by (`vision::prompt_rope3`, sliced to the call). With `want`, the
    /// candidates of the call's last row. The slot's rope delta is the caller's to set (`set_rope_delta`).
    pub fn prefill_piece_mm(
        &mut self,
        slot: usize,
        start: usize,
        tokens: &[u32],
        images: &[(usize, &[u16])],
        rope3: &[i32],
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        self.flush()?;
        let n = tokens.len();
        if n == 0 || n > self.prefill_rows {
            return Err(ModelError::Request(format!("an image prefill call takes 1..={} rows, got {n}", self.prefill_rows)));
        }
        if rope3.len() != 3 * n {
            return Err(ModelError::Request(format!("{} rope positions for {n} rows, expected three per row", rope3.len())));
        }
        self.ensure_pages(slot, start + n - 1)?;
        let mut b = crate::rows::RowBatch::from_requests(&[gb_engine::RowRequest {
            slot,
            tokens: tokens.to_vec(),
            first_position: start as u64,
        }]);
        b.rope3 = Some(rope3.to_vec());
        self.forward_trunk(&b, true, 0, images)?;
        self.sync()?;
        self.last_window = None;
        match want {
            None => Ok(None),
            Some(count) => {
                let h = self.cfg.hidden;
                let last = self.s.final_normed.subview((n - 1) * h * 2, h * 2);
                self.dev.lm_head.forward(&last, &mut self.s.logits, 1, Dtype::BF16, Dtype::F16, &mut self.s.ws, &self.stream)?;
                Ok(Some(self.candidates_of(1, count)?))
            }
        }
    }

    /// The rope delta of `slot`: a generated token's rope position is its cache index plus this, which for a prompt with images is the
    /// `delta` of `rope::get_rope_index` (0 for text). `begin_slot` clears it, so a prompt sets it after the slot begins.
    pub fn set_rope_delta(&mut self, slot: usize, delta: i64) -> Result<(), ModelError> {
        let d = i32::try_from(delta).map_err(|_| ModelError::Request(format!("rope delta {delta} does not fit an i32")))?;
        *self.rope_delta.get_mut(slot).ok_or_else(|| ModelError::Request(format!("slot {slot} has no rope delta")))? = d;
        Ok(())
    }

    /// The (T, H, W) triple of every row of the image prompt `slot` is prefilling (`vision::prompt_rope3`, flattened
    /// `[rows, 3]`), the companion of [`BailingModel::set_rope_delta`]. The MTP drafter's absorbed rows read these, so an image's
    /// rows keep their H and W and the text rows before or between images keep their own T (the delta alone shifts them).
    /// `begin_slot` and `end_slot` clear it, so a text prompt drafts on the plain delta again.
    pub fn set_mm_rope3(&mut self, slot: usize, rope3: &[i32]) -> Result<(), ModelError> {
        let v = self.mm_rope3.get_mut(slot).ok_or_else(|| ModelError::Request(format!("slot {slot} has no rope rows")))?;
        v.clear();
        v.extend_from_slice(rope3);
        Ok(())
    }

    /// The M-RoPE triples of `pos` (per row, its slot in `slots`) as `stage_rope_rows` takes them: the stored prompt rows of a
    /// multimodal slot where they cover the position, else that row's `cache position + slot delta` on all three axes. `None` when
    /// no slot carries an image prompt, which is every text call (the tables are then built from the deltas, as before).
    fn rope3_for(&self, pos: &[i32], slots: &[i32]) -> Option<Vec<i32>> {
        if self.mm_rope3.iter().all(Vec::is_empty) {
            return None;
        }
        let mut out = Vec::with_capacity(3 * pos.len());
        for (&p, &s) in pos.iter().zip(slots) {
            let rows = self.mm_rope3.get(s as usize).map(Vec::as_slice).unwrap_or(&[]);
            let at = 3 * p as usize;
            match rows.get(at..at + 3) {
                Some(t) => out.extend_from_slice(t),
                None => {
                    let d = *self.rope_delta.get(s as usize).unwrap_or(&0);
                    let q = p + d;
                    out.extend_from_slice(&[q, q, q]);
                }
            }
        }
        Some(out)
    }

    /// The candidates of the committed row at `pos` of `slot` from its normed trunk hidden in the MTP tap ring: the trunk head
    /// over those bytes, the kernel `prefill_chunk` runs on a chunk's last row, so the same bits. For a slot restored to exactly
    /// its prompt (a full prefix-cache hit), whose last row must not run again; `pos` must be among the ring's last `CAP_TAPS`
    /// committed rows. Refused without the MTP head (no tap ring).
    pub fn tap_candidates(&mut self, slot: usize, pos: usize, count: usize) -> Result<Candidates, ModelError> {
        if self.mtp.is_none() || slot >= self.slots {
            return Err(ModelError::Request("a full prefix hit needs the MTP tap ring".into()));
        }
        self.flush()?;
        let h = self.cfg.hidden;
        let row_bytes = h * 2;
        let mut row = self.s.final_normed.subview(0, row_bytes);
        row.copy_from_at(0, &self.dev_taps[slot], (pos % CAP_TAPS) * row_bytes, row_bytes, &self.stream)
            .map_err(|e| ModelError::Config(format!("taps d2d: {e}")))?;
        self.dev.lm_head.forward(&row, &mut self.s.logits, 1, Dtype::BF16, Dtype::F16, &mut self.s.ws, &self.stream)?;
        self.candidates_of(1, count)
    }

    /// The log-probability records of the first `chosen.len()` rows of the last prefill chunk (one call of
    /// [`BailingModel::prefill_chunk`] of at most [`BailingModel::prefill_rows`] tokens, whose final-normed rows are still in
    /// `final_normed`), appended to `out`: each row is reduced on the device to its log-sum-exp, the logit of token `chosen[r]`
    /// (-1: none) and its top `out.k` logits (`gb_cuda::logprob::rows_f16`: the head writes fp16), and only those are read back.
    /// The head runs in pieces of [`ROWS`] rows with the kernel the prefill's last row uses (`lm_head.forward`, bf16 in, fp16
    /// out). It overwrites the logits and candidate buffers; reads no per-slot state, writes none.
    pub fn chunk_row_records(&mut self, chosen: &[i32], out: &mut gb_engine::score::RowRecords) -> Result<(), ModelError> {
        use gb_cuda::logprob;
        let (h, vocab, k) = (self.cfg.hidden, self.cfg.vocab, out.k);
        if chosen.len() > self.prefill_rows
            || k == 0
            || k > logprob::MAX_TOP
            || k > vocab
            || logprob::workspace_bytes_f16(ROWS, vocab, k) + TOPK_COUNTER_BYTES > self.s.topk_ws.bytes()
        {
            return Err(ModelError::Request(format!(
                "a readout of {} rows with the top {k} of {vocab} (a chunk holds {} rows)",
                chosen.len(),
                self.prefill_rows
            )));
        }
        // the candidate buffers hold 64 entries a window row: the chosen ids go in front of the top ids, the normalisers behind
        // the top values
        const { assert!(logprob::MAX_TOP + 2 <= 64) };
        let (ids_at, norm_at) = (ROWS * 4, ROWS * logprob::MAX_TOP * 4);
        // the readout's top-k (the glm two-launch kernel) uses its workspace from the first byte: it gets the part of `topk_ws` past
        // the fused decode/verify top-k's self-resetting per-row counters. Given the whole buffer, it overwrote them, and every
        // later window then folded some rows' candidates early or never (wrong verify candidates, accepted garbage drafts) until
        // the server restarted.
        let pools = topk_pools(&self.s.topk_ws);
        let mut at = 0;
        while at < chosen.len() {
            let n = (chosen.len() - at).min(ROWS);
            put(&mut self.stage, &mut self.s.topk_ids, &chosen[at..at + n], &self.stream, "chosen ids")?;
            let x = self.s.final_normed.subview(at * h * 2, n * h * 2);
            self.dev.lm_head.forward(&x, &mut self.s.logits, n, Dtype::BF16, Dtype::F16, &mut self.s.ws, &self.stream)?;
            // SAFETY: fp16 logits `[n, vocab]`; i32 chosen `[n]` at the front of the ids buffer and the top ids behind it; the top
            // values at the front of the values buffer and the `[n, 2]` normalisers behind them; the top-k workspace (checked above).
            unsafe {
                logprob::rows_f16(
                    self.s.logits.ptr().cast_const(),
                    n,
                    vocab,
                    vocab,
                    k,
                    self.s.topk_ids.ptr().cast_const(),
                    self.s.topk_vals.ptr_at(norm_at),
                    self.s.topk_ids.ptr_at(ids_at),
                    self.s.topk_vals.ptr(),
                    pools.ptr(),
                    pools.bytes(),
                    &self.stream,
                )
            }
            .map_err(|e| ModelError::Config(format!("logprob rows: {e}")))?;
            self.sync()?;
            let (mut nv, mut iv, mut vv) = (vec![0f32; n * 2], vec![0i32; n * k], vec![0f32; n * k]);
            self.s.topk_vals.download_range(norm_at, &mut nv)?;
            self.s.topk_ids.download_range(ids_at, &mut iv)?;
            self.s.topk_vals.download_range(0, &mut vv)?;
            out.lse.extend(nv.chunks_exact(2).map(|p| p[0]));
            out.chosen.extend(nv.chunks_exact(2).map(|p| p[1]));
            out.top_ids.extend(iv.iter().map(|&t| t as u32));
            out.top_logits.extend(vv);
            at += n;
        }
        Ok(())
    }

    /// The full-vocabulary logits of row `row` of the last prefill chunk, widened to f32 from the head's fp16: the head on that
    /// one row, the kernel [`BailingModel::prefill_chunk`] runs for a chunk's last row.
    pub fn chunk_row_logits(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        let h = self.cfg.hidden;
        if row >= self.prefill_rows {
            return Err(ModelError::Request(format!("row {row} of a chunk of at most {} rows", self.prefill_rows)));
        }
        let x = self.s.final_normed.subview(row * h * 2, h * 2);
        self.dev.lm_head.forward(&x, &mut self.s.logits, 1, Dtype::BF16, Dtype::F16, &mut self.s.ws, &self.stream)?;
        self.sync()?;
        let mut raw = vec![0u16; self.cfg.vocab];
        self.s.logits.download_range(0, &mut raw)?;
        Ok(raw.into_iter().map(|v| gb_exl3::f16::f16_to_f64(v) as f32).collect())
    }

    /// Row `row` of the head's logits of the last window (`window_candidates`), widened to f32: the values its top-k was cut from,
    /// read from the buffer the head wrote (never by running the head again: a decode window may have run `linear_prerot`, a different
    /// kernel from the one-row head). Valid until the next call that runs the head (`prefill_chunk`, `tap_candidates`, an MTP draft
    /// without the restricted head).
    pub fn window_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        if row >= ROWS {
            return Err(ModelError::Request(format!("logits row {row} of a window of at most {ROWS} rows")));
        }
        self.sync()?;
        crate::full_row::read_row(&self.s.logits, row, head_layout(&self.cfg))
            .map_err(|e| ModelError::Config(format!("logits row: {e}")))
    }

    /// Keep the head's row 0 (the row `prefill_chunk` and `tap_candidates` just wrote: the finished prompt's last row) for `slot`,
    /// on the host, when `slot` is watched (`HostRows::watch`); nothing at all happens otherwise.
    pub fn keep_head_row(&mut self, slot: usize) -> Result<(), ModelError> {
        self.head_rows
            .keep(slot, 0, &self.s.logits, 0, &self.stream)
            .map_err(|e| ModelError::Config(format!("head row: {e}")))?;
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------------ MTP drafter

    /// Where an `L72` absorb up to `limit` starts: the slot's `absorbed` count, raised to the oldest row whose tap the ring still holds
    /// (positions `limit - (CAP_TAPS - 1)..`). Rows below it cannot be absorbed (their taps are gone), so when the absorb has to skip any,
    /// the slot's [`MtpSlot::valid_from`] moves up to where the written entries start and draft attention is windowed to them
    /// ([`l72_window`]); an absorb that skips nothing leaves it alone.
    fn clamp_to_taps(&mut self, slot: usize, limit: usize) -> usize {
        let m = &mut self.mtp.as_mut().unwrap().slots[slot];
        let (start, valid_from) = absorb_start(m.absorbed, limit);
        if let Some(v) = valid_from {
            if m.valid_from != v {
                // the first draft call of a prompt past the ring (or of a hit whose cut the ring has left): say where the drafter's window starts
                eprintln!(
                    "rexl3 level=info event=ling31_draft_window slot={slot} valid_from={v} rows_without_entry={v} note=\"past {CAP_TAPS} tokens the L72 draft cache holds entries only from valid_from; draft attention is windowed to them; output tokens are verified by the trunk and do not change\""
                );
            }
            m.valid_from = v;
        }
        start
    }

    /// The `L72` attention window of a query at `pos` of `slot`: [`l72_window`] of the slot's [`MtpSlot::valid_from`].
    fn l72_window_of(&self, slot: usize, pos: usize) -> Option<(usize, i32)> {
        l72_window(self.mtp.as_ref()?.slots[slot].valid_from, pos)
    }

    /// Draft up to `max` tokens of the sequence `tokens` (all committed, ending with the last fed token) via `L72`.
    pub fn mtp_propose(&mut self, slot: usize, tokens: &[u32], max: usize) -> Result<Option<Vec<u32>>, ModelError> {
        if self.mtp.is_none() || tokens.is_empty() || max == 0 {
            return Ok(None);
        }
        let n = tokens.len();
        let h = self.cfg.hidden;
        // The L72 layer at row `p` takes the trunk hidden of token `p` and the embedding of token `p + 1`
        // to predict token `p + 2` (modeling_bailing_moe_v3.py: roll(input_ids, -1) feeds token p+1 at row p).
        // The last prompt row has no next-token embedding yet, so it joins the draft chain instead of the absorb.
        let limit = n.saturating_sub(1);
        if limit == 0 {
            return Ok(None);
        }
        let mut absorbed = self.clamp_to_taps(slot, limit);
        while absorbed < limit {
            let hi = (absorbed + self.prefill_rows).min(limit);
            self.mtp_absorb_range(slot, tokens, absorbed, hi)?;
            absorbed = hi;
            self.mtp.as_mut().unwrap().slots[slot].absorbed = absorbed;
        }
        if self.mtp.as_ref().unwrap().slots[slot].absorbed < limit {
            return Ok(None);
        }
        // when the head's GPU register is stale (a slot was begun/restored and nothing was absorbed since), regenerate it
        // from the last row so `d0` never runs on stale hidden
        if self.mtp.as_ref().unwrap().slots[slot].head_dirty {
            let p = limit - 1;
            let idx = p % CAP_TAPS;
            let row_bytes = h * 2;
            self.s
                .hidden
                .copy_from_at(0, &self.dev_taps[slot], idx * row_bytes, row_bytes, &self.stream)
                .map_err(|e| ModelError::Config(format!("taps d2d: {e}")))?;
            let ids = vec![tokens[limit] as i32];
            self.ensure_pages(slot, p)?;
            self.mtp_absorb(&ids, &[slot as i32], &[p as i32], 1)?;
        }
        // `head_in` is the L72 output of the last absorbed row; it is now fresh
        self.mtp.as_mut().unwrap().slots[slot].head_dirty = false;
        // draft 0 from the last absorbed row (row n-2 predicts the token after the prompt)
        let mut drafts = Vec::with_capacity(max);
        let (d0, margin0) = self.mtp_head()?;
        drafts.push(d0);
        let tune = self.mtp.as_ref().unwrap().tune;
        // zero-GPU-cost prompt lookup continuation: when the gram ending in `d0` occurred earlier in the context, reuse
        // the tokens that followed it while the head is confident (no `mtp_chain` calls at all). A high-confidence head
        // tries the 4-gram repeat before spending chain compute; a low-margin head falls back to the 4/3-gram lookup
        // entirely. The former 2-gram fallback is gone: nearly every frequent pair (`", the"`, `"\n    "`, `" = "`)
        // matches somewhere in context, and its stuffed continuations cost full trunk verify rounds for little acceptance.
        if margin0 >= tune.chain_gate[0] && margin0 >= tune.pld_margin {
            if let Some(cont) = self.pld_continuation(tokens, d0, max - drafts.len(), 4) {
                drafts.extend(cont);
                return Ok(Some(drafts));
            }
        }
        // confidence-gated chain: only spend `mtp_chain` on drafts the head is sure about (margin >= gate means
        // p(d0) >= ~90%+); low-margin steps stop, and a chained draft is only pushed when its own margin clears
        // `accept_gate` (verifying a near-uniform head output wastes a full trunk round).
        let mut pos = n - 1;
        // the chain runs from the absorbed head's row, whose L72 output is `head_in`; the chain's own previous-output
        // register is `chain_in`, so `head_in` stays the absorb output for the next propose
        self.s
            .chain_in
            .copy_from(&self.s.head_in, h * 2, &self.stream)
            .map_err(|e| ModelError::Config(format!("chain start copy: {e}")))?;
        let mut margin = margin0;
        while drafts.len() < max && pos < self.max_context {
            let gate = if drafts.len() == 1 { tune.chain_gate[0] } else { tune.chain_gate[1] };
            if margin < gate {
                break;
            }
            let prev_tok = drafts[drafts.len() - 1] as i32;
            self.ensure_pages(slot, pos)?;
            self.mtp_chain(slot, prev_tok, pos)?;
            // `mtp_chain` leaves the new L72 row in `chain_in`; the head scores `head_in`, so move the chain's
            // output over before reading the next draft (a D2D copy of one row).
            self.s
                .head_in
                .copy_from(&self.s.chain_in, h * 2, &self.stream)
                .map_err(|e| ModelError::Config(format!("chain head copy: {e}")))?;
            let (d, m) = self.mtp_head()?;
            if m < tune.accept_gate {
                break;
            }
            drafts.push(d);
            margin = m;
            pos += 1;
        }
        // low-margin fallback: 4/3-gram prompt-lookup continuation
        if margin0 < tune.chain_gate[0] && margin0 >= tune.pld_margin {
            if let Some(cont) = self.pld_continuation(tokens, d0, max - drafts.len(), 3) {
                drafts.extend(cont);
                return Ok(Some(drafts));
            }
        }
        Ok(Some(drafts))
    }

    /// Backward search over the last 4096 committed tokens for the most recent occurrence of the 4-gram (then 3-gram)
    /// `(tokens[n-3], tokens[n-2], tokens[n-1], d0)` / `(tokens[n-2], tokens[n-1], d0)` and the tokens that followed it
    /// (up to `max_add`, capped at 2, of them). A match means the model's `d0` repeats an earlier phrase/identifier/code
    /// line, so its continuation drafts are accepted at very high rate with zero GPU work. `min_gram` selects the shortest
    /// gram to try (4 for the high-confidence head path, 3 for the low-margin fallback). There is intentionally no
    /// 2-gram fallback: nearly every frequent pair occurs somewhere in the last 4096 tokens, so a 2-gram match carries
    /// almost no predictive signal and its stuffed continuations force the trunk to verify junk.
    fn pld_continuation(&self, tokens: &[u32], d0: u32, max_add: usize, min_gram: usize) -> Option<Vec<u32>> {
        if max_add == 0 || tokens.len() < 4 {
            return None;
        }
        let n = tokens.len();
        let lo = n.saturating_sub(4096 + 4);
        // 4-gram first (a longer match predicts the continuation better)
        if min_gram <= 4 && n >= 5 {
            let q = [tokens[n - 3], tokens[n - 2], tokens[n - 1], d0];
            let hi = n - 6;
            if lo <= hi {
                let mut m = hi;
                loop {
                    if tokens[m] == q[0] && tokens[m + 1] == q[1] && tokens[m + 2] == q[2] && tokens[m + 3] == q[3] {
                        let take = max_add.min(n - (m + 4)).min(2);
                        return Some(tokens[m + 4..m + 4 + take].to_vec());
                    }
                    if m == lo {
                        break;
                    }
                    m -= 1;
                }
            }
        }
        // 3-gram
        if min_gram <= 3 {
            let q = [tokens[n - 2], tokens[n - 1], d0];
            let hi = n - 4;
            if lo <= hi {
                let mut m = hi;
                loop {
                    if tokens[m] == q[0] && tokens[m + 1] == q[1] && tokens[m + 2] == q[2] {
                        let take = max_add.min(n - (m + 3)).min(2);
                        return Some(tokens[m + 3..m + 3 + take].to_vec());
                    }
                    if m == lo {
                        break;
                    }
                    m -= 1;
                }
            }
        }
        None
    }

    /// `argmax(lm_head(h))` over the single row `head_in` (already on the GPU), plus the top-1 vs top-2 logit margin:
    /// the row is ALREADY `final_layernorm`-ed (the reference runs `lm_head(mtp_hidden_states)` on the layer outputs,
    /// which end in `final_layernorm`), so no norm is applied here. When the restricted draft head is built, it scores only
    /// its kept columns (bit-identical to the full head's) and the chosen column is mapped back to the full-vocab token id.
    /// The top-2 runs on the GPU; only 8 + 8 bytes are downloaded.
    fn mtp_head(&mut self) -> Result<(u32, f32), ModelError> {
        let restricted = self.mtp.as_ref().is_some_and(|m| m.sub.is_some());
        if restricted {
            let Scratch { head_in, topk_ids, topk_vals, topk_ws, .. } = &mut self.s;
            let (st, stage) = (&self.stream, &mut self.stage);
            let m = self.mtp.as_mut().unwrap();
            let sh = m.sub.as_mut().unwrap();
            sh.w.forward_k2(head_in, &mut sh.logits, 1, Dtype::BF16, Dtype::F16, sh.k2, &mut sh.ws, st)?;
            gb_cuda::ling_kda_proj_fused::topk_f16(
                &sh.logits,
                1,
                sh.cols,
                sh.cols,
                2,
                &mut *topk_ids,
                &mut *topk_vals,
                &mut *topk_ws,
                st,
            )?;
            stage.sync(st).map_err(|e| ModelError::Config(format!("sync: {e}")))?;
            let mut ids = [0i32; 2];
            let mut vals = [0f32; 2];
            topk_ids.subview(0, 8).download(&mut ids).map_err(|e| ModelError::Config(format!("topk download: {e}")))?;
            topk_vals.subview(0, 8).download(&mut vals).map_err(|e| ModelError::Config(format!("topk download: {e}")))?;
            let col = ids[0] as usize;
            if col >= sh.cols || sh.map[col] as u32 >= self.cfg.vocab as u32 {
                return Err(ModelError::Request("MTP head produced a padding id".into()));
            }
            return Ok((sh.map[col] as u32, vals[0] - vals[1]));
        }
        self.dev.lm_head.forward(
            &self.s.head_in,
            &mut self.s.logits,
            1,
            Dtype::BF16,
            Dtype::F16,
            &mut self.s.ws,
            &self.stream,
        )?;
        gb_cuda::ling_kda_proj_fused::topk_f16(
            &self.s.logits,
            1,
            self.cfg.vocab,
            self.cfg.vocab,
            2,
            &mut self.s.topk_ids,
            &mut self.s.topk_vals,
            &mut self.s.topk_ws,
            &self.stream,
        )?;
        self.sync()?;
        let mut ids = [0i32; 2];
        let mut vals = [0f32; 2];
        self.s.topk_ids.subview(0, 8).download(&mut ids).map_err(|e| ModelError::Config(format!("topk download: {e}")))?;
        self.s.topk_vals.subview(0, 8).download(&mut vals).map_err(|e| ModelError::Config(format!("topk download: {e}")))?;
        let best = ids[0] as u32;
        if best >= self.cfg.vocab as u32 {
            return Err(ModelError::Request("MTP head produced a padding id".into()));
        }
        Ok((best, vals[0] - vals[1]))
    }

    /// The embeddings of `ids` into `e_next` (the L72 layer's `e` input): gathered on the host from a table read in place, by the kernel
    /// from a device copy of it (which needs the ids on the device first).
    fn embed_next(&mut self, ids: &[i32]) -> Result<(), ModelError> {
        if self.embed_in_place {
            return embed_rows_in_place(
                &mut self.stage,
                &mut self.embed_host,
                &mut self.embed_cache,
                &self.embed_dev,
                self.cfg.vocab,
                self.cfg.hidden,
                ids,
                &mut self.s.e_next,
                &self.stream,
            );
        }
        put(&mut self.stage, &mut self.s.ids, ids, &self.stream, "ids")?;
        unsafe {
            glue::embed(
                self.embed_dev.ptr().cast_const(),
                self.s.ids.ptr().cast_const(),
                self.s.e_next.ptr(),
                ids.len(),
                self.cfg.hidden,
                self.cfg.vocab,
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// Run `L72` over `rows` absorbed rows whose trunk hidden rows are already in `self.s.hidden` (the caller copied them
    /// from the tap ring): `ids` (tokens), positions `pos`. The last row's L72 output is left on the GPU in `head_in`
    /// (no download, no sync).
    fn mtp_absorb(&mut self, ids: &[i32], slots: &[i32], pos: &[i32], rows: usize) -> Result<(), ModelError> {
        let h = self.cfg.hidden;
        self.embed_next(ids)?;
        self.stage
            .upload(&mut self.s.row_slot, slots, &self.stream)
            .map_err(|e| ModelError::Config(format!("slots upload: {e}")))?;
        self.stage.upload(&mut self.s.row_pos, pos, &self.stream).map_err(|e| ModelError::Config(format!("pos upload: {e}")))?;
        // the rows are the prompt's: a multimodal slot's rows take their own (T, H, W) (`set_mm_rope3`), so an image's rows keep
        // their H and W and the text rows before or between images are not shifted by the prompt's whole delta
        let rope3 = self.rope3_for(pos, slots);
        self.stage_rope_rows(pos, slots, rope3.as_deref())?;
        let window = self.l72_window_of(slots[0] as usize, pos[rows - 1] as usize);
        self.mtp_layer_forward(rows, Tail::Last, window)?;
        let last = self.s.hidden.subview((rows - 1) * h * 2, h * 2);
        self.s.head_in.copy_from(&last, h * 2, &self.stream).map_err(|e| ModelError::Config(format!("head copy: {e}")))?;
        Ok(())
    }

    /// Absorb the L72 rows `lo..hi` of `tokens` (row `p` takes token `p + 1`'s embedding and position `p`'s trunk tap),
    /// copying the taps straight from the device ring into `hidden` (D2D; no host round-trip), leaving the last row's
    /// output in `head_in`. Up to `self.prefill_rows` rows run per chunk; the absorb is row-invariant (every kernel on
    /// the L72 path is), so the chunk size never changes the resulting bits. Prefix rows past the chunk's last one run
    /// only the KV half of the block (`Tail::KvOnly`): their L72 outputs are never read.
    fn mtp_absorb_range(&mut self, slot: usize, tokens: &[u32], lo: usize, hi: usize) -> Result<(), ModelError> {
        let rows = hi - lo;
        if rows == 0 {
            return Ok(());
        }
        let mut ids = Vec::with_capacity(rows);
        let pos_v: Vec<i32> = (lo..hi).map(|p| p as i32).collect();
        for p in lo..hi {
            ids.push(tokens[p + 1] as i32);
        }
        // the tap ring wraps at `CAP_TAPS`: one contiguous D2D copy, or two across the wrap
        let row_bytes = self.cfg.hidden * 2;
        let start = lo % CAP_TAPS;
        if start + rows <= CAP_TAPS {
            self.s
                .hidden
                .copy_from_at(0, &self.dev_taps[slot], start * row_bytes, rows * row_bytes, &self.stream)
                .map_err(|e| ModelError::Config(format!("taps d2d: {e}")))?;
        } else {
            let first = CAP_TAPS - start;
            self.s
                .hidden
                .copy_from_at(0, &self.dev_taps[slot], start * row_bytes, first * row_bytes, &self.stream)
                .map_err(|e| ModelError::Config(format!("taps d2d: {e}")))?;
            self.s
                .hidden
                .copy_from_at(first * row_bytes, &self.dev_taps[slot], 0, (rows - first) * row_bytes, &self.stream)
                .map_err(|e| ModelError::Config(format!("taps d2d: {e}")))?;
        }
        self.ensure_pages(slot, hi - 1)?;
        let slot_v = vec![slot as i32; rows];
        self.mtp_absorb(&ids, &slot_v, &pos_v, rows)?;
        Ok(())
    }

    /// Pre-absorb the MTP drafter's L72 rows of `tokens` up to `tokens.len().saturating_sub(1)` (the last row joins the
    /// draft chain, never the absorb). Unlike `mtp_propose`, no draft chain runs: this only leaves the drafter ready to
    /// propose with every L72 MLA KV page `0..limit` populated, `slots[slot].absorbed = limit` and `head_dirty = false`
    /// (`head_in` holds the last absorbed row's output). The prefix cache calls this right before a snapshot cut, so the
    /// saved MTP state already contains the absorbed L72 pages and a warm hit only re-absorbs the tiny tail (or just
    /// re-generates `head_in`), instead of re-absorbing the whole prompt.
    pub fn mtp_absorb_up_to(&mut self, slot: usize, tokens: &[u32]) -> Result<(), ModelError> {
        if self.mtp.is_none() || tokens.len() < 2 {
            return Ok(());
        }
        let limit = tokens.len() - 1;
        let mut absorbed = self.clamp_to_taps(slot, limit);
        while absorbed < limit {
            let hi = (absorbed + self.prefill_rows).min(limit);
            self.mtp_absorb_range(slot, tokens, absorbed, hi)?;
            // Absorb chunks use the same HostStage as prefill; release their uploads before the next chunk.
            self.sync()?;
            absorbed = hi;
            self.mtp.as_mut().unwrap().slots[slot].absorbed = absorbed;
        }
        self.mtp.as_mut().unwrap().slots[slot].head_dirty = false;
        Ok(())
    }

    /// One `L72` chain row: the token `tok`'s embedding (gathered on the device from `embed_dev`) and the previous chain
    /// row's L72 output (`chain_in`, still on the GPU) at `pos`.
    fn mtp_chain(&mut self, slot: usize, tok: i32, pos: usize) -> Result<(), ModelError> {
        let h = self.cfg.hidden;
        self.embed_next(&[tok])?;
        let mut row0 = self.s.hidden.subview(0, h * 2);
        row0.copy_from(&self.s.chain_in, h * 2, &self.stream).map_err(|e| ModelError::Config(format!("prev copy: {e}")))?;
        self.stage
            .upload(&mut self.s.row_slot, &[slot as i32], &self.stream)
            .map_err(|e| ModelError::Config(format!("slots upload: {e}")))?;
        self.stage
            .upload(&mut self.s.row_pos, &[pos as i32], &self.stream)
            .map_err(|e| ModelError::Config(format!("pos upload: {e}")))?;
        // one generated row, always past the prompt's last image: its triple is the slot's delta on all three axes (an image row
        // is never generated), written out so the drafter is not silently reading the 1-D fallback
        let d = *self.rope_delta.get(slot).unwrap_or(&0);
        let at = pos as i32 + d;
        self.stage_rope_rows(&[pos as i32], &[slot as i32], Some(&[at, at, at]))?;
        let window = self.l72_window_of(slot, pos);
        self.mtp_layer_forward(1, Tail::All, window)?;
        let out = self.s.hidden.subview(0, h * 2);
        self.s.chain_in.copy_from(&out, h * 2, &self.stream).map_err(|e| ModelError::Config(format!("chain copy: {e}")))?;
        Ok(())
    }

    /// The `L72` block over `rows` rows whose ids/positions are already in the scratch (`hidden` holds the trunk hidden rows,
    /// `e_next` the token embeddings): `h_mtp = eh_proj(cat(enorm(e), hnorm(h)))`, then the decoder block. `tail` says how
    /// many rows run past the KV cache write (`Tail::Last` is the absorb; `Tail::All` a single chain row).
    fn mtp_layer_forward(&mut self, rows: usize, tail: Tail, window: Option<(usize, i32)>) -> Result<(), ModelError> {
        let mtp = self.dev.mtp.as_ref().ok_or_else(|| ModelError::Config("no MTP layer".into()))?;
        let h = self.cfg.hidden;
        let st = &self.stream;
        unsafe {
            glue::rmsnorm(self.s.e_next.ptr(), mtp.enorm.ptr(), self.s.norm.ptr(), rows, h, RMS_EPS, st)?;
            glue::rmsnorm(self.s.hidden.ptr(), mtp.hnorm.ptr(), self.s.final_normed.ptr(), rows, h, RMS_EPS, st)?;
        }
        // y = cat(enorm(e_next), hnorm(h_trunk)) @ eh_proj^T in one fused bf16 kernel (no f16 staging, no round-trips)
        let mut y = self.s.hidden.subview(0, rows * h * 2);
        ling_mla_attn::eh_proj_cat_bf16(&self.s.norm, &self.s.final_normed, &mtp.eh_proj, &mut y, rows, h, st)
            .map_err(|e| ModelError::Config(format!("eh_proj: {e}")))?;
        // the multi-row absorb (prefill-class) runs the MoE pass `fmoe::prefill`; single-row chain steps stay on `forward`.
        // Only the final row's MoE ever runs (a single decode-path call), whatever the chunk's width
        // Multi-row absorbs are prefill-class even though only their last row runs the Q/attention/MoE tail. Sending
        // Tail::Last down the decode path overflows the 64-row decode workspace as soon as a prompt needs an absorb chunk.
        self.layer_block_forward(true, rows > 1, rows, tail, window)?;
        // BailingMoeV3MTPLayer.forward ends with `hidden_states = self.final_layernorm(hidden_states)`
        // (modeling_bailing_moe_v3.py: the absorb/chain outputs are final-normed, the head runs lm_head on them
        // directly, and the next chain step feeds the normed output through hnorm again). Apply it on the rows that ran
        // the block's tail (one row for an absorb: its prefix rows never produced an output).
        let mtp = self.dev.mtp.as_ref().ok_or_else(|| ModelError::Config("no MTP layer".into()))?;
        let normed = match tail {
            Tail::All => rows,
            Tail::Last => 1,
        };
        let off = (rows - normed) * h * 2;
        unsafe {
            glue::rmsnorm(
                self.s.hidden.ptr_at(off),
                mtp.final_layernorm.ptr(),
                self.s.hidden.ptr_at(off),
                normed,
                h,
                RMS_EPS,
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// One decoder block (mixer + ffn) over the rows already in `hidden` (bf16). `mtp` selects the L72 layer; `prefill`
    /// runs the MoE pass `fmoe::prefill` (up to `self.prefill_rows` rows, `moe_pws`) instead of `fmoe::forward`
    /// (`moe_ws`). `tail` restricts the Q/attention/MoE half to the last row (`Tail::Last`): every row still runs
    /// `input_layernorm`, `kv_a`, the latent norm + RoPE and the KV cache write, and only the last row's L72 output is
    /// produced (row-invariance makes that the same bits as the full block on that row).
    fn layer_block_forward(
        &mut self,
        mtp: bool,
        prefill: bool,
        rows: usize,
        tail: Tail,
        window: Option<(usize, i32)>,
    ) -> Result<(), ModelError> {
        let layer = if mtp {
            &self.dev.mtp.as_ref().ok_or_else(|| ModelError::Config("no MTP layer".into()))?.layer
        } else {
            &self.dev.layers[0]
        };
        let st = &self.stream;
        let cfg = self.cfg.clone();
        let h = cfg.hidden;
        let eps = cfg.rms_eps as f32;
        let p1_dense = self.mla_contract == PrefillContract::P1;
        unsafe {
            glue::rmsnorm(self.s.hidden.ptr(), layer.input_norm.ptr(), self.s.norm.ptr(), rows, h, eps, st)?;
        }
        match &layer.mixer {
            MixerDevice::Mla(ml) => {
                let ord = self.mtp_mla_ord;
                // the KV half: every absorbed row writes its cache entry, and that is all a prompt prefix row needs.
                // `Tail::Last` runs the pinned prefill GEMM at the chunk's width (the row's bits do not depend on the
                // call width, so this is the same value the full block computed).
                if prefill && !p1_dense {
                    ml.kv_a
                        .forward_prefill_auto(
                            &self.s.norm,
                            &mut self.s.kv,
                            rows,
                            Dtype::BF16,
                            Dtype::BF16,
                            &mut self.s.prefill_ws,
                            st,
                        )
                        .map_err(|e| ModelError::Config(format!("L72 kv_a prefill m={rows}: {e}")))?;
                } else {
                    ml.kv_a.forward(&self.s.norm, &mut self.s.kv, rows, Dtype::BF16, Dtype::BF16, &mut self.s.ws, st)?;
                }
                let ri = self.row_index(rows);
                let rope_views = self.rope_rows_view(0, rows);
                let rope = rope_views.as_ref().map(|(c, s)| mla_gated::RowRope { cos: c, sin: s, stride: ROPE_STRIDE });
                mla_gated::kv_prep_rope(
                    &self.s.kv,
                    &ml.kv_a_norm,
                    &self.cos,
                    &self.sin,
                    rope,
                    &ri,
                    &self.table,
                    &mut self.mla_caches[ord],
                    rows,
                    st,
                )
                .map_err(|e| ModelError::Config(format!("L72 kv_prep m={rows}: {e}")))?;
                let t = match tail {
                    Tail::All => rows,
                    Tail::Last => 1,
                };
                // the Q/attention/residual half: only the rows whose L72 output is read (one for an absorb), addressed
                // by sub-views of the row-strided buffers at the last `t` rows — the row-invariant kernels give these
                // rows the same bits as a whole-block call would
                let off = |row_elems: usize| (rows - t) * row_elems;
                let q_elems = cfg.mla.heads * cfg.mla.qk_head_dim();
                if let MlaQ::Direct { q_proj } = &ml.q {
                    // the Direct query over the last `t` rows: q = q_proj(norm), written at the same offset the LoRA q_b writes
                    if prefill && !p1_dense {
                        q_proj
                            .forward_prefill_auto(
                                &self.s.norm.subview(off(h * 2), t * h * 2),
                                &mut self.s.q.subview(off(q_elems * 2), t * q_elems * 2),
                                t,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.prefill_ws,
                                st,
                            )
                            .map_err(|e| ModelError::Config(format!("L72 q_proj prefill m={t}: {e}")))?;
                    } else {
                        q_proj.forward(
                            &self.s.norm.subview(off(h * 2), t * h * 2),
                            &mut self.s.q.subview(off(q_elems * 2), t * q_elems * 2),
                            t,
                            Dtype::BF16,
                            Dtype::BF16,
                            &mut self.s.ws,
                            st,
                        )?;
                    }
                } else {
                    if prefill && !p1_dense {
                        ml.lora()
                            .0
                            .forward_prefill_auto(
                                &self.s.norm.subview(off(h * 2), t * h * 2),
                                &mut self.s.q_a.subview(off(lora_rank(&cfg) * 2), t * lora_rank(&cfg) * 2),
                                t,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut self.s.prefill_ws,
                                st,
                            )
                            .map_err(|e| ModelError::Config(format!("L72 q_a prefill m={t}: {e}")))?;
                    } else {
                        ml.lora().0.forward(
                            &self.s.norm.subview(off(h * 2), t * h * 2),
                            &mut self.s.q_a.subview(off(lora_rank(&cfg) * 2), t * lora_rank(&cfg) * 2),
                            t,
                            Dtype::BF16,
                            Dtype::BF16,
                            &mut self.s.ws,
                            st,
                        )?;
                    }
                    let mut qa = self.s.q_a.subview(off(lora_rank(&cfg) * 2), t * lora_rank(&cfg) * 2);
                    let q_elems = cfg.mla.heads * cfg.mla.qk_head_dim();
                    if prefill && !p1_dense {
                        // P2: rmsnorm(q_a in place) + rotate by q_b.suh into prefill_ws in ONE launch
                        // (rmsnorm_rot_in runs the exact glue::rmsnorm and gb_glm_p2_rotate math), then the P2
                        // GEMM on the rotated input (bit-identical per element to the separate launches)
                        let qa_in = qa.subview(0, t * lora_rank(&cfg) * 2);
                        let mut qa_out = qa.subview(0, t * lora_rank(&cfg) * 2);
                        let mut qb_xh = self.s.prefill_ws.subview(0, t * ml.lora().2.k * 2);
                        if gb_cuda::ling_kda_proj_fused::rmsnorm_rot_in(
                            &qa_in,
                            ml.lora().1,
                            &mut qa_out,
                            &ml.lora().2.suh,
                            &mut qb_xh,
                            t,
                            ml.lora().2.k,
                            eps,
                            st,
                        )
                        .is_ok()
                        {
                            gb_cuda::ling_kda_proj_fused::ling_p2_gemm_prerot(
                                &qb_xh,
                                &mut self.s.q.subview(off(q_elems * 2), t * q_elems * 2),
                                t,
                                Dtype::BF16,
                                ml.lora().2.k,
                                ml.lora().2.n,
                                ml.lora().2.k2,
                                ml.lora().2.codebook,
                                &ml.lora().2.trellis,
                                &ml.lora().2.svh,
                                st,
                            )
                            .map_err(|e| ModelError::Config(format!("L72 q_b prefill m={t}: {e}")))?;
                        } else {
                            unsafe { glue::rmsnorm(qa.ptr(), ml.lora().1.ptr(), qa.ptr(), t, lora_rank(&cfg), eps, st)? };
                            ml.lora()
                                .2
                                .forward_prefill_auto(
                                    &qa,
                                    &mut self.s.q.subview(off(q_elems * 2), t * q_elems * 2),
                                    t,
                                    Dtype::BF16,
                                    Dtype::BF16,
                                    &mut self.s.prefill_ws,
                                    st,
                                )
                                .map_err(|e| ModelError::Config(format!("L72 q_b prefill m={t}: {e}")))?;
                        }
                    } else if (cfg.variant == Variant::Vl || matches!(ml.lora().2.k2, 7 | 10))
                        && gb_cuda::ling_kda_proj_fused::rmsnorm_linear_bf16(
                            &mut qa,
                            ml.lora().1,
                            &ml.lora().2.trellis,
                            &ml.lora().2.suh,
                            &ml.lora().2.svh,
                            &mut self.s.q.subview(off(q_elems * 2), t * q_elems * 2),
                            t,
                            ml.lora().2.k,
                            ml.lora().2.n,
                            ml.lora().2.k2,
                            ml.lora().2.codebook as i32,
                            eps,
                            &mut self.s.ws,
                            st,
                        )
                        .is_err()
                    {
                        // the fused rmsnorm + q_b projection does not cover this shape: separate launches
                        unsafe { glue::rmsnorm(qa.ptr(), ml.lora().1.ptr(), qa.ptr(), t, lora_rank(&cfg), eps, st)? };
                        ml.lora().2.forward(
                            &qa,
                            &mut self.s.q.subview(off(q_elems * 2), t * q_elems * 2),
                            t,
                            Dtype::BF16,
                            Dtype::BF16,
                            &mut self.s.ws,
                            st,
                        )?;
                    }
                }
                let q = self.s.q.subview(off(q_elems * 2), t * q_elems * 2);
                let x = self.s.norm.subview(off(h * 2), t * h * 2);
                let ri = self.tail_row_index(rows, t);
                // the rope rows of the tail: the last `t` rows of the staged batch (a VL pack's row tables; see `rope_rows_view`)
                let tail_views = self.rope_rows_view(rows - t, t);
                let tail_rope = tail_views.as_ref().map(|(c, s)| mla_gated::RowRope { cos: c, sin: s, stride: ROPE_STRIDE });
                // The attention's key range. The query's rope was applied with its absolute position (`ri`); the keys carry theirs from
                // their write, so a window that starts at page `first_block` is the same attention over fewer keys: logical page 0 is
                // that page, and the row's position counts from there (kept in the first word of `seq_start`, which the next trunk batch
                // overwrites). Only a window of one query row is supported: that is every L72 attention (the chain row, an absorb's last).
                let (first_block, win_ri) = match window {
                    Some((first_block, vpos)) => {
                        assert_eq!(t, 1, "an L72 window is for a single query row");
                        let mut p = self.s.seq_start.subview(0, 4);
                        put(&mut self.stage, &mut p, &[vpos], st, "L72 window position")?;
                        (first_block, Some(RowIndex { slot: ri.slot.subview(0, 4), pos: p, rows: 1 }))
                    }
                    None => (0, None),
                };
                let attn_ri = win_ri.as_ref().unwrap_or(&ri);
                match self.mla_contract {
                    PrefillContract::P1 => {
                        mla_gated::q_prep_rope(
                            &q,
                            &ml.w,
                            &self.cos,
                            &self.sin,
                            tail_rope,
                            &ri,
                            &mut self.s.q_lat,
                            &mut self.s.q_rot,
                            t,
                            st,
                        )
                        .map_err(|e| ModelError::Config(format!("L72 q_prep m={t}: {e}")))?;
                        mla_gated::attend_from(
                            &self.s.q_lat,
                            &self.s.q_rot,
                            &self.mla_caches[ord],
                            &self.table,
                            first_block,
                            attn_ri,
                            &mut self.s.o_lat,
                            t,
                            self.cfg.mla.heads,
                            st,
                        )
                        .map_err(|e| ModelError::Config(format!("L72 attend m={t}: {e}")))?;
                        mla_gated::expand(&self.s.o_lat, &ml.w, &mut self.s.mla_out, t, st)
                            .map_err(|e| ModelError::Config(format!("L72 expand m={t}: {e}")))?;
                        mla_gated::gate_apply(&x, &ml.w, &self.s.mla_out, &mut self.s.gated, t, st)
                            .map_err(|e| ModelError::Config(format!("L72 gate m={t}: {e}")))?;
                    }
                    PrefillContract::P2 => {
                        // tensor-core L72: absorb + rope as separate launches, then the paired prefill
                        // attention (row-invariant, so blocks/verify/decode all use it), then the fused
                        // expand + output gate — the same P2 kernels the trunk uses under `mla_attention_rows`
                        ling_mla_attn::absorb(&q, &ml.w, &mut self.s.q_lat, t, st)
                            .map_err(|e| ModelError::Config(format!("L72 absorb tc m={t}: {e}")))?;
                        mla_gated::q_rope_only_rope(
                            &q,
                            &self.cos,
                            &self.sin,
                            tail_rope,
                            &ri,
                            &mut self.s.q_rot,
                            t,
                            self.cfg.mla.heads,
                            st,
                        )
                        .map_err(|e| ModelError::Config(format!("L72 q_rope_only m={t}: {e}")))?;
                        if prefill && t >= 2 {
                            // a prompt-row call: never windowed (an L72 window is for a single query row), so `first_block` is 0 here
                            ling_mla_attn::attend_from(
                                &self.s.q_lat,
                                &self.s.q_rot,
                                &self.mla_caches[ord],
                                &self.table,
                                first_block,
                                attn_ri,
                                &mut self.s.o_lat,
                                t,
                                true,
                                self.cfg.mla.heads,
                                st,
                            )
                        } else {
                            // a one-row call (a chain step, or the last row of an absorb): the decode kernel, split over the keys of the window
                            ling_mla_attn::attend_split_from(
                                &self.s.q_lat,
                                &self.s.q_rot,
                                &self.mla_caches[ord],
                                &self.table,
                                first_block,
                                attn_ri,
                                &mut self.s.o_lat,
                                &mut self.s.attn_ws,
                                t,
                                self.cfg.mla.heads,
                                st,
                            )
                        }
                        .map_err(|e| ModelError::Config(format!("L72 attend tc m={t}: {e}")))?;
                        ling_mla_attn::expand_gated(&self.s.o_lat, &x, &ml.w, &mut self.s.gated, t, None, None, st)
                            .map_err(|e| ModelError::Config(format!("L72 expand_gated tc m={t}: {e}")))?;
                    }
                }
                if prefill && !p1_dense {
                    ml.dense.forward_prefill_auto(
                        &self.s.gated,
                        &mut self.s.a,
                        t,
                        Dtype::BF16,
                        Dtype::BF16,
                        &mut self.s.prefill_ws,
                        st,
                    )?;
                    let hid = self.s.hidden.subview(off(h * 2), t * h * 2);
                    let nrm = self.s.norm.subview(off(h * 2), t * h * 2);
                    unsafe {
                        glue::add_rmsnorm(
                            hid.ptr().cast_const(),
                            self.s.a.ptr().cast_const(),
                            layer.post_norm.ptr().cast_const(),
                            hid.ptr(),
                            nrm.ptr(),
                            t,
                            h,
                            eps,
                            st,
                        )?;
                    }
                } else if prefill {
                    // P1 dense prefill: t may exceed the decode ROWS, so keep the original projector
                    // + residual add + post-norm (the fused kernel is for decode/verify windows only)
                    ml.dense.forward(&self.s.gated, &mut self.s.a, t, Dtype::BF16, Dtype::BF16, &mut self.s.ws, st)?;
                    let hid = self.s.hidden.subview(off(h * 2), t * h * 2);
                    let nrm = self.s.norm.subview(off(h * 2), t * h * 2);
                    unsafe {
                        glue::add_rmsnorm(
                            hid.ptr().cast_const(),
                            self.s.a.ptr().cast_const(),
                            layer.post_norm.ptr().cast_const(),
                            hid.ptr(),
                            nrm.ptr(),
                            t,
                            h,
                            eps,
                            st,
                        )?;
                    }
                } else {
                    // fused L72 dense decode projection + residual add + post-norm in one launch per stage
                    // (bit-identical per element to ml.dense.forward + glue::add_rmsnorm; ling_kda_proj_fused)
                    let hid = self.s.hidden.subview(off(h * 2), t * h * 2);
                    let _nrm = self.s.norm.subview(off(h * 2), t * h * 2);
                    let mut hid_out = self.s.hidden.subview(off(h * 2), t * h * 2);
                    let mut nrm_out = self.s.norm.subview(off(h * 2), t * h * 2);
                    let lin_cnt = self.s.prerot_ws.subview(3 * ROWS * h * 2 + 512, 132);
                    gb_cuda::ling_kda_proj_fused::linear_add_rmsnorm(
                        &self.s.gated,
                        Dtype::BF16,
                        &ml.dense.trellis,
                        &ml.dense.suh,
                        &ml.dense.svh,
                        &hid,
                        &layer.post_norm,
                        &mut hid_out,
                        &mut nrm_out,
                        t,
                        ml.dense.k,
                        ml.dense.n,
                        ml.dense.k2,
                        ml.dense.codebook as i32,
                        h,
                        eps,
                        &mut self.s.ws,
                        false,
                        &gb_cuda::ling_kda_proj_fused::Prerot::default(),
                        Some(&lin_cnt),
                        st,
                    )?;
                }
            }
            MixerDevice::Kda(_) => return Err(ModelError::Config("L72 cannot be KDA".into())),
        }
        // the MoE runs on the same rows the mixer's tail produced (the whole call, or the last row for an absorb)
        let t = match tail {
            Tail::All => rows,
            Tail::Last => 1,
        };
        let off = (rows - t) * h * 2;
        match &layer.ffn {
            FfnDevice::Moe(moe) => {
                let router = &moe.router;
                let x = self.s.norm.subview(off, t * h * 2);
                let mut y = self.s.moe_logits.subview(0, t * cfg.ffn.routed_experts * 4);
                let shape = fmoe::Shape {
                    t,
                    ne: cfg.ffn.routed_experts,
                    top_k: cfg.ffn.experts_per_token,
                    h,
                    i: cfg.ffn.moe_intermediate,
                    kc: alloc::moe_kc(cfg.hidden),
                    max_tokens: if prefill { self.prefill_rows } else { ROWS },
                };
                let gr = Some(fmoe::GroupRoute {
                    expert_bias: Some(&moe.expert_bias),
                    n_group: cfg.ffn.n_group,
                    topk_group: cfg.ffn.topk_group,
                    scale: cfg.ffn.routed_scaling_factor as f32,
                });
                let mtp_lid = mtp_swiglu_layer(&cfg);
                let limits =
                    fmoe::SwigluLimit { routed: cfg.routed_swiglu_limit(mtp_lid), shared: cfg.shared_swiglu_limit(mtp_lid) };
                if prefill {
                    // the MTP layer keeps the scalar router at every row count, so its logits do not depend on how many rows share the call
                    gb_cuda::ling_kda_proj_fused::bf16_linear_f32(&x, router, &mut y, t, h, cfg.ffn.routed_experts, &self.stream)
                        .map_err(|e| ModelError::Config(format!("moe router L72 m={t}: {e}")))?;
                    // the fused prefill MoE (scan+scatter fusion; no norm epilogue — the FFN residual is a plain add
                    // followed by `final_layernorm` in place, which cannot fuse with an add). Fall back to the
                    // separate launches when the fused path is unavailable.
                    match ling_fmoe::prefill_with_epilogue(
                        &x,
                        &self.s.moe_logits,
                        fmoe::LogitsDtype::F32,
                        Some(&self.s.moe_shared_gate),
                        &moe.tables(),
                        &mut self.s.moe_out,
                        shape,
                        gr,
                        limits,
                        cfg.post_silu_swiglu_clamp,
                        &mut self.s.moe_pws,
                        st,
                        None,
                    ) {
                        Ok(()) => {}
                        Err(e) if cfg.post_silu_swiglu_clamp => {
                            return Err(ModelError::Config(format!("ling prefill MoE (post-SiLU): {e:?}")));
                        }
                        Err(e) => {
                            let ws_need =
                                fmoe::prefill_workspace_bytes(shape.max_tokens, shape.top_k, shape.ne, shape.h, shape.i);
                            if self.s.moe_pws.bytes() < ws_need {
                                return Err(ModelError::Config(format!(
                                    "ling prefill MoE fallback needs {ws_need} B of workspace, have {}: {e:?}",
                                    self.s.moe_pws.bytes()
                                )));
                            }
                            fmoe::prefill(
                                &x,
                                &self.s.moe_logits,
                                fmoe::LogitsDtype::F32,
                                &self.s.moe_shared_gate,
                                &moe.tables(),
                                &mut self.s.moe_out,
                                shape,
                                gr,
                                limits,
                                &mut self.s.moe_pws,
                                st,
                            )?;
                        }
                    }
                } else {
                    ling_fmoe::forward_with_router(
                        &x,
                        router,
                        &mut y,
                        fmoe::LogitsDtype::F32,
                        &self.s.moe_shared_gate,
                        &moe.tables(),
                        &mut self.s.moe_out,
                        shape,
                        gr,
                        limits,
                        cfg.post_silu_swiglu_clamp,
                        &mut self.s.moe_ws,
                        st,
                        None,
                    )?;
                }
                // the FFN residual is a plain add: the next op is `final_layernorm` in place on `hidden` (`mtp_layer_forward`),
                // which cannot fuse with an add (its input and output are the same buffer)
                let hid = self.s.hidden.subview(off, t * h * 2);
                unsafe { glue::add(hid.ptr(), self.s.moe_out.ptr(), hid.ptr(), t * h, st)? };
            }
            FfnDevice::Dense(_) => return Err(ModelError::Config("L72 must be MoE".into())),
        }
        Ok(())
    }
}

/// Whether a refused `Graph::begin` must stop the process: only a sticky device fault does. The capture's own refusals (the 900-series)
/// and the other non-sticky codes run the window eagerly, as the finish path does (`CaptureError::fatal`). `CudaError::is_fatal` is
/// wrong here: it fails closed on every code outside its retryable list, so it would call a 900-series refusal fatal.
pub fn begin_refusal_is_fatal(e: &gb_cuda::CudaError) -> bool {
    is_sticky(e.0)
}

#[cfg(test)]
mod l72_window_tests {
    use super::*;

    /// The flat Ling-3.1 pack keeps the pre-#513 KDA dispatch: its fused qkv/f/g triple, f/g pair and single kernels are the
    /// widths main instantiated, so no Ling-3.2 entry or guard can move its numerics. (The `contract=p2` prefill runs the LP3 GEMM
    /// and never touches these tables; the decode/verify windows and a `p1` prefill do.)
    #[test]
    fn the_flat_pack_keeps_the_pre_513_kda_dispatch() {
        let flat =
            BailingConfig::from_json(&serde_json::from_str(include_str!("../../../../../testdata/ling31/config.json")).unwrap())
                .unwrap();
        let vl = BailingConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/ling32_air/config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(flat.variant, Variant::Flat);
        assert_eq!(vl.variant, Variant::Vl);
        // the shipped flat pack's widths: the pre-#513 triple entries, refused for nothing main ran
        for (q, f) in [(7, 6), (6, 6), (7, 7)] {
            assert!(gb_cuda::ling_kda_proj_fused::triple_supported_flat(q, f, 2), "({q},{f}) is a main entry");
            assert!(gb_cuda::ling_kda_proj_fused::triple_supported(q, f, f, 2));
        }
        // the Ling-3.2 widths are additions the flat pack never reads
        for (q, f) in [(10, 10), (12, 10), (12, 12)] {
            assert!(gb_cuda::ling_kda_proj_fused::triple_supported(q, f, f, 2), "({q},{f}) is a Ling-3.2 entry");
            assert!(!gb_cuda::ling_kda_proj_fused::triple_supported_flat(q, f, 2), "and not a flat one");
        }
        assert!(!gb_cuda::ling_kda_proj_fused::pair_supported_flat(12, 2));
        assert!(!gb_cuda::ling_kda_proj_fused::single_supported_flat(16, 2));
        // the two clamp forms, which is also the pack split the guards use
        assert!(!flat.post_silu_swiglu_clamp && vl.post_silu_swiglu_clamp);
    }

    #[test]
    fn an_absorb_that_skips_no_row_leaves_the_window_alone() {
        // a short prompt: every row of it is in the ring
        assert_eq!(absorb_start(0, 5_000), (0, None));
        assert_eq!(absorb_start(0, CAP_TAPS - 1), (0, None), "8,191 rows are exactly the ring");
        // a draft call after decode: the backlog is newer than the ring's oldest row
        assert_eq!(absorb_start(20_000, 20_050), (20_000, None));
        // `absorbed` past the limit (a stale count after a rollback) is clamped, not trusted
        assert_eq!(absorb_start(9_000, 8_000), (8_000, None));
    }

    #[test]
    fn a_prompt_past_the_ring_starts_its_entries_at_the_oldest_tapped_row() {
        // 9,000 rows, nothing absorbed: the first 809 have no tap, so no entry; the entries are 809..9,000
        assert_eq!(absorb_start(0, 9_000), (9_000 - (CAP_TAPS - 1), Some(9_000 - (CAP_TAPS - 1))));
        assert_eq!(absorb_start(0, 9_000).0, 809);
        // 30K prompt
        assert_eq!(absorb_start(0, 30_000), (21_809, Some(21_809)));
        // a prefix hit at 4,096 (absorbed 4,095) and a 30K prompt: the run 4,095.. is broken, the window moves up to the ring's start
        assert_eq!(absorb_start(4_095, 30_000), (21_809, Some(21_809)));
        // a hit close enough that the ring still holds the cut: contiguous, nothing skipped
        assert_eq!(absorb_start(25_000, 30_000), (25_000, None));
        // the ring boundary itself: absorbed == first tapped row skips nothing
        assert_eq!(absorb_start(21_809, 30_000), (21_809, None));
    }

    #[test]
    fn the_draft_window_starts_on_a_page_of_written_entries() {
        let page = mla_gated::BLOCK_TOKENS;
        assert_eq!(page, 256);
        // every position has an entry: the whole cache, no window
        assert_eq!(l72_window(0, 5_000), None);
        // entries from 809: the window starts at page 4 (position 1,024), the first boundary at or after 809, and a query at 9,000 sees
        // 9,000 - 1,024 = 7,976 as its position from there
        assert_eq!(l72_window(809, 9_000), Some((4, 7_976)));
        // a valid_from that is itself a boundary starts there
        assert_eq!(l72_window(1_024, 9_000), Some((4, 7_976)));
        assert_eq!(l72_window(1_025, 9_000), Some((5, 9_000 - 1_280)));
        // the window never holds an unwritten entry: its first position is >= valid_from, and less than a page past it
        for vf in [1usize, 255, 256, 257, 809, 4_095, 21_809, 100_000] {
            let pos = vf + CAP_TAPS;
            let (b, p) = l72_window(vf, pos).unwrap_or((0, pos as i32));
            let first = b * page;
            assert!(first >= vf || b == 0, "vf {vf}: window starts at {first}");
            assert!(first < vf + page, "vf {vf}: the window dropped {} written entries", first - vf);
            assert_eq!(first + p as usize, pos, "the window position is the query's counted from the window's first page");
        }
        // a query within a page of valid_from: the window starts at the first boundary, or at the query's own page when that is earlier
        // (never past the query; the drafter's queries are CAP_TAPS - 1 rows past valid_from, so this is a bound, not a case)
        assert_eq!(l72_window(1_000, 1_100), Some((4, 1_100 - 1_024)));
        assert_eq!(l72_window(1_200, 1_250), Some((4, 1_250 - 1_024)));
    }
}

#[cfg(test)]
mod rope_row_tests {
    use super::*;

    // A stub build has no device memory, so the view tests run on host-backed blocks (`DevBuf::zeroed_pageable_view`): a
    // block-backed buffer of the table's exact extent, which is what `subview` needs. The device tables themselves are
    // covered by the CUDA-gated test, which skips where there is no device.

    #[test]
    fn a_calls_rope_rows_are_cut_from_a_block_backed_table_at_their_own_offset() {
        let cos = DevBuf::zeroed_pageable_view(8 * ROPE_ROW_BYTES).unwrap();
        let sin = DevBuf::zeroed_pageable_view(8 * ROPE_ROW_BYTES).unwrap();
        let (c, s) = rope_row_views(&cos, &sin, 2, 3);
        assert_eq!((c.bytes(), s.bytes()), (3 * ROPE_ROW_BYTES, 3 * ROPE_ROW_BYTES));
        assert_eq!(c.ptr() as usize, cos.ptr() as usize + 2 * ROPE_ROW_BYTES);
        assert_eq!(s.ptr() as usize, sin.ptr() as usize + 2 * ROPE_ROW_BYTES);
        assert!(c.block().is_some() && s.block().is_some(), "a view keeps its table's block alive");
    }

    #[test]
    #[should_panic(expected = "subview of a buffer that is not a view into a block")]
    fn a_rope_table_that_is_not_a_block_view_panics_on_subview() {
        // The allocation the VL tables used to be (no block behind it). `slice` of a view has none either, so the live
        // panic (`DevBuf::subview`) is reproduced here without a device.
        let backed = DevBuf::zeroed_pageable_view(8 * ROPE_ROW_BYTES).unwrap();
        let unbacked = backed.slice(0, 8 * ROPE_ROW_BYTES);
        let _ = rope_row_views(&unbacked, &unbacked, 0, 1);
    }

    #[test]
    fn the_vl_rope_row_tables_are_block_views_that_a_call_cuts_its_rows_from() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let rows = 512;
        let (cos, sin) = rope_row_tables(rows).unwrap();
        assert!(cos.block().is_some() && sin.block().is_some(), "subview needs block-backed tables");
        assert_eq!((cos.bytes(), sin.bytes()), (rows * ROPE_ROW_BYTES, rows * ROPE_ROW_BYTES));
        let (c, s) = rope_row_views(&cos, &sin, 64, 64);
        assert_eq!((c.bytes(), s.bytes()), (64 * ROPE_ROW_BYTES, 64 * ROPE_ROW_BYTES));
        assert_eq!(c.ptr() as usize, cos.ptr() as usize + 64 * ROPE_ROW_BYTES);
    }
}

#[cfg(test)]
mod shared_dense_decode_tests {
    use super::*;

    fn zb(bytes: usize) -> DevBuf {
        DevBuf::zeroed_pageable_view(bytes.max(1)).unwrap()
    }

    fn lin(k: usize, n: usize, k2: usize) -> Lin {
        Lin { k, n, k2, codebook: gb_exl3::Codebook::Mul1, trellis: zb(16), suh: zb(k * 2), svh: zb(n * 2) }
    }

    /// A `Scratch` with the decode-window buffers (all host-backed views: no device needed) and the given `g`/`u`,
    /// `ws` and `prerot_ws` extents.
    fn scratch_with(h: usize, g_bytes: usize, ws_bytes: usize, prerot_bytes: usize) -> Scratch {
        let r = ROWS;
        let rh = r * h * 2;
        Scratch {
            rows: r,
            ids: zb(1),
            row_slot: zb(1),
            row_pos: zb(1),
            seq_start: zb(1),
            seq_slot: zb(1),
            keep: zb(1),
            hidden: zb(rh),
            norm: zb(rh),
            qkv: zb(1),
            f_out: zb(1),
            g_out: zb(1),
            q_a: zb(1),
            q: zb(1),
            kv: zb(1),
            q_lat: zb(1),
            q_rot: zb(1),
            o_lat: zb(1),
            mla_out: zb(1),
            gated: zb(1),
            g: zb(g_bytes),
            u: zb(g_bytes),
            a: zb(1),
            moe_logits: zb(1),
            moe_shared_gate: zb(1),
            moe_ws: zb(1),
            moe_pws: zb(1),
            moe_out: zb(rh),
            final_normed: zb(rh),
            logits: zb(1),
            topk_ids: zb(1),
            topk_vals: zb(1),
            topk_ws: zb(1),
            ws: zb(ws_bytes),
            prerot_ws: zb(prerot_bytes),
            prefill_ws: zb(1),
            attn_ws: zb(1),
            e_next: zb(1),
            head_in: zb(1),
            chain_in: zb(1),
            prefill_arena: None,
        }
    }

    #[test]
    fn pf_rotout_add_norm_switch_defaults_off_and_opts_in() {
        assert!(!parse_pf_rotout_add_norm(None), "unset: OFF (needle-exact)");
        assert!(!parse_pf_rotout_add_norm(Some("0")));
        assert!(!parse_pf_rotout_add_norm(Some("off")));
        assert!(parse_pf_rotout_add_norm(Some("1")), "REXL3_LING_PF_ROTOUT_ADD_NORM=1 opts in");
        assert!(parse_pf_rotout_add_norm(Some(" TRUE ")));
        assert!(parse_pf_rotout_add_norm(Some("on")));
    }

    #[test]
    fn shared_dense_decode_switch_defaults_on_and_rolls_back_on_zero() {
        assert!(shared_dense_decode_selected(None), "unset: ON");
        assert!(shared_dense_decode_selected(Some("1")));
        assert!(!shared_dense_decode_selected(Some("0")), "REXL3_LING_SHARED_DENSE_DECODE=0 rolls back");
    }

    #[test]
    fn ling33_shared_experts_take_the_dense_decode_arm_on_every_moe_layer() {
        let cfg =
            BailingConfig::from_json(&serde_json::from_str(include_str!("../../../../../testdata/ling33/config.json")).unwrap())
                .unwrap();
        assert_eq!(
            (cfg.hidden, cfg.ffn.routed_experts, cfg.ffn.experts_per_token, cfg.ffn.moe_intermediate),
            (4096, 512, 8, 1280)
        );
        assert_eq!(cfg.moe_layers().len(), 68);
        let clamped: Vec<usize> = (0..cfg.layers.len()).filter(|&l| cfg.shared_swiglu_limit(l) > 0.0).collect();
        assert_eq!(clamped, vec![64, 65, 66, 67, 68, 69, 70, 71], "the 8 clamped shared layers run the clamped dense arm");
        assert_eq!(clamped.len(), 8, "all 68 MoE layers take the dense decode arm (8 through the clamped SwiGLU kernel)");
        // the live pack's shared widths (K2 = 10 gate/up, 12 down) are instantiated by both dense kernels
        for k2 in [10usize, 12] {
            assert!(gb_cuda::ling_kda_proj_fused::pair_supported(k2, 2));
            assert!(gb_cuda::ling_kda_proj_fused::single_supported(k2, 2));
        }
        // the shared pair splits K (so no down-rotation epilogue is attached); the single keeps its fused
        // rot_out + add_rmsnorm epilogue (`linear_plan_workspace_bytes` covers the sk <= 64 plans)
        let (psk, _) = gb_cuda::ling_kda_proj_fused::plan_for(cfg.hidden, cfg.ffn.moe_intermediate);
        assert!(psk > 1 && psk <= 64);
        let (ssk, _) = gb_cuda::ling_kda_proj_fused::plan_for(cfg.ffn.moe_intermediate, cfg.hidden);
        assert!(ssk > 1 && ssk <= 64);
        // buffer bounds for every decode window width: the existing `ws` (sized from the dense FFN's down linear)
        // dominates both the shared pair and the shared silu_mul linear, and `prerot_ws` holds the `lin_cnt` counter
        let prerot_need = 3 * ROWS * cfg.hidden * 2 + 512 + 132;
        assert!(prerot_need <= 3 * ROWS * cfg.hidden * 2 + 1024);
        for rows in 1..=FAST_DECODE_ROWS {
            let xf = ((rows + 15) / 16 * 16 * cfg.hidden * 2 + 255) & !255;
            let shared_pair = 2 * xf + 2 * (psk * rows * cfg.ffn.moe_intermediate * 4);
            let shared_single =
                gb_cuda::exl3_linear::linear_plan_workspace_bytes(rows, cfg.ffn.moe_intermediate, cfg.hidden, ssk);
            let (dsk, _) = gb_cuda::ling_kda_proj_fused::plan_for(cfg.ffn.dense_intermediate, cfg.hidden);
            let dense_down = gb_cuda::exl3_linear::linear_plan_workspace_bytes(rows, cfg.ffn.dense_intermediate, cfg.hidden, dsk);
            assert!(dense_down >= shared_pair, "rows {rows}: dense down {dense_down} vs shared pair {shared_pair}");
            assert!(dense_down >= shared_single, "rows {rows}: dense down {dense_down} vs shared single {shared_single}");
            // g/u hold `rows * I` bf16: 16 rows at I = 1280 is 40 KiB, well inside the dense scratch
            assert!(rows * cfg.ffn.moe_intermediate * 2 <= ROWS * cfg.ffn.dense_intermediate.max(cfg.hidden) * 2);
        }
    }

    #[test]
    fn shared_dense_decode_ready_mirrors_the_dense_kernel_limits() {
        let (h, i) = (4096usize, 1280usize);
        let prerot = 3 * ROWS * h * 2 + 1024;
        let g_bytes = ROWS * i * 2;
        let ok_scratch = scratch_with(h, g_bytes, 4 << 20, prerot);
        let w = [lin(h, i, 10), lin(h, i, 10), lin(i, h, 12)];
        let eps = 1e-6f32;
        for rows in [1usize, 2, 6, 8, 16, 17, 24, 32] {
            assert!(shared_dense_decode_ready(&ok_scratch, rows, h, i, eps, &w), "rows {rows}");
        }
        // widths: the live pack also ships gate/up at K2 = 12
        let w12 = [lin(h, i, 12), lin(h, i, 12), lin(i, h, 12)];
        assert!(shared_dense_decode_ready(&ok_scratch, 6, h, i, eps, &w12));
        // window wider than the fused dense decode ceiling (32 rows: C = 4 verify window) / no rows / zero eps
        assert!(!shared_dense_decode_ready(&ok_scratch, 33, h, i, eps, &w));
        assert!(!shared_dense_decode_ready(&ok_scratch, 0, h, i, eps, &w));
        assert!(!shared_dense_decode_ready(&ok_scratch, 6, h, i, 0.0, &w));
        // uninstantiated widths, mismatched gate/up widths, wrong shapes / strip alignment
        let bad_gate_k2 = [lin(h, i, 9), lin(h, i, 9), lin(i, h, 12)];
        assert!(!shared_dense_decode_ready(&ok_scratch, 6, h, i, eps, &bad_gate_k2));
        let bad_down_k2 = [lin(h, i, 10), lin(h, i, 10), lin(i, h, 8)];
        assert!(!shared_dense_decode_ready(&ok_scratch, 6, h, i, eps, &bad_down_k2));
        let mismatched = [lin(h, i, 10), lin(h, i, 12), lin(i, h, 12)];
        assert!(!shared_dense_decode_ready(&ok_scratch, 6, h, i, eps, &mismatched));
        let wrong_n = [lin(h, i - 128, 10), lin(h, i - 128, 10), lin(i, h, 12)];
        assert!(!shared_dense_decode_ready(&ok_scratch, 6, h, i, eps, &wrong_n));
        let ragged = [lin(h, 1000, 10), lin(h, 1000, 10), lin(1000, h, 12)];
        assert!(!shared_dense_decode_ready(&ok_scratch, 6, h, 1000, eps, &ragged));
        // buffers: g/u too small for the widest window, prerot_ws short of the lin_cnt counter
        let small_g = scratch_with(h, g_bytes - 1, 1 << 20, prerot);
        assert!(!shared_dense_decode_ready(&small_g, ROWS, h, i, eps, &w));
        let small_prerot = scratch_with(h, g_bytes, 1 << 20, 3 * ROWS * h * 2 + 512 + 131);
        assert!(!shared_dense_decode_ready(&small_prerot, 6, h, i, eps, &w));
        // the SK = 5 fused single workspace (`ling_linear_workspace_bytes(ROWS, 1280, 4096)` = 1.32 MB) is not
        // covered by the 1 MB scratch, and the predicate refuses that rows = ROWS window
        let small_ws = scratch_with(h, g_bytes, 1 << 20, prerot);
        assert!(!shared_dense_decode_ready(&small_ws, ROWS, h, i, eps, &w));
        assert!(shared_dense_decode_ready(&small_ws, 6, h, i, eps, &w), "rows = 6 needs only 532 KB of ws");
    }

    /// `C = 4` verify windows (`24` rows = 4 sequences x 6 tokens) stay on the fused KDA decode launch
    /// (`prep_beta_fgg_window_norm_fused`, rows <= 32 with each sequence <= 16 rows), the fused dense shared-expert
    /// arm (`FUSED_DENSE_ROWS = 32`) and the fused MoE router (`FUSED_ROUTER_ROWS = 32`, `ling_router_gemv_v2_kernel`);
    /// the plain-layout fusions (deferred norm / prerot / fused post-MoE epilogue) stay at the 16-row
    /// `FAST_DECODE_ROWS` ceiling.
    #[test]
    fn c4_fused_decode_ceilings_cover_24_rows() {
        assert_eq!(KDA_FUSED_ROWS, 32);
        assert_eq!(KDA_FUSED_SEQ_ROWS, 16);
        assert_eq!(FUSED_DENSE_ROWS, 32);
        assert_eq!(FUSED_ROUTER_ROWS, 32);
        assert_eq!(FAST_DECODE_ROWS, 16);
        // C = 4 x 6 drafts = 24 verify rows, each sequence 6-7 rows: inside the fused KDA window and the per-seq guard.
        let rows = 24usize;
        let seq_len = 6usize;
        assert!(rows <= KDA_FUSED_ROWS && seq_len <= KDA_FUSED_SEQ_ROWS);
        assert!(rows > FAST_DECODE_ROWS && rows <= FUSED_DENSE_ROWS);
        // A single 24-row sequence (len > 16) falls back to the separate KDA launches instead of the fused one.
        assert!(rows <= KDA_FUSED_ROWS && 24 > KDA_FUSED_SEQ_ROWS);
        // The per-sequence split only separates graph keys when the fused KDA path is NOT taken: all fused splits of the
        // same `(rows, n_seq)` share one captured graph (collapsed to 0), a non-fused 24-row sequence keeps its length.
        let fused_a = window_graph_key(rows, 4, 1, 6, true);
        let fused_b = window_graph_key(rows, 4, 1, 7, true);
        let fused_c = window_graph_key(rows, 4, 1, 16, true);
        assert_eq!(fused_a, fused_b);
        assert_eq!(fused_a, fused_c);
        assert_eq!(fused_a.kda_fused_tail_max_seq, 0, "fused keys collapse the split to 0");
        let tail = window_graph_key(rows, 4, 1, 24, false);
        assert_ne!(fused_a, tail);
        assert_eq!(tail.kda_fused_tail_max_seq, 24, "non-fused keys keep the per-sequence length");
        // The eligibility helper matches the kernel guard: 24 rows split 6-7 runs fused; one 24-row sequence does not.
        let heads = 32usize;
        assert!(kda_fused_full_eligible(rows, seq_len, 4, heads, 4 * heads * 4));
        assert!(!kda_fused_full_eligible(rows, 24, 4, heads, 4 * heads * 4));
        assert!(!kda_fused_full_eligible(33, 6, 4, heads, 4 * heads * 4));
        // Fused-router eligibility: C = 4 rows (17..28) route on `ling_router_gemv_v2_kernel`; 33 rows and prefill do not.
        assert_eq!(FUSED_ROUTER_ROWS, 32);
        assert!(fused_router_eligible(false, 17, 4096, 512, 8, 4));
        assert!(fused_router_eligible(false, 24, 4096, 512, 8, 4));
        assert!(fused_router_eligible(false, 32, 4096, 512, 8, 4));
        assert!(!fused_router_eligible(false, 33, 4096, 512, 8, 4));
        assert!(!fused_router_eligible(true, 24, 4096, 512, 8, 4), "prefill keeps its own router arm");
        assert!(!fused_router_eligible(false, 24, 4096, 256, 8, 4));
        assert!(!fused_router_eligible(false, 24, 4096, 512, 1, 1));
    }
}

#[cfg(test)]
mod router_cublas_tests {
    use super::*;

    /// The env toggle defaults OFF (the cuBLAS GEMM is not row-count invariant) and opts in only on an explicit
    /// `1`/`on`/`true`/`yes`.
    #[test]
    fn router_cublas_env_default_is_off_and_explicit_opt_in() {
        assert!(!parse_router_cublas_toggle(None), "unset defaults to the row-invariant MMA router");
        assert!(!parse_router_cublas_toggle(Some("0")));
        assert!(!parse_router_cublas_toggle(Some("off")));
        assert!(!parse_router_cublas_toggle(Some("")));
        assert!(parse_router_cublas_toggle(Some("1")));
        assert!(parse_router_cublas_toggle(Some("on")));
        assert!(parse_router_cublas_toggle(Some("TRUE")));
        assert!(parse_router_cublas_toggle(Some(" yes ")));
    }

    /// The cuBLAS arm is gated on `rows >= 256`, the flag, and the shape `gb_mlag_bf16_router_f32` accepts; the rollback
    /// (`flag_on == false`) always keeps the row-invariant MMA kernel.
    #[test]
    fn router_cublas_threshold_shape_and_rollback_guard() {
        let (h, e) = (4096usize, 512usize);
        assert!(!router_cublas_enabled_with(4096, h, e, false), "REXL3_LING_ROUTER_CUBLAS=0 rolls back");
        assert!(!router_cublas_enabled_with(255, h, e, true));
        assert!(router_cublas_enabled_with(256, h, e, true));
        assert!(router_cublas_enabled_with(4096, h, e, true));
        assert!(!router_cublas_enabled_with(4096, h + 1, e, true), "k must be a multiple of 256");
        assert!(!router_cublas_enabled_with(4096, h, e - 1, true), "n must be a multiple of 64");
    }

    /// The cuBLAS call's transpose is `cublasGemmEx(OP_T, OP_N, m = e, n = rows, k = h, lda = h, ldb = h, ldc = e)` over the
    /// raw row-major bytes of `w` (`[e, h]`, seen as column-major `[h, e]`) and `x` (`[rows, h]`, seen as `[h, rows]`), writing
    /// `y`'s bytes (`[rows, e]` row-major == `[e, rows]` column-major). This pins that mapping against a CPU row-major
    /// `y = x @ w^T` with exact integer operands.
    #[test]
    fn router_cublas_column_major_transpose_equals_row_major_router_product() {
        let (rows, h, e) = (3usize, 12usize, 4usize);
        let x: Vec<i32> = (0..rows * h).map(|i| (i % 5) as i32 - 2).collect();
        let w: Vec<i32> = (0..e * h).map(|i| (i % 7) as i32 - 3).collect();
        // row-major reference: y[r, c] = sum_k x[r, k] * w[c, k]
        let mut want = vec![0i32; rows * e];
        for r in 0..rows {
            for c in 0..e {
                let mut acc = 0i32;
                for k in 0..h {
                    acc += x[r * h + k] * w[c * h + k];
                }
                want[r * e + c] = acc;
            }
        }
        // column-major cuBLAS with transa = OP_T, transb = OP_N:
        //   A_cm[k + c * h] = w[c * h + k] (lda = h, dims k x m = h x e)
        //   B_cm[k + r * h] = x[r * h + k] (ldb = h, dims k x n = h x rows)
        //   C_cm[c + r * e] = sum_k A_cm[k + c * h] * B_cm[k + r * h] (ldc = e, dims m x n = e x rows)
        let mut got = vec![0i32; rows * e];
        for r in 0..rows {
            for c in 0..e {
                let mut acc = 0i32;
                for k in 0..h {
                    let a_cm = w[c * h + k];
                    let b_cm = x[r * h + k];
                    acc += a_cm * b_cm;
                }
                got[c + r * e] = acc;
            }
        }
        assert_eq!(got, want, "column-major C_cm[e, rows] is the same bytes as row-major y[rows, e]");
    }
}

#[cfg(test)]
mod embed_cache_tests {
    use super::*;

    /// The host row cache is a pure copy of the table's bytes: hits, misses, 2-way set-associative evictions, repeated
    /// ids, bad ids, and empty batches all match the uncached `gather_rows` byte for byte. Collisions are forced with
    /// `cap = 4` (2 sets x 2 ways), where `id & 1` picks the set.
    #[test]
    fn embed_row_cache_is_bit_exact_to_gather_on_hits_misses_evictions_and_bad_ids() {
        let (vocab, hidden) = (32usize, 8usize);
        let row_bytes = hidden * 2;
        let table: Vec<u8> = (0..vocab * row_bytes).map(|i| (i.wrapping_mul(37).wrapping_add(11)) as u8).collect();
        let base = table.as_ptr();
        let mut cache = EmbedRowCache::new(4, row_bytes);
        assert!(cache.active(row_bytes));
        assert_eq!(cache.allocated_bytes(), 0, "lazily allocated on the first lookup");
        let ids: Vec<i32> = [
            3,
            3,
            7,
            3,
            7, // hits and misses in one set
            11,
            3,
            7,
            11, // three colliding ids: the LRU-way evicts the oldest
            0,
            4,
            0,
            8,
            4, // colliding ids in the other set
            15,
            16,
            15,
            15, // boundary rows
            -1,
            32,
            i32::MAX,
            i32::MIN, // out-of-range ids: zero rows, cache untouched
            3,
            11,
            0,
            8,
        ]
        .to_vec();
        let mut out = vec![0xAAu8; ids.len() * row_bytes];
        // SAFETY: `table` holds `vocab * row_bytes` readable bytes.
        unsafe { cache.gather(base, vocab, &ids, &mut out) };
        let mut want = vec![0x55u8; ids.len() * row_bytes];
        // SAFETY: same table extent as above.
        unsafe { super::super::load::gather_rows(base, vocab, row_bytes, &ids, &mut want) };
        assert_eq!(out, want, "cached gather equals uncached gather byte for byte");
        assert_eq!(cache.allocated_bytes(), 4 * (std::mem::size_of::<u32>() + row_bytes) + 2);
        // Independent 2-way LRU reference over the request order: each 2-row set holds its two most-recent tags.
        let mut expect_tags = vec![u32::MAX; 4];
        let mut expect_lru = vec![0u8; 2];
        for &id in &ids {
            if id < 0 || (id as usize) >= vocab {
                continue;
            }
            let tag = id as u32;
            let set = (tag as usize) & 1;
            let base = set * 2;
            let slot = if expect_tags[base] == tag {
                expect_lru[set] = 1;
                base
            } else if expect_tags[base + 1] == tag {
                expect_lru[set] = 0;
                base + 1
            } else {
                let way = (expect_lru[set] & 1) as usize;
                expect_lru[set] = (1 - way) as u8;
                base + way
            };
            expect_tags[slot] = tag;
        }
        assert_eq!(cache.tags, expect_tags, "2-way set-associative tags hold each set's two most-recent ids");
        assert_eq!(cache.lru, expect_lru, "the per-set LRU victim bits match the reference");
        // repeat everything backwards: every valid row is now a hit or a fresh store, still exact
        let rev: Vec<i32> = ids.iter().rev().copied().collect();
        let mut out2 = vec![0u8; rev.len() * row_bytes];
        // SAFETY: same table extent.
        unsafe { cache.gather(base, vocab, &rev, &mut out2) };
        let mut want2 = vec![0u8; rev.len() * row_bytes];
        // SAFETY: same table extent.
        unsafe { super::super::load::gather_rows(base, vocab, row_bytes, &rev, &mut want2) };
        assert_eq!(out2, want2);
        // empty batch: no rows, cache unchanged
        let before = cache.tags.clone();
        let mut empty: Vec<u8> = Vec::new();
        // SAFETY: zero-length output, no row read.
        unsafe { cache.gather(base, vocab, &[], &mut empty) };
        assert!(empty.is_empty());
        assert_eq!(cache.tags, before);
    }

    /// A bad id alone writes a zero row and does not allocate/overwrite any slot tag; a valid id still hits after it.
    #[test]
    fn embed_row_cache_bad_ids_leave_the_cache_untouched() {
        let (vocab, hidden) = (16usize, 4usize);
        let row_bytes = hidden * 2;
        let table: Vec<u8> = (0..vocab * row_bytes).map(|i| (i ^ 0x5A) as u8).collect();
        let mut cache = EmbedRowCache::new(8, row_bytes);
        // SAFETY: `table` holds `vocab * row_bytes` readable bytes.
        unsafe { cache.gather(table.as_ptr(), vocab, &[5, 13], &mut vec![0u8; 2 * row_bytes]) };
        let tags = cache.tags.clone();
        let data = cache.data.clone();
        let mut out = vec![0xFFu8; 3 * row_bytes];
        // SAFETY: out-of-range ids only fill zeros, no table read.
        unsafe { cache.gather(table.as_ptr(), vocab, &[-1, 16, i32::MAX], &mut out) };
        assert!(out.iter().all(|&b| b == 0), "bad ids produce zero rows");
        assert_eq!(cache.tags, tags, "bad ids do not evict or store");
        assert_eq!(cache.data, data);
        let mut hit = vec![0u8; row_bytes];
        // SAFETY: `table` holds `vocab * row_bytes` readable bytes.
        unsafe { cache.gather(table.as_ptr(), vocab, &[13], &mut hit) };
        assert_eq!(hit, table[13 * row_bytes..14 * row_bytes], "a prior tag is still a hit");
    }

    /// Multi-row batches read cache misses with sorted parallel `pread`s when the shard file is attached: the output
    /// bytes equal a serial `read_exact_at` pass row for row, and the final cache (tags + data) equals the serial
    /// mapping gather, over out-of-order, duplicate, boundary and bad token ids.
    #[test]
    fn embed_row_cache_parallel_sorted_pread_is_bit_exact_to_serial() {
        use std::io::Write;
        let (vocab, hidden) = (64usize, 12usize);
        let row_bytes = hidden * 2;
        let table: Vec<u8> = (0..vocab * row_bytes).map(|i| (i.wrapping_mul(131).wrapping_add(7) ^ (i >> 8)) as u8).collect();
        let path = std::env::temp_dir().join(format!("rexl3-embed-pread-{}-{}.bin", std::process::id(), vocab));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            // Non-table bytes before the table, like a real shard's offset.
            f.write_all(&vec![0xA5u8; 37]).unwrap();
            f.write_all(&table).unwrap();
            f.flush().unwrap();
        }
        let file = std::fs::File::open(&path).unwrap();
        let table_off = 37u64;
        // Out of order, duplicates, boundaries (0, vocab - 1) and bad ids; >= 32 rows and >= 32 misses.
        let mut ids: Vec<i32> = vec![
            63, 0, 31, 63, 12, 5, 44, 7, 0, 63, 63, 19, 2, 50, 1, 60, 22, 33, 8, 41, 9, 57, 16, 24, 3, 48, 11, 13, 29, 38, 14, 55,
        ];
        ids.extend([-1, 64, i32::MAX, i32::MIN, 0, 63, 17, 26, 49, 30, 6, 21, 45]);
        assert!(ids.len() >= EMBED_PREAD_MIN_IDS && ids.len() >= EMBED_PREAD_MIN_MISSES);
        let base = table.as_ptr();
        let mut got = vec![0x11u8; ids.len() * row_bytes];
        let mut cache = EmbedRowCache::new(16, row_bytes);
        cache.attach_shard_file(&file, table_off);
        assert!(cache.file.is_some(), "the shard file is attached");
        // SAFETY: `table` holds `vocab * row_bytes` readable bytes.
        unsafe { cache.gather(base, vocab, &ids, &mut got) };
        // Serial pread reference, request order, uncached.
        let mut want = vec![0x22u8; ids.len() * row_bytes];
        for (r, &id) in ids.iter().enumerate() {
            let dst = &mut want[r * row_bytes..(r + 1) * row_bytes];
            if id >= 0 && (id as usize) < vocab {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    file.read_exact_at(dst, table_off + id as u64 * row_bytes as u64).unwrap();
                }
                #[cfg(not(unix))]
                {
                    dst.copy_from_slice(&table[id as usize * row_bytes..(id as usize + 1) * row_bytes]);
                }
            } else {
                dst.fill(0);
            }
        }
        assert_eq!(got, want, "sorted parallel pread equals serial pread byte for byte");
        // Cache state and output equal the serial mapping gather exactly.
        let mut serial_cache = EmbedRowCache::new(16, row_bytes);
        let mut serial_out = vec![0u8; ids.len() * row_bytes];
        // SAFETY: same table extent as above.
        unsafe { serial_cache.gather(base, vocab, &ids, &mut serial_out) };
        assert_eq!(got, serial_out, "parallel gather output equals the serial gather");
        assert_eq!(cache.tags, serial_cache.tags, "cache tags match the serial gather");
        assert_eq!(cache.data, serial_cache.data, "cache data matches the serial gather");
        // A second gather over the same ids is all hits and still exact.
        let mut again = vec![0u8; ids.len() * row_bytes];
        // SAFETY: same table extent as above.
        unsafe { cache.gather(base, vocab, &ids, &mut again) };
        assert_eq!(again, want, "a warm gather reproduces the same rows");
        std::fs::remove_file(&path).ok();
    }

    /// Disabled (`cap = 0`) and device-copy paths allocate zero bytes; the default is 16,384 rows (128 MiB of rows at
    /// `hidden = 4096`), lazily allocated only on the first shard lookup.
    #[test]
    fn embed_row_cache_allocates_nothing_when_disabled_or_device_backed() {
        assert_eq!(embed_cache_rows_from(None), 16384);
        assert_eq!(embed_cache_rows_from(Some("16384")), 16384);
        assert_eq!(embed_cache_rows_from(Some("8192")), 8192);
        assert_eq!(embed_cache_rows_from(Some("4096")), 4096);
        assert_eq!(embed_cache_rows_from(Some("3000")), 4096, "rounded up to a power of two");
        assert_eq!(embed_cache_rows_from(Some("1")), 2, "at least one full 2-way set");
        for v in ["0", "off", "false", "no", "none", " 0 "] {
            assert_eq!(embed_cache_rows_from(Some(v)), 0, "{v:?} disables the cache");
        }
        let off = EmbedRowCache::new(0, 8192);
        assert!(!off.enabled());
        assert!(!off.active(8192));
        assert_eq!(off.allocated_bytes(), 0, "disabled cache allocates nothing");
        // Device-backed table: `Model` constructs the cache but `embed_rows_in_place` is never called, so nothing is reserved.
        let device = EmbedRowCache::new(DEFAULT_EMBED_CACHE_ROWS, 4096 * 2);
        assert!(device.enabled());
        assert_eq!(device.allocated_bytes(), 0, "device path must not allocate cache memory");
        assert_eq!(device.n_sets(), 8192, "default is 8,192 sets of 2 ways");
        assert_eq!(DEFAULT_EMBED_CACHE_ROWS * 4096 * 2, 128 << 20, "default row data is 128 MiB at hidden 4096");
        // A table whose row width does not match the cache is bypassed rather than mis-indexed.
        assert!(!EmbedRowCache::new(4096, 8192).active(4096));
    }

    /// Two ids that land in the same set (`id & (n_sets - 1)` equal) BOTH stay cached across repeated alternating
    /// touches; a third colliding id evicts only the least-recently-used one.
    #[test]
    fn embed_row_cache_two_way_retains_two_colliding_ids() {
        let (vocab, hidden) = (32usize, 4usize);
        let row_bytes = hidden * 2;
        let table: Vec<u8> = (0..vocab * row_bytes).map(|i| (i.wrapping_mul(53).wrapping_add(3)) as u8).collect();
        let base = table.as_ptr();
        // 8 rows = 4 sets x 2 ways; set_of(1) == set_of(5) == set_of(9) == 1.
        let mut cache = EmbedRowCache::new(8, row_bytes);
        let mut out = vec![0u8; 2 * row_bytes];
        // SAFETY: `table` holds `vocab * row_bytes` readable bytes.
        unsafe { cache.gather(base, vocab, &[1, 5], &mut out) };
        for _ in 0..64 {
            // SAFETY: same table extent; both ids alternate in one set.
            unsafe { cache.gather(base, vocab, &[1, 5], &mut out) };
            assert_eq!(out[..row_bytes], table[1 * row_bytes..2 * row_bytes]);
            assert_eq!(out[row_bytes..], table[5 * row_bytes..6 * row_bytes]);
        }
        assert!(cache.tags.contains(&1) && cache.tags.contains(&5), "a 2-way collision never thrashes: both ids stay cached");
        assert_eq!(cache.set_of(1), cache.set_of(5), "ids 1 and 5 share a set");
        // Touch 5 last, then insert a third colliding id: it must evict 1 (LRU), keeping 5.
        let mut touch = vec![0u8; 2 * row_bytes];
        // SAFETY: same table extent.
        unsafe { cache.gather(base, vocab, &[5, 9], &mut touch) };
        let mut out3 = vec![0u8; row_bytes];
        // SAFETY: same table extent.
        unsafe { cache.gather(base, vocab, &[5], &mut out3) };
        assert_eq!(out3, table[5 * row_bytes..6 * row_bytes], "the most-recently-used colliding id survives");
        let hit = cache.tags.contains(&9) && cache.tags.contains(&5);
        assert!(hit, "the third id replaced the LRU way and kept the MRU one");
        assert!(!cache.tags.contains(&1), "the LRU way's id was evicted");
    }

    /// A batch of repeated ids reads each unique missing row from the shard ONCE: deduplication happens before the
    /// sorted parallel `pread`, and the duplicates are filled from that single read.
    #[test]
    fn embed_row_cache_batch_dedupes_unique_missing_ids() {
        use std::io::Write;
        let (vocab, hidden) = (64usize, 8usize);
        let row_bytes = hidden * 2;
        let table: Vec<u8> = (0..vocab * row_bytes).map(|i| (i.wrapping_mul(97).wrapping_add(5) ^ (i >> 7)) as u8).collect();
        let path = std::env::temp_dir().join(format!("rexl3-embed-dedup-{}-{}.bin", std::process::id(), vocab));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&vec![0x3Cu8; 19]).unwrap();
            f.write_all(&table).unwrap();
            f.flush().unwrap();
        }
        let file = std::fs::File::open(&path).unwrap();
        let table_off = 19u64;
        // 6 unique tokens (including two that share set 1: 1 and 5), each repeated 40x = 240 rows.
        let uniq_ids = [1i32, 5, 7, 12, 33, 63];
        let mut ids: Vec<i32> = Vec::new();
        for _ in 0..40 {
            ids.extend(uniq_ids);
        }
        let mut cache = EmbedRowCache::new(16, row_bytes);
        cache.attach_shard_file(&file, table_off);
        let mut got = vec![0u8; ids.len() * row_bytes];
        // SAFETY: `table` holds `vocab * row_bytes` readable bytes.
        unsafe { cache.gather(table.as_ptr(), vocab, &ids, &mut got) };
        assert_eq!(cache.last_unique_misses, uniq_ids.len(), "only the unique missing ids are read from the shard");
        for (r, &id) in ids.iter().enumerate() {
            assert_eq!(got[r * row_bytes..(r + 1) * row_bytes], table[id as usize * row_bytes..(id as usize + 1) * row_bytes]);
        }
        // Warm repeat: all hits, nothing left to read.
        let mut again = vec![0u8; ids.len() * row_bytes];
        // SAFETY: same table extent.
        unsafe { cache.gather(table.as_ptr(), vocab, &ids, &mut again) };
        assert_eq!(again, got, "a warm repeated batch reproduces the same rows");
        std::fs::remove_file(&path).ok();
    }
}

#[cfg(test)]
mod kda_rotout_and_dspark_tests {
    use super::*;

    /// `kda_rotout_eligible` is the gate for the fused `rot_out` KDA prefill path: the `rows >= 256` cut (the
    /// raw_out launcher pads any row count to whole 16-row tiles itself), BF16 input, no bias, aligned k/n, even k2 in
    /// 2..=16 and the Mul1 codebook (== 2).
    #[test]
    fn kda_rotout_eligibility_matches_the_launcher_guards() {
        // default: on, 4-bit Mul1 KDA shape (k2 = 8), 256+ row chunks
        assert!(kda_rotout_eligible(true, 256, true, 4096, 8192, 8, 2, false));
        assert!(kda_rotout_eligible(true, 4096, true, 4096, 24576, 8, 2, false));
        // rows guard: at least 256; any row count >= 256 is eligible (the raw_out launcher pads to 16-row tiles)
        for rows in [0, 16, 128, 240, 255] {
            assert!(!kda_rotout_eligible(true, rows, true, 4096, 8192, 8, 2, false), "rows {rows} refused");
        }
        for rows in [256, 257, 258, 270, 271, 300, 512, 1023, 1024, 2048, 4096, 6144, 8191] {
            assert!(kda_rotout_eligible(true, rows, true, 4096, 8192, 8, 2, false), "rows {rows} allowed");
        }
        // bias, non-bf16 input, odd/out-of-range k2, non-Mul1 codebook, unaligned k/n, env off all refuse
        assert!(!kda_rotout_eligible(true, 256, true, 4096, 8192, 8, 2, true), "bias refuses");
        assert!(!kda_rotout_eligible(true, 256, false, 4096, 8192, 8, 2, false), "non-bf16 input refuses");
        assert!(!kda_rotout_eligible(true, 256, true, 4096, 8192, 7, 2, false), "odd k2 refuses");
        assert!(!kda_rotout_eligible(true, 256, true, 4096, 8192, 18, 2, false), "k2 > 16 refuses");
        assert!(!kda_rotout_eligible(true, 256, true, 4096, 8192, 8, 1, false), "non-Mul1 codebook refuses");
        assert!(!kda_rotout_eligible(true, 256, true, 4096, 8000, 8, 2, false), "n % 128 refuses");
        assert!(!kda_rotout_eligible(true, 256, true, 4000, 8192, 8, 2, false), "k % 128 refuses");
        assert!(!kda_rotout_eligible(false, 256, true, 4096, 8192, 8, 2, false), "env off refuses");
    }

    /// `REXL3_LING_KDA_FUSE_ROTOUT` defaults ON and the rollback spellings turn the fusion off.
    #[test]
    fn kda_rotout_env_switch_defaults_on_and_rolls_back_on_zero() {
        assert!(parse_fuse_rotout(None));
        for v in ["1", "on", "true", "yes", ""] {
            assert!(parse_fuse_rotout(Some(v)), "{v:?} keeps the fusion on");
        }
        for v in ["0", "off", "false", "no", "none", " OFF "] {
            assert!(!parse_fuse_rotout(Some(v)), "{v:?} rolls back");
        }
        // the live toggle reads the same parser (default ON when unset)
        assert_eq!(
            ling_kda_fuse_rotout_enabled(),
            parse_fuse_rotout(std::env::var("REXL3_LING_KDA_FUSE_ROTOUT").ok().as_deref())
        );
    }

    /// `REXL3_DSPARK_CHAIN=1` raises the draft ceiling to two in-distribution blocks (`2 * 5 = 10`), which still fits
    /// the verify window the model graphs (`1 + drafts <= ROWS = 16`), so passing the engine's `max` through
    /// `Backend::propose` to `dspark_propose` asks for the full chained block.
    #[test]
    fn dspark_chained_max_drafts_fits_the_verify_window() {
        use super::super::dspark;
        assert_eq!(dspark::chained_max_drafts(5), 10, "5 + 5 drafts");
        assert_eq!(dspark::chained_max_drafts(5), 2 * 5);
        assert!(dspark::chained_max_drafts(5) > 5, "chain widens the ceiling past one block");
        assert!(1 + dspark::chained_max_drafts(5) <= ROWS, "10 drafts + 1 anchor row must fit ROWS = 16");
        assert_eq!(dspark::chained_max_drafts(12), 16, "capped at MAX_BLOCK");
    }
}

#[cfg(test)]
mod prefill_arena_parity_tests {
    use super::*;

    /// `ScratchBufSizes::total` is the byte sum of the buffers `Scratch::new` allocates (the same `a.subview`/`zeroed`
    /// sizes). Compare it byte for byte against `alloc::AllocPlan::scratch_items_with`, with `kda_workspace` and (for a
    /// non-CSA pack) the standalone prefill KDA record accounted separately. Proves `planned_scratch_bytes ==
    /// actual_allocated_scratch_bytes` for both the Ling-3.3 CSA pack and the non-CSA Ling-3.1 pack at every chunk.
    #[test]
    fn scratch_layout_bytes_equal_the_alloc_plan_byte_for_byte() {
        let ling33 = BailingConfig::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/ling33/dspark_config.json")).unwrap(),
        )
        .unwrap();
        let ling31 =
            BailingConfig::from_json(&serde_json::from_str(include_str!("../../../../../testdata/ling31/config.json")).unwrap())
                .unwrap();
        for (name, cfg) in [("ling33", &ling33), ("ling31", &ling31)] {
            for requested in [128usize, 512, 1024, 2048, 4096, 8192] {
                let rows = alloc::prefill_chunk_for(requested);
                let sizes = ScratchBufSizes::new(cfg, rows);
                assert_eq!(sizes.layout.is_some(), cfg.is_csa(), "{name} @ {rows}");
                if let Some(l) = &sizes.layout {
                    for s in &l.slots {
                        assert_eq!(s.offset % alloc::ARENA_ALIGN, 0, "{name} @ {rows}: {}", s.name);
                        assert!(s.offset + s.size <= l.total_bytes, "{name} @ {rows}: {}", s.name);
                    }
                    assert_eq!(l.total_bytes, l.output_bytes + l.scratch_bytes);
                }
                let items = alloc::AllocPlan::scratch_items_with(cfg, rows, false);
                let sum: u64 = items.iter().map(|i| i.bytes).sum();
                let get = |n: &str| items.iter().find(|i| i.name == n).unwrap().bytes;
                let kda_ws = rows as u64 * alloc::kda_workspace_bytes_per_row(cfg) as u64;
                let actual = sizes.total();
                let planned_extra = if cfg.is_csa() {
                    // the prefill record is carved inside the shared arena (priced by its contribution / the arena);
                    // a VL pack's per-call rope rows live in the model's `cos`/`sin` buffers, outside `Scratch`
                    kda_ws + get("rope_rows")
                } else {
                    // the prefill record is a standalone `kda::Record::alloc` outside `Scratch`
                    kda_ws + get("kda_prefill_record") + get("rope_rows")
                };
                assert_eq!(
                    actual + planned_extra,
                    sum,
                    "{name} @ {rows}: ScratchBufSizes {} + {} != planned {}",
                    actual,
                    planned_extra,
                    sum
                );
            }
        }
    }
}
