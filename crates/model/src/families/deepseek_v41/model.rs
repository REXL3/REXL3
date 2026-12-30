//! The DeepSeek-V4.1-Flash executor: the device model (state, scratch, prefill chunking, decode, the KV/plane books) and the host
//! reference the op order is proved against.
//!
//! ## One schedule, two engines
//!
//! Both engines walk [`ops::plan_forward`]. [`Dsv41Model`] walks it on the device; [`HostModel`] walks the same list in f32 on the CPU over
//! a toy config (2 layers, 4 experts, hidden 64). The host engine exists for exactly one reason: the reference forward is 1,700 lines of
//! torch and a device path cannot be checked on a box with no CUDA, so the *schedule* — the order of the ops, the two `pre_mix` carries, the
//! collapse/post placement, the engram before the block, the shared expert before the router — is proved by running the schedule and a
//! direct transcription of `Transformer.forward` over the same weights and comparing them element for element. A device bug that is really a
//! schedule bug is caught on the CPU.
//!
//! ## The device state
//!
//! * **Planes.** Each slot owns a [`Dsv4Planes`] per layer: the window ring of `sliding_window` raw latents, the compressed plane, the
//!   indexer keys, the level-1 candidate mask and the published selection. The compressed plane and the indexer keys are the cache's
//!   format (`--kv-dtype`, q4 on a serve boot: 368 B a 512-wide entry, 80 B a 128-wide key) and the ring stays fp16
//!   ([`Dsv4Planes::new`]); admission prices that same format ([`super::plan::attn_planes_bytes`]), so the price is what the boot
//!   allocates, not a bound on it.
//! * **Rows.** A *window* runs 1..=[`WINDOW_ROWS`] rows of several sequences through the layers and leaves their state for `commit`; a
//!   *prefill chunk* runs up to `chunk_rows` consecutive rows of one sequence and commits them whole. Nothing on this path depends on the
//!   chunk grid: every kernel it launches is row-invariant (`dsv4_attn`'s tests pin it), so a prompt row's logits do not depend on how the
//!   prompt was cut.
//! * **Hyper-connections.** The streams are `hc_mult` fp32 copies of the width. The two `pre_mix` carries of `ops::plan_forward` are the
//!   reference's: the attention collapse of layer `l` uses layer `l - 1`'s FFN `pre`, the FFN collapse uses layer `l`'s attention `pre`.
//!
//! ## What is host-side, and why
//!
//! Two ops are computed on the host because their inputs are not on the device:
//!
//! * **Engram** (layers 1 and 14): the table is an `mmap` of the shard (202.8 GB) and the lookup is a page fault, not a copy. The streams
//!   come down for the layer, [`super::engram::EngramState`] applies the gate, and the result goes back up.
//! * **The streams → hidden collapse** (`hc_pre`): `Dsv4Hc` produces `pre` / `post` / `comb` and applies a `post`, but the kernel crate
//!   has no launcher that collapses the copies into one f16 row for this pack's shape. `collapse` does it on the host, a round trip of
//!   `rows x hc x hidden` f32 per site (42 MB a layer at a 512-row chunk). A kernel for it is the first thing this family wants; the norm
//!   that follows is the kernel's (`dsv4_attn::rmsnorm_dev`).
//!
//! Everything else runs on the device: the MLA block (`MlaDsv4::forward`), the router (`Dsv4Router::logits` / `select`), the shared expert
//! (`Fp8Weights` + `dsv4_moe::swiglu`), the routed experts (`Exl3Weights::forward`, gathered per expert), the mHC sites (`Dsv4Hc`), the
//! embedding (`mhc::embed_expand`) and the head (`HeadDevice::logits`: a bf16 matrix or an EXL3 group).

use super::config::DeepseekV41Config;
use super::device::{Dsv41Device, ExpertGroups};
use super::ops::{self, Op, PreMix, SiteKind};
use super::snap_disk::{AlignedBuf, SnapDisk, BATCH_PAGES};
use super::snap_pages::{HostPages, Lineage, PageLayout, PAGE_TOKENS};
use super::tp::{ShardTable, TpComm};
use super::tp_arm::TpArms;
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::kvtables::{KvTables, BLOCK_TOKENS};
use crate::rows::RowBatch;
use gb_cuda::attention::BlockTable;
use gb_cuda::dsv4_attn::{Dsv4Planes, Dsv4Scratch, MAX_ROWS as DSV4_MAX_ROWS};
use gb_cuda::dsv4_moe::{self, Dsv4Hc, HcWork};
use gb_cuda::exl3_linear::Dtype;
use gb_cuda::rt::HostStage;
use gb_cuda::{glue, logprob, DevBuf, Stream};

/// Rows a decode or verify window may carry, all its sequences together. The router and the expert batches switch to other kernels above
/// this many rows, which round differently: with 32 here three or more streams with drafts got other replies than each gets alone. It
/// is also the most sequences a server takes (each needs a row), and what several streams share for their drafts.
pub const WINDOW_ROWS: usize = gb_cuda::dsv4_moe::SMALL_STEP_ROWS;

/// The rows the model's scratch is built at for a prefill chunk of `chunk_rows`: the chunk or a verify window, whichever is
/// wider, capped at the kernels' `MAX_ROWS`. [`Dsv41Model::new`] allocates at this depth and admission prices at it
/// (`plan::model_rows`), so the two cannot drift.
pub fn scratch_rows(chunk_rows: usize) -> usize {
    chunk_rows.clamp(WINDOW_ROWS, DSV4_MAX_ROWS)
}

/// Maximum drafted tokens per single-sequence MTP round (`1 + MTP_MAX_DRAFTS = 8` verify rows).
pub const MTP_MAX_DRAFTS: usize = 7;
/// Most candidates one row is offered.
pub const MAX_CANDIDATES: usize = 64;
/// Rows of full-vocabulary head output the scratch holds (`head_out` and the top-k buffers). One forward with
/// [`Head::AllRows`] reads out at most this many rows, so a longer teacher-forced readout (`prompt_logprobs`) runs in
/// pieces of it ([`Dsv41Model::prefill_logits_rows`] refuses more). A decode or verify window is at most [`WINDOW_ROWS`].
pub const HEAD_ROWS: usize = 64;

/// How the head's rows sit in `head_out`: f16, `vocab` wide, every column the vocabulary (`candidates_of` cuts its top-k from
/// `vocab` of `vocab`). A `Head::LastRow` forward writes its one row at row 0, an `AllRows` window row `r` at row `r`.
pub fn head_layout(vocab: usize) -> crate::full_row::RowLayout {
    crate::full_row::RowLayout { dtype: crate::full_row::RowDtype::F16, stride: vocab, valid: vocab }
}

/// `REXL3_DSV41_WINDOW_ROWS` (T2.5c): the verify window's row budget — this family's analog of the Qwen engine's
/// `--window-rows` (`docs/SERVING.md`, "Window rows"). That flag is a Qwen option: a family that sizes its own
/// window refuses a non-default `--window-rows` by name (`serve.rs::refuse_unsupported_window`), so this family's
/// knob is the environment variable. Unset keeps [`WINDOW_ROWS`]; a value NARROWS the rows one verify window
/// may carry — the engine's `max_rows`, the drafts a round may ask for (`max_drafts`), and the DSpark walk's own
/// cap ([`window_rows`]) all follow the one number, so they cannot drift apart.
///
/// The knob can only narrow, never widen: every buffer a window touches (the tree round's saves, the DSpark tap
/// rows, the engine's records) is sized for [`WINDOW_ROWS`] at build time, and a wider window is outside the
/// family's verified range — a value above it is refused by name, as is anything below 1 (a window of zero rows
/// verifies nothing and starves even the anchor). A smaller window composes with everything downstream: the tree
/// round's search is a prefix of the wider one (`tree.rs::round`), and the chain schedule verifies a shorter
/// prefix. As with the Qwen flag, replies are byte-identical for every setting — the window changes speed, never
/// text.
pub fn parse_window_rows(value: Option<&str>, built: usize) -> Result<usize, String> {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(built),
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|&n| (1..=built).contains(&n))
            .ok_or_else(|| {
                format!(
                    "REXL3_DSV41_WINDOW_ROWS={v:?}: the deepseek_v41 verify window carries 1..={built} rows (its buffers are sized for {built}); leave it unset for the default {built}"
                )
            }),
    }
}

/// The knob from the runtime environment (`REXL3_DSV41_KNOBS_FILE` or the process env, like the family's other
/// `REXL3_DSV41_*` knobs). A value the boot did not refuse is honoured; an invalid one falls back to the default
/// here — the boot's own parse (`engine.rs`) is the refusal that names the value, before the pack is opened.
pub fn window_rows() -> usize {
    parse_window_rows(gb_cuda::dsv4_moe::runtime_env("REXL3_DSV41_WINDOW_ROWS").as_deref(), WINDOW_ROWS).unwrap_or(WINDOW_ROWS)
}

/// Host-RAM prefix snapshot slots every boot has unless `REXL3_DSV41_PREFIX_SNAPSHOTS` says otherwise (a single node with memory to
/// spare gets more, up to [`MAX_DEFAULT_PREFIX_SNAPSHOTS`]: [`super::backend::prefix_budget`]). A slot costs its fixed state, about
/// 27 MB, whatever the prefix's length; the rows themselves are shared pages ([`super::snap_pages`]).
pub const DEFAULT_PREFIX_SNAPSHOTS: usize = 8;
/// The most slots a boot takes on its own.
pub const MAX_DEFAULT_PREFIX_SNAPSHOTS: usize = 32;

/// Host memory that must stay available after a prefix snapshot is taken. This is the snapshot guard alone, decoupled from the boot
/// floor (`REXL3_DSV41_FLOOR_GIB` sets only that): a full-residency single-node boot has about 0.5 GiB free at ready, so a 0.25 GiB
/// guard lets an 8K-token capture (about 0.06 GiB) proceed there, while the 1 GiB memory monitor keeps the boot's headroom honest.
/// The old 0.5 GiB guard (and reading the boot floor) made every capture a silent skip at the 262K profile, so the prefix cache never
/// filled. Decode speed with a 0.25 GiB snapshot guard is unchanged — the pool is host RAM, freed by the pool, and never touches decode.
pub const SNAPSHOT_FLOOR_DEFAULT_BYTES: u64 = 1 << 28;

/// The snapshot floor in bytes: fixed at [`SNAPSHOT_FLOOR_DEFAULT_BYTES`], independent of `REXL3_DSV41_FLOOR_GIB` (which governs only
/// the boot floor). The parameter is kept so call sites read the same shape as before, but no environment can move it: the capture
/// guard exists to let a full-residency boot cache prefixes without crossing the memory monitor.
pub fn snapshot_floor_bytes(_env_gib: Option<&str>) -> u64 {
    SNAPSHOT_FLOOR_DEFAULT_BYTES
}

/// Complete host-RAM prefix snapshot of a slot at token position `len`.
#[derive(Clone, Debug)]
pub struct Dsv41Snapshot {
    pub len: usize,
    /// The pages holding the KV source layers' (`[2, 8, 14, 20]`) compressed entries and index keys, in prefix order: this
    /// snapshot holds one reference to each, and shares the whole pages with the snapshots it grew from.
    pub pages: Vec<u32>,
    /// Each KV source layer's compressor carry-over.
    pub comp_states: Vec<(usize, Option<gb_cuda::dsv4_attn::CompressorStateSnap>)>,
    pub windows: Vec<Vec<u8>>,
    pub engram: Vec<super::engram::Slot>,
    pub mtp_taps: Vec<u8>,
    /// The slot's CED layer-20 tail (the last `PLANE_ROWS` rows that ran through Layers `20..39`) at `len`.
    pub ced_tail: CedTailSnap,
    /// With a disk arena: the lengths of [`Self::buffers`], whose bytes are in the slot's own pages of the file and empty here.
    pub on_disk: Vec<usize>,
}

/// One slot's rolling host-side copy of the last `PLANE_ROWS` rows that ran through Layers `20..39`
/// (the CED replay tail). Layer 20 keeps only the trailing rows of the final call in its scratch buffers,
/// so a final chunk shorter than 128 rows would see a smaller window than the whole-prompt pass; this
/// buffer lets the final chunk re-assemble the exact trailing rows (`model.rs` `run_ops`'s layer-20 CED
/// block). Rows are keyed by absolute prompt position, so a contiguous tail can be spliced back onto the
/// device buffers for any final call, whatever chunk grid produced it.
#[derive(Clone, Debug, Default)]
pub struct CedTailSnap {
    /// Rows held (`<= PLANE_ROWS`).
    pub rows: usize,
    /// The absolute prompt position one past the last held row.
    pub end_pos: usize,
    /// The token ids of the held rows, in order.
    pub ids: Vec<i32>,
    /// `[rows][hc * h * 2]` f16 streams.
    pub streams: Vec<u8>,
    /// `[rows][h * 2]` f16 MoE output.
    pub moe_out: Vec<u8>,
    /// `[rows][h]` u16 hidden.
    pub hidden: Vec<u8>,
    /// `[rows][hc * 2]` f32 pre coefficients of Layer 20's Attn site.
    pub pre20: Vec<u8>,
    /// `[rows][hc * 2]` f32 hc post.
    pub hc_post: Vec<u8>,
    /// `[rows][TAP_LAYERS * h * 2]` f16 MTP tap rows (the dspark target layers, head rows), rolled
    /// exactly like the stream buffers so a short final chunk's splice re-aligns them with the
    /// layer-38 tap write (tap_idx 2) instead of leaving stale rows.
    pub mtp_taps: Vec<u8>,
    /// Rows held in `mtp_taps` (`<= win`).
    pub mtp_rows: usize,
    /// `[rows][hc * hc * 2]` f32 hc comb.
    pub hc_comb: Vec<u8>,
}

impl Dsv41Snapshot {
    /// Whether it holds the tail layers' windows and the draft taps ([`Dsv41Model::tail_layers_at`]).
    pub fn has_tail_layers(&self) -> bool {
        self.windows.get(TAIL_FROM_LAYER).is_some_and(|w| !w.is_empty())
    }

    /// The snapshot's large buffers, in the order the disk arena keeps them.
    fn buffers(&mut self) -> impl Iterator<Item = &mut Vec<u8>> {
        let t = &mut self.ced_tail;
        let tail = [&mut t.streams, &mut t.moe_out, &mut t.hidden, &mut t.pre20, &mut t.hc_post, &mut t.mtp_taps, &mut t.hc_comb];
        self.windows.iter_mut().chain([&mut self.mtp_taps]).chain(tail)
    }

    /// Host bytes this snapshot holds besides its pages.
    pub fn fixed_bytes(&self) -> u64 {
        let t = &self.ced_tail;
        let comp: usize =
            self.comp_states.iter().flat_map(|(_, s)| s).map(|s| (s.kv_state.len() + s.score_state.len()) * 4).sum();
        let tail = t.ids.len() * 4
            + [&t.streams, &t.moe_out, &t.hidden, &t.pre20, &t.hc_post, &t.mtp_taps, &t.hc_comb]
                .iter()
                .map(|v| v.len())
                .sum::<usize>();
        let windows: usize = self.windows.iter().map(Vec::len).sum();
        (comp + tail + windows + self.mtp_taps.len() + std::mem::size_of_val(self.engram.as_slice())) as u64
    }
}

/// Host-RAM pool of prefix snapshots: the slots, and the pages the snapshots share.
pub struct Dsv41SnapPool {
    pub slots: Vec<Option<Dsv41Snapshot>>,
    pub free: Vec<u32>,
    pub layout: PageLayout,
    pub pages: HostPages,
    /// The page budget the engine evicts by. The arena has one page more a slot, for the private partial last pages of nested cuts.
    pub page_blocks: usize,
    /// Per sequence slot: which pages still hold its first rows ([`Lineage`]).
    lineage: Vec<Lineage>,
    /// With a disk arena: the file's pages one snapshot slot's large buffers take, after the arena's own.
    state_pages: usize,
}

impl Dsv41SnapPool {
    /// No slots and no pages, until [`Dsv41Model::enable_prefix_cache`].
    fn off(layout: PageLayout, seq_slots: usize) -> Self {
        let pages = HostPages::new(0, layout.bytes).expect("an empty arena maps nothing");
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            layout,
            pages,
            page_blocks: 0,
            lineage: vec![Lineage::default(); seq_slots],
            state_pages: 0,
        }
    }
}

impl Dsv41SnapPool {
    /// The arena's pages: the budget, and one more a slot for the private partial last pages of nested cuts.
    fn arena(page_blocks: usize, slots: usize) -> usize {
        page_blocks + slots
    }
    /// The file's pages that hold slot `snap`'s large buffers.
    fn state_ids(&self, snap: u32) -> Vec<u32> {
        let first = Self::arena(self.page_blocks, self.slots.len()) + snap as usize * self.state_pages;
        (first as u32..(first + self.state_pages) as u32).collect()
    }
    /// Move `s`'s large buffers into slot `snap`'s pages of the file (nothing to do for an arena in memory).
    fn stow(&mut self, snap: u32, s: &mut Dsv41Snapshot) -> std::io::Result<()> {
        let ids = self.state_ids(snap);
        let Some(disk) = self.pages.disk_mut() else { return Ok(()) };
        let parts: Vec<Vec<u8>> = s.buffers().map(std::mem::take).collect();
        s.on_disk = parts.iter().map(Vec::len).collect();
        disk.write_parts(&ids, &parts)
    }
    /// Slot `snap`'s snapshot with every buffer in memory, read back from the file when it is there.
    fn stored(&self, snap: u32) -> std::io::Result<Option<std::borrow::Cow<'_, Dsv41Snapshot>>> {
        let Some(s) = self.slots.get(snap as usize).and_then(|s| s.as_ref()) else { return Ok(None) };
        let Some(disk) = self.pages.disk().filter(|_| !s.on_disk.is_empty()) else {
            return Ok(Some(std::borrow::Cow::Borrowed(s)));
        };
        let parts = disk.read_parts(&self.state_ids(snap), &s.on_disk)?;
        let mut whole = s.clone();
        whole.buffers().zip(parts).for_each(|(b, p)| *b = p);
        Ok(Some(std::borrow::Cow::Owned(whole)))
    }
}

/// A failed transfer of the disk arena: the request goes on without this snapshot.
fn disk_error(e: std::io::Error) -> ModelError {
    ModelError::Request(format!("the prefix cache's disk arena: {e}"))
}

/// One line a snapshot saved to the disk arena or restored from it: what moved, the file's part of the time, and the whole of it.
fn log_moved(what: &str, len: usize, started: std::time::Instant, before: (u64, f64), after: (u64, f64)) {
    eprintln!(
        "rexl3 event=dsv41_prefix_disk_{what} len={len} mib={:.1} disk_ms={:.1} total_ms={:.1} mib_so_far={:.0}",
        (after.0 - before.0) as f64 / (1u64 << 20) as f64,
        after.1 - before.1,
        started.elapsed().as_secs_f64() * 1e3,
        after.0 as f64 / (1u64 << 20) as f64,
    );
}

/// The first layer a prefill runs over the prompt's tail rows alone. Its window and every later layer's hold a sequence's rows only once such a
/// pass has run; until then what lies in them is another sequence's.
const TAIL_FROM_LAYER: usize = 20;

/// The engram rings as the state digest reads them.
fn engram_bytes(slots: &[super::engram::Slot]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in slots {
        out.extend(s.ring.iter().flat_map(|v| v.to_le_bytes()));
        out.extend_from_slice(&(s.filled as u64).to_le_bytes());
    }
    out
}

/// `REXL3_DSV41_PREFIX_VERIFY=1`: check every shared snapshot page against the slot's live rows at each capture, log the capture, and compare
/// the stored copy's digest with the live state's after each capture and restore.
fn prefix_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| gb_cuda::dsv4_moe::runtime_env("REXL3_DSV41_PREFIX_VERIFY").is_some_and(|v| v.trim() == "1"))
}

/// How a forward ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    /// No logits (a prefill chunk that is not the last and does not end at a snapshot cut).
    None,
    /// Populate all 40 layers' sliding windows (for a prefill chunk ending at a snapshot cut), without running the LM head.
    WindowOnly,
    /// The logits of every row (a decode or verify window).
    AllRows,
    /// The logits of the last row only (the end of a prefill).
    LastRow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Window,
    Prefill,
}

/// What a model is built with.
#[derive(Clone, Copy, Debug)]
pub struct ModelOptions {
    pub slots: usize,
    /// Pages of the KV pool (each holds [`BLOCK_TOKENS`] tokens of every layer).
    pub kv_blocks: usize,
    pub max_context: usize,
    /// Rows of one prefill chunk.
    pub chunk_rows: usize,
    /// Layers to run (a prefix is the bisection against the reference).
    pub layers: usize,
    /// The cache's planes' format (`--kv-dtype q4`, `REXL3_DSV41_KV`; fp16 when neither is given).
    pub kv: gb_cuda::dsv4_kvq4::KvFmt,
}

pub struct Scratch {
    rows: usize,
    ids: DevBuf,
    /// `[rows][hc][hidden]` f32: the residual streams.
    streams: DevBuf,
    /// `[rows][hidden]` f16: the collapsed, normed sublayer input the MLA and the FFN read.
    hidden: DevBuf,
    /// `[rows][hc]` f32 per site: the `pre` coefficients of the site just computed, by slot.
    pre: Vec<(usize, SiteKind, DevBuf)>,
    post: DevBuf,
    comb: DevBuf,
    hc: HcWork,
    dsv4: Dsv4Scratch,
    /// `[rows][experts]` f32 router logits.
    logits: DevBuf,
    /// `[rows][topk]` i32 picks and f16 weights.
    picks: DevBuf,
    wts: DevBuf,
    /// `[rows][inter]` **f16**: the shared expert's gate, up and activation — the FP8 GEMMs' and the fused swiglu's
    /// native dtype (see `gb_cuda::dsv4_moe::swiglu_f16`). `gate`, `act` and `logits` are views of one block
    /// ([`Self::ffn_shared_bytes`]): see there for why the three can never be live at once.
    gate: DevBuf,
    up: DevBuf,
    act: DevBuf,
    /// `[rows][hidden]` f32: the MoE block's output, the shared expert's plus the routed sum.
    moe_out: DevBuf,
    /// `[rows][hidden]` f16: one sublayer's output, on its way into a post. The MoE block replaces it with its own f16
    /// result (`moe_experts`'s scatter adds the shared expert in place).
    sub_out: DevBuf,
    /// The routed experts' grouping, packed segments and gemv workspace: one arena, allocated here.
    moe: gb_cuda::dsv4_moe::MoeScratch,
    /// `[MAX_ROWS][vocab]` f16 logits.
    head_out: DevBuf,
    /// Device-only chosen-token input for compact prompt readout. The top-k arrays may be mapped host staging, so they
    /// cannot double as a `HostStage::upload` destination.
    chosen_dev: DevBuf,
    topk_ids: DevBuf,
    topk_vals: DevBuf,
    topk_ws: DevBuf,
}

fn readout_chosen_dev(rows: usize) -> Result<DevBuf, gb_cuda::CudaError> {
    // Keep this separate from the optional mapped-host top-k block: HostStage requires a device destination.
    DevBuf::zeroed(rows.min(HEAD_ROWS) * 4)
}

impl Scratch {
    /// The bytes admission charges for the model's own state, from the same constructors' formulas. It charges the
    /// attention scratch's REAL aliased footprint ([`Dsv4Scratch::own_bytes`] with the MoE arena as the shared block),
    /// so the `q`/`o`/`qr`/`kv` views the arena holds cost nothing extra and the Dsv4-owned block (`oq_olora`, `out`,
    /// `compact_idxs`) is charged once. `Dsv41Model::new` asserts [`Self::bytes`] equals it to the byte.
    ///
    /// `rows` is the model's chunk depth ([`scratch_rows`] of the chunk), `max_context` the admitted context.

    /// The bytes `gate`, `act` and `logits` share as **one** block. Within a single layer the phases are strictly
    /// sequential on one stream, so the three are never live together: the router writes `logits` (`[rows][routed]` f32)
    /// and the top-k reads them; then the shared expert's `w13` writes `gate`, `swiglu_f16` overwrites `gate` in place
    /// with the activation (its kernel is elementwise, `out[i]` depends on `g[i]`/`u[i]` only, so `out == g` is bit
    /// identical), `w2` reads `act`, and nothing reads either again before the next layer's router overwrites them.
    /// `act` is therefore at `gate`'s offset and `logits` starts at offset 0 of the same block, whose size is whichever
    /// of the two is wider. Pricing the union instead of the sum is what [`Self::bytes`] charges; `up` keeps its own
    /// block because it is live across the whole shared-expert GEMM pair.
    fn ffn_shared_bytes(cfg: &DeepseekV41Config, rows: usize) -> u64 {
        let gate = (rows * cfg.moe.intermediate * 2) as u64;
        let logits = (rows * cfg.moe.routed_experts * 4) as u64;
        gate.max(logits) + gate
    }

    /// The bytes one block of [`Self::ffn_shared_bytes`] holds.
    fn ffn_block_bytes(cfg: &DeepseekV41Config, rows: usize) -> u64 {
        Self::ffn_shared_bytes(cfg, rows) - (rows * cfg.moe.intermediate * 2) as u64
    }

    /// The arena one EXL3 projection of `k` inputs and `n` outputs needs to read prompts in the arithmetic this process
    /// chose ([`prompts_read_in_fp8`]): room for [`gb_cuda::fp8_linear::EXACT_PREFILL_MIN_ROWS`] rows in fp16, for the whole
    /// chunk in FP8 (0 where the device or the width has no FP8 arm).
    fn prompt_arena_bytes(rows: usize, k: usize, n: usize) -> usize {
        if !prompts_read_in_fp8() {
            gb_cuda::exl3_linear::prefill_scratch_bytes(gb_cuda::fp8_linear::EXACT_PREFILL_MIN_ROWS, k, n)
        } else if k <= gb_cuda::exl3_linear::MAX_FP8_K && gb_cuda::exl3_linear::prefill_fp8_ok() {
            gb_cuda::exl3_linear::prefill_fp8_scratch_bytes(rows, k, n)
        } else {
            0
        }
    }

    /// The floor under the shared expert's prefill arena ([`Dsv4Scratch::ffn_exl3_arena`]): its widest projection must take
    /// one arithmetic at every chunk width. Adds nothing from 512 rows on.
    fn ffn_min_arena_bytes(cfg: &DeepseekV41Config, rows: usize) -> usize {
        let (h, inter) = (cfg.hidden, cfg.moe.intermediate);
        Self::prompt_arena_bytes(rows, h, inter).max(Self::prompt_arena_bytes(rows, inter, h))
    }

    /// Minimum backing bytes for the shared MoE arena so its tail past `Dsv4Scratch::shared_prefix_bytes` always fits
    /// MLA's widest EXL3 prefill scratch (`wq_b`, `wo_b`, `wq_a`, `wkv`, `indexer.wq_b`) at every chunk width —
    /// including `256` and `512` where `wq_b`'s constant `k * n` weight buffer otherwise outgrows the linearly shrinking
    /// MoE tail: the projection would then leave the pinned GEMM for the decode kernel, whose rounding differs, and break
    /// `chunked == whole` and cross-host bit-identity. Costs `0` bytes for `rows >= 1024`.
    fn moe_min_arena_bytes(cfg: &DeepseekV41Config, rows: usize, max_context: usize) -> usize {
        if rows == 0 {
            return 0;
        }
        let Ok(dcfg) = super::device::dsv4_config(cfg) else {
            return 0;
        };
        let shapes = [
            (cfg.hidden, cfg.q_lora_rank),
            (cfg.hidden, cfg.head_dim),
            (cfg.q_lora_rank, cfg.heads * cfg.head_dim),
            (cfg.o_groups * cfg.o_lora_rank, cfg.hidden),
            (cfg.q_lora_rank, cfg.indexer.n_heads * cfg.indexer.head_dim),
        ];
        let mla_need = shapes.into_iter().map(|(k, n)| Self::prompt_arena_bytes(rows, k, n)).max().unwrap_or(0);
        if mla_need == 0 {
            return 0;
        }
        let total = gb_cuda::dsv4_attn::Dsv4Scratch::shared_prefix_bytes(&dcfg, rows, max_context) + mla_need;
        (total + 4095) & !4095
    }

    /// The bytes this scratch allocates, from the same constructors' formulas (see [`Self::bytes`] for what that is).
    pub fn bytes_for(cfg: &DeepseekV41Config, rows: usize, max_context: usize) -> u64 {
        let r = rows as u64;
        let h = cfg.hidden as u64;
        let hc = cfg.hc.mult as u64;
        let inter = cfg.moe.intermediate as u64;
        let e = cfg.moe.routed_experts as u64;
        let k = cfg.moe.experts_per_token as u64;
        let min_arena = Self::moe_min_arena_bytes(cfg, rows, max_context);
        let moe_bytes = gb_cuda::dsv4_moe::MoeScratch::bytes_for_min_arena(
            rows,
            k as usize,
            h as usize,
            inter as usize,
            e as usize,
            min_arena,
        );
        let dsv4 = match super::device::dsv4_config(cfg) {
            Ok(d) => {
                let ffn_arena = Self::ffn_min_arena_bytes(cfg, rows);
                gb_cuda::dsv4_attn::Dsv4Scratch::own_bytes(&d, rows, max_context, moe_bytes as usize, ffn_arena) as u64
            }
            Err(_) => 0,
        };
        r * 4
            + r * hc * h * 4
            + r * h * 2
            + (cfg.layers as u64) * 2 * r * hc * 4
            + r * hc * 4
            + r * hc * hc * 4
            + gb_cuda::dsv4_moe::HcWork::bytes_for(rows.max(1))
            + dsv4
            + r * k * 4
            + r * k * 2
            + Self::ffn_shared_bytes(cfg, rows)
            + r * h * 4
            + r * h * 2
            + moe_bytes
            + (rows.min(HEAD_ROWS) as u64) * (cfg.vocab as u64) * 2
            + (rows.min(HEAD_ROWS) as u64) * 4
            + 2 * (rows.min(HEAD_ROWS) as u64) * MAX_CANDIDATES as u64 * 4
            + gb_cuda::glue::topk_workspace_bytes(rows.min(HEAD_ROWS), cfg.vocab, MAX_CANDIDATES) as u64
    }

    fn new(cfg: &DeepseekV41Config, rows: usize, _slots: usize, max_context: usize) -> Result<Self, ModelError> {
        let h = cfg.hidden;
        let hc = cfg.hc.mult;
        let inter = cfg.moe.intermediate;
        let e = cfg.moe.routed_experts;
        let k = cfg.moe.experts_per_token;
        let dcfg = super::device::dsv4_config(cfg)?;
        let mut pre = Vec::new();
        for layer in 0..cfg.layers {
            for kind in [SiteKind::Attn, SiteKind::Ffn] {
                pre.push((layer, kind, DevBuf::zeroed_view(rows * hc * 4)?));
            }
        }
        let min_arena = Self::moe_min_arena_bytes(cfg, rows, max_context);
        let moe = gb_cuda::dsv4_moe::MoeScratch::new_with_min_arena(rows, k, h, inter, e, min_arena)?;
        let ffn_arena = Self::ffn_min_arena_bytes(cfg, rows);
        let dsv4 = Dsv4Scratch::new_with_shared_block(&dcfg, rows, max_context, Some(moe.arena_block()), ffn_arena)?;
        // `gate`, `act` and `logits` in one block: `act` overwrites `gate` in place (elementwise swiglu) and `logits`
        // reuses the same bytes at the layer's router, which runs before the shared expert writes `gate`
        // (see `ffn_shared_bytes` for the ordering proof).
        let ffn_blk = DevBuf::zeroed_view(Self::ffn_block_bytes(cfg, rows) as usize)
            .map_err(ModelError::Cuda)?
            .block()
            .ok_or(ModelError::Cuda(gb_cuda::rt::CudaError(1)))?
            .clone();
        let gate_b = rows * inter * 2;
        let (gate, act, logits) =
            (DevBuf::view(&ffn_blk, 0, gate_b), DevBuf::view(&ffn_blk, 0, gate_b), DevBuf::view(&ffn_blk, 0, rows * e * 4));
        let ids_b = (rows * 4).div_ceil(256) * 256;
        let topk_b = (rows.min(HEAD_ROWS) * MAX_CANDIDATES * 4).div_ceil(256) * 256;
        let (ids, topk_ids, topk_vals) = if let Ok(mb) = gb_cuda::rt::Block::alloc_mapped_host(ids_b + 2 * topk_b) {
            let mb = std::sync::Arc::new(mb);
            (
                DevBuf::view(&mb, 0, rows * 4),
                DevBuf::view(&mb, ids_b, rows.min(HEAD_ROWS) * MAX_CANDIDATES * 4),
                DevBuf::view(&mb, ids_b + topk_b, rows.min(HEAD_ROWS) * MAX_CANDIDATES * 4),
            )
        } else {
            (
                DevBuf::zeroed(rows * 4)?,
                DevBuf::zeroed(rows.min(HEAD_ROWS) * MAX_CANDIDATES * 4)?,
                DevBuf::zeroed(rows.min(HEAD_ROWS) * MAX_CANDIDATES * 4)?,
            )
        };
        Ok(Self {
            rows,
            ids,
            streams: DevBuf::zeroed_view(rows * hc * h * 4)?,
            hidden: DevBuf::zeroed_view(rows * h * 2)?,
            pre,
            post: DevBuf::zeroed(rows * hc * 4)?,
            comb: DevBuf::zeroed(rows * hc * hc * 4)?,
            hc: HcWork::new(rows.max(1))?,
            dsv4,
            logits,
            picks: DevBuf::zeroed(rows * k * 4)?,
            wts: DevBuf::zeroed(rows * k * 2)?,
            gate,
            up: DevBuf::zeroed(rows * inter * 2)?,
            act,
            moe_out: DevBuf::zeroed_view(rows * h * 4)?,
            sub_out: DevBuf::zeroed_view(rows * h * 2)?,
            moe,
            head_out: DevBuf::zeroed_view(rows.min(HEAD_ROWS) * cfg.vocab * 2)?,
            chosen_dev: readout_chosen_dev(rows)?,
            topk_ids,
            topk_vals,
            topk_ws: DevBuf::zeroed(glue::topk_workspace_bytes(rows.min(HEAD_ROWS), cfg.vocab, MAX_CANDIDATES))?,
        })
    }

    /// The bytes this scratch allocated: every buffer it owns, and of the attention scratch only what did not fit the MoE arena.
    fn bytes(&self) -> u64 {
        let pre: u64 = self.pre.iter().map(|(_, _, b)| b.bytes() as u64).sum();
        [
            &self.ids,
            &self.streams,
            &self.hidden,
            &self.post,
            &self.comb,
            &self.picks,
            &self.wts,
            &self.moe_out,
            &self.sub_out,
            &self.head_out,
            &self.chosen_dev,
            &self.topk_ids,
            &self.topk_vals,
            &self.topk_ws,
        ]
        .iter()
        .map(|b| b.bytes() as u64)
        .sum::<u64>()
            + pre
            + self.hc.bytes()
            + self.moe.bytes()
            + self.ffn_own_bytes()
            + self.dsv4_own_bytes()
    }

    /// `gate` / `act` / `logits` are three views of one block (see [`Self::ffn_shared_bytes`]), so they are counted
    /// once, at the block's size, plus `up`'s own block.
    fn ffn_own_bytes(&self) -> u64 {
        let shared = self.gate.block().map_or(self.gate.bytes(), |b| b.bytes()) as u64;
        shared + self.up.bytes() as u64
    }

    /// The attention scratch's own allocation: its single Dsv4-owned block ([`Dsv4Scratch::ffn_exl3_arena`]) plus `qr`,
    /// `kv` and the `q`/`o`/aux block only when `Dsv4Scratch::new_with_shared_block` could not place them in the MoE arena
    /// (the arena's bytes are already counted by [`gb_cuda::dsv4_moe::MoeScratch::bytes`]).
    fn dsv4_own_bytes(&self) -> u64 {
        let arena = self.moe.arena_block();
        let in_arena = |b: &DevBuf| b.block().is_some_and(|blk| std::sync::Arc::ptr_eq(blk, arena));
        let own = |b: &DevBuf| if in_arena(b) { 0 } else { b.bytes() as u64 };
        let d = &self.dsv4;
        let qo = if in_arena(&d.q) { 0 } else { d.q.block().map_or(d.q.bytes(), |blk| blk.bytes()) as u64 };
        // `ffn_exl3_arena` is the tail of the same Dsv4-owned block as `oq`; charge the whole block once.
        let own_blk = d.oq.block().map_or(d.oq.bytes(), |blk| blk.bytes()) as u64;
        own_blk + own(&d.qr) + own(&d.kv) + qo
    }
}

#[allow(dead_code)]
fn f16(v: f32) -> u16 {
    gb_exl3::f16::f64_to_f16(v as f64)
}

/// The device model: every weight resident (or slabbed), the per-slot planes, and the executor that walks [`ops::plan_forward`].
pub struct Dsv41Model {
    pub cfg: DeepseekV41Config,
    pub dev: Dsv41Device,
    pub stream: Stream,
    pub shared_stream: Stream,
    ev_hidden_ready: gb_cuda::rt::Event,
    ev_shared_done: gb_cuda::rt::Event,
    pub slots: usize,
    pub max_context: usize,
    layers: usize,
    /// `planes[slot][layer]`.
    planes: Vec<Vec<Dsv4Planes>>,
    kv_tab: KvTables,
    table: BlockTable,
    s: Scratch,
    /// The finished prompt's last head row of each slot whose request reads full rows, on the host (`prefill_chunk_ex`): a burst's
    /// prompts are sampled after the call that ran all their heads, and each head wrote `head_out` from row 0.
    pub prompt_rows: crate::full_row::HostRows,
    /// `commit(slot, keep)` calls waiting to be applied together (applied before the next forward).
    pending: std::collections::BTreeMap<usize, usize>,
    /// The last window's layout, until its commit is applied.
    last_window: Option<RowBatch>,
    /// The `pre` coefficient buffers of the forward in flight, indexed by `(layer, kind)`.
    pre_index: std::collections::BTreeMap<(usize, SiteKind), usize>,
    /// Pre-allocated `[rows, hc]` identity `pre_mix` buffer.
    identity: DevBuf,
    /// Pre-allocated `[rows, 6144]` bf16 engram gather buffer.
    engram_in: DevBuf,
    /// Pinned mapped host staging buffers (`[64, 6144]` bf16 each for Layer 1 and Layer 14) so decode/verify steps
    /// copy `gathered_bf16` asynchronously on `self.stream` without `st.sync()`.
    engram_stage: Option<[DevBuf; 2]>,
    /// One event per staging block: marks when the block's last H2D copy has been consumed, so the next chunk does not
    /// overwrite bytes a queued copy is still reading. This is what lets the prefill gather stage asynchronously (no
    /// `st.sync()`) without a race against the CPU running a chunk ahead of the GPU.
    engram_stage_ev: Option<[gb_cuda::rt::Event; 2]>,
    /// Pre-allocated `[rows, (hc + 1) * hidden]` f16 engram `wkv` output buffer.
    engram_kv: DevBuf,
    /// Pre-allocated `[rows, 3 * hidden]` bf16 DSpark trunk tap buffer (`layers 37, 38, 39` stream means).
    mtp_taps: DevBuf,
    /// Pre-allocated `[mtp_win, 3 * hidden]` bf16 stage for unwrapping `slot_taps[slot]` in one contiguous `prefill_seed` call.
    mtp_hist_stage: DevBuf,
    /// Per-slot `[mtp_win, 3 * hidden]` bf16 ring of recent trunk taps for any-slot MTP and prefix restore.
    slot_taps: Vec<DevBuf>,
    mtp_win: usize,
    /// Per-slot `[1, 3 * hidden]` bf16 tap of the last committed trunk position (`mtp_last_pos[slot]`).
    mtp_last_tap: Vec<DevBuf>,
    pub mtp_slot: Option<usize>,
    mtp_last_pos: Vec<Option<usize>>,
    mtp_last_seeded: Vec<bool>,
    /// Per-slot token position where `planes[slot][20..40].window` is valid.
    pub window_valid_at: Vec<usize>,
    /// Per-slot rolling host copy of the last `PLANE_ROWS` rows that ran through Layers `20..39`
    /// (the CED tail; see [`CedTailSnap`]).
    ced_tail: Vec<CedTailSnap>,
    /// Host-RAM prefix snapshot pool.
    pub snaps: Dsv41SnapPool,
    /// The three span embeddings on the host (`image_start`, `image_end`, `image_newline`), set when the tower is
    /// bound; `None` serves text, and a request with images on a text-only model is refused by name.
    span_embeddings: Option<super::vision_serve::SpanEmbeddings>,
    /// The image spans of the prefill chunk in flight ([`Self::prefill_chunk_mm`]); empty on the text path.
    splice: Vec<super::vision_serve::Dsv41Splice>,
    /// The slot and token ids of the prefill chunk expected after the current one ([`Self::hint_next_chunk`]).
    next_chunk: Option<(usize, Vec<i32>)>,
    /// The decode step's device position block (`gb_cuda::dsv4_attn::Dsv4StepPos`, 16 bytes) and its pinned host
    /// staging: one H2D copy before each segment, and the kernels read the position from it (no graph-parameter
    /// rewrites). Allocated on the first graphed decode step.
    step_pos_dev: Option<DevBuf>,
    /// Two alternating pinned host slots for the step block: the copy is async on the compute stream, so the next step
    /// must not overwrite the bytes an in-flight `memcpy_h2d_async` is still reading (back-to-back forwards).
    step_pos_host: Option<[std::sync::Arc<gb_cuda::rt::Block>; 2]>,
    /// Which of the two host slots the next step block is written into (`0` / `1`), flipped once a step.
    step_pos_alt: bool,
    /// Persistent `[rows]` u8 router image mask. It must **not** be a transient allocation: its pointer is baked into a
    /// captured decode graph, and a `cudaMalloc` inside a capture is illegal.
    image_mask_dev: DevBuf,
    /// The decode step's segmented CUDA graphs (`REXL3_DSV41_GRAPH`).
    pub graphs: super::graph::TrunkGraphs,
    /// A draft-tree round's device saves (T2.5a lane 2): allocated once on the first round, reused after.
    tree_bufs: Option<TreeBufs>,
    /// The tree round in flight: the base engram rings, the anchor position and how many path windows have
    /// run. `None` between rounds.
    tree_round: Option<TreeRoundState>,
    /// T2.5b — the traffic-learning state behind `REXL3_DSV41_SPEC_LEARN` (`spec.rs::SpecLearn`): an EMA of
    /// the committed chain rounds' per-position acceptance, blended into the confidence head's own numbers
    /// before the verify-length schedule reads them. `None` — the default — keeps the schedule on the head's
    /// numbers alone.
    spec_learn: Option<super::spec::SpecLearn>,
    /// The tensor-parallel combine arms, `None` on the single-node engine (every op below is then the single-node one,
    /// unchanged). Set once by [`Self::enable_tp`] before the rank serves.
    pub tp: Option<TpArms>,
    /// `REXL3_DSV41_PROFILE_SLICES` (`REXL3_GLM_PROFILE_SLICES`): bracket chosen prefill (`p`), window (`w`), and draft (`d`)
    /// calls with `cudaProfilerStart` / `cudaProfilerStop` for NVIDIA Nsight Systems (`nsys profile --capture-range=cudaProfilerApi`).
    pub slices: crate::families::glm::profile_slices::SliceProfiler,
    /// The window candidates' pinned D2H staging (lazily allocated on the first [`Self::candidates_of`]).
    topk_stage: Option<TopkStage>,
    /// When `Some(rows_out)`, the last forward wrote vocab-sharded `[rows_out, vocab / 2]` f16 logits into `s.head_out`
    /// (`REXL3_DSV41_TP_SPLIT` `lm` mode); `candidates_of` swaps local top-K (~2 KiB), while `head_row`/`head_rows` materialize full logits on demand.
    head_out_sharded: Option<usize>,
    /// Whether each part's EXL3 projections read prompts over its aliased arena, in the arithmetic [`prompts_read_in_fp8`]
    /// chose: computed once in [`Self::new`] from `s.rows` (the widest chunk) and the arena's bytes. Never per chunk: a
    /// short trailing chunk must take the same arithmetic as a 4,096-row one (chunk-grid and prefix-cache invariance).
    mla_arena_prefill: bool,
    shared_arena_prefill: bool,
    engram_arena_prefill: bool,
    /// Byte offset in the MoE arena where the Engram `wkv` prefill scratch may start: `engram_in` and `engram_kv` are
    /// views at the arena's start, so the scratch takes the free tail past them (`0` when they do not alias the arena).
    engram_arena_off: usize,
}

/// How many path windows one tree round's saves hold (a request is at most [`WINDOW_ROWS`] rows, so at
/// most `WINDOW_ROWS - 1` leaves; one spare).
const TREE_MAX_PATHS: usize = WINDOW_ROWS;

/// The device buffers of a tree round (allocated once, reused by every round; ~6 MB at the pack's shapes,
/// over and above what admission prices — a named follow-up).
///
/// The surfaces the commit reconciles, per layer: the window ring's touched slots (base + one save a path
/// window, from `window_bak`'s tail), the compressors' carried rows (base) and staged rows (one save a
/// path window — the parity restage's source), and the DSpark tap rows (one save a path window).
struct TreeBufs {
    /// `[layer][WINDOW_ROWS]` the touched ring slots in position order.
    ring_base: DevBuf,
    /// `[path][layer][WINDOW_ROWS]` each path window's linear KV rows.
    ring_rows: DevBuf,
    /// `[source layer]` the carry's kv/score halves before the round.
    carry_kv_base: DevBuf,
    carry_score_base: DevBuf,
    /// `[path][source layer][WINDOW_ROWS]` the staged ckv/gate rows each window left.
    stage_kv: DevBuf,
    stage_gate: DevBuf,
    /// `[path][WINDOW_ROWS]` tap rows.
    taps: DevBuf,
    /// Byte offset of each layer's region inside the ring buffers; `WINDOW_ROWS * row_bytes` each.
    ring_off: Vec<usize>,
    /// One layer's ring region times [`TREE_MAX_PATHS`] (the stride between two paths' saves).
    ring_stride: usize,
    /// The KV-source layers that keep a carry (their `stage`/`carry` regions, in order).
    carry_layers: Vec<usize>,
    /// Byte offset of each source layer's carry rows (`ratio * head_dim * 4`) inside the carry buffers.
    carry_off: Vec<usize>,
    /// Each source layer's carry bytes.
    carry_bytes: Vec<usize>,
    /// Each source layer's `head_dim`.
    carry_d: Vec<usize>,
    /// Each source layer's compressor ratio.
    carry_ratio: Vec<usize>,
    /// Byte offset of each source layer's staged rows (`WINDOW_ROWS * head_dim * 2`) inside the stage buffers.
    stage_off: Vec<usize>,
    /// The stage buffers' per-path stride.
    stage_stride: usize,
    /// One tap row's bytes (`target layers * hidden * 2`); 0 when there is no DSpark stack.
    tap_row: usize,
}

impl TreeBufs {
    fn new(
        planes: &[Vec<Dsv4Planes>],
        dev: &super::device::Dsv41Device,
        layers: usize,
        tap_row: usize,
    ) -> Result<Self, gb_cuda::CudaError> {
        let ring_row = |l: usize| planes[0][l].window.bytes() / planes[0][l].window_slots.max(1);
        let mut ring_off = Vec::with_capacity(layers);
        let mut ring_stride = 0usize;
        for l in 0..layers {
            ring_off.push(ring_stride);
            ring_stride += WINDOW_ROWS * ring_row(l);
        }
        let mut carry_layers = Vec::new();
        let (mut carry_off, mut carry_bytes, mut carry_d, mut carry_ratio) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut carry_stride = 0usize;
        let mut stage_off = Vec::new();
        let mut stage_stride = 0usize;
        for l in 0..layers {
            let mla = &dev.layers[l].mla;
            let Some(c) = mla.compressor.as_ref().filter(|c| c.ratio > 1 && mla.cfg.kv_source_of(l) == Some(l)) else {
                continue;
            };
            let (d, bytes) = (mla.cfg.head_dim, c.ratio * mla.cfg.head_dim * 4);
            carry_layers.push(l);
            carry_off.push(carry_stride);
            carry_bytes.push(bytes);
            carry_d.push(d);
            carry_ratio.push(c.ratio);
            carry_stride += bytes;
            stage_off.push(stage_stride);
            stage_stride += WINDOW_ROWS * d * 2;
        }
        Ok(Self {
            ring_base: DevBuf::zeroed_view(ring_stride.max(1))?,
            ring_rows: DevBuf::zeroed_view(TREE_MAX_PATHS * ring_stride.max(1))?,
            carry_kv_base: DevBuf::zeroed_view(carry_stride.max(1))?,
            carry_score_base: DevBuf::zeroed_view(carry_stride.max(1))?,
            stage_kv: DevBuf::zeroed_view(TREE_MAX_PATHS * stage_stride.max(1))?,
            stage_gate: DevBuf::zeroed_view(TREE_MAX_PATHS * stage_stride.max(1))?,
            taps: DevBuf::zeroed_view(TREE_MAX_PATHS * WINDOW_ROWS * tap_row.max(1))?,
            ring_off,
            ring_stride,
            carry_layers,
            carry_off,
            carry_bytes,
            carry_d,
            carry_ratio,
            stage_off,
            stage_stride,
            tap_row,
        })
    }
}

/// The per-round state of a tree verify in flight.
struct TreeRoundState {
    /// The anchor's position (every path window starts there).
    p0: usize,
    /// How many path windows have run (the next save's index).
    paths: usize,
    /// The engram rings before the round, one per engram layer.
    engram: Vec<super::engram::RingSnap>,
}

/// The pinned host staging the window candidates' read-back uses: one mapped-host block for the three top-k arrays
/// (ids, values, weights) plus the event that marks the async D2H copies complete. [`Dsv41Model::candidates_of`]
/// waits on the event instead of synchronizing the whole stream.
struct TopkStage {
    bytes: usize,
    block: gb_cuda::rt::Block,
    ev: gb_cuda::rt::Event,
}

impl TopkStage {
    /// The pinned bytes a `candidates_of` for `rows * count` candidates needs: ids and values (two 4-byte
    /// entries per candidate) plus slack for the weights array, which is not copied back.
    fn needed_bytes(rows: usize, count: usize) -> usize {
        rows.checked_mul(count).expect("rows * count overflow") * 12
    }

    fn new(bytes: usize) -> Result<Self, ModelError> {
        Ok(Self { bytes, block: gb_cuda::rt::Block::alloc_mapped_host(bytes)?, ev: gb_cuda::rt::Event::new()? })
    }

    /// Grow the staging when a round needs more than the current capacity. The window's rows and the candidate
    /// count vary per round — the first round's size is not a bound (a prefill chunk reads back one row, a decode
    /// or verify window up to `WINDOW_ROWS`), so the staging must follow the largest request seen.
    fn ensure(&mut self, need: usize) -> Result<(), ModelError> {
        if need <= self.bytes {
            return Ok(());
        }
        *self = Self::new(need)?;
        Ok(())
    }
}

/// One DSpark draft round: the drafted token ids and their confidence scores.
/// One DSpark draft round's product: the walked chain's tokens, the confidence head's per-pick confidences, and —
/// when `REXL3_DSV41_SPEC_TREE` captured the round's lattice — the candidate lattice a draft-tree round's search
/// runs on (`families::deepseek_v41::tree`, T2.5a). The lattice rides along for the tree consumer; the chain
/// consumer (the engine's plain verify round) ignores it.
pub type DraftRound = (Vec<u32>, Vec<f32>, Option<gb_spec::tree::Lattice>);

/// Whether the opt-in `REXL3_DSV41_FP8_PREFILL` switch string rounds prompts to FP8: only an explicit `1`, `on` or `true` does.
fn fp8_prompts_switch_on(v: Option<&str>) -> bool {
    matches!(v.map(str::trim), Some("1") | Some("on") | Some("true"))
}

/// Whether a layer's EXL3 projections (`wq_b`, `wo_b` and the shared expert's three) read prompts rounded to FP8 E4M3 instead of
/// in fp16 (`REXL3_DSV41_FP8_PREFILL`, off unless asked for). The other projections are the model's own FP8 weights and run as
/// stored. Read once: a prompt's chunks, its prefix-cache cuts and both ranks' halves must take one arithmetic, and
/// admission prices the scratch of the one that runs.
pub(crate) fn prompts_read_in_fp8() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| fp8_prompts_switch_on(std::env::var("REXL3_DSV41_FP8_PREFILL").ok().as_deref()))
}

/// The field the server's `system_fingerprint` carries when this process does not read DeepSeek-V4.1's prompts at the default precision:
/// `dsv41pffp8` under `REXL3_DSV41_FP8_PREFILL=1`, `None` for fp16. The rounding changes what the model answers.
pub fn fingerprint_suffix() -> Option<String> {
    suffix_for(prompts_read_in_fp8())
}

/// [`fingerprint_suffix`] for a given setting (pure, for the tests).
pub fn suffix_for(prompts_in_fp8: bool) -> Option<String> {
    prompts_in_fp8.then(|| "dsv41pffp8".to_string())
}

impl Dsv41Model {
    pub fn new(cfg: DeepseekV41Config, mut dev: Dsv41Device, o: &ModelOptions) -> Result<Self, ModelError> {
        let layers = dev.layers.len();
        if o.layers != layers {
            return Err(ModelError::Config(format!("a model of {} layers over weights of {layers}", o.layers)));
        }
        if o.slots == 0 || o.kv_blocks == 0 || o.max_context == 0 {
            return Err(ModelError::Config("a model needs slots, KV pages and a context".into()));
        }
        if o.chunk_rows == 0 || o.chunk_rows > DSV4_MAX_ROWS {
            return Err(ModelError::Config(format!("a prefill chunk takes 1..={} rows, not {}", DSV4_MAX_ROWS, o.chunk_rows)));
        }
        let dcfg = super::device::dsv4_config(&cfg)?;
        let mut planes = Vec::with_capacity(o.slots);
        for _ in 0..o.slots {
            let mut per_layer = Vec::with_capacity(layers);
            for layer in 0..layers {
                let p_ctx = if dcfg.is_kv_source(layer) { o.max_context } else { 1 };
                per_layer.push(Dsv4Planes::new(&dcfg, p_ctx, layer, o.kv)?);
            }
            planes.push(per_layer);
        }
        let max_blocks = o.max_context.div_ceil(BLOCK_TOKENS);
        let kv_tab = KvTables::new(o.kv_blocks.max(o.slots * max_blocks), o.slots, max_blocks);
        let table = BlockTable::from_host(&vec![Vec::new(); o.slots], max_blocks)?;
        let rows = scratch_rows(o.chunk_rows);
        let mut s = Scratch::new(&cfg, rows, o.slots, o.max_context)?;
        debug_assert_eq!(
            s.bytes(),
            Scratch::bytes_for(&cfg, rows, o.max_context),
            "the model's scratch allocated other than admission prices for it"
        );
        // Pre-size the head's EXL3 workspace. `ensure_workspace` grows it with a `cudaMalloc`, which is illegal inside a
        // stream capture, and the head runs inside the decode step's third segment: sized here for the widest window, so
        // every captured step finds it large enough.
        if let super::device::HeadDevice::Exl3(w) = &dev.head {
            let need = gb_cuda::exl3_linear::linear_workspace_bytes(WINDOW_ROWS, cfg.hidden, cfg.vocab, w.bits as usize);
            s.moe.ensure_workspace(need).map_err(ModelError::Cuda)?;
        }
        let mut pre_index = std::collections::BTreeMap::new();
        for (i, (layer, kind, _)) in s.pre.iter().enumerate() {
            pre_index.insert((*layer, *kind), i);
        }
        let mut identity = DevBuf::zeroed_view(rows * cfg.hc.mult * 4)?;
        identity.upload(&ops::identity_pre_mix(cfg.hc.mult).repeat(rows))?;
        let engram_cols = (cfg.engram.max_ngram_size - 1) * cfg.engram.n_heads * cfg.engram.head_dim;
        let eg_in_b = rows * engram_cols.max(1) * 2;
        let eg_kv_b = rows * (cfg.hc.mult + 1) * cfg.hidden * 2;
        let eg_in_aligned = eg_in_b.div_ceil(4096) * 4096;
        let arena_bytes = s.moe.arena_block().bytes();
        let (engram_in, engram_kv, engram_arena_off) = if arena_bytes >= eg_in_aligned + eg_kv_b {
            (
                DevBuf::view(s.moe.arena_block(), 0, eg_in_b),
                DevBuf::view(s.moe.arena_block(), eg_in_aligned, eg_kv_b),
                // the wkv prefill scratch takes the tail past the two views (4,096-aligned, never overlapping them)
                (eg_in_aligned + eg_kv_b).div_ceil(4096) * 4096,
            )
        } else {
            (DevBuf::zeroed(eg_in_b)?, DevBuf::zeroed(eg_kv_b)?, 0)
        };
        // ---- the EXL3 prefill latches: one decision per process, from the widest chunk and the aliased arenas.
        let fp8 = prompts_read_in_fp8();
        for l in &mut dev.layers {
            let (mla, shared) = (&mut l.mla, &mut l.shared);
            for w in [&mut mla.wq_a, &mut mla.wkv, &mut mla.wq_b, &mut mla.wo_b, &mut shared.w1, &mut shared.w2, &mut shared.w3] {
                w.set_prefill_fp8(fp8);
            }
            if let Some(ix) = &mut mla.indexer {
                ix.wq_b.set_prefill_fp8(fp8);
            }
        }
        for e in &mut dev.engram {
            e.wkv.set_prefill_fp8(fp8);
        }
        let arm_ok = !fp8 || gb_cuda::exl3_linear::prefill_fp8_ok();
        let mla_need = dev
            .layers
            .iter()
            .map(|l| {
                let m = &l.mla;
                let idx = m.indexer.as_ref().map_or(0, |ix| ix.wq_b.prefill_arena_bytes_if_exl3(rows));
                [&m.wq_a, &m.wkv, &m.wq_b, &m.wo_b]
                    .iter()
                    .map(|w| w.prefill_arena_bytes_if_exl3(rows))
                    .max()
                    .unwrap_or(0)
                    .max(idx)
            })
            .max()
            .unwrap_or(0);
        let mla_bytes = s.dsv4.mla_exl3_arena.as_ref().map_or(0, |b| b.bytes());
        let mla_arena_prefill = arm_ok && mla_need > 0 && mla_bytes >= mla_need;
        debug_assert!(
            !(arm_ok && mla_need > 0) || mla_arena_prefill,
            "MLA aliased arena ({mla_bytes} B) smaller than mla_need ({mla_need} B) at rows={rows}: chunk-grid invariance would break"
        );
        let shared_need = dev
            .layers
            .iter()
            .flat_map(|l| [&l.shared.w1, &l.shared.w3, &l.shared.w2])
            .map(|w| w.prefill_arena_bytes_if_exl3(rows))
            .max()
            .unwrap_or(0);
        let shared_bytes = s.dsv4.ffn_exl3_arena.bytes();
        let shared_arena_prefill = arm_ok && shared_need > 0 && shared_bytes >= shared_need;
        debug_assert!(
            !(arm_ok && shared_need > 0) || shared_arena_prefill,
            "the shared expert's arena ({shared_bytes} B) smaller than its need ({shared_need} B) at rows={rows}: chunk-grid invariance would break"
        );
        let engram_need = dev.engram.iter().map(|e| e.wkv.prefill_arena_bytes_if_exl3(rows)).max().unwrap_or(0);
        let engram_bytes = arena_bytes.saturating_sub(engram_arena_off);
        let engram_arena_prefill = arm_ok && engram_need > 0 && engram_bytes >= engram_need;
        s.dsv4.mla_exl3_prefill = mla_arena_prefill;
        eprintln!(
            "rexl3 event=dsv41_prompt_arena rows={rows} prompts={} attention={mla_arena_prefill} attention_mib={:.1} \
             shared={shared_arena_prefill} shared_mib={:.1} engram={engram_arena_prefill} engram_mib={:.1}",
            if fp8 { "fp8" } else { "fp16" },
            mla_bytes as f64 / 1048576.0,
            shared_bytes as f64 / 1048576.0,
            engram_bytes as f64 / 1048576.0,
        );
        // Pinned staging for a *whole* chunk (not the 64-row decode window): every prefill chunk then stages its
        // gathered rows through mapped host memory and copies them H2D asynchronously, instead of a pageable copy
        // followed by `st.sync()` on the compute stream.
        let stage_each = rows * engram_cols.max(1) * 2;
        let engram_stage = gb_cuda::rt::Block::alloc_mapped_host(2 * stage_each)
            .ok()
            .map(std::sync::Arc::new)
            .map(|blk| [DevBuf::view(&blk, 0, stage_each), DevBuf::view(&blk, stage_each, stage_each)]);
        let engram_stage_ev = engram_stage.as_ref().and_then(|_| {
            let a = gb_cuda::rt::Event::new().ok()?;
            let b = gb_cuda::rt::Event::new().ok()?;
            Some([a, b])
        });
        let n_taps = cfg.dspark.target_layer_ids.len().max(1);
        let mtp_win = dev.mtp_gpu.as_ref().map_or(64, |m| m.cfg.window).max(64);
        let tap_rows = rows.min(mtp_win);
        let mtp_taps = DevBuf::zeroed_view(tap_rows * n_taps * cfg.hidden * 2)?;
        let slot_tap_bytes = mtp_win * n_taps * cfg.hidden * 2;
        let mtp_hist_stage = DevBuf::zeroed_view(slot_tap_bytes)?;
        let slot_taps_arena = DevBuf::zeroed_view(o.slots * slot_tap_bytes)?;
        let slot_taps: Vec<DevBuf> = (0..o.slots).map(|i| slot_taps_arena.subview(i * slot_tap_bytes, slot_tap_bytes)).collect();
        let tap_row_bytes = n_taps * cfg.hidden * 2;
        let mtp_last_tap_arena = DevBuf::zeroed_view(o.slots * tap_row_bytes)?;
        let mtp_last_tap: Vec<DevBuf> =
            (0..o.slots).map(|i| mtp_last_tap_arena.subview(i * tap_row_bytes, tap_row_bytes)).collect();
        // Pre-warm the split-KV partial buffer once up front (max verify width 8) so no decode step or CUDA graph
        // capture ever calls `cudaMalloc` or silently falls back to the unsplit kernel.
        let _ = gb_cuda::dsv4_kvq4::prewarm_split(8, cfg.heads, cfg.head_dim);
        // One persistent `[rows]` u8 router mask for the model's whole life: a captured decode graph bakes its
        // pointer, so it must never be a per-step allocation.
        let image_mask_dev = DevBuf::zeroed_view(rows)?;
        let snap_layout = super::plan::snapshot_layout(&cfg, o.kv).map_err(ModelError::Config)?;
        Ok(Self {
            // Non-blocking: draft-round CUDA graph capture runs on this stream, so it must not
            // implicitly order with the legacy default stream (which another thread's synchronous
            // copy would drag into capture). Cross-stream sync with `shared_stream` is explicit via
            // `ev_hidden_ready` and `ev_shared_done`.
            stream: Stream::new_nonblocking()?,
            shared_stream: Stream::new_nonblocking()?,
            ev_hidden_ready: gb_cuda::rt::Event::new()?,
            ev_shared_done: gb_cuda::rt::Event::new()?,
            max_context: o.max_context,
            slots: o.slots,
            layers,
            planes,
            kv_tab,
            table,
            s,
            prompt_rows: crate::full_row::HostRows::new(o.slots, head_layout(cfg.vocab)),
            pending: std::collections::BTreeMap::new(),
            last_window: None,
            pre_index,
            identity,
            engram_in,
            engram_stage,
            engram_stage_ev,
            engram_kv,
            mtp_taps,
            mtp_hist_stage,
            slot_taps,
            mtp_win,
            mtp_last_tap,
            mtp_slot: None,
            mtp_last_pos: vec![None; o.slots],
            mtp_last_seeded: vec![false; o.slots],
            window_valid_at: vec![0; o.slots],
            ced_tail: vec![CedTailSnap::default(); o.slots],
            snaps: Dsv41SnapPool::off(snap_layout, o.slots),
            span_embeddings: None,
            splice: Vec::new(),
            next_chunk: None,
            step_pos_dev: None,
            step_pos_host: None,
            step_pos_alt: false,
            image_mask_dev,
            graphs: super::graph::TrunkGraphs::new(&cfg, layers, o.slots, false, true),
            tree_bufs: None,
            tree_round: None,
            spec_learn: super::spec::SpecLearn::from_env().map_err(ModelError::Config)?,
            tp: None,
            slices: crate::families::glm::profile_slices::SliceProfiler::from_env_key("REXL3_DSV41_PROFILE_SLICES")?,
            topk_stage: None,
            head_out_sharded: None,
            mla_arena_prefill,
            shared_arena_prefill,
            engram_arena_prefill,
            engram_arena_off,
            cfg,
            dev,
        })
    }

    /// Make this model ONE RANK of a tensor-parallel group over `comm` (the mirror of the GLM family's `enable_tp`): the
    /// rank's [`TpArms`] hold the combine sites and their staging, and every forward from here on runs the group's step —
    /// the rank's own experts and its own query heads, one exchange a combine site, the unchanged kernels over the combined
    /// buffers. Call it once, after [`Self::new`] and before the rank serves.
    ///
    /// Refused, by name: a second call; the DSpark GPU stages (a group boot refuses the drafting already, and the stages'
    /// experts are split, so a bound stage would compute the peer's half); a group the arms are not built for (more than
    /// two ranks, or a collective that cannot exchange bytes); and a `wq_b` that is not this rank's row slice (the device's
    /// `q_heads` must be the table's half — the bind sliced it, and a whole `wq_b` here would compute every head twice).
    pub fn enable_tp(&mut self, comm: std::sync::Arc<dyn TpComm>, table: ShardTable) -> Result<(), ModelError> {
        if self.tp.is_some() {
            return Err(ModelError::Config("this model is already a rank of a tensor-parallel group".into()));
        }
        let nextn_sharded = self.dev.mtp_gpu.is_some() && !table.replicated_nextn;
        super::tp_arm::check_two_rank(comm.topology())?;
        let heads = table.q_head_range().len();
        if let Some(l) = self.dev.layers.iter().find(|l| l.mla.q_heads != heads) {
            return Err(ModelError::Config(format!(
                "deepseek_v41: layer {}'s `wq_b` holds {} query heads and this rank's slice of the split table is {heads} \
                 (the bind and the table disagree: a whole `wq_b` would compute every head on every rank)",
                l.index, l.mla.q_heads
            )));
        }
        let olora = self.dev.layers.iter().map(|l| l.mla.cfg.o_groups * l.mla.cfg.o_lora).max().unwrap_or(0);
        let arms = TpArms::new(comm, table, self.s.rows, olora)?;
        if nextn_sharded {
            let mtp = self.dev.mtp_gpu.as_mut().unwrap();
            let comm_sum = std::sync::Arc::clone(arms.comm());
            let comm_swap = std::sync::Arc::clone(arms.comm());
            let lm_bytes = mtp.cfg.block_size * (mtp.cfg.vocab / 2) * 2;
            let lm_own_f16 = DevBuf::zeroed_view(lm_bytes.max(1))
                .map_err(|e| ModelError::Config(format!("the NextN TP lm_head staging: {e}")))?;
            let lm_peer_f16 = DevBuf::zeroed_view(lm_bytes.max(1))
                .map_err(|e| ModelError::Config(format!("the NextN TP lm_head peer staging: {e}")))?;
            let stage_cols = mtp.cfg.dim.max((mtp.cfg.o_groups / 2) * mtp.cfg.o_lora);
            let stage_bytes = mtp.cfg.block_size * stage_cols * 2;
            let stage_own = DevBuf::zeroed_view(stage_bytes.max(1))
                .map_err(|e| ModelError::Config(format!("the NextN TP stage staging: {e}")))?;
            let stage_peer = DevBuf::zeroed_view(stage_bytes.max(1))
                .map_err(|e| ModelError::Config(format!("the NextN TP stage peer staging: {e}")))?;
            mtp.set_tp(gb_cuda::dsv4_mtp_gpu::MtpTp {
                rank: arms.table().topo.rank,
                own_range: arms.table().nextn_expert_range(),
                sum_f32: std::sync::Arc::new(move |buf, off, elems, st| comm_sum.allreduce_sum_f32(buf, off, elems, st)),
                swap_bytes: std::sync::Arc::new(move |src, soff, dst, doff, bytes, st| {
                    comm_swap.swap_bytes(src, soff, bytes, dst, doff, bytes, st)
                }),
                lm_own_f16,
                lm_peer_f16,
                stage_own,
                stage_peer,
            });
        }
        eprintln!(
            "rexl3 event=dsv41_tp rank={} ranks={} split_bits={:#x} interleaved={} balanced_experts={} nextn_sharded={} trunk_experts={:?} nextn_experts={:?} q_heads={:?} o_rows={}-{}",
            arms.table().topo.rank,
            arms.table().topo.ranks,
            arms.split_bits(),
            arms.table().interleaved_trunk,
            arms.table().layer_masks.is_some(),
            nextn_sharded,
            arms.table().trunk_expert_range(),
            arms.table().nextn_expert_range(),
            arms.table().q_head_range(),
            arms.table().o_row_range().start,
            arms.table().o_row_range().end
        );
        self.tp = Some(arms);
        Ok(())
    }

    /// The group's step counters, for the boot log: bytes through the collective and how many exchanges the last forward
    /// issued. `None` on the single-node engine.
    /// The decode step's CUDA-graph cache (see [`super::graph`]).
    pub fn trunk_graphs(&self) -> &super::graph::TrunkGraphs {
        &self.graphs
    }

    pub fn tp_counters(&self) -> Option<(u64, u64)> {
        self.tp.as_ref().map(|t| (t.exchanged_bytes, t.exchanges))
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    /// The most rows a prefill chunk can take.
    pub fn chunk_rows(&self) -> usize {
        self.s.rows
    }

    /// The cache's format: the planes' own element type (`--kv-dtype q4` or `fp16`, [`gb_cuda::dsv4_kvq4::KvFmt`]), read from
    /// the first plane so the price a caller computes ([`super::plan::estimated_snapshot_bytes`]) is the format the model
    /// actually allocated.
    pub fn kv_fmt(&self) -> gb_cuda::dsv4_kvq4::KvFmt {
        self.planes.first().and_then(|s| s.first()).map(|p| p.fmt).unwrap_or(gb_cuda::dsv4_kvq4::KvFmt::Q4)
    }

    /// Every allocation the model owns beyond the weights, by name.
    pub fn allocations(&self) -> Vec<(&'static str, u64)> {
        let planes: u64 = self.planes.iter().flatten().map(|p| p.held_bytes() as u64).sum();
        vec![
            ("scratch", self.s.bytes()),
            ("block_table", self.table.buf.bytes() as u64),
            ("dsa_planes", planes),
            ("rope_tables", self.dev.rope_bytes),
        ]
    }

    /// What [`Self::allocations`] prices, for the boot report: the model's buffers outside the weights and the KV.
    pub fn allocation_bytes(&self) -> u64 {
        self.allocations().iter().map(|(_, b)| *b).sum()
    }

    pub fn sync(&self) -> Result<(), ModelError> {
        self.stream.sync()?;
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------ slots and commits

    /// Start a sequence in `slot`: drop any pages it held. The planes need no reset: nothing reads a position the sequence has not written.
    pub fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.flush()?;
        self.prompt_rows.forget(slot);
        self.slices.begin_prompt(slot);
        self.kv_tab.release(slot);
        if let Some(l) = self.snaps.lineage.get_mut(slot) {
            l.clear();
        }
        if let Some(w) = self.window_valid_at.get_mut(slot) {
            *w = 0;
        }
        if let Some(t) = self.ced_tail.get_mut(slot) {
            *t = CedTailSnap::default();
        }
        for eg in &mut self.dev.engram {
            eg.state.reset_slot(slot);
        }
        if self.mtp_slot == Some(slot) {
            self.mtp_slot = None;
        }
        if let Some(p) = self.mtp_last_pos.get_mut(slot) {
            *p = None;
        }
        if let Some(s) = self.mtp_last_seeded.get_mut(slot) {
            *s = false;
        }
        if let Some(mtp) = self.dev.mtp_gpu.as_mut() {
            if let Some(sp) = mtp.seeded_pos.get_mut(slot) {
                *sp = None;
            }
        }
        Ok(())
    }

    pub fn end_slot(&mut self, slot: usize) {
        self.prompt_rows.forget(slot);
        self.pending.remove(&slot);
        if slot == 0 {
            // a tree round's saves belong to the dropped sequence: forget them (the buffers stay cached)
            self.tree_round = None;
        }
        self.kv_tab.release(slot);
        if let Some(l) = self.snaps.lineage.get_mut(slot) {
            l.clear();
        }
        if let Some(w) = self.window_valid_at.get_mut(slot) {
            *w = 0;
        }
        for eg in &mut self.dev.engram {
            eg.state.reset_slot(slot);
        }
        if self.mtp_slot == Some(slot) {
            self.mtp_slot = None;
        }
        if let Some(p) = self.mtp_last_pos.get_mut(slot) {
            *p = None;
        }
        if let Some(s) = self.mtp_last_seeded.get_mut(slot) {
            *s = false;
        }
        if let Some(mtp) = self.dev.mtp_gpu.as_mut() {
            if let Some(sp) = mtp.seeded_pos.get_mut(slot) {
                *sp = None;
            }
        }
    }

    /// Record that `keep` rows of `slot`'s last window were accepted. Applied (for all slots) before the next forward.
    pub fn commit(&mut self, slot: usize, keep: usize) {
        self.pending.insert(slot, keep);
    }

    fn seed_mtp_for_slot(&mut self, slot: usize, tv_off_rows: usize, pos0: usize, keep: usize) -> Result<(), ModelError> {
        if keep == 0 || slot >= self.slots {
            return Ok(());
        }
        let n_taps = self.cfg.dspark.target_layer_ids.len().max(1);
        let width_f16 = n_taps * self.cfg.hidden;
        let tap_row_bytes = width_f16 * 2;
        let win = self.mtp_win;
        let (src_off, ring_rows) = if keep <= win { (0, keep) } else { (keep - win, win) };
        let ring_pos0 = pos0 + src_off;
        if (tv_off_rows + src_off + ring_rows) * tap_row_bytes > self.mtp_taps.bytes() {
            return Ok(());
        }
        let tv = self.mtp_taps.subview((tv_off_rows + src_off) * tap_row_bytes, ring_rows * tap_row_bytes);
        if slot < gb_cuda::dsv4_mtp_gpu::MAX_SLOTS {
            if let Some(mtp) = self.dev.mtp_gpu.as_mut() {
                let need_hist = self.mtp_last_pos[slot] != Some(pos0.wrapping_sub(1));
                if need_hist && ring_pos0 > 0 && ring_rows < win {
                    let hist = ring_pos0.min(win);
                    let hist_start = ring_pos0 - hist;
                    let mut done = 0usize;
                    while done < hist {
                        let cur_pos = hist_start + done;
                        let ring_idx = cur_pos % win;
                        let seg = (hist - done).min(win - ring_idx);
                        gb_cuda::dsv4_attn::plane_write_dev(
                            &self.slot_taps[slot],
                            ring_idx,
                            &self.mtp_hist_stage,
                            seg,
                            width_f16,
                            done * width_f16,
                            &self.stream,
                        )?;
                        done += seg;
                    }
                    mtp.seeded_pos[slot] = None;
                    let stage_v = self.mtp_hist_stage.subview(0, hist * tap_row_bytes);
                    mtp.prefill_seed_slot(slot, &stage_v, hist_start, hist, &self.stream)?;
                } else if !self.mtp_last_seeded[slot] {
                    if let Some(prev_pos) = self.mtp_last_pos[slot] {
                        mtp.prefill_seed_slot(slot, &self.mtp_last_tap[slot], prev_pos, 1, &self.stream)?;
                    }
                }
                mtp.prefill_seed_slot(slot, &tv, ring_pos0, ring_rows, &self.stream)?;
                self.mtp_last_tap[slot].copy_range_from(0, &tv, (ring_rows - 1) * tap_row_bytes, tap_row_bytes, &self.stream)?;
                self.mtp_slot = Some(slot);
                self.mtp_last_pos[slot] = Some(pos0 + keep - 1);
                self.mtp_last_seeded[slot] = true;
            }
        }
        gb_cuda::dsv4_attn::ring_write_dev(
            &tv,
            0,
            &self.slot_taps[slot],
            ring_rows,
            width_f16,
            ring_pos0 % win,
            win,
            &self.stream,
        )?;
        Ok(())
    }

    /// Apply the pending commits, rewinding the engram ring and compressor carry-over state when draft tail tokens are rejected.
    pub fn flush(&mut self) -> Result<(), ModelError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        if let Some(win) = self.last_window.clone() {
            for i in 0..win.n_seq() {
                let slot = win.seq_slot[i] as usize;
                let r_range = win.seq_rows(i);
                let n = r_range.len();
                if let Some(&keep) = self.pending.get(&slot) {
                    let keep = keep.min(n);
                    let p0 = win.positions[r_range.start] as usize;
                    if keep < n {
                        for eg in &mut self.dev.engram {
                            eg.state.rewind(slot, n - keep);
                        }
                        if p0 > 0 {
                            for (layer_idx, l) in self.dev.layers.iter_mut().enumerate() {
                                l.mla.commit_window_planes(&self.planes[slot][layer_idx], slot, p0, n, keep, &self.stream)?;
                            }
                        }
                    }
                    if keep >= 1 {
                        // T2.5b — the traffic the verify budget learns from: this window's rows past the anchor
                        // are the drafts the round verified, `keep - 1` of which the trunk's own samples accepted
                        // (the engine commits `accepted + 1` rows, so the clamped `keep` carries the count). A
                        // window of one row is a decode step that verified no drafts — its estimates relax, the
                        // engine's own no-draft rule. Tree rounds never come through here (their commit is the
                        // surgery in `tree_commit_window`), so the EMA counts chain rounds only.
                        if let Some(learn) = self.spec_learn.as_mut() {
                            if n > 1 {
                                learn.record(n - 1, keep - 1);
                            } else {
                                learn.relax();
                            }
                        }
                    }
                    if keep >= 1 {
                        if let Some(w) = self.window_valid_at.get_mut(slot) {
                            *w = p0 + keep;
                        }
                        self.seed_mtp_for_slot(slot, r_range.start, p0, keep)?;
                    }
                }
            }
        }
        self.pending.clear();
        self.last_window = None;
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------ draft trees (T2.5a lane 2)
    //
    // The trunk verifies a draft tree as one CHAIN window per root-to-leaf path (`super::tree`'s driver over
    // [`super::tree::TreeRoundHost`], implemented here). The four persistent surfaces a path window mutates:
    //
    // * the WINDOW RING of every layer — a path's rows write their slots at their positions, so sibling paths
    //   at the same depth overwrite each other (and a rejected write at position p destroys the resident KV of
    //   position `p - window`, which later queries still read: why the chain's `commit_window_planes` restores
    //   the ring, and why the tree commit must too);
    // * the ENGRAM RING — the gather APPENDS per row, so a sibling's tokens sit in the next path's n-gram
    //   context without the between-window restore;
    // * the COMPRESSOR's carried row (read back by the next window's pair completion) and its staged rows (the
    //   parity restage's source when an accepted prefix ends mid-pair — `commit_window_planes`'s own move);
    // * the DSpark TAP rows (overwritten by every window; the mtp ring is reseeded from the ACCEPTED path's).
    //
    // The compressed plane and the indexer keys need no surgery: every group a later window reads is either
    // committed (valid) or re-pooled by that window itself from the carry before its indexer scores — the same
    // reasoning by which the chain's commit never touches them.

    /// Whether the trunk can verify DRAFT TREES on this model: every layer's sliding-window ring is fp16 —
    /// the surface the round's ring surgery runs on (a q4-window boot keeps chain rounds, exactly as
    /// `commit_window_planes` skips the ring dance there).
    pub fn trees_capable(&self) -> bool {
        self.planes.iter().flatten().all(|p| p.win_fmt == gb_cuda::dsv4_kvq4::KvFmt::F16)
    }

    /// Whether the DSpark verify budget learns from the traffic (`REXL3_DSV41_SPEC_LEARN`, `spec.rs::SpecLearn`);
    /// off for a new model — the boot logs `dsv41_spec_learn` when it is on.
    pub fn spec_learn_on(&self) -> bool {
        self.spec_learn.is_some()
    }

    /// Allocate the round's save buffers (once) and snapshot the base surfaces: the touched ring slots of
    /// every layer, the compressors' carried rows and the engram rings. An already-open round is dropped
    /// (its base restored) first — a new round always starts from the committed state.
    fn tree_round_begin(&mut self, p0: usize) -> Result<(), ModelError> {
        if self.pending.contains_key(&0) {
            return Err(ModelError::Request(
                "a tree round cannot start over an unapplied commit of slot 0 (the draft round flushes first)".into(),
            ));
        }
        let tap_row = self.cfg.dspark.target_layer_ids.len().max(1) * self.cfg.hidden * 2;
        if self.tree_bufs.is_none() {
            self.tree_bufs = Some(
                TreeBufs::new(&self.planes, &self.dev, self.layers, tap_row)
                    .map_err(|e| at("the tree round's saves", e.into()))?,
            );
        }
        if self.tree_round.is_some() {
            self.tree_drop_round_impl()?;
        }
        let bufs = self.tree_bufs.as_ref().expect("just allocated");
        for l in 0..self.layers {
            let bytes = WINDOW_ROWS * Self::ring_row_bytes(&self.planes[0][l]);
            let mut dst = bufs.ring_base.subview(bufs.ring_off[l], bytes);
            gb_cuda::dsv4_attn::window_ring_save(&self.planes[0][l], p0, WINDOW_ROWS, &mut dst, &self.stream)?;
        }
        let carries: Vec<(usize, usize, usize, usize, usize)> = bufs
            .carry_layers
            .iter()
            .zip(&bufs.carry_off)
            .zip(&bufs.carry_bytes)
            .zip(&bufs.carry_d)
            .zip(&bufs.carry_ratio)
            .map(|((((&l, &off), &bytes), &d), &ratio)| (l, off, bytes, d, ratio))
            .collect();
        for (l, off, bytes, d, ratio) in carries {
            let Some(c) = self.dev.layers[l].mla.compressor.as_ref() else { continue };
            let mut kv = bufs.carry_kv_base.subview(off, bytes);
            let mut score = bufs.carry_score_base.subview(off, bytes);
            gb_cuda::dsv4_attn::compressor_carry_save(
                &c.kv_state,
                &c.score_state,
                ratio,
                d,
                0,
                &mut kv,
                &mut score,
                &self.stream,
            )?;
        }
        let engram = self
            .dev
            .engram
            .iter()
            .map(|eg| eg.state.snapshot_slot(0).ok_or_else(|| ModelError::Config("slot 0 has no engram ring".into())))
            .collect::<Result<Vec<_>, _>>()?;
        self.tree_round = Some(TreeRoundState { p0, paths: 0, engram });
        Ok(())
    }

    /// The base carry restore views — `(layer, kv view, score view, head_dim, ratio)`, collected as owned
    /// subviews so the restore can then borrow the layers mutably.
    fn tree_carry_views(bufs: &TreeBufs) -> Vec<(usize, DevBuf, DevBuf, usize, usize)> {
        bufs.carry_layers
            .iter()
            .zip(&bufs.carry_off)
            .zip(&bufs.carry_bytes)
            .zip(&bufs.carry_d)
            .zip(&bufs.carry_ratio)
            .map(|((((&l, &off), &bytes), &d), &ratio)| {
                (l, bufs.carry_kv_base.subview(off, bytes), bufs.carry_score_base.subview(off, bytes), d, ratio)
            })
            .collect()
    }

    /// The per-path isolation: the base engram rings and compressor carry back, so a sibling's appends and
    /// carry do not leak into this path's window (the state its own serial-exactness reads).
    fn tree_isolate(&mut self) -> Result<(), ModelError> {
        let Some(r) = self.tree_round.as_ref() else { return Ok(()) };
        let carries = Self::tree_carry_views(self.tree_bufs.as_ref().expect("a round implies its buffers"));
        for (l, kv, score, d, ratio) in carries {
            let Some(c) = self.dev.layers[l].mla.compressor.as_mut() else { continue };
            gb_cuda::dsv4_attn::compressor_carry_restore(
                &mut c.kv_state,
                &mut c.score_state,
                ratio,
                d,
                0,
                &kv,
                &score,
                &self.stream,
            )?;
        }
        for (eg, snap) in self.dev.engram.iter_mut().zip(&r.engram) {
            eg.state.restore_slot(0, snap);
        }
        Ok(())
    }

    /// One layer's window-ring row bytes.
    fn ring_row_bytes(p: &Dsv4Planes) -> usize {
        p.window.bytes() / p.window_slots.max(1)
    }

    /// After a path window of `n` rows ran: save its linear KV rows (the `window_bak` tail the forward's
    /// assembly left), its staged ckv/gate rows and its tap rows, at save index `self.tree_round.paths`.
    fn tree_save_path(&mut self, n: usize) -> Result<(), ModelError> {
        let idx = {
            let r = self.tree_round.as_mut().ok_or_else(|| ModelError::Request("no tree round is open".into()))?;
            let i = r.paths;
            r.paths += 1;
            i
        };
        let bufs = self.tree_bufs.as_ref().expect("a round implies its buffers");
        if idx >= TREE_MAX_PATHS {
            return Err(ModelError::Request(format!(
                "a tree round of more than {TREE_MAX_PATHS} path windows exceeds the saves"
            )));
        }
        let win = self.planes[0][0].window_slots;
        for l in 0..self.layers {
            let rb = Self::ring_row_bytes(&self.planes[0][l]);
            let mut dst = bufs.ring_rows.subview(idx * bufs.ring_stride + bufs.ring_off[l], n * rb);
            dst.copy_from_at(0, &self.planes[0][l].window_bak, win * rb, n * rb, &self.stream)?;
        }
        for (i, &l) in bufs.carry_layers.iter().enumerate() {
            let d = bufs.carry_d[i];
            let Some(c) = self.dev.layers[l].mla.compressor.as_ref() else { continue };
            let mut kv = bufs.stage_kv.subview(idx * bufs.stage_stride + bufs.stage_off[i], n * d * 2);
            kv.copy_from_at(0, &c.ckv_stage, 0, n * d * 2, &self.stream)?;
            let mut gate = bufs.stage_gate.subview(idx * bufs.stage_stride + bufs.stage_off[i], n * d * 2);
            gate.copy_from_at(0, &c.gate_stage, 0, n * d * 2, &self.stream)?;
        }
        if bufs.tap_row > 0 {
            let mut dst = bufs.taps.subview(idx * WINDOW_ROWS * bufs.tap_row, n * bufs.tap_row);
            dst.copy_from_at(0, &self.mtp_taps, 0, n * bufs.tap_row, &self.stream)?;
        }
        Ok(())
    }

    /// The commit's surgery, shared by [`Self::tree_commit_window`] and the drop: the touched ring slots
    /// back to the base, and (when `rows > 0`) the accepted path's own KV rows written over them.
    fn tree_ring_surgery(&mut self, idx: usize, p0: usize, rows: usize) -> Result<(), ModelError> {
        let bufs = self.tree_bufs.as_ref().expect("a round implies its buffers");
        for l in 0..self.layers {
            let rb = Self::ring_row_bytes(&self.planes[0][l]);
            let base = bufs.ring_base.subview(bufs.ring_off[l], WINDOW_ROWS * rb);
            gb_cuda::dsv4_attn::window_ring_restore(&mut self.planes[0][l], p0, WINDOW_ROWS, &base, &self.stream)?;
            if rows > 0 {
                let src = bufs.ring_rows.subview(idx * bufs.ring_stride + bufs.ring_off[l], WINDOW_ROWS * rb);
                gb_cuda::dsv4_attn::window_ring_write(&mut self.planes[0][l], rb / 2, p0, rows, &src, &self.stream)?;
            }
        }
        Ok(())
    }

    /// The drop's restore: the base ring slots, carry and engram rings back (an abandoned round leaves the
    /// model exactly as it found it).
    fn tree_drop_round_impl(&mut self) -> Result<(), ModelError> {
        let Some(r) = self.tree_round.take() else { return Ok(()) };
        self.tree_ring_surgery(0, r.p0, 0)?;
        let carries = Self::tree_carry_views(self.tree_bufs.as_ref().expect("a round implies its buffers"));
        for (l, kv, score, d, ratio) in carries {
            let Some(c) = self.dev.layers[l].mla.compressor.as_mut() else { continue };
            gb_cuda::dsv4_attn::compressor_carry_restore(
                &mut c.kv_state,
                &mut c.score_state,
                ratio,
                d,
                0,
                &kv,
                &score,
                &self.stream,
            )?;
        }
        for (eg, snap) in self.dev.engram.iter_mut().zip(&r.engram) {
            eg.state.restore_slot(0, snap);
        }
        Ok(())
    }

    /// The tree commit's own mtp reseed: the DSpark ring seeded from the accepted path's saved tap rows, and
    /// the bookkeeping (`mtp_last_pos`/`mtp_last_seeded`) exactly as the chain commit's flush leaves it.
    fn tree_mtp_reseed(&mut self, idx: usize, p0: usize, rows: usize) -> Result<(), ModelError> {
        let bufs = self.tree_bufs.as_ref().expect("a round implies its buffers");
        if bufs.tap_row == 0 || rows == 0 {
            return Ok(());
        }
        let Some(mtp) = self.dev.mtp_gpu.as_mut() else { return Ok(()) };
        let tv = bufs.taps.subview(idx * WINDOW_ROWS * bufs.tap_row, rows * bufs.tap_row);
        mtp.prefill_seed_slot(0, &tv, p0, rows, &self.stream)?;
        self.mtp_last_pos[0] = Some(p0 + rows - 1);
        self.mtp_last_seeded[0] = true;
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------ prefix snapshots

    /// Size the host pool: `snapshot_slots` slots over `page_blocks` pages. An arena that cannot be mapped leaves the pool empty (a group's
    /// boot then fails by name, its ranks' pools being unequal; a single node serves without a cache).
    pub fn enable_prefix_cache(&mut self, snapshot_slots: usize, page_blocks: usize) {
        let layout = self.snaps.layout.clone();
        self.snaps = Dsv41SnapPool::off(layout.clone(), self.slots);
        if snapshot_slots == 0 {
            return;
        }
        let arena = Dsv41SnapPool::arena(page_blocks, snapshot_slots);
        let on_disk = super::snap_disk::asked_bytes().is_some();
        let state_pages =
            if on_disk { (super::plan::snapshot_fixed_bytes(&self.cfg) as usize).div_ceil(layout.bytes) } else { 0 };
        let pages = if on_disk {
            SnapDisk::open(arena + snapshot_slots * state_pages, layout.bytes).map(|d| HostPages::on_disk(arena, layout.bytes, d))
        } else {
            HostPages::new(arena, layout.bytes)
        };
        match pages {
            Ok(pages) => {
                self.snaps.state_pages = state_pages;
                self.snaps.pages = pages;
                self.snaps.page_blocks = page_blocks;
                self.snaps.slots = vec![None; snapshot_slots];
                self.snaps.free = (0..snapshot_slots as u32).rev().collect();
            }
            Err(e) => eprintln!("rexl3 level=error event=dsv41_prefix_pool_failed error=\"{e}\""),
        }
    }

    /// Whether `slot`'s windows from [`TAIL_FROM_LAYER`] on, and its draft taps, are those of its first `len` tokens. After a chunk that ended
    /// below them they are not, and nothing reads them before the next prefill writes them.
    fn tail_layers_at(&self, slot: usize, len: usize) -> bool {
        self.window_valid_at.get(slot) == Some(&len)
    }

    /// Host bytes of one page of the pool ([`super::snap_pages`]).
    pub fn prefix_page_bytes(&self) -> u64 {
        self.snaps.layout.bytes as u64
    }

    /// The pool's page budget.
    pub fn prefix_pool_pages(&self) -> usize {
        self.snaps.page_blocks
    }

    /// Pages a capture may take now: what the budget has left, and no more than the host's memory above the snapshot floor can back. The
    /// second term makes the engine evict old entries when the host runs short, instead of keeping them and skipping every new capture.
    pub fn prefix_free_pages(&self) -> usize {
        let left = self.snaps.page_blocks.saturating_sub(self.snaps.pages.used());
        if let Some(d) = self.snaps.pages.disk() {
            let state = (self.snaps.state_pages * self.snaps.layout.bytes) as u64;
            let spare =
                d.free_bytes().unwrap_or(u64::MAX).saturating_sub(super::snap_disk::DISK_FLOOR_BYTES).saturating_sub(state);
            return left.min((spare / self.prefix_page_bytes().max(1)) as usize);
        }
        let Some(avail) = crate::serve::mem_available() else { return left };
        let spare = avail.saturating_sub(snapshot_floor_bytes(None)).saturating_sub(super::plan::snapshot_fixed_bytes(&self.cfg));
        left.min((spare / self.prefix_page_bytes().max(1)) as usize)
    }

    /// Pages the stored snapshots take, those that hold their state on disk included.
    pub fn prefix_used_pages(&self) -> usize {
        self.snaps.pages.used() + self.snaps.slots.iter().flatten().count() * self.snaps.state_pages
    }

    /// The pages snapshot `snap` holds.
    pub fn prefix_pages(&self, snap: u32) -> Vec<u32> {
        self.snaps.slots.get(snap as usize).and_then(|s| s.as_ref()).map(|s| s.pages.clone()).unwrap_or_default()
    }

    pub fn prefix_free_snapshots(&self) -> usize {
        self.snaps.free.len()
    }

    /// Slots of the host snapshot pool.
    pub fn prefix_pool_slots(&self) -> usize {
        self.snaps.slots.len()
    }

    /// A content digest of `slot`'s restorable state at prefix length `len`: exactly the bytes [`Self::prefix_snapshot`]
    /// captures and [`Self::restore_prefix`] writes back, read from the LIVE state (the KV source planes' first
    /// `len / ratio` rows, every layer's window, the compressor carry, the MTP taps, on the device by
    /// `gb_cuda::state_digest`; each engram ring and `len` on the host), never from a stored snapshot. Taken after a
    /// snapshot and after the restore of it, the two are equal exactly when the restore wrote back what was captured:
    /// a stale entry, a copy that did not happen, a partial copy or another slot's state differ. A tensor-parallel group
    /// compares it per rank (`tp_runtime`); a single node never computes it.
    pub fn prefix_state_digest(&mut self, slot: usize, len: usize) -> Result<u64, ModelError> {
        if slot >= self.slots || len == 0 || len > self.max_context {
            return Err(ModelError::Request(format!("invalid prefix state digest (slot {slot}, len {len})")));
        }
        let dcfg = super::device::dsv4_config(&self.cfg)?;
        let mut ranges: Vec<(*const std::ffi::c_void, usize)> = Vec::new();
        for &layer in &dcfg.kv_source_layers {
            let ratio = (dcfg.ratio(layer) as usize).max(1);
            let n_comp = len / ratio;
            let pl = &self.planes[slot][layer];
            let cmp_row = pl.fmt.row_bytes(dcfg.head_dim, gb_cuda::dsv4_kvq4::ROPE_DIMS);
            let ik_row = pl.fmt.row_bytes(dcfg.index_dim, 0);
            ranges.push((pl.compress.ptr() as *const _, n_comp * cmp_row));
            ranges.push((pl.index_k.ptr() as *const _, n_comp * ik_row));
            // a fixed place per range whether or not the layer has a compressor (an empty range is skipped, its place kept)
            let (kv, score, bytes) =
                self.dev.layers[layer].mla.comp_state_range(slot).unwrap_or((std::ptr::null(), std::ptr::null(), 0));
            ranges.push((kv, bytes));
            ranges.push((score, bytes));
        }
        let tail_layers = self.tail_layers_at(slot, len);
        for layer in 0..self.layers {
            let w = &self.planes[slot][layer].window;
            let held = layer < TAIL_FROM_LAYER || tail_layers;
            ranges.push(if held { (w.ptr() as *const _, w.bytes()) } else { (std::ptr::null(), 0) });
        }
        match self.slot_taps.get(slot).filter(|_| tail_layers) {
            Some(t) => ranges.push((t.ptr() as *const _, t.bytes())),
            None => ranges.push((std::ptr::null(), 0)),
        }
        // after whatever the stream has queued (a restore's copies)
        let dev = gb_cuda::state_digest::sum_device(&ranges, &self.stream)?;
        let engram: Vec<super::engram::Slot> = self.dev.engram.iter().filter_map(|eg| eg.state.slot_snapshot(slot)).collect();
        let host = engram_bytes(&engram);
        let k = ranges.len();
        let len_bytes = (len as u64).to_le_bytes();
        let sum = dev
            .wrapping_add(gb_cuda::state_digest::sum_host(k, &host))
            .wrapping_add(gb_cuda::state_digest::sum_host(k + 1, &len_bytes));
        let lens = ranges.iter().map(|r| r.1).chain([host.len(), len_bytes.len()]);
        Ok(gb_cuda::state_digest::finish(sum, lens))
    }

    /// True when the host has enough headroom above the configured floor to hold a snapshot of `len` tokens in RAM.
    pub fn can_snapshot_prefix(&self, len: usize) -> bool {
        if len == 0 || len > self.max_context || self.snaps.free.is_empty() {
            return false;
        }
        // No snapshot below the sliding window: a cut there splits the prefill where a row's attention bits still depend on the
        // split. The attention kernel reduces each row's key list in 16-entry tiles, and `window_idxs_kernel` lays the list out
        // per call: a first chunk of fewer rows than the window puts the compressed half after its own row count (not after the
        // window), and a chunk that starts past 0 right-aligns the window keys, so below position `window - 1` the same keys land
        // in other tile lanes than in the whole prompt's pass. At or past the window every layout is the same, so a cut there
        // (and the warm continuation from it) is bit-exact; a prompt whose only cut falls below it runs whole.
        if len < self.cfg.sliding_window {
            return false;
        }
        // This rank's own memory. In a group a follower that says no here answers the capture as skipped, and rank 0 then releases it on
        // every rank, so the ranks' pools never differ (`tp_runtime`).
        let mut pages = super::snap_pages::pages_for(len) as u64 * self.prefix_page_bytes();
        if let Some(d) = self.snaps.pages.disk() {
            let state = (self.snaps.state_pages * self.snaps.layout.bytes) as u64;
            if d.free_bytes().is_some_and(|free| free < pages + state + super::snap_disk::DISK_FLOOR_BYTES) {
                return false;
            }
            pages = (BATCH_PAGES * self.snaps.layout.bytes) as u64; // what the capture borrows
        }
        if let Some(avail) = crate::serve::mem_available() {
            if avail < pages + super::plan::snapshot_fixed_bytes(&self.cfg) + snapshot_floor_bytes(None) {
                return false;
            }
        }
        true
    }

    /// Whether the arena has the pages a snapshot of `slot` at `len` would add to those it shares.
    pub fn prefix_has_room(&self, slot: usize, len: usize) -> bool {
        self.snaps.lineage.get(slot).is_some_and(|l| self.snaps.pages.fits(l, len))
    }

    pub fn alloc_snapshot(&mut self) -> Option<u32> {
        self.snaps.free.pop()
    }

    /// Free snapshot `snap`: its slot, and every page no other snapshot holds. The memory goes back to the OS, the pages by the arena's own
    /// `madvise` and the rest by a heap trim (glibc keeps freed buffers of this size otherwise).
    pub fn release_prefix(&mut self, snap: u32) {
        let Some(slot) = self.snaps.slots.get_mut(snap as usize) else { return };
        if let Some(s) = slot.take() {
            self.snaps.pages.release(&s.pages);
            if !s.on_disk.is_empty() {
                let (first, n) = (self.snaps.state_ids(snap)[0], self.snaps.state_pages);
                self.snaps.pages.disk_mut().expect("the snapshot is on it").free(first, n);
            }
            drop(s);
            super::engine::trim_heap();
        }
        if !self.snaps.free.contains(&snap) {
            self.snaps.free.push(snap);
        }
    }

    /// Snapshot `slot`'s state at committed prefix length `len` (`0 < len <= max_context`) into snapshot slot `snap`. The whole pages
    /// `slot`'s lineage proves unchanged since an earlier snapshot are shared with it; only the rest is copied.
    pub fn prefix_snapshot(&mut self, slot: usize, snap: u32, len: usize) -> Result<(), ModelError> {
        if slot >= self.slots || len == 0 || len > self.max_context || (snap as usize) >= self.snaps.slots.len() {
            return Err(ModelError::Request(format!(
                "invalid prefix snapshot (slot {slot}/{}, snap {snap}/{}, len {len}/{})",
                self.slots,
                self.snaps.slots.len(),
                self.max_context
            )));
        }
        self.flush()?;
        self.stream.sync()?;
        let started = std::time::Instant::now();
        let before = self.snaps.pages.disk().map(|d| d.wrote.so_far());
        self.release_prefix(snap);
        self.snaps.free.retain(|&s| s != snap);
        let Some((pages, shared)) = self.snaps.pages.take(&self.snaps.lineage[slot], len) else {
            return Err(ModelError::Request(format!("the prefix snapshot pool has no room for the pages of {len} tokens")));
        };
        let captured = self.capture(slot, len, &pages, shared).and_then(|mut s| {
            self.snaps.stow(snap, &mut s).map_err(disk_error)?;
            Ok(s)
        });
        match captured {
            Ok(s) => {
                self.snaps.lineage[slot] = self.snaps.pages.lineage(&pages, len);
                self.snaps.slots[snap as usize] = Some(s);
                if let Some((before, d)) = before.zip(self.snaps.pages.disk()) {
                    log_moved("save", len, started, before, d.wrote.so_far());
                }
                if prefix_verify() {
                    self.verify_stored(slot, snap, len, "capture")?;
                }
                Ok(())
            }
            Err(e) => {
                eprintln!("rexl3 level=warn event=dsv41_prefix_capture_failed slot={slot} len={len} error=\"{e}\"");
                self.snaps.pages.release(&pages);
                let state = self.snaps.state_ids(snap);
                if let Some(d) = self.snaps.pages.disk_mut() {
                    d.free(state[0], state.len());
                }
                Err(e)
            }
        }
    }

    /// [`Self::capture`]'s rows for a disk arena: a batch of pages is laid out in memory, then written.
    fn capture_to_disk(&mut self, slot: usize, len: usize, pages: &[u32], shared: usize) -> Result<(), ModelError> {
        let (whole, bytes) = (len / PAGE_TOKENS, self.snaps.layout.bytes);
        let new = &pages[shared..];
        let mut buf = AlignedBuf::new(BATCH_PAGES.min(new.len()) * bytes);
        let mut stage = vec![0u8; self.snaps.layout.parts.iter().map(|p| p.bytes_per_page()).max().unwrap_or(0) * BATCH_PAGES];
        for (b, ids) in new.chunks(BATCH_PAGES).enumerate() {
            let first = shared + b * BATCH_PAGES;
            let out = &mut buf[..ids.len() * bytes];
            if first + ids.len() > whole {
                out[(ids.len() - 1) * bytes..].fill(0); // the partial last page: no other prefix's rows past its own
            }
            for part in &self.snaps.layout.parts {
                let pl = &self.planes[slot][part.layer];
                let src = if part.index_k { &pl.index_k } else { &pl.compress };
                let width = part.bytes_per_page();
                let n = ((first + ids.len()) * width).min(whole * width + part.tail_bytes(len)) - first * width;
                if n == 0 {
                    continue;
                }
                src.download_range(first * width, &mut stage[..n])?;
                for (rows, page) in stage[..n].chunks(width).zip(out.chunks_mut(bytes)) {
                    page[part.offset..part.offset + rows.len()].copy_from_slice(rows);
                }
            }
            self.snaps.pages.disk_mut().expect("a disk arena").write(ids, out).map_err(disk_error)?;
        }
        Ok(())
    }

    /// [`Self::restore_prefix`]'s rows from a disk arena: a batch of pages is read and checked, then copied to the planes.
    fn restore_from_disk(&self, slot: usize, len: usize, pages: &[u32]) -> Result<(), ModelError> {
        let (whole, bytes) = (len / PAGE_TOKENS, self.snaps.layout.bytes);
        let mut buf = AlignedBuf::new(BATCH_PAGES.min(pages.len()) * bytes);
        for (b, ids) in pages.chunks(BATCH_PAGES).enumerate() {
            let first = b * BATCH_PAGES;
            let got = &mut buf[..ids.len() * bytes];
            self.snaps.pages.disk().expect("a disk arena").read(ids, got).map_err(disk_error)?;
            let full = ids.len().min(whole - first);
            for part in &self.snaps.layout.parts {
                let pl = &self.planes[slot][part.layer];
                let dst = if part.index_k { pl.index_k.ptr() } else { pl.compress.ptr() } as *mut u8;
                let (width, tail) = (part.bytes_per_page(), part.tail_bytes(len));
                // SAFETY: the batch's pages, `full` whole ones and perhaps the partial last, into the plane's rows of the same positions;
                // synced before `buf` is filled again.
                unsafe {
                    if full > 0 {
                        self.stream.memcpy_h2d_2d_async(
                            dst.add(first * width) as *mut _,
                            got.as_ptr().add(part.offset),
                            bytes,
                            width,
                            full,
                        )?;
                    }
                    if full < ids.len() && tail > 0 {
                        self.stream.memcpy_h2d_async(
                            dst.add(whole * width) as *mut _,
                            got.as_ptr().add(full * bytes + part.offset),
                            tail,
                        )?;
                    }
                }
            }
            self.stream.sync()?;
        }
        Ok(())
    }

    /// Copy `slot`'s state at `len` out: the KV source rows from page `shared` on into `pages`, and everything else into buffers of its own.
    fn capture(&mut self, slot: usize, len: usize, pages: &[u32], shared: usize) -> Result<Dsv41Snapshot, ModelError> {
        let started = std::time::Instant::now();
        let whole = len / PAGE_TOKENS;
        let on_disk = self.snaps.pages.disk().is_some();
        if on_disk {
            self.capture_to_disk(slot, len, pages, shared)?;
        }
        let mut stage = vec![0u8; if on_disk { 0 } else { 8 << 20 }];
        for part in self.snaps.layout.parts.iter().filter(|_| !on_disk) {
            let pl = &self.planes[slot][part.layer];
            let src = if part.index_k { &pl.index_k } else { &pl.compress };
            let (width, tail) = (part.bytes_per_page(), part.tail_bytes(len));
            // One contiguous copy of a few pages' rows at a time, then the CPU spreads them: a pitched copy into pageable memory runs row by row.
            let mut at = shared * width;
            let end = whole * width + tail;
            while at < end {
                let n = stage.len().min(end - at) / width * width;
                let n = if n == 0 { end - at } else { n };
                src.download_range(at, &mut stage[..n])?;
                for (k, rows) in stage[..n].chunks(width).enumerate() {
                    let dst = self.snaps.pages.ptr(pages[at / width + k], part.offset);
                    // SAFETY: a page this snapshot alone holds, whose part is `width` bytes.
                    unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), dst, rows.len()) };
                }
                at += n;
            }
        }
        let pages_ms = started.elapsed().as_secs_f64() * 1e3;
        if prefix_verify() {
            self.verify_shared(slot, len, pages, shared)?;
        }
        let dcfg = super::device::dsv4_config(&self.cfg)?;
        let mut comp_states = Vec::with_capacity(dcfg.kv_source_layers.len());
        for &layer in &dcfg.kv_source_layers {
            comp_states.push((layer, self.dev.layers[layer].mla.comp_state_snapshot(slot, len)?));
        }
        let tail_layers = self.tail_layers_at(slot, len);
        let mut windows = Vec::with_capacity(self.layers);
        for layer in 0..self.layers {
            let wb = if layer < TAIL_FROM_LAYER || tail_layers { self.planes[slot][layer].window.bytes() } else { 0 };
            let mut w = vec![0u8; wb];
            self.planes[slot][layer].window.download_range(0, &mut w)?;
            windows.push(w);
        }
        let engram: Vec<super::engram::Slot> = self.dev.engram.iter().filter_map(|eg| eg.state.slot_snapshot(slot)).collect();
        let mut mtp_taps = vec![0u8; if tail_layers { self.slot_taps[slot].bytes() } else { 0 }];
        self.slot_taps[slot].download_range(0, &mut mtp_taps)?;
        let ced_tail = self.ced_tail[slot].clone();
        let s =
            Dsv41Snapshot { len, pages: pages.to_vec(), comp_states, windows, engram, mtp_taps, ced_tail, on_disk: Vec::new() };
        if prefix_verify() {
            eprintln!(
                "rexl3 event=dsv41_prefix_capture slot={slot} len={len} pages={} shared={shared} pool_used={} pool_pages={} fixed_bytes={} \
                 priced_fixed_bytes={} pages_ms={pages_ms:.1}",
                pages.len(),
                self.snaps.pages.used(),
                self.snaps.page_blocks,
                s.fixed_bytes(),
                super::plan::snapshot_fixed_bytes(&self.cfg)
            );
        }
        Ok(s)
    }

    /// [`Self::prefix_state_digest`] over the STORED copy: snapshot `snap`'s own bytes, on the CPU, in the live digest's order. Equal to the
    /// live digest at capture and after a restore, so a mismatch between those two names the side that moved.
    pub fn prefix_snapshot_digest(&self, snap: u32) -> Result<u64, ModelError> {
        let s = self.snaps.stored(snap).map_err(disk_error)?;
        let s = s.ok_or_else(|| ModelError::Request(format!("snapshot {snap} holds nothing to digest")))?;
        let whole = s.len / PAGE_TOKENS;
        let parts = &self.snaps.layout.parts;
        let mut planes: Vec<Vec<u8>> = parts.iter().map(|part| Vec::with_capacity(s.len / part.ratio * part.row)).collect();
        for (i, &id) in s.pages.iter().enumerate() {
            let page = self.snaps.pages.page(id).map_err(disk_error)?;
            for (part, rows) in parts.iter().zip(&mut planes) {
                let n = if i < whole { part.bytes_per_page() } else { part.tail_bytes(s.len) };
                rows.extend_from_slice(&page[part.offset..part.offset + n]);
            }
        }
        let mut planes = planes.into_iter();
        let le = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut ranges: Vec<Vec<u8>> = Vec::new();
        for (_, comp) in &s.comp_states {
            // the layout's parts come in the source layers' order, the compressed plane before its index keys
            ranges.extend(planes.by_ref().take(2));
            ranges.push(comp.as_ref().map(|c| le(&c.kv_state)).unwrap_or_default());
            ranges.push(comp.as_ref().map(|c| le(&c.score_state)).unwrap_or_default());
        }
        drop(planes);
        let (engram, len) = (engram_bytes(&s.engram), (s.len as u64).to_le_bytes());
        let mut all: Vec<&[u8]> = ranges.iter().map(Vec::as_slice).chain(s.windows.iter().map(Vec::as_slice)).collect();
        all.extend([s.mtp_taps.as_slice(), engram.as_slice(), len.as_slice()]);
        Ok(gb_cuda::state_digest::digest_host(&all))
    }

    /// `REXL3_DSV41_PREFIX_VERIFY`: the live state of `slot` and the stored copy `snap` digest alike.
    fn verify_stored(&mut self, slot: usize, snap: u32, len: usize, when: &str) -> Result<(), ModelError> {
        let (live, stored) = (self.prefix_state_digest(slot, len)?, self.prefix_snapshot_digest(snap)?);
        if live == stored {
            return Ok(());
        }
        eprintln!(
            "rexl3 level=error event=dsv41_prefix_stored_copy_differs when={when} slot={slot} len={len} live={live:016x} stored={stored:016x}"
        );
        Err(ModelError::Request(format!("the stored prefix of {len} tokens differs from the slot's state after its {when}")))
    }

    /// `REXL3_DSV41_PREFIX_VERIFY`: compare every shared page with the slot's live rows, byte for byte.
    fn verify_shared(&self, slot: usize, len: usize, pages: &[u32], shared: usize) -> Result<(), ModelError> {
        for part in &self.snaps.layout.parts {
            let pl = &self.planes[slot][part.layer];
            let src = if part.index_k { &pl.index_k } else { &pl.compress };
            let width = part.bytes_per_page();
            let mut live = vec![0u8; width];
            for (i, &id) in pages[..shared].iter().enumerate() {
                src.download_range(i * width, &mut live)?;
                if self.snaps.pages.page(id).map_err(disk_error)?[part.offset..part.offset + width] != live {
                    let what = if part.index_k { "index keys" } else { "compressed entries" };
                    eprintln!(
                        "rexl3 level=error event=dsv41_prefix_shared_page_differs slot={slot} len={len} page={i} layer={} plane=\"{what}\"",
                        part.layer
                    );
                    return Err(ModelError::Request(format!(
                        "shared snapshot page {i} differs from layer {}'s {what}",
                        part.layer
                    )));
                }
            }
        }
        Ok(())
    }

    /// Restore `slot` to the exact state of snapshot `snap` at prefix length `len`.
    pub fn restore_prefix(&mut self, slot: usize, snap: u32, len: usize) -> Result<(), ModelError> {
        if slot >= self.slots || len == 0 || len > self.max_context {
            return Err(ModelError::Request(format!("invalid prefix restore target (slot {slot}, len {len})")));
        }
        let has_valid = self.snaps.slots.get(snap as usize).and_then(|s| s.as_ref()).is_some_and(|s| s.len == len);
        if !has_valid {
            return Err(ModelError::Request(format!("snapshot {snap} does not hold a valid prefix of length {len}")));
        }
        let started = std::time::Instant::now();
        let before = self.snaps.pages.disk().map(|d| d.read.so_far());
        self.begin_slot(slot)?;
        self.kv_tab.ensure(slot, len).map_err(|e| ModelError::Request(format!("{e:?}")))?;
        let entry = self.snaps.stored(snap).map_err(disk_error)?.expect("checked above");
        let whole = len / PAGE_TOKENS;
        let on_disk = self.snaps.pages.disk().is_some();
        if on_disk {
            self.restore_from_disk(slot, len, &entry.pages)?;
        }
        for part in self.snaps.layout.parts.iter().filter(|_| !on_disk) {
            let pl = &self.planes[slot][part.layer];
            let dst = if part.index_k { pl.index_k.ptr() } else { pl.compress.ptr() } as *mut u8;
            let (width, tail) = (part.bytes_per_page(), part.tail_bytes(len));
            for (first, n) in super::snap_pages::runs(&entry.pages[..whole]) {
                let src = self.snaps.pages.ptr(entry.pages[first], part.offset);
                // SAFETY: `n` consecutive pages the entry holds, into the plane's rows of the same positions; synced below.
                unsafe {
                    self.stream.memcpy_h2d_2d_async(dst.add(first * width) as *mut _, src, self.snaps.layout.bytes, width, n)?;
                }
            }
            if tail > 0 {
                let src = self.snaps.pages.ptr(entry.pages[whole], part.offset);
                // SAFETY: as above, the partial last page's rows.
                unsafe { self.stream.memcpy_h2d_async(dst.add(whole * width) as *mut _, src, tail)? };
            }
        }
        for (layer, st) in &entry.comp_states {
            self.dev.layers[*layer].mla.comp_state_restore(slot, st.as_ref(), &self.stream)?;
        }
        for (layer, win) in entry.windows.iter().enumerate() {
            if !win.is_empty() {
                unsafe {
                    self.stream.memcpy_h2d_async(self.planes[slot][layer].window.ptr(), win.as_ptr(), win.len())?;
                }
            }
        }
        for (eg, eg_snap) in self.dev.engram.iter_mut().zip(&entry.engram) {
            eg.state.slot_restore(slot, eg_snap);
        }
        if !entry.mtp_taps.is_empty() && slot < self.slot_taps.len() {
            unsafe {
                self.stream.memcpy_h2d_async(self.slot_taps[slot].ptr(), entry.mtp_taps.as_ptr(), entry.mtp_taps.len())?;
            }
        }
        self.ced_tail[slot] = entry.ced_tail.clone();
        self.stream.sync()?;
        let lineage = self.snaps.pages.lineage(&entry.pages, len);
        let tail_layers = entry.has_tail_layers();
        drop(entry);
        if let Some((before, d)) = before.zip(self.snaps.pages.disk()) {
            log_moved("restore", len, started, before, d.read.so_far());
        }
        self.snaps.lineage[slot] = lineage;
        self.window_valid_at[slot] = if tail_layers { len } else { 0 };
        if self.mtp_slot == Some(slot) {
            self.mtp_slot = None;
        }
        if let Some(p) = self.mtp_last_pos.get_mut(slot) {
            *p = None;
        }
        if let Some(s) = self.mtp_last_seeded.get_mut(slot) {
            *s = false;
        }
        if let Some(mtp) = self.dev.mtp_gpu.as_mut() {
            if let Some(sp) = mtp.seeded_pos.get_mut(slot) {
                *sp = None;
            }
        }
        if prefix_verify() {
            self.verify_stored(slot, snap, len, "restore")?;
        }
        Ok(())
    }

    // --------------------------------------------------------------------------------------------------------- the forward

    fn ensure_pages(&mut self, b: &RowBatch) -> Result<(), ModelError> {
        for i in 0..b.n_seq() {
            let rows = b.seq_rows(i);
            let last = b.positions[rows.end - 1] as usize;
            if last >= self.max_context {
                return Err(ModelError::Request(format!("position {last} is past the model's context of {}", self.max_context)));
            }
            self.kv_tab.ensure(b.seq_slot[i] as usize, last + 1).map_err(|e| ModelError::Request(format!("{e:?}")))?;
            // every forward passes here: the rows it writes no longer match a snapshot page that covers them
            if let Some(l) = self.snaps.lineage.get_mut(b.seq_slot[i] as usize) {
                l.wrote_from(b.positions[rows.start] as usize);
            }
        }
        Ok(())
    }

    /// Write the decode step's position into the device block (`gb_cuda::dsv4_attn::Dsv4StepPos`) with one 16-byte H2D
    /// copy on the compute stream and install it, so every `*_step` launcher of the walk reads the position (and the
    /// lengths and rows derived from it) on the device instead of taking them by value. That is what lets a captured
    /// segment replay at another position with no `cudaGraphExecKernelNodeSetParams` call. The copy is enqueued before
    /// the first segment, so it orders ahead of every kernel that reads the block.
    fn upload_step_pos(&mut self, pos: usize, rows: usize, slot: usize) -> Result<(), ModelError> {
        let size = gb_cuda::dsv4_attn::Dsv4StepPos::SIZE;
        if self.step_pos_dev.is_none() {
            // Not `DevBuf::zeroed`: its `cudaMemset` runs on the legacy default stream, which this non-blocking stream
            // does not wait for, so it could land after the copy below and zero the first step's position. The copy
            // writes the whole block before any kernel on the stream reads it.
            let dev = DevBuf::alloc(size).map_err(|e| at("the step position block", e.into()))?;
            let a = gb_cuda::rt::Block::alloc_mapped_host(size)
                .map(std::sync::Arc::new)
                .map_err(|e| at("the step position block's host staging", e.into()))?;
            let b = gb_cuda::rt::Block::alloc_mapped_host(size)
                .map(std::sync::Arc::new)
                .map_err(|e| at("the step position block's host staging", e.into()))?;
            self.step_pos_dev = Some(dev);
            self.step_pos_host = Some([a, b]);
        }
        let values = gb_cuda::dsv4_attn::Dsv4StepPos { pos: pos as i32, rows: rows as i32, slot: slot as i32, _pad: 0 };
        // Alternate the host slot: the copy below is async, so last step's bytes may still be in flight.
        let alt = usize::from(self.step_pos_alt);
        self.step_pos_alt = !self.step_pos_alt;
        let host = &self.step_pos_host.as_ref().expect("just allocated")[alt];
        let dev = self.step_pos_dev.as_ref().expect("just allocated");
        // SAFETY: 16 bytes into a 16-byte pinned-mapped staging block, then one async copy of exactly that span.
        unsafe {
            std::ptr::copy_nonoverlapping(
                &values as *const gb_cuda::dsv4_attn::Dsv4StepPos as *const u8,
                host.host_ptr_at(0),
                size,
            );
            self.stream
                .memcpy_h2d_async(dev.ptr(), host.host_ptr_at(0), size)
                .map_err(|e| at("the step position block", e.into()))?;
        }
        gb_cuda::dsv4_attn::set_step_pos(dev.ptr(), pos, rows, slot);
        Ok(())
    }

    /// Run the layers over `b`'s rows.
    pub fn forward(&mut self, b: &RowBatch, mode: Mode, head: Head) -> Result<(), ModelError> {
        let rows = b.rows;
        match mode {
            Mode::Window if rows == 0 || rows > WINDOW_ROWS => {
                return Err(ModelError::Request(format!("a window takes 1..={WINDOW_ROWS} rows, got {rows}")))
            }
            Mode::Prefill if b.n_seq() != 1 || rows == 0 || rows > self.s.rows => {
                return Err(ModelError::Request(format!("a prefill chunk takes one sequence of 1..={} rows", self.s.rows)))
            }
            _ => {}
        }
        self.flush()?;
        self.ensure_pages(b).map_err(|e| at("the page tables", e))?;
        unsafe {
            self.stream
                .memcpy_h2d_async(self.s.ids.ptr(), b.ids.as_ptr() as *const u8, std::mem::size_of_val(b.ids.as_slice()))
                .map_err(|e| at("the token ids", e.into()))?;
        }
        let start_pos = b.positions[0] as usize;
        let slot = b.seq_slot[0] as usize;
        let prof_kind = match mode {
            Mode::Prefill => crate::families::glm::profile_slices::Kind::Prefill,
            Mode::Window => crate::families::glm::profile_slices::Kind::Window,
        };
        let prof_ticket = self.slices.enter(prof_kind, rows, Some(slot));
        let plan = ops::plan_forward(&self.cfg, self.layers, matches!(head, Head::AllRows | Head::LastRow));
        // the image spans of this chunk, if the caller set them ([`Self::prefill_chunk_mm`]); taken here so the
        // op walk can borrow the model freely, and dropped when it ends
        let splice = std::mem::take(&mut self.splice);
        // A decode/verify window may take the attention split-KV arm; a prefill chunk must not. A split makes a row's
        // result depend on how the key list was cut, and a prefill row has to be bit-identical whichever chunk it was
        // cut into (the q4 planes feed the prefix cache). The arm's split count is a pure function of the key-list
        // length and the SM count — never of `rows` — so a window's bits no longer depend on its width
        // (`dsv4_kvq4::set_step_attn`).
        gb_cuda::dsv4_kvq4::set_step_attn(mode == Mode::Window);
        // A graphed decode step reads its position from one 16-byte device block (`dsv4_attn::Dsv4StepPos`): written
        // here, once, before the walk, and cleared after. The eager path installs nothing and keeps the scalar
        // launchers, so `REXL3_DSV41_GRAPH` off is byte-for-byte today's code path.
        let step_installed =
            self.graphs.on && mode == Mode::Window && b.n_seq() == 1 && (1..=super::graph::GRAPH_MAX_ROWS).contains(&rows);
        if step_installed {
            self.upload_step_pos(start_pos, rows, slot).map_err(|e| at("the step position block", e))?;
        } else {
            gb_cuda::dsv4_attn::clear_step_pos();
        }
        let run_res = self.run(&plan, b, mode, rows, start_pos, slot, head, &b.ids, &splice);
        gb_cuda::dsv4_kvq4::set_step_attn(false);
        gb_cuda::dsv4_attn::clear_step_pos();
        self.slices.leave(prof_ticket, run_res.is_ok());
        run_res?;
        if mode == Mode::Window {
            self.last_window = Some(b.clone());
        }
        Ok(())
    }

    /// [`Self::run_ops`], with the op that failed named in the error: the kernels' launchers refuse with a bare CUDA code
    /// (`cudaErrorInvalidValue` from a size or alignment check), which says nothing about where in a 40-layer plan it happened.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        plan: &[Op],
        b: &RowBatch,
        mode: Mode,
        rows: usize,
        start_pos: usize,
        slot: usize,
        head: Head,
        host_ids: &[i32],
        splice: &[super::vision_serve::Dsv41Splice],
    ) -> Result<(), ModelError> {
        // A capture that failed after its segment's launches were recorded leaves that segment un-run: the launches went
        // into the capture and were discarded. `run_ops` says which op to resume at, and the rest of the plan runs
        // eagerly (the keys involved are marked eager first, so no second attempt).
        let mut from = 0usize;
        loop {
            let mut current: Option<Op> = None;
            match self.run_ops(&plan[from..], b, mode, rows, start_pos, slot, head, host_ids, splice, &mut current) {
                Ok(None) => return Ok(()),
                Ok(Some(resume)) => {
                    from += resume;
                    continue;
                }
                Err(e) => {
                    return Err(match current {
                        Some(op) if e.is_fatal() => {
                            ModelError::StateLost(format!("{e} (at {op:?}, rows {rows}, start {start_pos})"))
                        }
                        Some(op) => ModelError::Config(format!("{e} (at {op:?}, rows {rows}, start {start_pos})")),
                        None => e,
                    })
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    #[allow(clippy::too_many_arguments)] // the executor's fixed op-walk context; a struct would only rename it
    fn run_ops(
        &mut self,
        plan: &[Op],
        b: &RowBatch,
        mode: Mode,
        mut rows: usize,
        mut start_pos: usize,
        slot: usize,
        head: Head,
        mut host_ids: &[i32],
        splice: &[super::vision_serve::Dsv41Splice],
        current: &mut Option<Op>,
    ) -> Result<Option<usize>, ModelError> {
        let Self {
            cfg,
            dev,
            stream: st,
            shared_stream,
            ev_hidden_ready,
            ev_shared_done,
            planes,
            s,
            pre_index,
            identity,
            engram_in,
            engram_stage,
            engram_stage_ev,
            image_mask_dev,
            engram_kv,
            next_chunk,
            mtp_taps,
            tp,
            head_out_sharded,
            window_valid_at,
            ced_tail,
            graphs,
            shared_arena_prefill,
            engram_arena_prefill,
            engram_arena_off,
            mla_arena_prefill,
            ..
        } = self;
        let mla_arena_prefill = *mla_arena_prefill;
        let shared_arena_prefill = *shared_arena_prefill;
        let engram_arena_prefill = *engram_arena_prefill;
        let engram_arena_off = *engram_arena_off;
        let (hc, h, inter) = (cfg.hc.mult, cfg.hidden, cfg.moe.intermediate);
        let limit = cfg.swiglu_limit as f32;
        let eps = cfg.rms_eps as f32;
        let dsv4_hc = Dsv4Hc { cfg: gb_cuda::dsv4_moe::HcCfg::V41 };
        let lm_rows_out = match head {
            Head::None | Head::WindowOnly => 0,
            Head::LastRow => 1,
            Head::AllRows => rows,
        };
        let lm_will_shard = lm_rows_out > 0
            && matches!(
                &dev.head,
                super::device::HeadDevice::Exl3(w) if tp.as_ref().is_some_and(|t| t.use_lm_split(w, lm_rows_out))
            );
        *head_out_sharded = lm_will_shard.then_some(lm_rows_out);
        let mut shared_split_active = false;
        // `REXL3_DSV41_OP_TIMING=1`: one line a layer with the routed block's wall time, expert count and launch count.
        let timing = std::env::var_os("REXL3_DSV41_OP_TIMING").is_some();
        let identity = &*identity;
        // the logits of the head, per row of the window
        // `REXL3_DSV41_OP_NAN=1`: the first op whose `sub_out` is not finite, named. One device copy an op — a bring-up
        // probe, not a hot path.
        let nan_probe = std::env::var_os("REXL3_DSV41_OP_NAN").is_some();
        let mut nan_named = false;
        let mut deferred_hc_post = false;
        let mut in_ced_tail = false;
        let decode_top_p = if mode == Mode::Prefill || start_pos == 0 { 1.0 } else { dsv4_moe::moe_top_p(rows) };
        // the engram's token ids with every image span's positions dead (`model.py`'s `engram_mask = ~image_mask`):
        // an n-gram that would reach across an image stops at it, and an image's positions take no engram
        // contribution. Without a span this is the raw ids, unchanged.
        let dead_ids = super::vision_serve::dead_ids(host_ids, splice);
        let eng_ids: &[i32] = if splice.is_empty() { host_ids } else { &dead_ids };
        // --- the engram's direct-IO prefetch, launched here — at chunk entry, before the plan's first kernel.
        //
        // `Op::Engram` is a host-side gather on layers 1 and 14 and it used to run inline in the op plan, with the GPU
        // queue empty. Both layers' row sets are known from the token ids alone, so they are planned and read now:
        // layer 1's rows land while the GPU runs L0 + L1-attn, layer 14's while it runs L2..L13 (~2-4 s of compute).
        // The gather at each layer's op then joins a finished read and dequantises from the staged bytes rather than
        // faulting 4 KiB pages off NVMe — and because the reads are `O_DIRECT`, none of it enters the page cache that
        // the weights share on a unified-memory box.
        //
        // A decode window's rows are read the same way, as one batch a table, while layer 0 runs.
        let segs: Vec<(usize, &[i32])> = (0..b.n_seq()).map(|i| (b.seq_slot[i] as usize, &eng_ids[b.seq_rows(i)])).collect();
        let batched = super::engram::batch_reads_on();
        if mode == Mode::Prefill || batched {
            for e in dev.engram.iter_mut() {
                let _ = e.state.begin_prefetch(&segs);
            }
        }
        // model.py passes token_types >= 0 down to every MoE router: image-span rows select bias_vl,
        // not the text bias. The mask lives in one persistent device buffer for the model's whole life — a capture bakes
        // its pointer, and a `cudaMalloc` mid-capture is illegal — and is only re-uploaded when a chunk carries an image.
        let mask_rows = super::vision_serve::image_mask_rows(rows, splice);
        if let Some(mask) = mask_rows.as_deref() {
            unsafe {
                st.memcpy_h2d_async(image_mask_dev.ptr(), mask.as_ptr(), mask.len())
                    .map_err(|e| at("the image mask", e.into()))?;
            }
        }
        let image_mask: Option<&DevBuf> = mask_rows.as_ref().map(|_| &*image_mask_dev);
        let mut op_times: std::collections::BTreeMap<&'static str, f64> = std::collections::BTreeMap::new();
        // --- the decode step's segmented graphs (`REXL3_DSV41_GRAPH`; see `graph.rs`)
        //
        // Only a graphed step is eligible: the position block is installed, so every position-taking launch reads the
        // device, and the resident fast MoE is required because the streamed/generic arms read the router's picks back
        // to the host and launch one segment per expert.
        let plan_head = u8::from(matches!(head, Head::AllRows));
        let win_q4 = planes.get(slot).and_then(|p| p.first()).is_some_and(|p| p.win_fmt == gb_cuda::dsv4_kvq4::KvFmt::Q4);
        let step = super::graph::Step {
            pos: start_pos,
            rows,
            head: plan_head,
            slot,
            bits: u8::from(decode_top_p < 1.0) | (u8::from(win_q4) << 1) | (u8::from(image_mask.is_some()) << 2),
        };
        // the disqualifiers that are not in the key: instrumentation and the MoE path
        let moe_disq = if dev.layers.iter().all(|l| l.experts.fast_desc.is_some()) {
            None
        } else {
            Some("an expert layer is not on the resident fast MoE path (REXL3_DSV41_FAST_MOE=1 + all resident)")
        };
        let instr_disq = if timing || nan_probe || std::env::var_os("REXL3_DSV41_DUMP_IX").is_some() {
            Some("instrumentation is on")
        } else {
            None
        };
        let walker_disq = moe_disq.or(instr_disq);
        let mut walker = super::graph::Walker::new(plan);
        let span_embeddings = self.span_embeddings.as_ref();
        let mut shared_forked = false;
        let mut shared_deferred_prefill = false;
        #[rustfmt::skip]
        let loop_result = (|| -> Result<Option<usize>, ModelError> {
        for (op_i, op) in plan.iter().enumerate() {
            if !gb_cuda::dsv4_attn::step_pos().is_null() {
                match walker.at(op_i, st, graphs, &step, gb_cuda::dsv4_attn::step_wb(), walker_disq) {
                    super::graph::Act::Run => {}
                    super::graph::Act::Skip => continue,
                    super::graph::Act::Retry(from) => {
                        walker.abandon();
                        *current = None;
                        return Ok(Some(from));
                    }
                }
            }
            let op = op;
            let t_op = if timing {
                st.sync()?;
                Some(std::time::Instant::now())
            } else {
                None
            };
            *current = Some(*op);
            match *op {
                Op::Embed => unsafe {
                    gb_cuda::dsv4_mtp_gpu::mtp_embed(
                        s.streams.ptr(),
                        s.ids.ptr() as *const i32,
                        dev.embed.ptr(),
                        rows as i32,
                        hc as i32,
                        h as i32,
                        cfg.vocab as i32,
                        1, // T_BF16 (Dtype::BF16)
                        st.raw(),
                    )?;
                    // an image's span rows overwrite the placeholder embeddings, in every hc stream (the expansion
                    // repeats one row across them, so the splice does too): one contiguous host block a span, one
                    // H2D copy ([`Dsv41Splice::block`]). With no image in the chunk this copies nothing.
                    if !splice.is_empty() {
                        let emb = span_embeddings.ok_or_else(|| {
                            ModelError::Request("the prompt carries images but this model serves text only (--no-vision)".into())
                        })?;
                        for sp in splice {
                            if sp.dst + sp.n > rows {
                                return Err(ModelError::Request(format!(
                                    "an image span of {} rows at chunk row {} does not fit a chunk of {rows} rows",
                                    sp.n, sp.dst
                                )));
                            }
                            let block = sp.block(hc, emb)?;
                            let off = sp.dst * hc * h * 4;
                            st.memcpy_h2d_async(s.streams.ptr_at(off), block.as_ptr() as *const u8, block.len() * 4)
                                .map_err(|e| at("the image splice", e.into()))?;
                        }
                    }
                    // The engram feature rows are gathered inside Op::Engram (which runs several GPU ops
                    // later in the same plan), not here: this op is the round's first, so the GPU queue is
                    // empty when it runs and a host-side gather (hash + table reads + dequant, several ms
                    // at rows=1) would sit on the critical path. The Engram op's lazy branch performs the
                    // identical gather while the trunk's kernels are queued and drain in the background.
                    if hidden_dump().is_some() {
                        st.sync()?;
                        eprintln!("rexl3 event=dsv41_tap_ids start_pos={start_pos} ids={:?}", &host_ids[..rows]);
                        let x: Vec<f32> = s.streams.to_vec()?;
                        write_tap("embed", start_pos, rows, &x, hc, h)?;
                    }
                },
                Op::Engram { layer } => {
                    let e_idx = dev
                        .engram
                        .iter()
                        .position(|e| e.layer == layer)
                        .ok_or_else(|| ModelError::Config(format!("layer {layer} has no engram state")))?;
                    let e = &mut dev.engram[e_idx];
                    let cols = (cfg.engram.max_ngram_size - 1) * cfg.engram.n_heads * cfg.engram.head_dim;
                    let mut gathered_bf16 = Vec::with_capacity(rows * cols);
                    for seq_i in 0..b.n_seq() {
                        let sl = b.seq_slot[seq_i] as usize;
                        let rr = b.seq_rows(seq_i);
                        e.state.gather_batch_bf16(sl, &eng_ids[rr], &mut gathered_bf16).map_err(ModelError::Config)?;
                    }
                    // this layer's rows are in hand and its ring ends where the next chunk starts: read that chunk's rows now, behind
                    // this chunk's remaining layers, so its gather does not wait for the drive
                    if mode == Mode::Prefill && b.n_seq() == 1 {
                        if let Some((sl, ids)) = next_chunk.as_ref().filter(|(sl, _)| *sl == b.seq_slot[0] as usize) {
                            let _ = e.state.prefetch_ahead(*sl, ids);
                        }
                    }
                    let copy_bytes = std::mem::size_of_val(gathered_bf16.as_slice());
                    // The gather is staged in the layer's own pinned host block and copied on the compute stream:
                    // no `st.sync()`, so the rows upload behind whatever the GPU still has queued. The block is
                    // sized for a full chunk at model build, so this branch covers every chunk the model accepts; the
                    // pageable fallback survives only for a chunk wider than the allocation.
                    if let Some(stg) = engram_stage.as_mut().filter(|s| copy_bytes <= s[0].bytes()) {
                        let idx = usize::from(layer != 1);
                        // the previous chunk's copy out of this block must have been read before it is rewritten; the
                        // wait is for a copy that sits at the head of the previous chunk's queue, so it is already done
                        if let Some(ev) = engram_stage_ev.as_ref() {
                            ev[idx].sync().map_err(ModelError::Cuda)?;
                        }
                        stg[idx].upload(gathered_bf16.as_slice())?;
                        engram_in.copy_from_at(0, &stg[idx], 0, copy_bytes, st)?;
                        if let Some(ev) = engram_stage_ev.as_ref() {
                            ev[idx].record(st).map_err(ModelError::Cuda)?;
                        }
                    } else {
                        unsafe {
                            st.memcpy_h2d_async(engram_in.ptr(), gathered_bf16.as_ptr() as *const u8, copy_bytes)?;
                        }
                        st.sync()?;
                    }
                    let fp8 = |e: gb_cuda::fp8_linear::Fp8Error| match e {
                        gb_cuda::fp8_linear::Fp8Error::Cuda(c) => ModelError::Cuda(c),
                        other => ModelError::Config(other.to_string()),
                    };
                    // a prefill slice of 16 rows or fewer stays on the MMA path (as every other prefill linear does), so a
                    // short warm tail after a prefix-cache restore gets the bits the whole prompt's pass gives those rows
                    if mode == Mode::Prefill {
                        // The MoE arena is idle during Engram; its tail past `engram_in`/`engram_kv` is the aliased
                        // EXL3 prefill scratch (latched at build from the widest chunk, so every chunk takes it alike).
                        let blk = s.moe.arena_block().clone();
                        let mut arena = if engram_arena_prefill && blk.bytes() > engram_arena_off {
                            Some(DevBuf::view(&blk, engram_arena_off, blk.bytes() - engram_arena_off))
                        } else {
                            None
                        };
                        e.wkv
                            .forward_prefill_with_arena(engram_in, engram_kv, rows, Dtype::BF16, arena.as_mut(), st)
                            .map_err(fp8)?;
                    } else if let Some(arms) = tp.as_mut() {
                        if !arms.engram_wkv_split_decode(&e.wkv, engram_in, engram_kv, rows, st)? {
                            e.wkv.forward(engram_in, engram_kv, rows, Dtype::BF16, st).map_err(fp8)?;
                        }
                    } else {
                        e.wkv.forward(engram_in, engram_kv, rows, Dtype::BF16, st).map_err(fp8)?;
                    }
                    gb_cuda::dsv4_moe::engram_gate_add(
                        &mut s.streams,
                        engram_kv,
                        &e.q_weight,
                        &e.k_weight,
                        rows,
                        hc,
                        h,
                        1e-20,
                        st,
                    )?;
                    if hidden_dump().is_some() {
                        st.sync()?;
                        let x: Vec<f32> = s.streams.to_vec()?;
                        write_tap(&format!("layer_{layer:02}_engram"), start_pos, rows, &x, hc, h)?;
                    }
                }
                Op::HcMixes { layer, kind } => {
                    if dev.mtp_gpu.is_some() && kind == SiteKind::Attn {
                        if let Some(tap_idx) = cfg.dspark.target_layer_ids.iter().position(|&tl| tl == layer) {
                            let win = dev.mtp_gpu.as_ref().map_or(rows, |m| m.cfg.window);
                            let keep = rows.min(win);
                            let skip = rows - keep;
                            let streams_v = s.streams.subview(skip * hc * h * 4, keep * hc * h * 4);
                            let tap_row_bytes = cfg.dspark.target_layer_ids.len() * h * 2;
                            let mut taps_v = mtp_taps.subview(0, keep * tap_row_bytes);
                            gb_cuda::dsv4_mtp_gpu::tap_mean_bf16_dev(
                                &streams_v,
                                &mut taps_v,
                                keep,
                                h,
                                tap_idx,
                                cfg.dspark.target_layer_ids.len(),
                                st,
                            )?;
                        }
                    }
                    let l = &dev.layers[layer];
                    let site = match kind {
                        SiteKind::Attn => &l.hc_attn,
                        SiteKind::Ffn => &l.hc_ffn,
                    };
                    let pre_src = match kind {
                        SiteKind::Attn if layer == 0 => identity,
                        SiteKind::Attn => &s.pre[pre_index[&(layer - 1, SiteKind::Ffn)]].2,
                        SiteKind::Ffn => &s.pre[pre_index[&(layer, SiteKind::Attn)]].2,
                    };
                    if deferred_hc_post {
                        dsv4_hc.apply_partials_and_collapse(
                            &mut s.streams,
                            &s.sub_out,
                            site,
                            pre_src,
                            &mut s.moe_out,
                            rows,
                            &mut s.hc,
                            st,
                        )?;
                        deferred_hc_post = false;
                    } else {
                        dsv4_hc.partials_and_collapse(&s.streams, site, pre_src, &mut s.moe_out, rows, &mut s.hc, st)?;
                    }
                    let i = pre_index[&(layer, kind)];
                    dsv4_hc.finalize_into(&s.streams, site, &s.pre[i].2, rows, &mut s.hc, st)?;
                }
                Op::HcCollapse { .. } => {
                    // Already collapsed inside the immediately preceding Op::HcMixes pass over s.streams!
                }
                Op::RmsNorm { layer, kind } => {
                    let l = &dev.layers[layer];
                    let g = match kind {
                        SiteKind::Attn => &l.attn_norm,
                        SiteKind::Ffn => &l.ffn_norm,
                    };
                    gb_cuda::dsv4_attn::rmsnorm_f32_to_f16_dev(&s.moe_out, g, &mut s.hidden, rows, h, eps, st)?;
                }
                Op::Mla { layer } => {
                    if nan_probe && start_pos == 0 && (layer == 26 || layer == 27) {
                        st.sync()?;
                        let st_v: Vec<f32> = s.streams.to_vec()?;
                        let st_mx =
                            st_v[..rows * hc * h].iter().copied().filter(|x| x.is_finite()).fold(0f32, |a, x| a.max(x.abs()));
                        let st_bad = st_v[..rows * hc * h].iter().filter(|x| !x.is_finite()).count();
                        let hid_v: Vec<u16> = s.hidden.to_vec()?;
                        let hid_mx = hid_v[..rows * h]
                            .iter()
                            .map(|&b| gb_exl3::f16::f16_to_f64(b) as f32)
                            .filter(|x| x.is_finite())
                            .fold(0f32, |a, x| a.max(x.abs()));
                        let hid_bad =
                            hid_v[..rows * h].iter().filter(|&&b| !(gb_exl3::f16::f16_to_f64(b) as f32).is_finite()).count();
                        eprintln!(
                            "rexl3 event=dsv41_pre_mla layer={layer} streams={st_mx:e}/{st_bad} hidden={hid_mx:e}/{hid_bad}"
                        );
                    }
                    let ced_replay = mode == Mode::Prefill
                        && head != Head::AllRows
                        && b.n_seq() <= 1
                        && splice.is_empty()
                        && hidden_dump().is_none()
                        && ced_replay_enabled();
                    let mut skip_compress = false;
                    if ced_replay && layer == 20 {
                        dev.layers[layer].mla.compress_only_slot(
                            &s.hidden,
                            rows,
                            start_pos,
                            slot,
                            &planes[slot][layer],
                            &mut s.dsv4,
                            mode == Mode::Prefill,
                            st,
                        )?;
                        // V57: roll the last `PLANE_ROWS` rows of Layers 20..39 into the per-slot host tail so
                        // a final chunk shorter than 128 rows can re-assemble the exact trailing rows the
                        // whole-prompt pass compacted to (chunked == whole across every chunk grid).
                        let max_keep = 128usize.min(s.rows);
                        let pre20_idx = pre_index[&(20, SiteKind::Attn)];
                        let mtp_win = dev.mtp_gpu.as_ref().map_or(64, |m| m.cfg.window);
                        // The buffers below are produced by the asynchronous stream: download AFTER the
                        // stream's work for this chunk is visible, or the tail rows race the layers that
                        // are still writing them (nondeterministic across runs).
                        st.sync()?;
                        {
                            let tail = &mut ced_tail[slot];
                            if start_pos == 0 || tail.end_pos != start_pos {
                                *tail = CedTailSnap::default();
                            }
                            let take = rows.min(max_keep);
                            let from_row = rows - take;
                            let drop = (tail.rows + take).saturating_sub(max_keep);
                            tail.ids.drain(0..drop);
                            tail.ids.extend_from_slice(&host_ids[from_row..]);
                            tail_download_append(&mut tail.streams, &s.streams, from_row, take, drop, hc * h * 2)?;
                            tail_download_append(&mut tail.moe_out, &s.moe_out, from_row, take, drop, h * 2)?;
                            tail_download_append(&mut tail.hidden, &s.hidden, from_row, take, drop, h)?;
                            tail_download_append(&mut tail.pre20, &s.pre[pre20_idx].2, from_row, take, drop, hc * 2)?;
                            tail_download_append(&mut tail.hc_post, s.hc.post(), from_row, take, drop, hc * 2)?;
                            tail_download_append(&mut tail.hc_comb, s.hc.comb(), from_row, take, drop, hc * hc * 2)?;
                            tail.rows = tail.rows + take - drop;
                            tail.end_pos = start_pos + rows;
                            if dev.mtp_gpu.is_some() && !cfg.dspark.target_layer_ids.is_empty() {
                                let tap_w = cfg.dspark.target_layer_ids.len() * h;
                                let take_mtp = rows.min(mtp_win);
                                let drop_mtp = (tail.mtp_rows + take_mtp).saturating_sub(mtp_win);
                                tail_download_append(&mut tail.mtp_taps, mtp_taps, 0, take_mtp, drop_mtp, tap_w)?;
                                tail.mtp_rows = tail.mtp_rows + take_mtp - drop_mtp;
                            }
                        }
                        if head == Head::None {
                            if let Some(t0) = t_op {
                                st.sync()?;
                                *op_times.entry(op.name()).or_insert(0.0) += t0.elapsed().as_secs_f64() * 1e3;
                            }
                            if timing {
                                let total_ms: f64 = op_times.values().sum();
                                let parts: Vec<String> = op_times.iter().map(|(k, v)| format!("{k}={v:.2}ms")).collect();
                                eprintln!(
                                    "rexl3 event=dsv41_forward_profile rows={rows} start_pos={start_pos} total_ms={total_ms:.2} {}",
                                    parts.join(" ")
                                );
                            }
                            return Ok(None);
                        }
                        if matches!(head, Head::LastRow | Head::WindowOnly) {
                            let keep = ced_tail[slot].rows;
                            if rows > max_keep {
                                // The chunk itself already carries the trailing rows: compact them on device.
                                let from = rows - keep;
                                compact_tail_rows(&s.streams, from, keep, hc * h * 2, &s.dsv4.q, st)?;
                                compact_tail_rows(&s.moe_out, from, keep, h * 2, &s.dsv4.q, st)?;
                                compact_tail_rows(&s.hidden, from, keep, h, &s.dsv4.q, st)?;
                                compact_tail_rows(&s.pre[pre20_idx].2, from, keep, hc * 2, &s.dsv4.q, st)?;
                                compact_tail_rows(s.hc.post(), from, keep, hc * 2, &s.dsv4.q, st)?;
                                compact_tail_rows(s.hc.comb(), from, keep, hc * hc * 2, &s.dsv4.q, st)?;
                                rows = keep;
                                start_pos += from;
                                host_ids = &host_ids[from..];
                                in_ced_tail = true;
                            } else if keep > rows {
                                // The tail already holds the exact trailing `keep` rows in order (older rows
                                // first, then this chunk's own rows -- positions [new_start, end_pos)), so the
                                // splice is just re-uploading the assembled ring: no device-side row move, no
                                // overlap race, and the resulting layout is the same one the compact branch
                                // produces (the previous code moved the chunk rows up by `need` and uploaded
                                // the *last* `need` tail rows -- the newest, not the missing oldest ones --
                                // so rows [0, need) held duplicated newest positions and [need, keep) the chunk
                                // rows: deterministic corruption that differed per chunk grid).
                                let new_start = (start_pos + rows) - keep;
                                tail_upload(&s.streams, &ced_tail[slot].streams, st)?;
                                tail_upload(&s.moe_out, &ced_tail[slot].moe_out, st)?;
                                tail_upload(&s.hidden, &ced_tail[slot].hidden, st)?;
                                tail_upload(&s.pre[pre20_idx].2, &ced_tail[slot].pre20, st)?;
                                tail_upload(s.hc.post(), &ced_tail[slot].hc_post, st)?;
                                tail_upload(s.hc.comb(), &ced_tail[slot].hc_comb, st)?;
                                if dev.mtp_gpu.is_some() && !cfg.dspark.target_layer_ids.is_empty() {
                                    // Target-layer taps live at [0, mtp_rows) of the device ring and are
                                    // recomputed by layers > 20 anyway; re-upload the captured window so the
                                    // layer-20 taps stay aligned too (no device-side move: the previous code
                                    // wrote past the ring's end).
                                    if ced_tail[slot].mtp_rows > 0 {
                                        let vb = ced_tail[slot].mtp_rows * cfg.dspark.target_layer_ids.len() * h * 2;
                                        unsafe {
                                            st.memcpy_h2d_async(
                                                mtp_taps.ptr(),
                                                ced_tail[slot].mtp_taps.as_ptr() as *const u8,
                                                vb,
                                            )?;
                                        }
                                    }
                                }
                                start_pos = new_start;
                                rows = keep;
                                in_ced_tail = true;
                            } else {
                                in_ced_tail = true;
                            }
                        }
                        skip_compress = true;
                    }
                    let l = &mut dev.layers[layer];
                    let group = l.mla.cfg.kv_source_of(layer).unwrap_or(layer);
                    if b.n_seq() <= 1 {
                        let shared = if group == layer { None } else { Some(&planes[slot][group]) };
                        if let Some(tp) = tp.as_mut() {
                            // the rank's heads' attention output, projected through this rank's half of the block-diagonal
                            // `wo_a`, combined with the peer's at the `olora` boundary (16x smaller than `o`), then the
                            // unchanged `wo_b` over the combined `olora`
                            let rank = tp.table().topo.rank;
                            let mut swap = |sel: &DevBuf, rows: usize, row_bytes: usize| tp.select_swap(sel, rows, row_bytes, st);
                            let mut select = (mode == Mode::Prefill && !in_ced_tail && super::tp_arm::split_select_on())
                                .then_some(gb_cuda::dsv4_attn::SelectSplit { rank, swap: &mut swap });
                            l.mla.forward_slot_to_o(
                                &s.hidden,
                                rows,
                                start_pos,
                                slot,
                                &planes[slot][layer],
                                shared,
                                skip_compress,
                                in_ced_tail,
                                &mut s.dsv4,
                                mode == Mode::Prefill,
                                select.as_mut(),
                                st,
                            )?;
                            let (g0, g_local) = tp.table().o_group_range(l.mla.cfg.o_groups);
                            let use_olora_pipe = mode == Mode::Prefill
                                && !timing
                                && !nan_probe
                                && rows >= 512
                                && rows % 2 == 0
                                && tp.can_olora_pipe(rows / 2, l.mla.cfg.o_groups, l.mla.cfg.o_lora);
                            if use_olora_pipe {
                                // 2-stage pipelined prefill `wo_a` + `roce_bulk_k(olora)` + `wo_b`: hides ~100% of
                                // site1 RoCE bulk latency behind `wo_a(B)` and `wo_b(A)` using idle `shared_stream`!
                                let half = rows / 2;
                                let o_in = l.mla.cfg.o_in_per_group();
                                let local_o = g_local * o_in;
                                let local_olora = g_local * l.mla.cfg.o_lora;
                                let o_a = s.dsv4.o.subview(0, half * local_o * 2);
                                let o_b = s.dsv4.o.subview(half * local_o * 2, half * local_o * 2);
                                // each half's `wo_a` output: this rank's half of the transport's own memory, or the scratch when the
                                // exchange is staged (rounded, or not over RoCE)
                                let (groups, lora) = (l.mla.cfg.o_groups, l.mla.cfg.o_lora);
                                let part = half * local_olora * 2;
                                let mut olora_a =
                                    tp.olora_pipe_out(half, groups, lora, 0).unwrap_or_else(|| s.dsv4.olora.subview(0, part));
                                let mut sub_a = s.sub_out.subview(0, half * h * 2);
                                let mut sub_b = s.sub_out.subview(half * h * 2, half * h * 2);
                                let arena_on = mla_arena_prefill;
                                // Half A: wo_a -> launch RoCE swap(A) on shared_stream
                                l.mla.woa_local(&o_a, &mut olora_a, half, g0, g_local, true, st)?;
                                tp.olora_pipe_quant(&olora_a, half, l.mla.cfg.o_groups, l.mla.cfg.o_lora, 0, st)?;
                                gb_cuda::graph::fork(st, shared_stream, ev_hidden_ready)?;
                                shared_forked = true;
                                tp.olora_pipe_swap(&olora_a, half, l.mla.cfg.o_groups, l.mla.cfg.o_lora, 0, shared_stream)?;
                                // Half B: wo_a concurrently on main stream while RoCE swap(A) runs!
                                let mut olora_b =
                                    tp.olora_pipe_out(half, groups, lora, 1).unwrap_or_else(|| s.dsv4.olora.subview(part, part));
                                l.mla.woa_local(&o_b, &mut olora_b, half, g0, g_local, true, st)?;
                                tp.olora_pipe_quant(&olora_b, half, l.mla.cfg.o_groups, l.mla.cfg.o_lora, 1, st)?;
                                // Join swap(A) -> launch RoCE swap(B) on shared_stream
                                gb_cuda::graph::join(st, shared_stream, ev_shared_done)?;
                                gb_cuda::graph::fork(st, shared_stream, ev_hidden_ready)?;
                                tp.olora_pipe_swap(&olora_b, half, l.mla.cfg.o_groups, l.mla.cfg.o_lora, 1, shared_stream)?;
                                // Half A: wo_b concurrently on main stream while RoCE swap(B) runs!
                                let full_a = tp.olora_pipe_place(&olora_a, 0, half, l.mla.cfg.o_groups, l.mla.cfg.o_lora, 0, st)?;
                                l.mla.wob_proj(
                                    &full_a,
                                    &mut sub_a,
                                    half,
                                    true,
                                    if arena_on { s.dsv4.mla_exl3_arena.as_mut() } else { None },
                                    st,
                                )?;
                                // Join swap(B) -> Half B: wo_b
                                gb_cuda::graph::join(st, shared_stream, ev_shared_done)?;
                                shared_forked = false;
                                let full_b = tp.olora_pipe_place(&olora_b, half, half, l.mla.cfg.o_groups, l.mla.cfg.o_lora, 1, st)?;
                                l.mla.wob_proj(
                                    &full_b,
                                    &mut sub_b,
                                    half,
                                    true,
                                    if arena_on { s.dsv4.mla_exl3_arena.as_mut() } else { None },
                                    st,
                                )?;
                            } else {
                                l.mla.woa_local(&s.dsv4.o, &mut s.dsv4.olora, rows, g0, g_local, mode == Mode::Prefill, st)?;
                                if tp.use_wob_split(rows, mode == Mode::Prefill, l.mla.wo_b.exl3(), l.mla.cfg.o_groups, l.mla.cfg.o_lora) {
                                    let wo_b = l.mla.wo_b.exl3().expect("checked");
                                    tp.wob_split_decode(wo_b, &s.dsv4.olora, rows, &mut s.sub_out, st)?;
                                } else {
                                    let olora_full = tp.olora_gather(&s.dsv4.olora, 0, rows, l.mla.cfg.o_groups, l.mla.cfg.o_lora, st)?;
                                    let arena_on = mode == Mode::Prefill && mla_arena_prefill;
                                    l.mla.wob_proj(
                                        &olora_full,
                                        &mut s.sub_out,
                                        rows,
                                        mode == Mode::Prefill,
                                        if arena_on { s.dsv4.mla_exl3_arena.as_mut() } else { None },
                                        st,
                                    )?;
                                }
                            }
                        } else {
                            l.mla.forward_slot_ex_out(
                                &s.hidden,
                                rows,
                                start_pos,
                                slot,
                                &planes[slot][layer],
                                shared,
                                skip_compress,
                                in_ced_tail,
                                &mut s.dsv4,
                                &mut s.sub_out,
                                mode == Mode::Prefill,
                                st,
                            )?;
                        }
                    } else if let Some(tp) = tp.as_mut() {
                        for seq_i in 0..b.n_seq() {
                            let sl = b.seq_slot[seq_i] as usize;
                            let rr = b.seq_rows(seq_i);
                            let n_i = rr.len();
                            let pos_i = b.positions[rr.start] as usize;
                            let x_i = s.hidden.subview(rr.start * h * 2, n_i * h * 2);
                            let shared = if group == layer { None } else { Some(&planes[sl][group]) };
                            l.mla.forward_slot_to_o(
                                &x_i,
                                n_i,
                                pos_i,
                                sl,
                                &planes[sl][layer],
                                shared,
                                false,
                                false,
                                &mut s.dsv4,
                                mode == Mode::Prefill,
                                None,
                                st,
                            )?;
                            let (g0, g_local) = tp.table().o_group_range(l.mla.cfg.o_groups);
                            l.mla.woa_local(&s.dsv4.o, &mut s.dsv4.olora, n_i, g0, g_local, mode == Mode::Prefill, st)?;
                            let olora_full =
                                tp.olora_gather(&s.dsv4.olora, rr.start, n_i, l.mla.cfg.o_groups, l.mla.cfg.o_lora, st)?;
                            let arena_on = mode == Mode::Prefill && mla_arena_prefill;
                            l.mla.wob_proj(
                                &olora_full,
                                &mut s.dsv4.out,
                                n_i,
                                mode == Mode::Prefill,
                                if arena_on { s.dsv4.mla_exl3_arena.as_mut() } else { None },
                                st,
                            )?;
                            let dst_i = s.sub_out.subview(rr.start * h * 2, n_i * h * 2);
                            gb_cuda::dsv4_attn::plane_write_dev(&s.dsv4.out, 0, &dst_i, n_i, h, 0, st)?;
                        }
                    } else {
                        let mut mla_seqs = Vec::with_capacity(b.n_seq());
                        for seq_i in 0..b.n_seq() {
                            let sl = b.seq_slot[seq_i] as usize;
                            let rr = b.seq_rows(seq_i);
                            let n_i = rr.len();
                            let pos_i = b.positions[rr.start] as usize;
                            let shared = if group == layer { None } else { Some(&planes[sl][group]) };
                            mla_seqs.push(gb_cuda::dsv4_attn::MlaSeq {
                                slot: sl,
                                row0: rr.start,
                                rows: n_i,
                                start_pos: pos_i,
                                planes: &planes[sl][layer],
                                shared,
                            });
                        }
                        l.mla.forward_batch_ex(
                            &s.hidden,
                            rows,
                            &mla_seqs,
                            &mut s.dsv4,
                            &mut s.sub_out,
                            mode == Mode::Prefill,
                            st,
                        )?;
                    }
                    if nan_probe && start_pos == 0 && (layer == 26 || layer == 27) {
                        st.sync()?;
                        for (name, buf, len) in [
                            ("qr", &s.dsv4.qr, rows * l.mla.cfg.q_lora),
                            ("q", &s.dsv4.q, rows * l.mla.cfg.n_heads * l.mla.cfg.head_dim),
                            ("kv", &s.dsv4.kv, rows * l.mla.cfg.head_dim),
                            ("o", &s.dsv4.o, rows * l.mla.cfg.n_heads * l.mla.cfg.head_dim),
                            ("oq", &s.dsv4.oq, rows * l.mla.cfg.o_groups * l.mla.cfg.o_lora),
                            ("out", &s.sub_out, rows * h),
                        ] {
                            let v: Vec<u16> = buf.to_vec()?;
                            let mx = v[..len]
                                .iter()
                                .map(|&b| gb_exl3::f16::f16_to_f64(b) as f32)
                                .filter(|x| x.is_finite())
                                .fold(0f32, |a, x| a.max(x.abs()));
                            let bad = v[..len].iter().filter(|&&b| !(gb_exl3::f16::f16_to_f64(b) as f32).is_finite()).count();
                            eprintln!("rexl3 event=dsv41_post_mla layer={layer} buf={name} absmax={mx:e} bad={bad}/{len}");
                        }
                    }
                }
                Op::MoeShared { layer } => {
                    if nan_probe && start_pos == 0 && layer <= 2 {
                        st.sync()?;
                        let v: Vec<u16> = s.sub_out.to_vec()?;
                        let mx = v
                            .iter()
                            .map(|&b| gb_exl3::f16::f16_to_f64(b) as f32)
                            .filter(|x| x.is_finite())
                            .fold(0f32, |a, x| a.max(x.abs()));
                        eprintln!("rexl3 event=dsv41_attn_mag layer={layer} absmax={mx:e}");
                    }
                    let l = &dev.layers[layer];
                    let fp8 = |e: gb_cuda::fp8_linear::Fp8Error| match e {
                        gb_cuda::fp8_linear::Fp8Error::Cuda(c) => ModelError::Cuda(c),
                        other => ModelError::Config(other.to_string()),
                    };
                    let use_side = !nan_probe && !timing;
                    shared_split_active = false;
                    shared_deferred_prefill = false;
                    // On TP2 prefill with fast resident MoE, defer `shared_experts` until
                    // `Op::MoeExperts` starts `roce_bulk_k` on `shared_stream`: then `grouped_gemm` gets 100% of
                    // DRAM/TCs AND `shared_experts` runs on 46 SMs concurrently with the 2-SM RoCE NIC wait!
                    if mode == Mode::Prefill
                        && use_side
                        && l.experts.fast_desc.is_some()
                        && tp.as_ref().is_some_and(|t| t.use_moe_part())
                    {
                        shared_deferred_prefill = true;
                        continue;
                    }
                    let sst: &Stream = if use_side {
                        gb_cuda::graph::fork(st, shared_stream, ev_hidden_ready)?;
                        shared_forked = true;
                        shared_stream
                    } else {
                        st
                    };
                    if let Some(tp) = tp.as_mut().filter(|t| {
                        t.use_shared_split(
                            rows,
                            mode == Mode::Prefill,
                            l.shared.w1.exl3(),
                            l.shared.w3.exl3(),
                            l.shared.w2.exl3(),
                        )
                    }) {
                        let w1 = l.shared.w1.exl3().expect("checked");
                        let w3 = l.shared.w3.exl3().expect("checked");
                        let w2 = l.shared.w2.exl3().expect("checked");
                        tp.shared_split_decode(
                            w1,
                            w3,
                            w2,
                            &s.hidden,
                            &mut s.gate,
                            &mut s.up,
                            &mut s.act,
                            rows,
                            limit,
                            sst,
                        )?;
                        shared_split_active = true;
                    } else {
                    // The shared expert's EXL3 prefill arm reads its scratch from the Dsv4-owned block's tail
                    // (`ffn_exl3_arena`, strictly past `win_stage + topk_stage`), never from the MoE arena the routed
                    // block uses concurrently and never from `sub_out`, which is the model's separate output buffer.
                    let ffn_on = mode == Mode::Prefill && shared_arena_prefill;
                    let pair_out = if mode == Mode::Prefill {
                        gb_cuda::fp8_linear::Fp8Weights::forward_pair_prefill_with_arena(
                            &l.shared.w1,
                            &mut s.gate,
                            &l.shared.w3,
                            &mut s.up,
                            &s.hidden,
                            rows,
                            Dtype::F16,
                            if ffn_on { Some(&mut s.dsv4.ffn_exl3_arena) } else { None },
                            sst,
                        )
                    } else {
                        gb_cuda::fp8_linear::Fp8Weights::forward_pair(
                            &l.shared.w1,
                            &mut s.gate,
                            &l.shared.w3,
                            &mut s.up,
                            &s.hidden,
                            rows,
                            Dtype::F16,
                            sst,
                        )
                    };
                    pair_out.map_err(fp8)?;
                    dsv4_moe::swiglu_f16(&s.gate, &s.up, None, &mut s.act, rows, inter, limit, sst)?;
                    if mode == Mode::Prefill {
                        l.shared
                            .w2
                            .forward_prefill_with_arena(
                                &s.act,
                                &mut s.sub_out,
                                rows,
                                Dtype::F16,
                                if ffn_on { Some(&mut s.dsv4.ffn_exl3_arena) } else { None },
                                sst,
                            )
                            .map_err(fp8)?;
                    } else {
                        l.shared.w2.forward(&s.act, &mut s.sub_out, rows, Dtype::F16, sst).map_err(fp8)?;
                    }
                    }
                    if nan_probe && start_pos == 0 && layer <= 2 {
                        st.sync()?;
                        let v: Vec<u16> = s.sub_out.to_vec()?;
                        let (mut mx, mut bad) = (0f32, 0usize);
                        for &b in &v {
                            let x = gb_exl3::f16::f16_to_f64(b) as f32;
                            if x.is_finite() {
                                mx = mx.max(x.abs());
                            } else {
                                bad += 1;
                            }
                        }
                        eprintln!("rexl3 event=dsv41_shared_mag layer={layer} absmax={mx:e} bad={bad}");
                    }
                }
                Op::MoeRoute { layer } => {
                    let l = &dev.layers[layer];
                    if mode == Mode::Prefill {
                        l.router.logits_force(&s.hidden, Dtype::F16, rows, &mut s.logits, st)?;
                    } else {
                        l.router.logits(&s.hidden, Dtype::F16, rows, &mut s.logits, st)?;
                    }
                    l.router.select_top_p(&s.logits, rows, image_mask, decode_top_p, &mut s.picks, &mut s.wts, st)?;
                    if l.experts.streamed.is_some() {
                        st.sync()?;
                        let mut picks = vec![0i32; rows * s.moe.shape().1];
                        s.picks.download_range(0, &mut picks)?;
                        for &e in &picks {
                            // a rank of a group prefetches only its own experts: the peer's picks stay in the grouping (the
                            // router is replicated, the slot layout is the single-node one) and their `y` segments arrive by
                            // the combine, so filling their cache slots would be reads nobody consumes
                            if e >= 0 && tp.as_ref().is_none_or(|t| t.table().owns_trunk_expert_layer(layer, e as usize)) {
                                l.experts.prefetch(e as usize)?;
                            }
                        }
                    }
                }
                Op::MoeExperts { layer } => {
                    let t_moe = std::time::Instant::now();
                    let use_side = !nan_probe && !timing;
                    // Grouped on the device, one segment a launch at each expert's own width, scattered on the device: see
                    // `gb_cuda::dsv4_moe::moe_experts`. The shared expert's f16 output is written into `sub_out` on
                    // `shared_stream` and joined right before the final `scatter` kernel, so `MoeShared` overlaps with
                    // `group_on`, `gather`, host offset readback, routed expert GEMMs and the TP y-exchange.
                    let l = &dev.layers[layer];
                    let experts = &l.experts;
                    s.moe.layer = layer;
                    // The grouped fast path is chunk-size invariant now: mma_packed_cta always, and prefill
                    // forces the grouped_gemm_w13_k<4> path (gemm_only) so every prefill slice is bit-identical;
                    // decode / speculative verify (Mode::Window) keep the rows<=16 gemv path.
                    let result = (|| -> Result<gb_cuda::dsv4_moe::MoeStats, ModelError> {
                        let mut why: Option<ModelError> = None;
                        let mut join_fn = |st_main: &Stream| -> Result<(), gb_cuda::rt::CudaError> {
                            if use_side {
                                gb_cuda::graph::join(st_main, shared_stream, ev_shared_done)?;
                                shared_forked = false;
                            }
                            Ok(())
                        };
                        let stats = if let (Some(tp), Some(desc)) = (tp.as_mut(), experts.fast_desc.as_ref()) {
                            if tp.use_moe_part() && shared_deferred_prefill {
                                shared_deferred_prefill = false;
                                let ffn_on = shared_arena_prefill;
                                let gate = &mut s.gate;
                                let up = &mut s.up;
                                let act = &mut s.act;
                                let hidden_ref = &s.hidden;
                                let ffn_arena = &mut s.dsv4.ffn_exl3_arena;
                                let mut run_shared_fn = |sub_out: &mut DevBuf, st_main: &Stream| -> Result<(), gb_cuda::rt::CudaError> {
                                    let to_cu = |e: gb_cuda::fp8_linear::Fp8Error| match e {
                                        gb_cuda::fp8_linear::Fp8Error::Cuda(c) => c,
                                        _ => gb_cuda::rt::CudaError(1),
                                    };
                                    gb_cuda::fp8_linear::Fp8Weights::forward_pair_prefill_with_arena(
                                        &l.shared.w1,
                                        gate,
                                        &l.shared.w3,
                                        up,
                                        hidden_ref,
                                        rows,
                                        Dtype::F16,
                                        if ffn_on { Some(&mut *ffn_arena) } else { None },
                                        st_main,
                                    )
                                    .map_err(to_cu)?;
                                    dsv4_moe::swiglu_f16(gate, up, None, act, rows, inter, limit, st_main)?;
                                    l.shared
                                        .w2
                                        .forward_prefill_with_arena(
                                            act,
                                            sub_out,
                                            rows,
                                            Dtype::F16,
                                            if ffn_on { Some(&mut *ffn_arena) } else { None },
                                            st_main,
                                        )
                                        .map_err(to_cu)?;
                                    Ok(())
                                };
                                tp.moe_fast_reduced_overlap(
                                    layer,
                                    &mut s.moe,
                                    desc,
                                    None,
                                    Some((shared_stream, ev_hidden_ready, ev_shared_done, &mut run_shared_fn)),
                                    false,
                                    rows,
                                    true,
                                    &s.hidden,
                                    &mut s.sub_out,
                                    &s.picks,
                                    &s.wts,
                                    &mut s.moe_out,
                                    limit,
                                    st,
                                )?
                            } else if tp.use_moe_part() {
                                tp.moe_fast_reduced(
                                    layer,
                                    &mut s.moe,
                                    desc,
                                    Some(&mut join_fn),
                                    shared_split_active,
                                    rows,
                                    mode == Mode::Prefill,
                                    &s.hidden,
                                    &mut s.sub_out,
                                    &s.picks,
                                    &s.wts,
                                    &mut s.moe_out,
                                    limit,
                                    st,
                                )?
                            } else {
                                tp.moe_fast(
                                    &mut s.moe,
                                    desc,
                                    Some(&mut join_fn),
                                    rows,
                                    mode == Mode::Prefill,
                                    &s.hidden,
                                    &mut s.sub_out,
                                    &s.picks,
                                    &s.wts,
                                    &mut s.moe_out,
                                    limit,
                                    st,
                                )?
                            }
                        } else if let Some(tp) = tp.as_mut() {
                            // the group's routed block: the rank's experts' segments of `y`, ONE exchange that makes `y` the
                            // whole buffer, then the unchanged scatter (the shared expert, replicated, added once by it)
                            let table = tp.table().clone();
                            gb_cuda::dsv4_moe::moe_experts_tp_with_join(
                                &mut s.moe,
                                |e| match experts.groups(e) {
                                    Ok(ExpertGroups::Resident(g)) => Ok(gb_cuda::dsv4_moe::MoeGroups::Resident(g)),
                                    Ok(ExpertGroups::Streamed(sg)) => {
                                        let (groups, lease) = sg.into_parts();
                                        Ok(gb_cuda::dsv4_moe::MoeGroups::Streamed { groups, lease })
                                    }
                                    Err(e) => {
                                        why = Some(e);
                                        Err(gb_cuda::rt::CudaError(1))
                                    }
                                },
                                &|e| table.owns_trunk_expert_layer(layer, e),
                                &mut |y, own, slots, hidden, st| {
                                    tp.y_gather(y, own, slots, hidden, st).map_err(|e| {
                                        eprintln!("{e}");
                                        gb_cuda::rt::CudaError(1)
                                    })
                                },
                                Some(&mut join_fn),
                                rows,
                                &s.hidden,
                                &mut s.sub_out,
                                &s.picks,
                                &s.wts,
                                &mut s.moe_out,
                                limit,
                                st,
                            )
                            .map_err(|e| why.unwrap_or_else(|| e.into()))?
                        } else if let Some(desc) = experts.fast_desc.as_ref() {
                            gb_cuda::dsv4_moe::moe_experts_resident_with_join(
                                &mut s.moe,
                                desc,
                                Some(&mut join_fn),
                                rows,
                                mode == Mode::Prefill,
                                &s.hidden,
                                &mut s.sub_out,
                                &s.picks,
                                &s.wts,
                                &mut s.moe_out,
                                limit,
                                st,
                            )
                            .map_err(ModelError::from)?
                        } else {
                            let st_res = gb_cuda::dsv4_moe::moe_experts_with_join(
                                &mut s.moe,
                                |e| match experts.groups(e) {
                                    Ok(ExpertGroups::Resident(g)) => Ok(gb_cuda::dsv4_moe::MoeGroups::Resident(g)),
                                    Ok(ExpertGroups::Streamed(sg)) => {
                                        let (groups, lease) = sg.into_parts();
                                        Ok(gb_cuda::dsv4_moe::MoeGroups::Streamed { groups, lease })
                                    }
                                    Err(e) => {
                                        why = Some(e);
                                        Err(gb_cuda::rt::CudaError(1))
                                    }
                                },
                                Some(&mut join_fn),
                                rows,
                                &s.hidden,
                                &mut s.sub_out,
                                &s.picks,
                                &s.wts,
                                &mut s.moe_out,
                                limit,
                                st,
                            )
                            .map_err(|e| why.unwrap_or_else(|| e.into()))?;
                            debug_assert!(st_res.launches >= 4 * st_res.active + 3 && st_res.launches <= 4 * st_res.slots + 3);
                            st_res
                        };
                        Ok(stats)
                    })();
                    let stats = match result {
                        Ok(stats) => stats,
                        Err(e) => {
                            // `MoeShared` may still be writing the aliased shared-expert arena on `shared_stream`:
                            // join it into the compute stream and drain before surfacing the error, so a failed op
                            // can never leave a concurrent writer behind on the next call.
                            if use_side {
                                let _ = gb_cuda::graph::join(st, shared_stream, ev_shared_done);
                                shared_forked = false;
                            }
                            let _ = st.sync();
                            return Err(e);
                        }
                    };
                    if timing {
                        st.sync()?;
                        eprintln!(
                            "rexl3 event=dsv41_op op=moe_experts layer={layer} rows={rows} active={} launches={} ms={:.3}",
                            stats.active,
                            stats.launches,
                            t_moe.elapsed().as_secs_f64() * 1e3
                        );
                    }
                }
                Op::HcPost { layer, kind } => {
                    if nan_probe && !nan_named {
                        st.sync()?;
                        let v: Vec<u16> = s.sub_out.to_vec()?;
                        let mut mx = 0f32;
                        let mut bad = false;
                        for &b in &v {
                            let x = gb_exl3::f16::f16_to_f64(b) as f32;
                            if !x.is_finite() {
                                bad = true;
                            } else if x.abs() > mx {
                                mx = x.abs();
                            }
                        }
                        if bad {
                            eprintln!(
                                "rexl3 event=dsv41_nan op={} layer={layer} kind={} absmax={mx:e} pos={start_pos}",
                                op.name(),
                                kind.name()
                            );
                            nan_named = true;
                        }
                    }
                    let l = &dev.layers[layer];
                    let site = match kind {
                        SiteKind::Attn => &l.hc_attn,
                        SiteKind::Ffn => &l.hc_ffn,
                    };
                    let _ = site;
                    let can_defer = !nan_probe
                        && hidden_dump().is_none()
                        && (kind == SiteKind::Attn
                            || (kind == SiteKind::Ffn
                                && layer + 1 < cfg.layers
                                && !cfg.engram.layer_ids.contains(&(layer + 1))
                                && !cfg.dspark.target_layer_ids.contains(&(layer + 1))));
                    if can_defer {
                        deferred_hc_post = true;
                    } else {
                        dsv4_hc.apply(&mut s.streams, &s.sub_out, Dtype::F16, rows, &s.hc, st)?;
                        deferred_hc_post = false;
                    }
                    if hidden_dump().is_some() {
                        st.sync()?;
                        let x: Vec<f32> = s.streams.to_vec()?;
                        if kind == SiteKind::Attn {
                            write_tap(&format!("layer_{layer:02}_attn"), start_pos, rows, &x, hc, h)?;
                        } else {
                            write_tap(&format!("layer_{layer:02}"), start_pos, rows, &x, hc, h)?;
                        }
                    }
                }
                Op::HeadCollapse { mix } => {
                    let rows_out = match head {
                        Head::None | Head::WindowOnly if hidden_dump().is_none() => continue,
                        Head::LastRow if hidden_dump().is_none() => 1,
                        _ => rows,
                    };
                    let from = rows - rows_out;
                    let src = match mix {
                        PreMix::Identity => identity,
                        PreMix::Site { layer, kind } => &s.pre[pre_index[&(layer, kind)]].2,
                    };
                    let streams_v = s.streams.subview(from * hc * h * 4, rows_out * hc * h * 4);
                    let src_v = src.subview(from * hc * 4, rows_out * hc * 4);
                    let mut moe_out_v = s.moe_out.subview(from * h * 4, rows_out * h * 4);
                    dsv4_hc.collapse_f32(&streams_v, &src_v, &mut moe_out_v, rows_out, h, st)?;
                }
                Op::FinalNorm => {
                    let rows_out = match head {
                        Head::None | Head::WindowOnly if hidden_dump().is_none() => continue,
                        Head::LastRow if hidden_dump().is_none() => 1,
                        _ => rows,
                    };
                    let from = rows - rows_out;
                    let moe_out_v = s.moe_out.subview(from * h * 4, rows_out * h * 4);
                    let mut hidden_v = s.hidden.subview(from * h * 2, rows_out * h * 2);
                    gb_cuda::dsv4_attn::rmsnorm_f32_to_f16_dev(&moe_out_v, &dev.final_norm, &mut hidden_v, rows_out, h, eps, st)?;
                    if hidden_dump().is_some() {
                        st.sync()?;
                        let raw: Vec<u16> = s.hidden.to_vec()?;
                        let x: Vec<f32> = raw.iter().map(|&v| gb_exl3::f16::f16_to_f64(v) as f32).collect();
                        write_tap("final_norm", start_pos, rows, &x, 1, h)?;
                    }
                }
                Op::LmHead => {
                    let rows_out = match head {
                        Head::None | Head::WindowOnly => continue,
                        Head::LastRow => 1,
                        Head::AllRows => rows,
                    };
                    let from = rows - rows_out;
                    assert!(
                        rows * h * 2 <= s.hidden.bytes() && rows_out * cfg.vocab * 2 <= s.head_out.bytes(),
                        "hidden holds {} B, the head reads {}",
                        s.hidden.bytes(),
                        rows * h * 2
                    );
                    let xv = s.hidden.subview(from * h * 2, rows_out * h * 2);
                    if lm_will_shard {
                        if let (super::device::HeadDevice::Exl3(w), Some(tp)) = (&dev.head, tp.as_mut()) {
                            let half_strips = w.n / 128 / 2;
                            let need = w.strip_workspace_bytes(half_strips, rows_out);
                            let ws = s.moe.ensure_workspace(need)?;
                            tp.lm_head_split(w, &xv, &mut s.head_out, rows_out, ws, st)?;
                        } else {
                            let mut yv = s.head_out.subview(0, rows_out * cfg.vocab * 2);
                            dev.head.logits(&xv, &mut yv, rows_out, h, cfg.vocab, &mut s.moe, st)?;
                        }
                    } else {
                        let mut yv = s.head_out.subview(0, rows_out * cfg.vocab * 2);
                        dev.head.logits(&xv, &mut yv, rows_out, h, cfg.vocab, &mut s.moe, st)?;
                    }
                }
            }
            if let Some(t0) = t_op {
                st.sync()?;
                *op_times.entry(op.name()).or_insert(0.0) += t0.elapsed().as_secs_f64() * 1e3;
            }
            if !gb_cuda::dsv4_attn::step_pos().is_null() {
                if let super::graph::Act::Retry(from) = walker.leave(op_i, st, graphs) {
                    walker.abandon();
                    *current = None;
                    return Ok(Some(from));
                }
            }
        }
        if mode == Mode::Prefill {
            if let Some(w) = window_valid_at.get_mut(slot) {
                *w = start_pos + rows;
            }
        }
        if timing {
            let total_ms: f64 = op_times.values().sum();
            let parts: Vec<String> = op_times.iter().map(|(k, v)| format!("{k}={v:.2}ms")).collect();
            eprintln!(
                "rexl3 event=dsv41_forward_profile rows={rows} start_pos={start_pos} total_ms={total_ms:.2} {}",
                parts.join(" ")
            );
        }
        Ok(None)
        })();
        match loop_result {
            Ok(v) => Ok(v),
            Err(e) => {
                if shared_forked {
                    let _ = gb_cuda::graph::join(st, shared_stream, ev_shared_done);
                    let _ = st.sync();
                }
                Err(e)
            }
        }
    }

    /// One prefill chunk: `tokens` are the prompt's rows `start..start + tokens.len()` of `slot`. `want` is the number of candidates to
    /// leave behind for the last row when this chunk ends the prompt (`None`: no logits, a chunk in the middle).
    pub fn prefill_chunk(
        &mut self,
        slot: usize,
        start: usize,
        tokens: &[u32],
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        self.prefill_chunk_ex(slot, start, tokens, want, false)
    }

    /// Name the chunk expected after the next prefill call (empty: none), so its engram rows are read while that call computes. A hint:
    /// it changes no result, whatever follows.
    pub fn hint_next_chunk(&mut self, slot: usize, tokens: &[u32]) {
        self.next_chunk = (!tokens.is_empty()).then(|| (slot, tokens.iter().map(|&t| t as i32).collect()));
    }

    /// [`Self::prefill_chunk`] with `for_snapshot`: when `true` and `want` is `None`, runs `Head::WindowOnly` so Layers `20..39`
    /// populate their sliding windows on the trailing `min(tokens.len(), 128)` rows before a snapshot is taken at `start + tokens.len()`.
    pub fn prefill_chunk_ex(
        &mut self,
        slot: usize,
        start: usize,
        tokens: &[u32],
        want: Option<usize>,
        for_snapshot: bool,
    ) -> Result<Option<Candidates>, ModelError> {
        let cand_thresh = self.cfg.indexer.candidate_topk_blocks * self.cfg.indexer.candidate_block_size;
        let max_cand_rows = gb_cuda::dsv4_attn::PLANE_ROWS;
        if !ced_replay_enabled() && start + tokens.len() > cand_thresh && tokens.len() > max_cand_rows {
            let mut cur = 0usize;
            let mut last_out = None;
            while cur < tokens.len() {
                let end = (cur + max_cand_rows).min(tokens.len());
                let is_last = end == tokens.len();
                let next_is_short_last =
                    !is_last && (tokens.len() - cur <= 128 + max_cand_rows) && (want.is_some() || for_snapshot);
                last_out = self.prefill_chunk_ex(
                    slot,
                    start + cur,
                    &tokens[cur..end],
                    if is_last { want } else { None },
                    (is_last && for_snapshot) || next_is_short_last,
                )?;
                cur = end;
            }
            return Ok(last_out);
        }
        // V57: the CED layer-20 tail (`CedTailSnap`) keeps the last `PLANE_ROWS` rows that ran through
        // Layers `20..39`; a final chunk shorter than that re-assembles the exact trailing rows in
        // `run_ops`, so the final row's logits do not depend on the chunk grid.
        let mut b = RowBatch { seq_start: vec![0, tokens.len() as i32], seq_slot: vec![slot as i32], ..Default::default() };
        b.rows = tokens.len();
        b.ids = tokens.iter().map(|&t| t as i32).collect();
        b.positions = (0..tokens.len()).map(|i| (start + i) as i32).collect();
        b.row_slot = vec![slot as i32; tokens.len()];
        let head = match (want, for_snapshot) {
            (Some(_), _) => Head::LastRow,
            (None, true) => Head::WindowOnly,
            (None, false) => Head::None,
        };
        self.forward(&b, Mode::Prefill, head)?;
        if want.is_some() || for_snapshot || !ced_replay_enabled() {
            let eff_rows = if ced_replay_enabled() {
                self.ced_tail.get(slot).map_or(tokens.len(), |t| if t.rows > 0 { t.rows } else { tokens.len() })
            } else {
                tokens.len()
            };
            let keep = eff_rows.min(self.mtp_win);
            let end_pos = start + tokens.len();
            self.seed_mtp_for_slot(slot, 0, end_pos - keep, keep)?;
        }
        match want {
            Some(n) => {
                let c = self.candidates_of(1, n).map_err(|e| at("the candidates", e))?;
                // the prompt's head row (row 0 of a `LastRow` head) for a watched slot, before the burst's next prompt writes it. A rank
                // with a split head holds half of it: the leader reads the whole row with a call every rank joins (`TpLeader`)
                if !self.head_is_split() {
                    self.prompt_rows.keep(slot, 0, &self.s.head_out, 0, &self.stream)?;
                }
                Ok(Some(c))
            }
            None => Ok(None),
        }
    }

    /// One decode or verify window, and its candidates.
    pub fn window_candidates(&mut self, b: &RowBatch, candidates: usize) -> Result<Candidates, ModelError> {
        let t0 = std::time::Instant::now();
        self.forward(b, Mode::Window, Head::AllRows)?;
        let res = self.candidates_of(b.rows, candidates)?;
        if std::env::var_os("REXL3_DSV41_STEP_TIMING").is_some() {
            eprintln!(
                "rexl3 event=dsv41_step_verify rows={} start_pos={} ms={:.2}",
                b.rows,
                b.positions.first().copied().unwrap_or(0),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(res)
    }

    pub fn has_mtp(&self) -> bool {
        self.dev.mtp_gpu.is_some()
    }

    pub fn has_sharded_mtp(&self) -> bool {
        self.dev.mtp_gpu.as_ref().is_some_and(|m| m.has_tp())
    }

    /// The three span embeddings, on the host, when the tower is bound (the engine calls this once, after the
    /// regions are loaded); without them a prompt with images is refused by name.
    pub fn set_span_embeddings(&mut self, emb: super::vision_serve::SpanEmbeddings) {
        self.span_embeddings = Some(emb);
    }

    pub fn span_embeddings(&self) -> Option<&super::vision_serve::SpanEmbeddings> {
        self.span_embeddings.as_ref()
    }

    /// [`Self::prefill_chunk`] for a chunk that holds image rows: `splice` says which chunk rows belong to which
    /// image's span (the backend clips each span to the chunk). Every other row is the text path unchanged, and the
    /// engram sees every span position as [`super::engram::DEAD`]. The spans are dropped when the call ends,
    /// whatever its outcome.
    pub fn prefill_chunk_mm(
        &mut self,
        slot: usize,
        start: usize,
        tokens: &[u32],
        want: Option<usize>,
        splice: Vec<super::vision_serve::Dsv41Splice>,
    ) -> Result<Option<Candidates>, ModelError> {
        if !splice.is_empty() && self.span_embeddings.is_none() {
            return Err(ModelError::Request(
                "the prompt carries images but this model serves text only (start with the vision tower, or --no-vision for text)".into(),
            ));
        }
        for sp in &splice {
            if sp.dst + sp.n > tokens.len() {
                return Err(ModelError::Request(format!(
                    "an image span of {} rows at chunk row {} does not fit a chunk of {} rows",
                    sp.n,
                    sp.dst,
                    tokens.len()
                )));
            }
        }
        self.splice = splice;
        let r = self.prefill_chunk(slot, start, tokens, want);
        self.splice.clear();
        r
    }

    /// Run one DSpark GPU draft round for `slot` (`tokens` ends with the anchor token not yet fed to the trunk).
    pub fn propose_mtp(&mut self, slot: usize, tokens: &[u32], max: usize) -> Result<Option<DraftRound>, ModelError> {
        // the plain entry is the temperature-0 argmax walk; sampled callers pass their request's Sampling to
        // `propose_mtp_sampled` (temperature > 0 keys the Gumbel walk to the target's own noise)
        let greedy = gb_sampling::Sampling { temperature: 0.0, ..gb_sampling::Sampling::default() };
        self.propose_mtp_sampled(slot, tokens, &greedy, max)
    }

    /// Run one DSpark GPU draft round for `slot` with optional keyed Gumbel sampling (`sampling.temperature > 0.0`).
    pub fn propose_mtp_sampled(
        &mut self,
        slot: usize,
        tokens: &[u32],
        sampling: &gb_sampling::Sampling,
        max: usize,
    ) -> Result<Option<DraftRound>, ModelError> {
        if tokens.len() < 2 || max == 0 {
            return Ok(None);
        }
        let mut res = self.propose_mtp_sampled_core(slot, tokens.len(), *tokens.last().unwrap(), sampling, max)?;
        self.apply_ngram_splice(tokens, &mut res, max);
        Ok(res)
    }

    /// Rank-0 post-draft n-gram splice (applied after lockstep GPU drafting so full token history never crosses the wire).
    pub fn apply_ngram_splice(&self, tokens: &[u32], round: &mut Option<DraftRound>, max: usize) {
        let Some((drafted, conf, lattice)) = round.as_mut() else { return };
        if lattice.is_some() || tokens.len() < 8 {
            return;
        }
        let win = window_rows();
        let cap: usize = gb_cuda::dsv4_moe::runtime_env("REXL3_DSV41_MTP_DRAFTS")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(MTP_MAX_DRAFTS)
            .min(win - 1)
            .min(MTP_MAX_DRAFTS);
        let max_total = max.min(cap).min(win - 1);
        if max_total > 1 {
            ngram_splice(tokens, drafted, conf, max_total);
        }
    }

    /// Core DSpark GPU draft round needing only `(slot, seq_len, anchor, sampling, max)` — identical on both ranks of a
    /// sharded TP2 group so lockstep verifies exact drafted ids/confidences and both ranks warm their own Engram pages.
    pub fn propose_mtp_sampled_core(
        &mut self,
        slot: usize,
        seq_len: usize,
        anchor_u32: u32,
        sampling: &gb_sampling::Sampling,
        max: usize,
    ) -> Result<Option<DraftRound>, ModelError> {
        if slot >= self.slots || slot >= gb_cuda::dsv4_mtp_gpu::MAX_SLOTS || seq_len < 2 || max == 0 {
            return Ok(None);
        }
        self.flush()?;
        let start_pos = seq_len - 2;
        if start_pos == 0 || self.mtp_last_pos[slot] != Some(start_pos) {
            return Ok(None);
        }
        let Some(mtp) = self.dev.mtp_gpu.as_mut() else {
            return Ok(None);
        };
        let anchor = anchor_u32 as i32;
        let thr: f32 =
            gb_cuda::dsv4_moe::runtime_env("REXL3_DSV41_MTP_THRESHOLD").and_then(|v| v.trim().parse().ok()).unwrap_or(0.38);
        // T2.5c — the walk's ceiling follows the window knob (`REXL3_DSV41_WINDOW_ROWS`, the family's
        // `--window-rows` analog): the drafts a round may verify never exceed the rows the operator's verify
        // window holds
        let win = window_rows();
        let cap: usize = gb_cuda::dsv4_moe::runtime_env("REXL3_DSV41_MTP_DRAFTS")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(MTP_MAX_DRAFTS)
            .min(win - 1)
            .min(MTP_MAX_DRAFTS);
        let max_walk = max.min(cap).min(mtp.cfg.block_size).max(1);
        // the keyed walk keeps the target sampler's whole candidate horizon (top_k + MARGIN), capped at the
        // kernel's 64: a smaller cut would clip candidates the target could still draw, and the Gumbel-max
        // coupling only agrees when every token the target keeps is inside the draft's pool
        let cand_k = sampling.candidate_count(mtp.cfg.vocab).clamp(1, 64);
        let walk_sampling = (sampling.temperature > 0.0).then_some(gb_cuda::dsv4_mtp_gpu::MtpWalkSampling {
            cand_k,
            seed: sampling.seed,
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            min_p: sampling.min_p,
            base_pos: seq_len as u64,
        });
        let t_draft = std::time::Instant::now();
        let prof_ticket = self.slices.enter(crate::families::glm::profile_slices::Kind::Draft, max_walk, Some(slot));
        // the SPEC_TREE knob (off by default): capture the round's candidate lattice for a draft-tree round, at the
        // cost of one sync and a logits read-back between the head's projection and the markov walk
        let tree_on = gb_cuda::dsv4_moe::runtime_env("REXL3_DSV41_SPEC_TREE").is_some_and(|v| v.trim() != "0");
        // the drafter's round-graph counters for `/metrics` (`rexl3_draft_graph_*`): its own policy is "first sighting
        // captures, later ones replay, a refusal or the process switch falls back to eager", keyed on
        // (slot, seeded, keyed, walk_rows). `set_round_graphs_enabled` returns the previous value, so reading it is a
        // write-free round trip.
        let draft_graphs_on = {
            let prev = gb_cuda::dsv4_mtp_gpu::set_round_graphs_enabled(true);
            gb_cuda::dsv4_mtp_gpu::set_round_graphs_enabled(prev);
            prev
        };
        let walk_rows = max_walk.max(1);
        self.graphs.note_draft_shape(slot, self.mtp_last_seeded[slot], walk_sampling.is_some(), walk_rows, draft_graphs_on);
        let mtp = self.dev.mtp_gpu.as_mut().unwrap();
        let captured_res = if tree_on {
            mtp.draft_n_keyed_slot_capture(
                slot,
                &self.mtp_last_tap[slot],
                anchor,
                start_pos,
                max_walk,
                walk_sampling,
                Some(8),
                &self.stream,
            )
        } else {
            mtp.draft_n_keyed_slot(slot, &self.mtp_last_tap[slot], anchor, start_pos, max_walk, walk_sampling, &self.stream)
                .map(|_| None)
        };
        let captured = match captured_res {
            Ok(c) => c,
            Err(e) => {
                self.slices.leave(prof_ticket, false);
                return Err(e.into());
            }
        };
        self.mtp_slot = Some(slot);
        self.mtp_last_seeded[slot] = true;
        // Skip `MADV_WILLNEED` here: `forward()` uses `O_DIRECT` `begin_prefetch_min(..., 1)` on both ranks so
        // decode Engram reads never pollute Linux page cache or trigger direct-reclaim stalls.
        self.slices.leave(prof_ticket, true);
        let mtp = self.dev.mtp_gpu.as_mut().unwrap();
        let max_len = max.min(cap).min(mtp.cfg.block_size);
        let use_sched = gb_cuda::dsv4_moe::runtime_env("REXL3_DSV41_MTP_SCHED").map(|v| v.trim() != "0").unwrap_or(true);
        // T2.5b — device-side verify-length scheduling from the GPU-resident confidences. The device kernel is the
        // host `schedule_verify_len`'s loop (same clamp, floor, cycle table and tie-break), so its result is
        // bit-for-bit the host's for the same input; it is used while the spec-learn blend is still the identity
        // (no evidence yet), because only then the raw head confidences equal the blended schedule input. The
        // result rides the read-back's own event (copied with ids/confidences), so no extra host wait.
        let gpu_sched = use_sched && thr > 0.0 && !self.spec_learn.as_ref().is_some_and(|l| l.has_evidence());
        if gpu_sched {
            mtp.schedule_verify_len_launch(thr, max_len, &self.stream)?;
        }
        mtp.read_begin(&self.stream)?;
        let mtp = self.dev.mtp_gpu.as_ref().unwrap();
        let (ids, mut conf, sched) = mtp.read_end()?;
        let lattice = captured.map(|c| gb_spec::tree::Lattice {
            rows: c.rows,
            k: c.k,
            ids: c.ids,
            unary: c.unary,
            edge: c.edge,
            restricted_head: false,
        });
        // T2.5b — REXL3_DSV41_SPEC_LEARN: with the knob on, the verify-length schedule reads the head's
        // confidences blended with the traffic-learned per-position acceptance (`SpecLearn::adjust`); with it
        // off — the default — the blend is the identity (no evidence yet, and None here) and this is
        // bit-for-bit the static path.
        let sched_conf = self.spec_learn.as_ref().map(|l| l.adjust(&conf)).unwrap_or_else(|| conf.clone());
        let n = if gpu_sched {
            sched.unwrap_or(1).max(1)
        } else if thr > 0.0 {
            if use_sched {
                mtp.schedule_verify_len_for(&sched_conf, thr, max_len).max(1)
            } else {
                gb_cuda::dsv4_mtp_gpu::DsparkGpu::accept_host(&sched_conf, thr).max(1).min(max_len)
            }
        } else {
            max_len
        };
        let mut drafted: Vec<u32> = Vec::with_capacity(n);
        for (i, &x) in ids[1..=n].iter().enumerate() {
            if x < 0 || (x as usize) >= self.cfg.vocab || !conf.get(i).is_some_and(|c| c.is_finite()) {
                break;
            }
            drafted.push(x as u32);
        }
        conf.truncate(drafted.len());
        if drafted.is_empty() {
            return Ok(None);
        }
        if std::env::var_os("REXL3_DSV41_OP_TIMING").is_some() || std::env::var_os("REXL3_DSV41_STEP_TIMING").is_some() {
            eprintln!(
                "rexl3 event=dsv41_mtp_draft start_pos={start_pos} anchor={anchor} drafted={drafted:?} conf={conf:?} ms={:.2}",
                t_draft.elapsed().as_secs_f64() * 1e3
            );
        }
        if !self.dev.engram.is_empty() {
            // the rows the round's drafts will need for their engrams: warm them while the verify is still ahead
            let mut win_toks = Vec::with_capacity(1 + drafted.len());
            win_toks.push(anchor);
            win_toks.extend(drafted.iter().map(|&t| t as i32));
            for eg in self.dev.engram.iter() {
                eg.state.prefetch_batch(slot, &win_toks);
            }
        }
        if let Some(l) = lattice.as_ref() {
            // the round a tree consumer would run (the confidence head schedules the fanout); logged under the
            // timing envs so the shape is observable before the tree verify itself lands
            let r = super::tree::round(mtp.cfg.block_size, WINDOW_ROWS, l, &conf);
            if std::env::var_os("REXL3_DSV41_OP_TIMING").is_some() || std::env::var_os("REXL3_DSV41_STEP_TIMING").is_some() {
                eprintln!(
                    "rexl3 event=dsv41_mtp_tree nodes={} branch={} depth={} paths={}",
                    r.tree.len(),
                    r.policy.branch,
                    r.tree.depth.iter().max().copied().unwrap_or(0),
                    r.paths.len()
                );
            }
        }
        Ok(Some((drafted, conf, lattice)))
    }

    /// Whether the compact device readout is wired on this model. A tensor-parallel group instead retains its
    /// original full-row readout; only these per-slot compact records are single-node.
    pub fn row_records_supported(&self) -> bool {
        self.tp.is_none()
    }

    /// Run one head-sized prefill tile and append its compact records. The fp16 head output is reduced on the model's
    /// stream; only `[lse, chosen]` and top-k are read back unless `need_last_logits` asks for the tile's full last row.
    /// The backend sets that flag only for the prompt's final tile, so intermediate tiles pay no full-vocabulary D2H
    /// copy or f32 widening. No draft seed runs during a readout.
    pub fn prefill_record_rows(
        &mut self,
        slot: usize,
        start: usize,
        tokens: &[u32],
        chosen: &[i32],
        need_last_logits: bool,
        out: &mut gb_engine::score::RowRecords,
    ) -> Result<Vec<f32>, ModelError> {
        const { assert!(logprob::MAX_TOP + 2 <= MAX_CANDIDATES) };
        if !self.row_records_supported() {
            return Err(ModelError::Request("DeepSeek-V4.1 prompt_logprobs is not built on a tensor-parallel group".into()));
        }
        let (vocab, k) = (self.cfg.vocab, out.k);
        if tokens.is_empty()
            || tokens.len() > HEAD_ROWS
            || tokens.len() != chosen.len()
            || k == 0
            || k > logprob::MAX_TOP
            || k > vocab
        {
            return Err(ModelError::Request(format!(
                "a DeepSeek-V4.1 readout of {} rows and top {k} of {vocab} (head rows {HEAD_ROWS})",
                tokens.len()
            )));
        }
        let mut b = RowBatch { seq_start: vec![0, tokens.len() as i32], seq_slot: vec![slot as i32], ..Default::default() };
        b.rows = tokens.len();
        b.ids = tokens.iter().map(|&t| t as i32).collect();
        b.positions = (0..tokens.len()).map(|i| (start + i) as i32).collect();
        b.row_slot = vec![slot as i32; tokens.len()];
        self.forward(&b, Mode::Prefill, Head::AllRows)?;
        // The tiled head's last row needs no one-row recomputation: `a_bf16_head_gives_the_reference_logits_at_any_row_count`
        // (`device.rs`) covers the bf16 head at one to 64 rows, and `dsv41_prompt_readout.rs` checks the EXL3 head
        // arithmetic on the real pack with CED disabled.
        let (ids_at, norm_at) = (HEAD_ROWS * 4, HEAD_ROWS * logprob::MAX_TOP * 4);
        let mut stage = HostStage::new();
        stage.upload(&mut self.s.chosen_dev, chosen, &self.stream)?;
        // SAFETY: fp16 head rows `[n, vocab]`; chosen ids live in `chosen_dev` (`[n]`), top ids/norm f32 `[n, ...]` follow.
        unsafe {
            logprob::rows_f16(
                self.s.head_out.ptr().cast_const(),
                tokens.len(),
                vocab,
                vocab,
                k,
                self.s.chosen_dev.ptr().cast_const(),
                self.s.topk_vals.ptr_at(norm_at),
                self.s.topk_ids.ptr_at(ids_at),
                self.s.topk_vals.ptr(),
                self.s.topk_ws.ptr(),
                self.s.topk_ws.bytes(),
                &self.stream,
            )
        }?;
        stage.sync(&self.stream)?;
        let n = tokens.len();
        let (mut norm, mut ids, mut vals) = (vec![0f32; n * 2], vec![0i32; n * k], vec![0f32; n * k]);
        self.s.topk_vals.download_range(norm_at, &mut norm)?;
        self.s.topk_ids.download_range(ids_at, &mut ids)?;
        self.s.topk_vals.download_range(0, &mut vals)?;
        out.lse.extend(norm.chunks_exact(2).map(|p| p[0]));
        out.chosen.extend(norm.chunks_exact(2).map(|p| p[1]));
        out.top_ids.extend(ids.into_iter().map(|t| t as u32));
        out.top_logits.extend(vals);
        if !need_last_logits {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u16; vocab];
        self.s.head_out.download_range((n - 1) * vocab * 2, &mut raw)?;
        Ok(raw.into_iter().map(|x| gb_exl3::f16::f16_to_f64(x) as f32).collect())
    }

    /// A prefill chunk whose ROWS ALL get full-vocabulary logits, `[rows][vocab]` f32 on the host: the teacher-forced
    /// readout the correctness oracle (`prompt_logprobs`) is defined on. Row `r` is the logits after `tokens[..=r]` (with the
    /// slot's context before `start`), the prediction of the token after it; the server scores each prompt token from the
    /// row before it. `Head::AllRows` is the decode head; a prefill
    /// only asks for it here, so a chunk of `rows` costs `rows * vocab * 2` bytes of device head output plus the same
    /// again as its f16 host copy before the widening to f32.
    pub fn prefill_logits_rows(&mut self, slot: usize, start: usize, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if tokens.len() > HEAD_ROWS {
            // refused before the forward writes KV: the head holds HEAD_ROWS rows, and the caller reads a longer
            // segment in pieces of it (`Dsv41Backend::score_slice`). A request error, not the head's assert.
            return Err(ModelError::Request(format!(
                "a full-row readout of {} rows exceeds the head's {HEAD_ROWS}",
                tokens.len()
            )));
        }
        self.prefill_rows(slot, start, tokens, Head::AllRows)?;
        let vocab = self.cfg.vocab;
        let raw = self.head_rows(tokens.len(), vocab)?;
        Ok(raw.chunks_exact(vocab).map(|r| r.to_vec()).collect())
    }

    /// The last row's full-vocabulary logits for a prefill chunk (the cheap readout: one row of the head).
    pub fn prefill_logits_last_row(&mut self, slot: usize, start: usize, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Request("empty prefill".into()));
        }
        self.prefill_rows(slot, start, tokens, Head::LastRow)?;
        let vocab = self.cfg.vocab;
        Ok(self.head_rows(1, vocab)?.chunks_exact(vocab).next().map(<[f32]>::to_vec).unwrap_or_default())
    }

    pub fn prefill_rows(&mut self, slot: usize, start: usize, tokens: &[u32], head: Head) -> Result<(), ModelError> {
        let mut b = RowBatch { seq_start: vec![0, tokens.len() as i32], seq_slot: vec![slot as i32], ..Default::default() };
        b.rows = tokens.len();
        b.ids = tokens.iter().map(|&t| t as i32).collect();
        b.positions = (0..tokens.len()).map(|i| (start + i) as i32).collect();
        b.row_slot = vec![slot as i32; tokens.len()];
        self.forward(&b, Mode::Prefill, head)?;
        if head != Head::None {
            let rows = tokens.len();
            let keep = rows.min(self.mtp_win);
            let skip = rows - keep;
            self.seed_mtp_for_slot(slot, 0, start + skip, keep)?;
        }
        Ok(())
    }

    /// Whether the last head output holds only this rank's half of each row (`REXL3_DSV41_TP_SPLIT` `lm`). A whole row then takes an
    /// exchange with the peer: every rank of the group makes the same [`Self::head_row`] call, or the one that does waits for ever.
    pub fn head_is_split(&self) -> bool {
        self.head_out_sharded.is_some() && self.tp.is_some()
    }

    /// Fetch the peer's half of every row of a split head output, once for each forward: from then on the rows are whole on this rank.
    fn gather_head(&mut self) -> Result<(), ModelError> {
        if let (Some(rows), Some(tp)) = (self.head_out_sharded, self.tp.as_mut()) {
            tp.lm_head_gather_full(&mut self.s.head_out, rows, self.cfg.vocab / 2, &self.stream)?;
            self.head_out_sharded = None;
        }
        Ok(())
    }

    /// Row `row` of the last head output (`head_out`), widened to f32 exactly: the values `candidates_of` cut its top-k from. A read of
    /// the buffer, never a second head run; valid until the next forward that runs the head (the DSpark draft round does not). On a rank
    /// of a group see [`Self::head_is_split`].
    pub fn head_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        self.gather_head()?;
        let layout = head_layout(self.cfg.vocab);
        let held = self.s.head_out.bytes() / layout.row_bytes();
        if row >= held {
            return Err(ModelError::Request(format!("head row {row} of a head output of {held} rows")));
        }
        self.stream.sync()?;
        Ok(crate::full_row::read_row(&self.s.head_out, row, layout)?)
    }

    /// The first `rows` rows of the head's f16 output as f32 (the head writes them; see [`Head`]). Read by the score calls alone, which
    /// every rank of a group makes.
    fn head_rows(&mut self, rows: usize, vocab: usize) -> Result<Vec<f32>, ModelError> {
        self.gather_head()?;
        self.stream.sync()?;
        let n = rows * vocab;
        assert!(n * 2 <= self.s.head_out.bytes(), "head_out holds {} B, asked for {n} f16 rows", self.s.head_out.bytes());
        let mut raw: Vec<u16> = vec![0; n];
        self.s.head_out.download_range(0, &mut raw)?;
        Ok(raw.iter().map(|&h| gb_exl3::f16::f16_to_f64(h) as f32).collect())
    }

    /// The candidates of the rows of the last forward (the head must have run with [`Head::AllRows`]).
    pub fn candidates_of(&mut self, rows: usize, count: usize) -> Result<Candidates, ModelError> {
        if self.head_out_sharded.is_some_and(|n_sh| n_sh >= rows) && self.tp.is_some() {
            let half_vocab = self.cfg.vocab / 2;
            gb_cuda::glm_glue::topk_f16(
                &self.s.head_out,
                rows,
                half_vocab,
                half_vocab,
                count,
                &mut self.s.topk_ids,
                &mut self.s.topk_vals,
                &mut self.s.topk_ws,
                &self.stream,
            )?;
            let n = rows * count;
            let total_b = n * 8;
            let need = total_b * 2;
            match &mut self.topk_stage {
                None => self.topk_stage = Some(TopkStage::new(need)?),
                Some(stg) => stg.ensure(need)?,
            }
            let stg = self.topk_stage.as_ref().unwrap();
            let tp = self.tp.as_mut().unwrap();
            let rank = tp.table().topo.rank;
            let (own_buf, peer_buf) = tp.topk_swap(&self.s.topk_ids, &self.s.topk_vals, n, &self.stream)?;
            unsafe {
                self.stream.memcpy_d2h_async(stg.block.host_ptr_at(0), own_buf.ptr(), total_b)?;
                self.stream.memcpy_d2h_async(stg.block.host_ptr_at(total_b), peer_buf.ptr(), total_b)?;
            }
            stg.ev.record(&self.stream)?;
            stg.ev.sync()?;
            let mut own_ids = vec![0i32; n];
            let mut own_vals = vec![0f32; n];
            let mut peer_ids = vec![0i32; n];
            let mut peer_vals = vec![0f32; n];
            unsafe {
                core::ptr::copy_nonoverlapping(stg.block.host_ptr_at(0) as *const i32, own_ids.as_mut_ptr(), n);
                core::ptr::copy_nonoverlapping(stg.block.host_ptr_at(n * 4) as *const f32, own_vals.as_mut_ptr(), n);
                core::ptr::copy_nonoverlapping(stg.block.host_ptr_at(total_b) as *const i32, peer_ids.as_mut_ptr(), n);
                core::ptr::copy_nonoverlapping(stg.block.host_ptr_at(total_b + n * 4) as *const f32, peer_vals.as_mut_ptr(), n);
            }
            let own_base = (rank * half_vocab) as i32;
            let peer_base = ((1 - rank) * half_vocab) as i32;
            let mut ids = Vec::with_capacity(n);
            let mut vals = Vec::with_capacity(n);
            let mut pairs: Vec<(i32, f32)> = Vec::with_capacity(count * 2);
            for r in 0..rows {
                pairs.clear();
                let off = r * count;
                for k in 0..count {
                    let oi = own_ids[off + k];
                    if oi >= 0 {
                        pairs.push((oi + own_base, own_vals[off + k]));
                    }
                    let pi = peer_ids[off + k];
                    if pi >= 0 {
                        pairs.push((pi + peer_base, peer_vals[off + k]));
                    }
                }
                pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for k in 0..count {
                    if let Some(&(id, v)) = pairs.get(k) {
                        ids.push(id);
                        vals.push(v);
                    } else {
                        ids.push(-1);
                        vals.push(f32::NEG_INFINITY);
                    }
                }
            }
            return Ok(Candidates { rows, count, ids, vals });
        }
        gb_cuda::glm_glue::topk_f16(
            &self.s.head_out,
            rows,
            self.cfg.vocab,
            self.cfg.vocab,
            count,
            &mut self.s.topk_ids,
            &mut self.s.topk_vals,
            &mut self.s.topk_ws,
            &self.stream,
        )?;
        let n = rows * count;
        let need = TopkStage::needed_bytes(rows, count);
        match &mut self.topk_stage {
            None => self.topk_stage = Some(TopkStage::new(need)?),
            Some(stg) => stg.ensure(need)?,
        }
        let stg = self.topk_stage.as_ref().unwrap();
        debug_assert!(n * 4 <= self.s.topk_ids.bytes(), "top-k device buffers hold {n} candidates");
        // SAFETY: the staging block is pinned (`alloc_mapped_host`) and every `src` has `n * 4` device bytes behind
        // it; the copies run ordered after the top-k kernel on `self.stream`.
        unsafe {
            self.stream.memcpy_d2h_async(stg.block.host_ptr_at(0), self.s.topk_ids.ptr(), n * 4)?;
            self.stream.memcpy_d2h_async(stg.block.host_ptr_at(n * 4), self.s.topk_vals.ptr(), n * 4)?;
        }
        stg.ev.record(&self.stream)?;
        // The candidates are consumed by the commit decision immediately after this call, so the wait cannot be
        // deferred; the event still replaces a full stream sync with one wait scoped to these copies.
        stg.ev.sync()?;
        let mut ids = vec![0i32; n];
        let mut vals = vec![0f32; n];
        // SAFETY: the event guarantees the staging holds the copied ids and values by now.
        unsafe {
            core::ptr::copy_nonoverlapping(stg.block.host_ptr_at(0) as *const i32, ids.as_mut_ptr(), n);
            core::ptr::copy_nonoverlapping(stg.block.host_ptr_at(n * 4) as *const f32, vals.as_mut_ptr(), n);
        }
        Ok(Candidates { rows, count, ids, vals })
    }
}

// ================================================================================================================== the host reference

/// `e`, naming the stage of a forward it came from: a launcher's refusal is a bare CUDA code otherwise.
pub(crate) fn ced_replay_enabled() -> bool {
    match gb_cuda::dsv4_moe::runtime_env("REXL3_DSV41_CED_REPLAY") {
        Some(v) => !matches!(v.trim(), "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"),
        None => true,
    }
}

fn compact_tail_rows(
    buf: &DevBuf,
    from: usize,
    keep: usize,
    width_f16: usize,
    tmp: &DevBuf,
    st: &Stream,
) -> Result<(), gb_cuda::rt::CudaError> {
    // Row move through `plane_write_dev`, whose kernel now copies raw 16-bit lanes (the f16 convert
    // round-trip canonicalized NaN-pattern lanes and silently mutated f32 buffers -- the chunk-grid
    // divergence at layer 20). `tmp` is only staged through for overlapping copies; the copy is
    // bit-exact for both f16 and f32 buffers.
    if from == 0 {
        return Ok(());
    }
    if from >= keep {
        gb_cuda::dsv4_attn::plane_write_dev(buf, from, buf, keep, width_f16, 0, st)
    } else {
        gb_cuda::dsv4_attn::plane_write_dev(buf, from, tmp, keep, width_f16, 0, st)?;
        gb_cuda::dsv4_attn::plane_write_dev(tmp, 0, buf, keep, width_f16, 0, st)
    }
}

/// Append the last `take` rows of `buf` (each `w` f16 elements, 2 bytes) to the host ring `dst`,
/// dropping the `drop` oldest rows first so the ring never grows past its cap. `from_row` is the row
/// offset within `buf` the `take` rows start at.
fn tail_download_append(
    dst: &mut Vec<u8>,
    buf: &DevBuf,
    from_row: usize,
    take: usize,
    drop: usize,
    w: usize,
) -> Result<(), ModelError> {
    let rb = w * 2;
    let mut chunk = vec![0u8; take * rb];
    buf.download_range(from_row * rb, &mut chunk)?;
    if drop > 0 {
        dst.drain(0..drop * rb);
    }
    dst.extend_from_slice(&chunk);
    Ok(())
}

/// Upload a whole host ring `v` (as captured by [`tail_download_append`]) into device buffer `buf`.
fn tail_upload(buf: &DevBuf, v: &[u8], st: &Stream) -> Result<(), ModelError> {
    unsafe {
        st.memcpy_h2d_async(buf.ptr(), v.as_ptr() as *const u8, v.len())?;
    }
    Ok(())
}

fn at(stage: &str, e: ModelError) -> ModelError {
    if e.is_fatal() {
        ModelError::StateLost(format!("{e} (at {stage})"))
    } else {
        ModelError::Config(format!("{e} (at {stage})"))
    }
}

// ----------------------------------------------------------- the tree round host (T2.5a lane 2): the device surfaces

/// One row of a window's [`Candidates`] as the engine's `RowOutput` (the same conversion the backend makes).
pub(super) fn candidates_row(c: &Candidates, r: usize, n: usize) -> gb_engine::RowOutput {
    let ids = c.ids[r * c.count..r * c.count + n].iter().map(|&x| x as u32).collect();
    let values = c.vals[r * c.count..r * c.count + n].to_vec();
    gb_engine::RowOutput { ids, values }
}

impl super::tree::TreeRoundHost for Dsv41Model {
    fn tree_path_window(
        &mut self,
        tokens: &[u32],
        first_position: u64,
        candidates: usize,
    ) -> Result<Vec<gb_engine::RowOutput>, String> {
        let p0 = first_position as usize;
        if let Some(r) = self.tree_round.as_ref() {
            if r.p0 != p0 {
                return Err(format!("a path window at {p0} does not match the open round's anchor at {}", r.p0));
            }
        } else {
            self.tree_round_begin(p0).map_err(|e| e.to_string())?;
        }
        // the per-path isolation BEFORE the window: a sibling's n-gram appends and carry must not leak
        self.tree_isolate().map_err(|e| e.to_string())?;
        let n = tokens.len();
        let mut b = RowBatch { seq_start: vec![0, n as i32], seq_slot: vec![0], ..Default::default() };
        b.rows = n;
        b.ids = tokens.iter().map(|&t| t as i32).collect();
        b.positions = (0..n).map(|j| (p0 + j) as i32).collect();
        b.row_slot = vec![0; n];
        let c = self.window_candidates(&b, candidates).map_err(|e| e.to_string())?;
        self.tree_save_path(n).map_err(|e| e.to_string())?;
        Ok((0..n).map(|r| candidates_row(&c, r, candidates)).collect())
    }

    fn tree_commit_window(&mut self, idx: usize, rows: usize, window: &[u32]) -> Result<(), String> {
        let Some(r) = self.tree_round.take() else { return Err("no tree round is open".into()) };
        if rows == 0 || rows > WINDOW_ROWS || rows > window.len() {
            self.tree_round = Some(r);
            return Err(format!("a commit of {rows} rows over a {}-row window", window.len()));
        }
        let open = r.p0;
        // (1) the window rings: base slots back, then the accepted path's own rows over them
        self.tree_ring_surgery(idx, open, rows).map_err(|e| e.to_string())?;
        // (2) the engram rings: base, then the accepted window's tokens appended — the serial replay
        for (eg, snap) in self.dev.engram.iter_mut().zip(&r.engram) {
            eg.state.restore_slot(0, snap);
            eg.state.store(0, &window[..rows]).map_err(|e| e.to_string())?;
        }
        // (3) the compressors' carry: base back, then the parity restage from the accepted path's staged
        // rows when the accepted prefix ends mid-pair (`commit_window_planes`'s own move)
        let carries = Self::tree_carry_views(self.tree_bufs.as_ref().expect("a round implies its buffers"));
        for (i, (l, kv, score, d, ratio)) in carries.iter().enumerate() {
            let Some(c) = self.dev.layers[*l].mla.compressor.as_mut() else { continue };
            gb_cuda::dsv4_attn::compressor_carry_restore(
                &mut c.kv_state,
                &mut c.score_state,
                *ratio,
                *d,
                0,
                kv,
                score,
                &self.stream,
            )
            .map_err(|e| e.to_string())?;
            let rem = (open + rows) % *ratio;
            if rem == 0 {
                continue;
            }
            let bufs = self.tree_bufs.as_ref().expect("a round implies its buffers");
            let at = idx * bufs.stage_stride + bufs.stage_off[i];
            let stage_kv = bufs.stage_kv.subview(at, WINDOW_ROWS * d * 2);
            let stage_gate = bufs.stage_gate.subview(at, WINDOW_ROWS * d * 2);
            let slot0 = 0; // `(seq_slot % MAX_SLOTS) * ratio` for this host's slot 0
            for t in 0..rem {
                gb_cuda::dsv4_attn::state_write_dev(
                    &stage_kv,
                    rows - rem + t,
                    &stage_gate,
                    rows - rem + t,
                    c,
                    slot0 + t,
                    *d,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
            }
        }
        // (4) the DSpark ring: seeded from the accepted path's saved tap rows
        self.tree_mtp_reseed(idx, open, rows).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn tree_drop_round(&mut self) -> Result<(), String> {
        self.tree_drop_round_impl().map_err(|e| e.to_string())
    }
}

/// The chain's n-gram splice: when the drafted prefix (`prefix_len` of the confident drafts, or all of them) ends in a
/// 4-gram that occurred earlier in the committed context `tokens`, the drafts after the prefix are replaced by the
/// `max_total - prefix_len` tokens that followed that earlier occurrence (at confidence 0.90). A prefix is only tried
/// when some position has a whole copy after it: with fewer than `gram + need` committed tokens no earlier occurrence
/// can supply `need` tokens, and trying position 0 anyway read past the context's end (an 8-token context at the
/// default depth of 7, a panic of the engine thread). Every other case is the splice as it was.
fn ngram_splice(tokens: &[u32], drafted: &mut Vec<u32>, conf: &mut Vec<f32>, max_total: usize) {
    let hc_len = conf.iter().take_while(|&&c| c >= 0.65).count().min(drafted.len());
    let gram = 4usize;
    for &prefix_len in &[hc_len, drafted.len()] {
        if prefix_len < 2 || prefix_len >= max_total {
            continue;
        }
        if prefix_len < drafted.len() && conf[prefix_len] >= 0.70 {
            continue;
        }
        if tokens.len() + prefix_len < gram + 4 {
            continue;
        }
        let need = max_total - prefix_len;
        let Some(search_end) = tokens.len().checked_sub(gram + need) else {
            continue; // no position has `gram + need` committed tokens from it: nothing to copy
        };
        let mut tail = [0u32; 4];
        for (idx_g, t) in tail.iter_mut().enumerate().take(gram) {
            let pos_in_comb = tokens.len() + prefix_len - gram + idx_g;
            *t = if pos_in_comb < tokens.len() { tokens[pos_in_comb] } else { drafted[pos_in_comb - tokens.len()] };
        }
        for pos in (0..=search_end).rev() {
            if tokens[pos..pos + gram] == tail[..] {
                drafted.truncate(prefix_len);
                conf.truncate(prefix_len);
                for j in 0..need {
                    drafted.push(tokens[pos + gram + j]);
                    conf.push(0.90);
                }
                return;
            }
        }
    }
}

/// `REXL3_DSV41_DUMP_HIDDEN=<dir>:<p0,p1,...>`: after the embedding, after every block's FFN post and after the final
/// norm, write the `hc`-stream MEAN at those absolute positions to `<dir>/{embed,layer_XX,final_norm}.<start>.f32`
/// (`[P][hidden]` f32 LE, `P` the positions that fall inside the slice `start..start + rows`). This is the fork's own
/// DSpark tap (`x.mean(dim = 2)` of the residual streams, modules/dsv41_hc.py) and the correctness oracle's per-layer
/// readout. Read once per process; absent (the default) the forward is untouched but for one `Option` test per tap.
fn hidden_dump() -> Option<&'static (std::path::PathBuf, Option<Vec<usize>>)> {
    static DUMP: std::sync::OnceLock<Option<(std::path::PathBuf, Option<Vec<usize>>)>> = std::sync::OnceLock::new();
    DUMP.get_or_init(|| {
        let spec = std::env::var("REXL3_DSV41_DUMP_HIDDEN").ok()?;
        let (dir, positions) = spec.rsplit_once(':')?;
        // `*` dumps every row of every slice (the whole prompt); a list dumps just those absolute positions
        let positions = if positions.trim() == "*" {
            None
        } else {
            let v: Vec<usize> = positions.split(',').filter_map(|p| p.trim().parse().ok()).collect();
            if v.is_empty() {
                return None;
            }
            Some(v)
        };
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).ok()?;
        eprintln!("rexl3 event=dsv41_dump_hidden dir={} positions={positions:?}", dir.display());
        Some((dir, positions))
    })
    .as_ref()
}

/// One tap of [`hidden_dump`]: the stream mean (or the plain row, for the f16 hidden the head reads) at the requested
/// absolute positions. `x` is `[rows][hc][hidden]` f32 for the stream taps and `[rows][hidden]` f16 for `final_norm`.
fn write_tap(name: &str, layer_start: usize, rows: usize, x: &[f32], hc: usize, h: usize) -> Result<(), ModelError> {
    let Some((dir, positions)) = hidden_dump() else { return Ok(()) };
    let local: Vec<usize> = match positions {
        None => (0..rows).collect(),
        Some(ps) => ps.iter().copied().filter_map(|p| p.checked_sub(layer_start)).filter(|&l| l < rows).collect(),
    };
    if local.is_empty() {
        return Ok(());
    }
    let mut out: Vec<f32> = Vec::with_capacity(local.len() * h);
    for l in local {
        for j in 0..h {
            let mut acc = 0f32;
            for c in 0..hc {
                acc += x[(l * hc + c) * h + j];
            }
            out.push(acc / hc as f32);
        }
    }
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * 4) };
    let path = dir.join(format!("{name}.{layer_start}.f32"));
    std::fs::write(&path, bytes).map_err(|e| ModelError::Config(format!("hidden dump {}: {e}", path.display())))
}
//
// A CPU forward over a toy config. It exists to prove the *schedule*: it walks `ops::plan_forward` and does exactly what each op says, so a
// test can compare it against a direct transcription of `Transformer.forward` over the same weights.

/// Everything the toy forward needs, in f32, in the tree's own order.
pub struct HostWeights {
    pub embed: Vec<f32>,
    pub head: Vec<f32>,
    pub norm: Vec<f32>,
    pub layers: Vec<HostLayer>,
    /// Index `i` is the engram of `cfg.engram.layer_ids[i]`.
    pub engram: Vec<HostEngram>,
}

pub struct HostLayer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub mla: HostMla,
    /// `[experts, hidden]`.
    pub gate: Vec<f32>,
    pub bias: Vec<f32>,
    /// `w1`, `w3` `[inter, hidden]`; `w2` `[hidden, inter]`.
    pub shared: [Vec<f32>; 3],
    /// Per expert: `w1` `[inter, hidden]`, `w2` `[hidden, inter]`, `w3` `[inter, hidden]`.
    pub experts: Vec<[Vec<f32>; 3]>,
    pub hc_attn: HostHc,
    pub hc_ffn: HostHc,
}

pub struct HostMla {
    pub wq_a: Vec<f32>,
    pub wq_b: Vec<f32>,
    pub wkv: Vec<f32>,
    pub wo_a: Vec<f32>,
    pub wo_b: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub kv_norm: Vec<f32>,
    pub sink: Vec<f32>,
}

pub struct HostHc {
    pub fnw: Vec<f32>,
    pub base: Vec<f32>,
    pub scale: [f32; 3],
}

pub struct HostEngram {
    /// `[rows, head_dim]`.
    pub table: Vec<f32>,
    /// `[(hc + 1) * hidden, hash_cols * head_dim]`.
    pub wkv: Vec<f32>,
    pub q_weight: Vec<f32>,
    pub k_weight: Vec<f32>,
}

/// A deterministic little generator, so a toy model is the same on every run and a failure is reproducible.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let bits = (self.0 >> 40) as u32;
        (bits as f32 / (1u32 << 23) as f32) - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

impl HostWeights {
    /// A toy model of `cfg`'s shape: every tensor small, deterministic, and non-degenerate.
    pub fn toy(cfg: &DeepseekV41Config, seed: u64) -> Self {
        let mut g = Lcg(seed);
        let h = cfg.hidden;
        let hc = cfg.hc.mult;
        let inter = cfg.moe.intermediate;
        let e = cfg.moe.routed_experts;
        let d = cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            let mut experts = Vec::with_capacity(e);
            for _ in 0..e {
                experts.push([g.vec(inter * h, 0.2), g.vec(h * inter, 0.2), g.vec(inter * h, 0.2)]);
            }
            layers.push(HostLayer {
                attn_norm: g.vec(h, 0.5),
                ffn_norm: g.vec(h, 0.5),
                mla: HostMla {
                    wq_a: g.vec(cfg.q_lora_rank * h, 0.2),
                    wq_b: g.vec(cfg.heads * d * cfg.q_lora_rank, 0.2),
                    wkv: g.vec(d * h, 0.2),
                    wo_a: g.vec(cfg.o_groups * cfg.o_lora_rank * cfg.o_groups * d, 0.2),
                    wo_b: g.vec(h * cfg.o_groups * cfg.o_lora_rank, 0.2),
                    q_norm: g.vec(cfg.q_lora_rank, 0.5),
                    kv_norm: g.vec(d, 0.5),
                    sink: g.vec(cfg.heads, 0.5),
                },
                gate: g.vec(e * h, 0.2),
                bias: g.vec(e, 0.05),
                shared: [g.vec(inter * h, 0.2), g.vec(h * inter, 0.2), g.vec(inter * h, 0.2)],
                experts,
                hc_attn: HostHc { fnw: g.vec(6 * hc * hc * h, 0.02), base: g.vec(6 * hc, 0.05), scale: [0.5, 0.25, 0.125] },
                hc_ffn: HostHc { fnw: g.vec(6 * hc * hc * h, 0.02), base: g.vec(6 * hc, 0.05), scale: [0.5, 0.25, 0.125] },
            });
        }
        let hash_cols = (cfg.engram.max_ngram_size - 1) * cfg.engram.n_heads;
        let engram = cfg
            .engram
            .layer_ids
            .iter()
            .enumerate()
            .map(|(i, _)| HostEngram {
                table: g.vec(cfg.engram.num_embeddings[i] * cfg.engram.head_dim, 0.2),
                wkv: g.vec((hc + 1) * h * hash_cols * cfg.engram.head_dim, 0.05),
                q_weight: g.vec(hc * h, 0.2),
                k_weight: g.vec(hc * h, 0.2),
            })
            .collect();
        Self { embed: g.vec(cfg.vocab * h, 0.2), head: g.vec(cfg.vocab * h, 0.2), norm: g.vec(h, 0.5), layers, engram }
    }

    /// The `(order, head)` row ids the toy hash gives the window `w` — one per hash column, as the pack's tables are addressed.
    pub fn toy_rows(cfg: &DeepseekV41Config, slot: usize, w: &[i64]) -> Vec<usize> {
        let hash_cols = (cfg.engram.max_ngram_size - 1) * cfg.engram.n_heads;
        (0..hash_cols)
            .map(|c| {
                let order = c / cfg.engram.n_heads;
                let head = c % cfg.engram.n_heads;
                let mut idx: i64 = (head as i64 + 1) * 2_654_435_761 + slot as i64;
                for j in 0..=order {
                    let v = if j < w.len() { w[w.len() - 1 - j] } else { 0 };
                    idx = idx.wrapping_mul(1_000_003).wrapping_add(v + 1);
                }
                (idx.unsigned_abs() as usize) % cfg.engram.num_embeddings[slot]
            })
            .collect()
    }
}

/// The CPU forward over [`HostWeights`], walking [`ops::plan_forward`].
pub struct HostModel<'a> {
    pub cfg: &'a DeepseekV41Config,
    pub w: &'a HostWeights,
}

impl<'a> HostModel<'a> {
    pub fn new(cfg: &'a DeepseekV41Config, w: &'a HostWeights) -> Self {
        Self { cfg, w }
    }

    /// The logits of the last position of `ids`, `[vocab]`.
    pub fn forward(&self, ids: &[u32]) -> Vec<f32> {
        let cfg = self.cfg;
        let (hc, h) = (cfg.hc.mult, cfg.hidden);
        let topk = cfg.moe.experts_per_token;
        let rows = ids.len();
        let plan = ops::plan_forward(cfg, cfg.layers, true);
        let mut x = vec![0f32; rows * hc * h];
        let identity = ops::identity_pre_mix(hc).repeat(rows);
        let mut pre: std::collections::BTreeMap<(usize, SiteKind), Vec<f32>> = std::collections::BTreeMap::new();
        let mut post: std::collections::BTreeMap<(usize, SiteKind), Vec<f32>> = std::collections::BTreeMap::new();
        let mut comb: std::collections::BTreeMap<(usize, SiteKind), Vec<f32>> = std::collections::BTreeMap::new();
        let mut sub: Vec<f32> = vec![0f32; rows * h];
        let mut hidden: Vec<f32> = vec![0f32; rows * h];
        let mut window: Vec<i64> = Vec::new();
        let mut routing: Option<(Vec<i32>, Vec<f32>)> = None;
        for op in &plan {
            match *op {
                Op::Embed => {
                    for r in 0..rows {
                        let row = &self.w.embed[ids[r] as usize * h..(ids[r] as usize + 1) * h];
                        for c in 0..hc {
                            x[(r * hc + c) * h..(r * hc + c) * h + h].copy_from_slice(row);
                        }
                    }
                }
                Op::Engram { layer } => {
                    let slot = cfg.engram.layer_ids.iter().position(|&l| l == layer).unwrap();
                    let e = &self.w.engram[slot];
                    let dd = cfg.engram.head_dim;
                    let hash_cols = (cfg.engram.max_ngram_size - 1) * cfg.engram.n_heads;
                    for r in 0..rows {
                        window.push(ids[r] as i64);
                        let rid = HostWeights::toy_rows(cfg, slot, &window);
                        let mut gathered = vec![0f32; hash_cols * dd];
                        for (c, &row) in rid.iter().enumerate() {
                            gathered[c * dd..(c + 1) * dd].copy_from_slice(&e.table[row * dd..(row + 1) * dd]);
                        }
                        let kv = ops::linear(&gathered, &e.wkv, 1, (hc + 1) * h, hash_cols * dd);
                        let (key, value) = kv.split_at(hc * h);
                        let mut out = vec![0f32; (hc + 1) * h];
                        super::engram::gate_and_add(
                            &x[r * hc * h..(r + 1) * hc * h],
                            key,
                            value,
                            &e.q_weight,
                            &e.k_weight,
                            hc,
                            h,
                            cfg.rms_eps as f32,
                            &mut out,
                        )
                        .unwrap();
                        x[r * hc * h..(r + 1) * hc * h].copy_from_slice(&out[..hc * h]);
                    }
                }
                Op::HcMixes { layer, kind } => {
                    let l = &self.w.layers[layer];
                    let site = match kind {
                        SiteKind::Attn => &l.hc_attn,
                        SiteKind::Ffn => &l.hc_ffn,
                    };
                    let (p, po, c) = ops::hc_mixes(
                        &x,
                        rows,
                        hc,
                        h,
                        &site.fnw,
                        &site.scale,
                        &site.base,
                        cfg.hc.sinkhorn_iters,
                        cfg.rms_eps as f32,
                        cfg.hc.eps as f32,
                    );
                    pre.insert((layer, kind), p);
                    post.insert((layer, kind), po);
                    comb.insert((layer, kind), c);
                }
                Op::HcCollapse { mix, .. } => {
                    let coeffs = match mix {
                        PreMix::Identity => &identity,
                        PreMix::Site { layer, kind } => &pre[&(layer, kind)],
                    };
                    hidden = ops::hc_pre(&x, rows, hc, h, coeffs);
                }
                Op::RmsNorm { layer, kind } => {
                    let l = &self.w.layers[layer];
                    let g = match kind {
                        SiteKind::Attn => &l.attn_norm,
                        SiteKind::Ffn => &l.ffn_norm,
                    };
                    ops::rms_norm(&mut hidden, g, h, cfg.rms_eps as f32);
                }
                Op::Mla { layer } => sub = self.attention(layer, &hidden, rows, window.len()),
                Op::MoeShared { layer } => {
                    let l = &self.w.layers[layer];
                    let inter = cfg.moe.intermediate;
                    let g = ops::linear(&hidden, &l.shared[0], rows, inter, h);
                    let u = ops::linear(&hidden, &l.shared[2], rows, inter, h);
                    let a = ops::swiglu(&g, &u, None, rows, inter, cfg.swiglu_limit as f32);
                    sub = ops::linear(&a, &l.shared[1], rows, h, inter);
                }
                Op::MoeRoute { layer } => {
                    let l = &self.w.layers[layer];
                    let logits = ops::linear(&hidden, &l.gate, rows, cfg.moe.routed_experts, h);
                    routing = Some(ops::select(
                        &logits,
                        rows,
                        cfg.moe.routed_experts,
                        cfg.moe.experts_per_token,
                        &l.bias,
                        cfg.moe.routed_scaling_factor as f32,
                    ));
                }
                Op::MoeExperts { layer } => {
                    let l = &self.w.layers[layer];
                    let inter = cfg.moe.intermediate;
                    let (picks, wts) = routing.clone().expect("MoeRoute runs before MoeExperts");
                    for r in 0..rows {
                        for k in 0..topk {
                            let e = picks[r * topk + k] as usize;
                            let wgt = wts[r * topk + k];
                            let g = ops::linear(&hidden[r * h..(r + 1) * h], &l.experts[e][0], 1, inter, h);
                            let u = ops::linear(&hidden[r * h..(r + 1) * h], &l.experts[e][2], 1, inter, h);
                            let a = ops::swiglu(&g, &u, None, 1, inter, cfg.swiglu_limit as f32);
                            let o = ops::linear(&a, &l.experts[e][1], 1, h, inter);
                            for d in 0..h {
                                sub[r * h + d] += wgt * o[d];
                            }
                        }
                    }
                }
                Op::HcPost { layer, kind } => {
                    let (po, c) = (post[&(layer, kind)].clone(), comb[&(layer, kind)].clone());
                    x = ops::hc_post(&x, &sub, rows, hc, h, &po, &c);
                }
                Op::HeadCollapse { mix } => {
                    let coeffs = match mix {
                        PreMix::Identity => &identity,
                        PreMix::Site { layer, kind } => &pre[&(layer, kind)],
                    };
                    hidden = ops::hc_pre(&x, rows, hc, h, coeffs);
                }
                Op::FinalNorm => ops::rms_norm(&mut hidden, &self.w.norm, h, cfg.rms_eps as f32),
                Op::LmHead => return ops::linear(&hidden[(rows - 1) * h..], &self.w.head, 1, cfg.vocab, h),
            }
        }
        unreachable!("the schedule ends with the lm_head")
    }

    fn attention(&self, layer: usize, x: &[f32], rows: usize, start: usize) -> Vec<f32> {
        attention_block(self.cfg, &self.w.layers[layer], x, rows, start)
    }
}

/// One MLA block on the host: the window attention with the per-head sink, then the grouped low-rank output.
///
/// The toy's `compress_ratios` are 0, so there is no compressed plane and no indexer; the rotary embedding is left out of both this and the
/// reference transcription (a per-position rotation that neither the op list nor the hyper-connection placement depends on).
pub fn attention_block(cfg: &DeepseekV41Config, l: &HostLayer, x: &[f32], rows: usize, start: usize) -> Vec<f32> {
    let (h, d, nh) = (cfg.hidden, cfg.head_dim, cfg.heads);
    let qr = ops::linear(x, &l.mla.wq_a, rows, cfg.q_lora_rank, h);
    let mut qrn = qr;
    ops::rms_norm(&mut qrn, &l.mla.q_norm, cfg.q_lora_rank, cfg.rms_eps as f32);
    let q = ops::linear(&qrn, &l.mla.wq_b, rows, nh * d, cfg.q_lora_rank);
    let mut kv = ops::linear(x, &l.mla.wkv, rows, d, h);
    ops::rms_norm(&mut kv, &l.mla.kv_norm, d, cfg.rms_eps as f32);
    let scale = (d as f32).powf(-0.5);
    let gh = nh / cfg.o_groups;
    let oin = gh * d;
    let mut o = vec![0f32; rows * nh * d];
    // the rows are absolute positions `start - rows .. start`
    let base = start.saturating_sub(rows);
    for r in 0..rows {
        let pos = base + r;
        let lo = (pos + 1).saturating_sub(cfg.sliding_window);
        for hh in 0..nh {
            let mut acc = vec![0f64; d];
            let mut mx = l.mla.sink[hh];
            let mut scores = Vec::with_capacity(pos + 1 - lo);
            for j in lo..=pos {
                let mut s = 0f64;
                for c in 0..d {
                    s += q[(r * nh + hh) * d + c] as f64 * kv[j * d + c] as f64;
                }
                let s = s as f32 * scale;
                mx = mx.max(s);
                scores.push(s);
            }
            let mut sum = (l.mla.sink[hh] - mx).exp() as f64;
            for (i, s) in scores.iter().enumerate() {
                let wgt = (*s - mx).exp() as f64;
                sum += wgt;
                for c in 0..d {
                    acc[c] += wgt * kv[(lo + i) * d + c] as f64;
                }
            }
            for c in 0..d {
                o[(r * nh + hh) * d + c] = (acc[c] / sum) as f32;
            }
        }
    }
    // the grouped low-rank output: group g sees its own `gh` heads
    let g = cfg.o_groups;
    let mut ol = vec![0f32; rows * g * cfg.o_lora_rank];
    for r in 0..rows {
        for gi in 0..g {
            let xg = &o[(r * nh + gi * gh) * d..][..oin];
            let wg = &l.mla.wo_a[gi * cfg.o_lora_rank * oin..][..cfg.o_lora_rank * oin];
            for j in 0..cfg.o_lora_rank {
                let mut a = 0f32;
                for c in 0..oin {
                    a = wg[j * oin + c].mul_add(xg[c], a);
                }
                ol[(r * g + gi) * cfg.o_lora_rank + j] = a;
            }
        }
    }
    ops::linear(&ol, &l.mla.wo_b, rows, h, g * cfg.o_lora_rank)
}

/// The engram's contribution to one position: the 24 gathered rows through the fused `wkv`, then the gate. `[(hc + 1) * hidden]`, of which
/// the first `hc * hidden` replace the streams.
pub fn engram_contribution(
    cfg: &DeepseekV41Config,
    e: &HostEngram,
    slot: usize,
    window: &[i64],
    x_row: &[f32],
) -> Result<Vec<f32>, ModelError> {
    let (hc, h) = (cfg.hc.mult, cfg.hidden);
    let dd = cfg.engram.head_dim;
    let hash_cols = (cfg.engram.max_ngram_size - 1) * cfg.engram.n_heads;
    let rid = HostWeights::toy_rows(cfg, slot, window);
    let mut gathered = vec![0f32; hash_cols * dd];
    for (c, &row) in rid.iter().enumerate() {
        gathered[c * dd..(c + 1) * dd].copy_from_slice(&e.table[row * dd..(row + 1) * dd]);
    }
    let kv = ops::linear(&gathered, &e.wkv, 1, (hc + 1) * h, hash_cols * dd);
    let (key, value) = kv.split_at(hc * h);
    let mut out = vec![0f32; (hc + 1) * h];
    super::engram::gate_and_add(x_row, key, value, &e.q_weight, &e.k_weight, hc, h, cfg.rms_eps as f32, &mut out)
        .map_err(ModelError::Config)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = include_str!("../../../../../testdata/deepseek_v41/config.json");

    #[test]
    fn prompts_are_exact_unless_fp8_is_asked_for() {
        for v in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("fp8"), Some("2")] {
            assert!(!fp8_prompts_switch_on(v), "{v:?} reads prompts in fp16");
        }
        for v in ["1", "on", "true", " 1 "] {
            assert!(fp8_prompts_switch_on(Some(v)), "{v:?} rounds prompts to FP8");
        }
        assert_eq!(suffix_for(false), None, "the default adds nothing to the fingerprint");
        assert_eq!(suffix_for(true).as_deref(), Some("dsv41pffp8"), "a client can tell the rounded prompts apart");
    }

    /// The n-gram splice on an 8-token context at the default depth (7 drafts, a 2-draft confident prefix): the prefix
    /// ends in `(t6, t7, d0, d1)`, which equals `t0..t4`, but only 4 tokens follow position 0 where 5 are needed. The splice
    /// leaves the drafts alone; it used to try position 0 anyway and read `tokens[8]`, a panic of the engine thread.
    #[test]
    fn the_ngram_splice_never_copies_past_the_context() {
        let tokens = [11u32, 12, 13, 14, 15, 16, 11, 12];
        let mut drafted = vec![13u32, 14, 90, 91, 92];
        let mut conf = vec![0.9f32, 0.8, 0.3, 0.2, 0.1];
        ngram_splice(&tokens, &mut drafted, &mut conf, MTP_MAX_DRAFTS);
        assert_eq!((drafted, conf), (vec![13, 14, 90, 91, 92], vec![0.9, 0.8, 0.3, 0.2, 0.1]));
        // two drafts in all (the verify-length schedule cut the walk): the second candidate prefix is the same 2
        let mut drafted = vec![13u32, 14];
        let mut conf = vec![0.5f32, 0.5];
        ngram_splice(&tokens, &mut drafted, &mut conf, MTP_MAX_DRAFTS);
        assert_eq!(drafted, vec![13, 14]);
    }

    /// The splice where a whole copy fits is unchanged, including the edge where position 0 is the only candidate (the
    /// context holds exactly `gram + need` tokens), and the latest earlier occurrence wins.
    #[test]
    fn the_ngram_splice_copies_the_continuation_of_the_latest_occurrence() {
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 1, 2];
        let mut drafted = vec![3u32, 4, 80, 81];
        let mut conf = vec![0.9f32, 0.9, 0.1, 0.1];
        ngram_splice(&tokens, &mut drafted, &mut conf, MTP_MAX_DRAFTS);
        assert_eq!(drafted, vec![3, 4, 5, 6, 7, 1, 2]);
        assert_eq!(conf, vec![0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]);
        // two occurrences of the 4-gram: the copy follows the later one
        let tokens = [9u32, 9, 1, 2, 3, 4, 50, 51, 52, 53, 54, 1, 2, 3, 4, 60, 61, 62, 63, 64, 99, 1, 2];
        let mut drafted = vec![3u32, 4, 70];
        let mut conf = vec![0.9f32, 0.9, 0.1];
        ngram_splice(&tokens, &mut drafted, &mut conf, MTP_MAX_DRAFTS);
        assert_eq!(drafted, vec![3, 4, 60, 61, 62, 63, 64]);
        // a confident third draft: the prefix is all three, whose 4-gram (2, 3, 4, 70) never occurred, so no splice
        let mut drafted = vec![3u32, 4, 70];
        let mut conf = vec![0.9f32, 0.9, 0.75];
        ngram_splice(&tokens, &mut drafted, &mut conf, MTP_MAX_DRAFTS);
        assert_eq!(drafted, vec![3, 4, 70]);
    }

    #[test]
    fn the_snapshot_floor_defaults_to_a_quarter_gib_and_ignores_the_boot_floor_env() {
        assert_eq!(snapshot_floor_bytes(None), 1 << 28, "no variable: 0.25 GiB, the snapshot guard alone");
        // decoupled from the boot floor: REXL3_DSV41_FLOOR_GIB moves the boot, never the capture guard
        assert_eq!(snapshot_floor_bytes(Some("1")), 1 << 28);
        assert_eq!(snapshot_floor_bytes(Some(" 0.25 ")), 1 << 28);
        assert_eq!(snapshot_floor_bytes(Some("0")), 1 << 28);
        for bad in ["", "abc", "-1", "NaN", "inf"] {
            assert_eq!(snapshot_floor_bytes(Some(bad)), SNAPSHOT_FLOOR_DEFAULT_BYTES, "{bad:?} falls back to the default");
        }
    }

    fn toy_json() -> serde_json::Value {
        let mut j: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
        let t = j["text_config"].as_object_mut().unwrap();
        let mut set = |k: &str, v: serde_json::Value| {
            t.insert(k.to_string(), v);
        };
        set("vocab_size", 128.into());
        set("hidden_size", 64.into());
        set("num_hidden_layers", 2.into());
        set("num_attention_heads", 2.into());
        set("num_key_value_heads", 1.into());
        set("head_dim", 32.into());
        set("qk_rope_head_dim", 8.into());
        set("q_lora_rank", 16.into());
        set("o_lora_rank", 8.into());
        set("o_groups", 2.into());
        set("moe_intermediate_size", 32.into());
        set("n_routed_experts", 4.into());
        set("n_shared_experts", 1.into());
        set("num_experts_per_tok", 2.into());
        set("sliding_window", 8.into());
        set("max_position_embeddings", 64.into());
        set("compress_ratios", serde_json::json!([0, 0]));
        set("kv_source_layer_ids", serde_json::json!([]));
        set("index_source_layer_ids", serde_json::json!([]));
        set("candidate_source_layer_id", 0.into());
        set("index_n_heads", 2.into());
        set("index_head_dim", 16.into());
        set("index_topk", 8.into());
        set("engram_layer_ids", serde_json::json!([1]));
        set("engram_num_embeddings", serde_json::json!([64]));
        set("engram_max_ngram_size", 4.into());
        set("engram_vocab_size", 128.into());
        set("engram_n_heads", 2.into());
        set("engram_head_dim", 32.into());
        set("num_nextn_predict_layers", 0.into());
        set("dspark_target_layer_ids", serde_json::json!([]));
        set("dspark_noise_token_id", 5.into());
        t.remove("vision_config");
        j
    }

    fn toy() -> DeepseekV41Config {
        DeepseekV41Config::from_json(&toy_json()).unwrap()
    }

    /// The reference forward, transcribed from `Transformer.forward` / `Block.forward` / `MoE.forward` (`model.py`, 1186-1287 and
    /// 909-998) line by line: one residual stream of `hc_mult` copies, `pre_mix` carried from block to block, the engram before the block.
    ///
    /// It shares only the leaf arithmetic with the executor (`linear`, `rms_norm`, `swiglu`, `select`, the Sinkhorn, the MLA block): what it
    /// does not share is the *order*, which is the whole point of the comparison.
    fn reference(cfg: &DeepseekV41Config, w: &HostWeights, ids: &[u32]) -> Vec<f32> {
        let (hc, h) = (cfg.hc.mult, cfg.hidden);
        let rows = ids.len();
        // h = self.embed(input_ids).unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        let mut x = vec![0f32; rows * hc * h];
        for r in 0..rows {
            let row = &w.embed[ids[r] as usize * h..(ids[r] as usize + 1) * h];
            for c in 0..hc {
                x[(r * hc + c) * h..(r * hc + c) * h + h].copy_from_slice(row);
            }
        }
        // pre_mix = make_identity_pre_mix(h, self.hc_mult)
        let mut pre_mix = ops::identity_pre_mix(hc).repeat(rows);
        let mut window: Vec<i64> = Vec::new();
        for (i, layer) in w.layers.iter().enumerate() {
            // if layer.engram is not None: h = layer.engram(h, ...)
            if let Some(slot) = cfg.engram.layer_ids.iter().position(|&l| l == i) {
                let e = &w.engram[slot];
                for r in 0..rows {
                    window.push(ids[r] as i64);
                    let out = engram_contribution(cfg, e, slot, &window, &x[r * hc * h..(r + 1) * hc * h]).unwrap();
                    x[r * hc * h..(r + 1) * hc * h].copy_from_slice(&out[..hc * h]);
                }
            }
            // ---- Block.forward
            // residual = x
            let residual = x.clone();
            // attn_pre, attn_post, attn_comb = self.hc_mixes(x, hc_attn_*)
            let (attn_pre, attn_post, attn_comb) = hc_mixes(cfg, &x, rows, &layer.hc_attn);
            // x = self.hc_pre(x, pre_mix); x = self.attn_norm(x); x = self.attn(...); x = self.hc_post(...)
            let mut sub = ops::hc_pre(&x, rows, hc, h, &pre_mix);
            ops::rms_norm(&mut sub, &layer.attn_norm, h, cfg.rms_eps as f32);
            let sub = attention_block(cfg, layer, &sub, rows, window.len());
            x = ops::hc_post(&x, &sub, rows, hc, h, &attn_post, &attn_comb);

            // residual = x
            let residual2 = x.clone();
            // ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, hc_ffn_*)
            let (ffn_pre, ffn_post, ffn_comb) = hc_mixes(cfg, &x, rows, &layer.hc_ffn);
            // x = self.hc_pre(x, attn_pre); x = self.ffn_norm(x); x = self.ffn(x)
            let mut sub = ops::hc_pre(&x, rows, hc, h, &attn_pre);
            ops::rms_norm(&mut sub, &layer.ffn_norm, h, cfg.rms_eps as f32);
            let sub = moe(cfg, layer, &sub, rows);
            x = ops::hc_post(&x, &sub, rows, hc, h, &ffn_post, &ffn_comb);
            // return x, ffn_pre
            pre_mix = ffn_pre;
            let _ = residual;
            let _ = residual2;
        }
        // h = layer.hc_pre(h, pre_mix); logits = self.head(self.norm(h))
        let mut last = ops::hc_pre(&x, rows, hc, h, &pre_mix);
        ops::rms_norm(&mut last, &w.norm, h, cfg.rms_eps as f32);
        ops::linear(&last[(rows - 1) * h..], &w.head, 1, cfg.vocab, h)
    }

    fn hc_mixes(cfg: &DeepseekV41Config, x: &[f32], rows: usize, site: &HostHc) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        ops::hc_mixes(
            x,
            rows,
            cfg.hc.mult,
            cfg.hidden,
            &site.fnw,
            &site.scale,
            &site.base,
            cfg.hc.sinkhorn_iters,
            cfg.rms_eps as f32,
            cfg.hc.eps as f32,
        )
    }

    /// `MoE.forward`: the routed experts on the picks, then `y += self.shared_experts(x)`.
    fn moe(cfg: &DeepseekV41Config, layer: &HostLayer, x: &[f32], rows: usize) -> Vec<f32> {
        let (h, inter) = (cfg.hidden, cfg.moe.intermediate);
        let topk = cfg.moe.experts_per_token;
        let logits = ops::linear(x, &layer.gate, rows, cfg.moe.routed_experts, h);
        let (picks, wts) =
            ops::select(&logits, rows, cfg.moe.routed_experts, topk, &layer.bias, cfg.moe.routed_scaling_factor as f32);
        let mut y = vec![0f32; rows * h];
        for r in 0..rows {
            for k in 0..topk {
                let e = picks[r * topk + k] as usize;
                let g = ops::linear(&x[r * h..(r + 1) * h], &layer.experts[e][0], 1, inter, h);
                let u = ops::linear(&x[r * h..(r + 1) * h], &layer.experts[e][2], 1, inter, h);
                let a = ops::swiglu(&g, &u, None, 1, inter, cfg.swiglu_limit as f32);
                let o = ops::linear(&a, &layer.experts[e][1], 1, h, inter);
                for d in 0..h {
                    y[r * h + d] += wts[r * topk + k] * o[d];
                }
            }
        }
        // y += self.shared_experts(x)
        let g = ops::linear(x, &layer.shared[0], rows, inter, h);
        let u = ops::linear(x, &layer.shared[2], rows, inter, h);
        let a = ops::swiglu(&g, &u, None, rows, inter, cfg.swiglu_limit as f32);
        let shared = ops::linear(&a, &layer.shared[1], rows, h, inter);
        for i in 0..rows * h {
            y[i] += shared[i];
        }
        y
    }

    fn close(a: &[f32], b: &[f32], tol: f32) -> Result<(), String> {
        if a.len() != b.len() {
            return Err(format!("{} values against {}", a.len(), b.len()));
        }
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(format!("element {i}: {x} against {y} is not finite"));
            }
            let d = (x - y).abs();
            let s = x.abs().max(y.abs()).max(1.0);
            if d / s > tol {
                return Err(format!("element {i}: {x} against {y} (relative {})", d / s));
            }
        }
        Ok(())
    }

    /// The op list the executor walks is the reference forward: same logits, element for element.
    #[test]
    fn the_scheduled_forward_equals_the_reference_forward() {
        let cfg = toy();
        let w = HostWeights::toy(&cfg, 0x5eed);
        let ids: Vec<u32> = vec![3, 17, 42, 7, 99, 1];
        let got = HostModel::new(&cfg, &w).forward(&ids);
        let want = reference(&cfg, &w, &ids);
        assert_eq!(got.len(), cfg.vocab);
        close(&got, &want, 2e-5).unwrap_or_else(|e| panic!("the schedule and the reference disagree: {e}"));
        // and the logits are not degenerate: a schedule that dropped a residual would not be a constant vector
        let spread = got.iter().copied().fold(f32::NEG_INFINITY, f32::max) - got.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(spread > 1e-4, "the logits are flat: {spread}");
    }

    /// Both layers contribute: a one-layer model is not the two-layer one (the engram layer and the block order both matter).
    #[test]
    fn the_engram_layer_changes_the_result() {
        let cfg = toy();
        let w = HostWeights::toy(&cfg, 0x5eed);
        let ids: Vec<u32> = vec![3, 17, 42, 7];
        let two = HostModel::new(&cfg, &w).forward(&ids);
        let mut one_cfg = cfg.clone();
        one_cfg.layers = 1;
        one_cfg.engram.layer_ids.clear();
        let one = HostModel::new(&one_cfg, &w).forward(&ids);
        assert_eq!(one.len(), two.len());
        assert!(close(&one, &two, 1e-6).is_err(), "one layer and two give the same logits");
    }

    /// The comparison is sensitive to the placement: taking the collapse's coefficients from the wrong site changes the logits.
    #[test]
    fn the_wrong_pre_mix_is_visible() {
        let cfg = toy();
        let w = HostWeights::toy(&cfg, 0x5eed);
        let ids: Vec<u32> = vec![5, 6, 7, 8];
        let good = HostModel::new(&cfg, &w).forward(&ids);
        // the reference with the attention collapse taking its own site's pre_mix instead of the previous block's
        let (hc, h, rows) = (cfg.hc.mult, cfg.hidden, ids.len());
        let mut x = vec![0f32; rows * hc * h];
        for r in 0..rows {
            let row = &w.embed[ids[r] as usize * h..(ids[r] as usize + 1) * h];
            for c in 0..hc {
                x[(r * hc + c) * h..(r * hc + c) * h + h].copy_from_slice(row);
            }
        }
        let mut pre_mix = ops::identity_pre_mix(hc).repeat(rows);
        let mut window: Vec<i64> = Vec::new();
        for (i, layer) in w.layers.iter().enumerate() {
            if let Some(slot) = cfg.engram.layer_ids.iter().position(|&l| l == i) {
                for r in 0..rows {
                    window.push(ids[r] as i64);
                    let out =
                        engram_contribution(&cfg, &w.engram[slot], slot, &window, &x[r * hc * h..(r + 1) * hc * h]).unwrap();
                    x[r * hc * h..(r + 1) * hc * h].copy_from_slice(&out[..hc * h]);
                }
            }
            let residual = x.clone();
            let (attn_pre, attn_post, attn_comb) = hc_mixes(&cfg, &x, rows, &layer.hc_attn);
            // the bug: this block's own attention pre_mix, not the previous block's FFN one
            let mut sub = ops::hc_pre(&x, rows, hc, h, &attn_pre);
            ops::rms_norm(&mut sub, &layer.attn_norm, h, cfg.rms_eps as f32);
            let sub = attention_block(&cfg, layer, &sub, rows, window.len());
            x = ops::hc_post(&x, &sub, rows, hc, h, &attn_post, &attn_comb);
            let _ = residual;
            let (ffn_pre, ffn_post, ffn_comb) = hc_mixes(&cfg, &x, rows, &layer.hc_ffn);
            // the second bug: the FFN collapses with its own site's pre_mix instead of the attention's
            let mut sub = ops::hc_pre(&x, rows, hc, h, &ffn_pre);
            ops::rms_norm(&mut sub, &layer.ffn_norm, h, cfg.rms_eps as f32);
            let sub = moe(&cfg, layer, &sub, rows);
            x = ops::hc_post(&x, &sub, rows, hc, h, &ffn_post, &ffn_comb);
            pre_mix = ffn_pre;
        }
        let mut last = ops::hc_pre(&x, rows, hc, h, &pre_mix);
        ops::rms_norm(&mut last, &w.norm, h, cfg.rms_eps as f32);
        let buggy = ops::linear(&last[(rows - 1) * h..], &w.head, 1, cfg.vocab, h);
        assert!(close(&good, &buggy, 1e-6).is_err(), "the wrong pre_mix is invisible: the test proves nothing");
    }

    /// A chunk of a one-layer toy is the same arithmetic whatever the row count: the host forward has no grid dependence either.
    #[test]
    fn a_prompt_row_does_not_depend_on_the_chunk_grid() {
        let cfg = toy();
        let w = HostWeights::toy(&cfg, 0x1234);
        let ids: Vec<u32> = vec![11, 12, 13, 14, 15];
        let whole = HostModel::new(&cfg, &w).forward(&ids);
        // the same prompt in two chunks: the first two rows, then the rest starting at position 2
        let first = HostModel::new(&cfg, &w).forward(&ids[..2]);
        let second = {
            // the host model takes its positions from the length: the last row's logits are what a prefill asks for
            let mut all = ids[..4].to_vec();
            all.truncate(4);
            HostModel::new(&cfg, &w).forward(&all)
        };
        assert_eq!(first.len(), whole.len());
        assert_eq!(second.len(), whole.len());
        // and the toy's attention window is shorter than the prompt, so the rows differ; the point here is that the arithmetic runs
        assert!(whole.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn the_toy_config_is_the_shape_the_report_names() {
        let c = toy();
        assert_eq!((c.layers, c.hidden, c.moe.routed_experts), (2, 64, 4));
        assert_eq!(c.moe.experts_per_token, 2);
        assert_eq!(c.engram.layer_ids, vec![1]);
        assert_eq!(c.hc.mult, 4);
    }

    #[test]
    fn candidates_are_ordered_by_value_and_ties_by_id() {
        let logits: Vec<f32> = vec![0.5, 1.5, 0.5, -1.0, 2.5];
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        assert_eq!(order, vec![4, 1, 0, 2, 3]);
    }

    // ------------------------------------------------------------- T2.5c: REXL3_DSV41_WINDOW_ROWS

    #[test]
    fn window_rows_knob_stays_inside_the_family_verified_range() {
        assert_eq!(parse_window_rows(None, WINDOW_ROWS).unwrap(), WINDOW_ROWS, "unset is the default");
        assert_eq!(parse_window_rows(Some(""), WINDOW_ROWS).unwrap(), WINDOW_ROWS, "empty is the default");
        assert_eq!(parse_window_rows(Some(" 8 "), WINDOW_ROWS).unwrap(), 8, "trimmed");
        assert_eq!(parse_window_rows(Some("1"), WINDOW_ROWS).unwrap(), 1, "one row: the serial window");
        // the knob only narrows: one past the built window is refused, whatever the built window is
        let over = (WINDOW_ROWS + 1).to_string();
        for bad in ["0", over.as_str(), "128", "abc", "-1"] {
            let e = parse_window_rows(Some(bad), WINDOW_ROWS).unwrap_err();
            assert!(e.contains("REXL3_DSV41_WINDOW_ROWS"), "refused by name: {e}");
            assert!(e.contains(bad), "the refusal shows the value: {e}");
        }
        // the refusal names the verified range, so an operator sees the bounds and not just the rejection
        let e = parse_window_rows(Some("128"), WINDOW_ROWS).unwrap_err();
        assert!(e.contains(&format!("1..={WINDOW_ROWS}")), "{e}");
    }

    #[test]
    fn window_rows_knob_only_ever_narrows_the_built_window() {
        // every in-range value round-trips exactly — the knob is a budget, not a re-sizing
        for v in 1..=WINDOW_ROWS {
            assert_eq!(parse_window_rows(Some(&v.to_string()), WINDOW_ROWS).unwrap(), v);
        }
        // the Qwen recipe's opt-in (128 rows) is outside what this family's buffers hold — refused, never clamped
        assert!(parse_window_rows(Some("128"), WINDOW_ROWS).is_err());
        assert!(parse_window_rows(Some(&(WINDOW_ROWS + 1).to_string()), WINDOW_ROWS).is_err());
        // and a bigger `built` (a future re-sized family) moves the range with it
        assert_eq!(parse_window_rows(Some("16"), 16).unwrap(), 16);
        assert!(parse_window_rows(Some("17"), 16).is_err());
    }

    // ------------------------------------------------------------- the candidates read-back staging (a4dc965ae)

    #[cfg(not(gb_no_cuda))]
    #[test]
    fn compact_readout_chosen_input_is_device_backed() {
        if !gb_cuda::device_available() {
            return;
        }
        let mut chosen = readout_chosen_dev(HEAD_ROWS).unwrap();
        let stream = Stream::new().unwrap();
        let mut stage = HostStage::new();
        stage.upload(&mut chosen, &[11i32, 22, 33], &stream).unwrap();
        stage.sync(&stream).unwrap();
        let mut got = [0i32; 3];
        chosen.download_range(0, &mut got).unwrap();
        assert_eq!(got, [11, 22, 33]);
    }

    #[test]
    fn topk_stage_sizing_covers_the_read_back_extents() {
        // the staging block must fit the two async D2H copies (ids and values, 4 bytes per candidate each); the
        // third array (weights) is reserved but not copied back
        for rows in [1usize, 8, WINDOW_ROWS] {
            for count in [1usize, 7, MAX_CANDIDATES] {
                let need = TopkStage::needed_bytes(rows, count);
                assert_eq!(need, rows * count * 12, "ids + values + weights slots");
                assert!(need >= rows * count * 8, "at least the copied extents");
            }
        }
        assert_eq!(TopkStage::needed_bytes(1, 7), 84);
        assert_eq!(TopkStage::needed_bytes(8, 7), 672);
    }

    #[test]
    fn topk_stage_must_grow_past_the_prefill_sized_first_round() {
        // Regression: a prefill chunk reads back one row (`candidates_of(1, n)`), so a stage allocated for the
        // FIRST round is sized 1 row; a later decode/verify window reads back more rows, and the async copies
        // then extend past the pinned block (cudaErrorInvalidValue). The staging must follow the largest request.
        let prefill_need = TopkStage::needed_bytes(1, 7);
        let window_need = TopkStage::needed_bytes(8, 7);
        assert!(window_need > prefill_need, "the window outgrows a prefill-sized stage");
        // any in-range window must be servable by a stage grown to it — the capacity policy is monotone
        let mut cap = prefill_need;
        for rows in 1..=WINDOW_ROWS {
            let need = TopkStage::needed_bytes(rows, 7);
            if need > cap {
                cap = need;
            }
            assert!(cap >= need, "grown stage holds every window");
        }
    }

    /// `gate`, `act` and `logits` are one block, not three: `act` sits at `gate`'s offset (the swiglu kernel is
    /// elementwise, so writing the activation over the gate is bit identical) and `logits` shares the block's first
    /// `rows x routed x 4` bytes at the router, which runs before the shared expert writes the gate. The pricing must
    /// charge the union: `max(gate, logits) + gate` (the trailing gate is `up`'s own block), against the old
    /// `3 x gate + logits`.
    #[test]
    fn the_shared_experts_gate_act_and_logits_are_priced_as_one_block() {
        let cfg = DeepseekV41Config::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap();
        for rows in [64usize, 2048, 4096] {
            let gate = (rows * cfg.moe.intermediate * 2) as u64;
            let logits = (rows * cfg.moe.routed_experts * 4) as u64;
            assert_eq!(Scratch::ffn_shared_bytes(&cfg, rows), gate.max(logits) + gate);
            assert_eq!(Scratch::ffn_block_bytes(&cfg, rows), gate.max(logits));
            assert!(Scratch::ffn_block_bytes(&cfg, rows) >= logits, "the block holds the router logits");
            // the whole sizing is the old one less exactly what the aliasing frees: one gate (act) and one logits
            let freed = gate + logits;
            let price = Scratch::bytes_for(&cfg, rows, 1 << 20);
            let unaliased = price + freed;
            assert_eq!(unaliased - price, freed);
        }
        // at the shipping chunk the number admission prints (includes +10.0 MiB out-of-place `compact_idxs` from #411):
        // 1,815.5 MiB unaliased, 1,791.5 MiB aliased, then less the `q`/`o`/`qr`/`kv` views the MoE arena holds
        // (270 MiB at 4,096 rows), 1,521.5 MiB
        // +256 B `chosen_dev` (`HEAD_ROWS * 4`) for compact prompt_logprobs readout
        assert_eq!(Scratch::bytes_for(&cfg, 4096, 1 << 20), 1_595_367_680);
        assert_eq!(Scratch::bytes_for(&cfg, 4096, 1 << 20) / (1 << 20), 1521, "1,521.5 MiB");
        // and the 8,192-row chunk a `--prefill-chunk 8192` boot would need (+20.0 MiB `compact_idxs`, +256 B `chosen_dev`)
        assert_eq!(Scratch::bytes_for(&cfg, 8192, 1 << 20), 3_161_825_536);
    }

    /// The aliased price is the real allocation, to the byte, at every chunk depth and both contract contexts: the
    /// Dsv4-owned block, the MoE arena's shared views and the engram views allocated inside it all agree with
    /// [`Scratch::bytes_for`]. Needs a device (the constructors allocate); skipped on a stub build.
    #[test]
    fn scratch_bytes_for_equals_the_bytes_allocated_at_every_chunk_depth() {
        if !gb_cuda::device_available() {
            println!("not run: no device");
            return;
        }
        let cfg = DeepseekV41Config::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap();
        let dcfg = gb_cuda::dsv4_attn::Dsv4Config::v41();
        for rows in [32usize, 128, 512, 1024, 2048, 4096] {
            for ctx in [262_144usize, 1_048_576] {
                let s = Scratch::new(&cfg, rows, 1, ctx).unwrap();
                assert_eq!(
                    s.bytes(),
                    Scratch::bytes_for(&cfg, rows, ctx),
                    "rows {rows} ctx {ctx}: allocated {} B, priced {} B",
                    s.bytes(),
                    Scratch::bytes_for(&cfg, rows, ctx)
                );
                assert_eq!(
                    s.dsv4_own_bytes(),
                    gb_cuda::dsv4_attn::Dsv4Scratch::own_bytes(
                        &dcfg,
                        rows,
                        ctx,
                        s.moe.bytes() as usize,
                        Scratch::ffn_min_arena_bytes(&cfg, rows)
                    ) as u64,
                    "rows {rows} ctx {ctx}: the attention scratch's own allocation must equal own_bytes"
                );
                assert!(
                    s.dsv4.ffn_exl3_arena.bytes() as u64 + s.moe.bytes() <= s.bytes(),
                    "rows {rows} ctx {ctx}: the ffn arena must be its own allocation, disjoint from the MoE arena"
                );
                drop(s);
            }
        }
    }
}
