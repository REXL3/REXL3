//! Build a ready-to-serve [`gb_engine::Engine`] around [`super::backend::MuseGlimmerBackend`].
//!
//! **The boot, in order.** Read and check the pack's `config.json` and main-shard headers against the 417-group recipe; open
//! the pack (`Pack::open`) and load the target weights ([`MuseGlimmerWeights::load`]); check and load the optional `--draft DIR`
//! companion (`dflash2::check` + `dflash2::load`); choose the KV mode ([`super::alloc::KvMode`]: `Q4` when asked, or when BF16
//! does not fit the room left on this device at the requested context, else `Bf16`); allocate the scratch and the per-slot state;
//! size the prefix-cache arena against the free memory left once those are allocated; build the memory profile, the admission
//! (clamped to the per-slot `max_ctx`) and the cost model; and return the engine with its prefix-cache config and boot facts.
//!
//! The numbers in [`KvAsk`], [`kv_mode_from_ask`], [`prefix_shape`] and [`plan_residency_bytes`] are pure: the contract tests
//! pin the 24 GB RTX 4090 (`Q4`, 262,144-token context + DFlash-2) and 121 GB GB10 (`BF16`, 262,144 + DFlash-2 + prefix cache)
//! working points without a device.

use super::alloc::{KvMode, Scratch, State, MAX_ROWS, PREFILL_CHUNK_CAP};
use super::backend::{prefix_snapshot_bytes, MuseGlimmerBackend, PREFIX_CAP_TOKENS};
use super::config::MuseGlimmerConfig;
use super::dflash2;
use super::inventory;
use super::memory::{memory_profile_for_pack, ACTIVATION_RESERVE, DRAFTER_STATE_BYTES_PER_SLOT, PREFIX_SNAPSHOT_CAP_TOKENS};
use super::model::MuseGlimmerModel;
use super::vision::{self, MuseGlimmerVisionTower, MuseGlimmerVisionWeights};
use super::vision_serve::{FeatureBudget, MuseGlimmerEncoder};
use super::weights::MuseGlimmerWeights;
use crate::error::ModelError;
use crate::memory::VisionOptions;
use crate::serve::{PrefixCacheOption, ServeOptions};
use gb_cuda::muse_glimmer::PAGE_TOKENS;
use gb_engine::{boot, BudgetPolicy, Drafter, Engine, EngineConfig, NoDrafts};
use gb_sched::prefix::CutPolicy;
use gb_sched::{Admission, CostModel, DraftCost, ModelMemory, Pools, RoundCost, StepCost};
use gb_spec::{CopyDrafter, SpecMode};

/// The variable that chooses the KV cache's element type: `bf16` (also `fp16`/`f16`/`half`; BF16 is this family's 16-bit
/// cache), `q4` (`int4`; the 68-byte Q4 records), `auto` (the default: BF16 when it fits the room left at the requested context,
/// Q4 when it does not). Anything else is refused by name.
pub const KV_DTYPE_ENV: &str = "REXL3_KV_DTYPE";
/// Verify-step ms by rows, measured on the GB10 (`sm_121`) with the served 4.38 bpw pack + DFlash-2:
/// `62.54 + 0.836 * rows` (1 row 63.4 ms — the weight-read floor; 16 rows 75.9 ms; 64 rows 116.0 ms; 128 rows 169.5 ms).
/// Sampling the linear curve at the shapes the engine plans and decodes keeps `StepCost` / `CostModel` exactly on the
/// measured line instead of the stale `~0.10-0.22 ms/row` anchors.
pub const STEP_MS: &[(usize, f64)] = &[
    (1, 63.376),
    (2, 64.212),
    (4, 65.884),
    (8, 69.228),
    (16, 75.916),
    (32, 89.292),
    (48, 102.668),
    (64, 116.044),
    (96, 142.796),
    (128, 169.548),
];
/// Tree-window verify ms by rows for ONE stream, measured on the GB10 (`sm_121`) working point with CUDA-graphed tree
/// windows (`forward_tree_rows` replays a captured graph keyed by shape, its round metadata staged in fixed device
/// buffers): the sweep timed 8/16/24/32/48/64-row windows (rows = anchor + nodes); 4-row anchors interpolate the 1..8 leg.
/// A single stream plans up to 63 nodes (64 rows with the anchor).
pub const TREE_STEP_MS: &[(usize, f64)] =
    &[(1, 64.1), (2, 64.7), (4, 66.1), (8, 69.9), (16, 74.2), (24, 80.0), (32, 85.4), (48, 96.8), (64, 108.4)];
/// Two-stream tree window (rows = 2 anchors + 2 * nodes a stream, capped at 32 rows total): measured on the GB10 with
/// graphed tree windows at rows 8 (8x1 node), 16 (8 nodes a stream) and 32 (15 nodes a stream).
pub const TREE_STEP_MS_WIDE_2: &[(usize, f64)] =
    &[(1, 64.5), (2, 65.0), (4, 65.8), (8, 66.4), (16, 73.2), (24, 76.6), (32, 79.6)];
/// Four-stream tree window (rows capped at 32 total: 8 rows a stream), measured at rows 8 (4x1 node), 16 (4x3 nodes) and
/// 32 (4x7 nodes). Its line is reused for 8 streams (same 32-row cap).
pub const TREE_STEP_MS_WIDE_4: &[(usize, f64)] =
    &[(1, 65.0), (2, 65.5), (4, 66.5), (8, 70.5), (16, 74.2), (24, 74.8), (32, 75.1)];
/// Past the first stream a tree window is capped at 32 rows total (16 rows a stream at 2 streams, 8 a stream at 4): see the
/// wide measured curves above.
pub const TREE_STEP_MS_WIDE_ROWS: usize = 32;
/// Extra verify ms per context token (see [`STEP_MS`]).
pub const VERIFY_MS_PER_KV_TOKEN: f64 = 1.62e-4;
/// Extra ms per draft row and context token (see [`STEP_MS`]).
pub const ROW_MS_PER_KV_TOKEN: f64 = 1.12e-5;
/// The DFlash-2 draft of `k` picks: base ms and per-pick ms at a short context. A full-vocabulary 5-layer DFlash-2 draft
/// measures 13.1 ms on an sm_121 GB10; the 6-bit 202K head reads 1.009 GB once for any `nd = 1..15`, so the marginal per-pick
/// cost is tiny. Only the draft budget's decision depends on these, never a committed token.
pub const DRAFT_BASE_MS: f64 = 13.0;
pub const DRAFT_MS_PER_PICK: f64 = 0.05;
/// The DFlash-2 draft reads its 2,048-position window whatever the depth: no draft depth term.
pub const DFLASH2_DRAFT_MS_PER_KV_TOKEN: f64 = 0.0;
/// Most drafts one round carries (the Muse-Glimmer DFlash-2 block of 16 gives 15).
pub const MAX_DRAFTS: usize = dflash2::GEOM.block_size - 1;
/// Default fill-cap row caps (roots included) for the Muse-Glimmer tree lattice by concurrency bucket `[C1, C2, C3, C4+]`.
/// C1 = 16: the one-pass (NT=1) verify window — measured on the GB10 with Wave-4D's faster draft (edge-walk + batched
/// commit) 16 rows beats 24 (+3.7% mean tok/s on fixed-prompt 512-token prose: 36.22 vs 34.92; verify 73.8 vs 81.0 ms)
/// because rows 17..24 leave the fused one-pass kernel path for a ~4 ms fixed NT=2 penalty. C2/C3/C4 = 32 (Wave-4C sweep).
/// `REXL3_TREE_C{1,2,3,4}_ROWS` overrides at boot.
pub const DEFAULT_TREE_FILL_C1_ROWS: usize = 16;
pub const DEFAULT_TREE_FILL_C2_ROWS: usize = 32;
pub const DEFAULT_TREE_FILL_C3_ROWS: usize = 32;
pub const DEFAULT_TREE_FILL_C4_ROWS: usize = 32;

fn env_bool_default(name: &str, default: bool) -> bool {
    match std::env::var(name).ok().as_deref().map(str::trim) {
        None | Some("") => default,
        Some("0") | Some("false") | Some("off") | Some("FALSE") | Some("OFF") => false,
        Some("1") | Some("true") | Some("on") | Some("TRUE") | Some("ON") => true,
        Some(_) => default,
    }
}

fn env_usize_default(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n >= 1).unwrap_or(default)
}

/// `REXL3_MUSE_TREE`: `0`/`false`/`off` turns draft-tree verification off (chain rounds on the same binary); unset, `1`,
/// `true` or `on` keeps trees on when the DFlash-2 draft is loaded (`--no-spec-tree` still turns them off too).
pub fn muse_tree_from_env(v: Option<&str>) -> bool {
    !matches!(v.map(str::trim), Some("0") | Some("false") | Some("off") | Some("FALSE") | Some("OFF"))
}

/// Free device memory a boot must still have after the weights, draft, state, scratch and prefix arena are allocated for the
/// draft-only Hadamard-space Q4 `lm_head` to engage on its own (`1.5 GiB`; the 121 GiB GB10 and a 24 GB RTX 4090 at 262K Q4
/// KV, where the Q4 head is ~755 MiB and the rest keeps CUDA graphs and the driver comfortable).
pub const QHEAD_MIN_POST_KV_FREE_BYTES: u64 = 1536 << 20;

/// Default bits of the automatic draft-only Hadamard-space `lm_head` ([`qhead_auto_bits`]): Q4 (`4`). Q3 was measured
/// on the GB10 and rejected: its head is faster (525.5 MB vs 693.6 MB per round) but its top-16 candidates are worse,
/// cutting C=2/C=4 acceptance and net tok/s (C4 87.0 vs 95.3 agg_wall tok/s, C2 54.8 vs 59.9). The exact 6-bit target
/// head is untouched. `REXL3_DRAFT_HEAD_BITS=3` overrides for A/B.
pub const QHEAD_AUTO_BITS: u8 = 4;

/// `REXL3_DRAFT_HEAD_BITS`: explicit `3` or `4` for the draft head A/B; anything else is ignored (the default applies).
pub fn draft_head_bits_override(v: Option<&str>) -> Option<u8> {
    match v.map(str::trim) {
        Some("3") => Some(3),
        Some("4") => Some(4),
        _ => None,
    }
}

/// The draft-only Hadamard-space head's bit width to enable on its own: Q4 ([`QHEAD_AUTO_BITS`]) when `REXL3_DRAFT_VOCAB`
/// is unset or empty, the target head is at least 5 bits wide (reconstruction is worthwhile), and `free_bytes` leaves at
/// least [`QHEAD_MIN_POST_KV_FREE_BYTES`] of headroom after the KV cache, scratch and prefix arena are allocated; `None`
/// otherwise.
pub fn qhead_auto_bits(vocab_env: Option<&str>, head_bits: usize, free_bytes: u64) -> Option<u8> {
    let unset = vocab_env.is_none_or(|v| v.trim().is_empty());
    (unset && head_bits >= 5 && free_bytes >= QHEAD_MIN_POST_KV_FREE_BYTES).then_some(QHEAD_AUTO_BITS)
}

/// The programmatic-dependent-launch (PDL) mask a boot sets: `REXL3_GLM_PDL` (the registered `0..=7` override) when it
/// parses, else `gb_cuda::exl3_linear::pdl_bits::ALL` on `sm_120+` (`compute_capability() >= (12, 0)`, the Blackwell
/// GB10 `sm_121` / `sm_120` devices) and `0` on older GPUs (also the no-CUDA stub). Always masked to the PDL bits.
pub fn pdl_mask_for_env(env: Option<&str>, cc: Option<(i32, i32)>) -> i32 {
    let blackwell = cc.is_some_and(|(major, minor)| (major, minor) >= (12, 0));
    let default = if blackwell { gb_cuda::exl3_linear::pdl_bits::ALL } else { 0 };
    env.and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(default) & gb_cuda::exl3_linear::pdl_bits::ALL
}

/// The post-KV headroom a boot must leave for the automatic Q4 draft head: [`QHEAD_MIN_POST_KV_FREE_BYTES`] only when
/// [`qhead_auto_bits`] can engage (a draft is loaded, `REXL3_DRAFT_VOCAB` is unset/empty, and the target head is at least
/// 5 bits wide); zero otherwise, so a boot that will not quantize the head does not reserve for it.
pub fn qhead_reserve_bytes(has_draft: bool, vocab_env: Option<&str>, head_bits: usize) -> u64 {
    if has_draft && qhead_auto_bits(vocab_env, head_bits, QHEAD_MIN_POST_KV_FREE_BYTES).is_some() {
        QHEAD_MIN_POST_KV_FREE_BYTES
    } else {
        0
    }
}

/// Window-sized snapshots that `on`/`auto` carve: two, the least a cache is.
pub const PREFIX_AUTO_SNAPSHOTS: usize = 2;
/// Device memory kept free beside the prefix arena at boot, over the server's floor.
pub const PREFIX_MARGIN_BYTES: u64 = 8 << 30;
/// Under this many tokens of reach the cache is not worth its arena: off.
pub const PREFIX_MIN_REACH: usize = 4096;

/// The family's cut policy (the interactive policy sized for a long-tokenizer loop, as Inkling-2-Mini's).
pub const CUT_POLICY: CutPolicy = CutPolicy { min_cut: 64, tail: 32, ghost_min_gain: 256, min_gap: 64 };

/// What the operator asked of the KV cache's element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvAsk {
    /// Prefer BF16; fall back to Q4 when BF16 does not fit the room left.
    Auto,
    /// The same fallback, stated explicitly (`--kv-dtype bf16`).
    Bf16,
    /// Q4 records (the 262K working point on a 24 GB card).
    Q4,
}

/// [`KV_DTYPE_ENV`] parsed: `None`/empty/`auto` -> [`KvAsk::Auto`]; `bf16`/`fp16`/`f16`/`half` -> [`KvAsk::Bf16`];
/// `q4`/`int4` -> [`KvAsk::Q4`]; anything else refused by name.
pub fn kv_ask_from(v: Option<&str>) -> Result<KvAsk, String> {
    let norm = |s: &str| s.trim().to_ascii_lowercase();
    match v.map(norm).as_deref() {
        None | Some("") | Some("auto") => Ok(KvAsk::Auto),
        Some("bf16" | "fp16" | "f16" | "half") => Ok(KvAsk::Bf16),
        Some("q4" | "int4") => Ok(KvAsk::Q4),
        Some(other) => Err(format!(
            "{KV_DTYPE_ENV}={other:?}: muse_glimmer serves a bf16 (the default) or q4 KV cache; the values are auto, bf16, q4"
        )),
    }
}

fn kv_name(mode: KvMode) -> &'static str {
    match mode {
        KvMode::Bf16 => "bf16",
        KvMode::Q4 => "q4",
    }
}

/// The state + scratch bytes a boot of `slots` slots at `max_ctx` tokens and `max_rows` rows allocates in `kv_mode` (the
/// bytes the KV-mode choice compares against the room left after the weights and the draft).
pub fn state_scratch_bytes(cfg: &MuseGlimmerConfig, slots: usize, max_ctx: usize, kv_mode: KvMode, max_rows: usize) -> u64 {
    State::planned_bytes(cfg, slots, max_ctx, kv_mode).saturating_add(Scratch::planned_bytes(cfg, max_rows))
}

/// The state + scratch bytes of a prefill-capable boot: `decode_rows` decode/verify rows and a prefill chunk of
/// `prefill_chunk` rows (exactly what [`Scratch::alloc_with_prefill`] allocates, priced by
/// [`Scratch::planned_bytes_with_prefill`]).
pub fn state_scratch_bytes_with_prefill(
    cfg: &MuseGlimmerConfig,
    slots: usize,
    max_ctx: usize,
    kv_mode: KvMode,
    decode_rows: usize,
    prefill_chunk: usize,
) -> u64 {
    State::planned_bytes(cfg, slots, max_ctx, kv_mode).saturating_add(Scratch::planned_bytes_with_prefill(
        cfg,
        decode_rows,
        prefill_chunk,
    ))
}

/// Choose the KV mode for `room` bytes of free device memory (after the weights, the draft and the floor):
///
/// * [`KvAsk::Q4`]: Q4 if it fits, else an error naming the shortfall;
/// * [`KvAsk::Auto`] / [`KvAsk::Bf16`]: BF16 when the state + scratch fit the room, else Q4 when it fits, else an error naming
///   both modes' costs and the room.
pub fn kv_mode_from_ask(
    cfg: &MuseGlimmerConfig,
    slots: usize,
    max_ctx: usize,
    max_rows: usize,
    ask: KvAsk,
    room: u64,
) -> Result<(KvMode, &'static str), ModelError> {
    let need = |mode: KvMode| state_scratch_bytes(cfg, slots, max_ctx, mode, max_rows);
    kv_mode_choose(slots, max_ctx, max_rows, ask, room, need)
}

/// [`kv_mode_from_ask`] pricing the actual prefill-capable scratch ([`state_scratch_bytes_with_prefill`]): `decode_rows`
/// decode/verify rows and a `prefill_chunk`-row prefill slab.
#[allow(clippy::too_many_arguments)]
pub fn kv_mode_from_ask_with_prefill(
    cfg: &MuseGlimmerConfig,
    slots: usize,
    max_ctx: usize,
    decode_rows: usize,
    prefill_chunk: usize,
    ask: KvAsk,
    room: u64,
) -> Result<(KvMode, &'static str), ModelError> {
    let need = |mode: KvMode| state_scratch_bytes_with_prefill(cfg, slots, max_ctx, mode, decode_rows, prefill_chunk);
    kv_mode_choose(slots, max_ctx, decode_rows, ask, room, need)
}

fn kv_mode_choose(
    slots: usize,
    max_ctx: usize,
    max_rows: usize,
    ask: KvAsk,
    room: u64,
    need: impl Fn(KvMode) -> u64,
) -> Result<(KvMode, &'static str), ModelError> {
    let (bf16, q4) = (need(KvMode::Bf16), need(KvMode::Q4));
    let refuse = || {
        ModelError::Config(format!(
            "muse_glimmer: {slots} slot(s) of {max_ctx} tokens need {bf16} bytes of state and scratch with bf16 KV and {q4} \
             with q4 KV, only {room} bytes are left on this device at {max_rows} rows (try --kv-dtype q4, fewer slots or a \
             shorter --max-model-len)"
        ))
    };
    match ask {
        KvAsk::Q4 => {
            if q4 <= room {
                Ok((KvMode::Q4, KV_DTYPE_ENV))
            } else {
                Err(refuse())
            }
        }
        KvAsk::Bf16 | KvAsk::Auto => {
            if bf16 <= room {
                Ok((KvMode::Bf16, "bf16"))
            } else if q4 <= room {
                let source = if ask == KvAsk::Bf16 {
                    "bf16 asked, q4 fallback: bf16 does not fit"
                } else {
                    "auto: bf16 does not fit, q4 chosen"
                };
                Ok((KvMode::Q4, source))
            } else {
                Err(refuse())
            }
        }
    }
}

/// Candidate prefill chunk sizes for a requested `requested` chunk, widest first: the request clamped to
/// [`PREFILL_CHUNK_CAP`] (`4608`), then `2304` (`CAP / 2`), `2048` (the 24 GB RTX 4090 ceiling), `512` and [`MAX_ROWS`]
/// (`128`) only when they are smaller than the request. The widest entry that fits the boot's free memory wins.
pub fn prefill_chunk_ladder(requested: usize) -> Vec<usize> {
    let req = requested.clamp(1, PREFILL_CHUNK_CAP);
    let mut out = vec![req];
    for step in [PREFILL_CHUNK_CAP, PREFILL_CHUNK_CAP / 2, 2048, 512, MAX_ROWS] {
        if step < req && !out.contains(&step) {
            out.push(step);
        }
    }
    out
}

/// Pick the widest prefill chunk from `ladder` whose state + prefill scratch at its `(pass_rows, max_rows)` fit `limit`
/// bytes in a KV mode `ask` accepts (BF16 or Q4 for `Auto`/`Bf16`, Q4 only for `Q4`): `(chunk, pass_rows, max_rows)`.
/// Falls back to the narrowest candidate when none fit, so the KV-mode refusal names the shortfall.
pub fn pick_prefill_chunk(
    cfg: &MuseGlimmerConfig,
    slots: usize,
    max_ctx: usize,
    window_rows: usize,
    ladder: &[usize],
    ask: KvAsk,
    limit: u64,
) -> (usize, usize, usize) {
    let rows_for = |chunk: usize| {
        let pass_rows = chunk.max(window_rows).clamp(1, PREFILL_CHUNK_CAP);
        let max_rows = pass_rows.clamp(1, MAX_ROWS);
        (pass_rows, max_rows)
    };
    let fits = |chunk: usize, mode: KvMode| {
        let (_, max_rows) = rows_for(chunk);
        state_scratch_bytes_with_prefill(cfg, slots, max_ctx, mode, max_rows, chunk) <= limit
    };
    for &chunk in ladder {
        let ok = match ask {
            KvAsk::Q4 => fits(chunk, KvMode::Q4),
            KvAsk::Bf16 | KvAsk::Auto => fits(chunk, KvMode::Bf16) || fits(chunk, KvMode::Q4),
        };
        if ok {
            let (pass_rows, max_rows) = rows_for(chunk);
            return (chunk, pass_rows, max_rows);
        }
    }
    let chunk = *ladder.last().unwrap_or(&MAX_ROWS);
    let (pass_rows, max_rows) = rows_for(chunk);
    (chunk, pass_rows, max_rows)
}

/// The non-weight residency a boot needs: the per-slot state, the activation scratch, the draft's context ring per slot (when
/// drafting) and the prefix-cache arena.
pub fn plan_residency_bytes(
    cfg: &MuseGlimmerConfig,
    slots: usize,
    max_ctx: usize,
    kv_mode: KvMode,
    max_rows: usize,
    with_draft: bool,
    prefix_bytes: u64,
) -> u64 {
    let draft = if with_draft { slots as u64 * DRAFTER_STATE_BYTES_PER_SLOT } else { 0 };
    state_scratch_bytes(cfg, slots, max_ctx, kv_mode, max_rows).saturating_add(draft).saturating_add(prefix_bytes)
}

/// Snapshot slots that fit `mib` MiB when each slot is `snap_bytes` (0 when a slot does not fit at all).
pub fn prefix_slots(mib: u64, snap_bytes: u64) -> usize {
    if snap_bytes == 0 {
        return 0;
    }
    ((mib << 20) / snap_bytes) as usize
}

/// What the operator asked of the prefix cache: nothing (`off`, or `--prefix-cache-mib 0`), window-sized snapshots (`on` and
/// `auto`, sized here from the memory left at boot), or an explicit size in MiB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixAsk {
    Window,
    Mib(u64),
}

pub(crate) fn prefix_request(o: &ServeOptions) -> Option<PrefixAsk> {
    match o.prefix_cache {
        PrefixCacheOption::Off | PrefixCacheOption::Mib(0) => None,
        PrefixCacheOption::On | PrefixCacheOption::Auto => Some(PrefixAsk::Window),
        PrefixCacheOption::Mib(m) => Some(PrefixAsk::Mib(m)),
    }
}

/// The prefix cache's shape: `(snapshot slots, cap tokens, arena bytes)`, or `None` when no cache is asked for or none fits.
/// `free` is the memory the boot may still spend (planning free less the floor), measured after the weights, the draft and the
/// state. `Window` (`on`, `auto`): two snapshots whose cap is the window (whole pages); when two do not fit `free` less
/// `margin` the cap halves until they do, and under [`PREFIX_MIN_REACH`] tokens the cache is off. `Mib(m)`: snapshots of the
/// window's cap that `m` MiB holds; fewer than two or an arena past `free` less the margin is refused by name.
#[allow(clippy::too_many_arguments)]
pub fn prefix_shape(
    ask: Option<PrefixAsk>,
    cfg: &MuseGlimmerConfig,
    kv_mode: KvMode,
    with_draft: bool,
    max_ctx: usize,
    free: Option<u64>,
    margin: u64,
) -> Result<Option<(usize, usize, usize)>, ModelError> {
    let Some(ask) = ask else { return Ok(None) };
    let window_cap = (max_ctx.min(PREFIX_CAP_TOKENS) / PAGE_TOKENS) * PAGE_TOKENS;
    if window_cap == 0 {
        return Ok(None);
    }
    let room = free.map(|f| f.saturating_sub(margin));
    match ask {
        PrefixAsk::Mib(mib) => {
            let snap = prefix_snapshot_bytes(cfg, kv_mode, window_cap, with_draft);
            let slots = prefix_slots(mib, snap);
            if slots < 2 {
                return Err(ModelError::Config(format!(
                    "the prefix cache: {mib} MiB holds {slots} snapshot(s) of {snap} bytes ({window_cap} tokens, the window); two are the least a cache is (raise the size, or use --prefix-cache auto)"
                )));
            }
            let bytes = slots as u64 * snap;
            if let Some(r) = room {
                if bytes > r {
                    return Err(ModelError::Config(format!(
                        "the prefix cache: {slots} snapshots of {snap} bytes ({bytes} bytes) do not fit the {r} bytes this boot has left beside its margin (use --prefix-cache auto)"
                    )));
                }
            }
            Ok(Some((slots, window_cap, bytes as usize)))
        }
        PrefixAsk::Window => {
            let mut cap = window_cap;
            loop {
                let snap = prefix_snapshot_bytes(cfg, kv_mode, cap, with_draft);
                let bytes = PREFIX_AUTO_SNAPSHOTS as u64 * snap;
                if room.is_none_or(|r| bytes <= r) {
                    return Ok(Some((PREFIX_AUTO_SNAPSHOTS, cap, bytes as usize)));
                }
                cap = (cap / 2 / PAGE_TOKENS) * PAGE_TOKENS;
                if cap < PREFIX_MIN_REACH {
                    eprintln!(
                        "rexl3 event=muse_glimmer_prefix_plan entries=0 reason=\"two snapshots of {PREFIX_MIN_REACH} tokens do not fit the memory left\""
                    );
                    return Ok(None);
                }
            }
        }
    }
}

/// The boot marker for the prefix cache: the snapshots the arena holds, its reach in tokens and its bytes.
pub fn prefix_plan_line(entries: usize, cap_tokens: usize, bytes: usize) -> String {
    format!("rexl3 event=muse_glimmer_prefix_plan entries={entries} cap_tokens={cap_tokens} bytes={bytes}")
}

/// The same marker for a cache that did not engage: `entries=0` and why.
pub fn prefix_plan_off_line(reason: &str) -> String {
    format!("rexl3 event=muse_glimmer_prefix_plan entries=0 reason=\"{reason}\"")
}

/// The drafter a run uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftSource {
    /// The DFlash-2 draft (`--draft DIR`, `super::dflash2`), proposed by the backend.
    Dflash2,
    /// The copy drafter alone (no model compute).
    Copy,
    /// No drafting: every round is one serial row per sequence.
    Serial,
}

/// Which drafter a run uses: DFlash-2 when the draft pack is loaded and `--spec` allows the MTP slot, else the copy drafter
/// when `--spec` allows it, else serial.
pub fn draft_source(drafting: bool, spec: SpecMode, has_dflash: bool) -> DraftSource {
    if !drafting {
        DraftSource::Serial
    } else if has_dflash && spec.uses_mtp() {
        DraftSource::Dflash2
    } else if spec.uses_copy() {
        DraftSource::Copy
    } else {
        DraftSource::Serial
    }
}

/// The spec round's cost model: the verify step by rows plus its depth term, and the DFlash-2 draft (no depth term).
pub fn round_cost() -> RoundCost {
    let verify: Vec<(usize, usize, f64)> = STEP_MS.iter().map(|&(rows, ms)| (1, rows, ms)).collect();
    // the tree table, measured with graphed tree windows: one stream to 64 rows (63 nodes + anchor), two streams to 32
    // (15 nodes a stream), four and eight streams to 32 (7 nodes a stream at 4). `RoundCost::tree_window_rows` reads these
    // per-stream lines, so C=1 may plan up to 63 nodes and multi-stream windows cap at 32 rows total.
    let mut tree: Vec<(usize, usize, f64)> = Vec::new();
    for &(rows, ms) in TREE_STEP_MS {
        tree.push((1, rows, ms));
    }
    for &(rows, ms) in TREE_STEP_MS_WIDE_2 {
        tree.push((2, rows, ms));
    }
    for &(rows, ms) in TREE_STEP_MS_WIDE_4 {
        tree.push((4, rows, ms));
        tree.push((8, rows, ms));
    }
    let head: Vec<(usize, f64)> = (1..=MAX_DRAFTS).map(|k| (k, DRAFT_MS_PER_PICK * k as f64)).collect();
    let draft = DraftCost::new(vec![(1, DRAFT_BASE_MS)], head, 0.0)
        .with_depth(DFLASH2_DRAFT_MS_PER_KV_TOKEN, ROW_MS_PER_KV_TOKEN)
        .expect("finite, non-negative depth rates");
    RoundCost {
        verify: StepCost::from_grid(verify),
        tree_verify: Some(StepCost::from_grid(tree)),
        draft: Some(draft),
        kv_ms_per_token: VERIFY_MS_PER_KV_TOKEN,
        kv_pass_ms_per_token: 0.0,
        fixed_ms: 0.0,
    }
}

/// Probe, bind, upload and assemble the live CUDA serving engine for a Muse-Glimmer-1.5-30B pack.
pub fn build_engine(o: &ServeOptions) -> Result<Engine<MuseGlimmerBackend>, ModelError> {
    let dir = &o.model_dir;
    let cfg = MuseGlimmerConfig::from_dir(dir).map_err(ModelError::Config)?;
    let shards = inventory::read_main(dir).map_err(ModelError::Config)?;
    inventory::check_main_shards(&cfg, &shards).map_err(|errs| ModelError::Config(errs.join("; ")))?;

    let slots = o.slots.max(1);
    let max_ctx = o.max_model_len.max(1);
    if max_ctx > cfg.max_position_embeddings {
        return Err(ModelError::Config(format!(
            "--max-model-len {max_ctx} is past the model's max_position_embeddings {}",
            cfg.max_position_embeddings
        )));
    }
    if o.window_rows == 0 || o.window_rows > MAX_ROWS {
        return Err(ModelError::Config(format!(
            "--window-rows {}: muse_glimmer verifies windows of at most {MAX_ROWS} rows",
            o.window_rows
        )));
    }
    crate::plan::refuse_kv_tokens_fixed(
        o.kv_tokens,
        "Muse-Glimmer",
        &format!("one whole window per slot (--slots {slots} x --max-model-len {max_ctx})"),
    )
    .map_err(ModelError::Config)?;
    // `REXL3_PREFILL_CHUNK=<n>` overrides the CLI request (clamped to the cap). The effective cap is 4,608 rows on a
    // large-RAM host (128 GB DGX Spark, >= 40 GiB planning free) and 2,048 rows otherwise, so a 24 GB RTX 4090 keeps its
    // proven 2,048 chunk and never reserves the +3 GiB of 4,608-row scratch.
    let cli_chunk =
        std::env::var("REXL3_PREFILL_CHUNK").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(o.prefill_chunk);
    // The server's default `--prefill-chunk 4096` maps to the full 4608-row cap here (the shared `check_options` cap is
    // 4096); an explicit other request (or REXL3_PREFILL_CHUNK) is honoured as given, clamped to the cap.
    let requested_chunk = if cli_chunk == 4096 { PREFILL_CHUNK_CAP } else { cli_chunk.clamp(1, PREFILL_CHUNK_CAP) };
    // The widest pass the draft load sizes its window buffers for: the legacy 2,048-row prefill pass or a verify window.
    let requested_pass_rows = requested_chunk.min(2048).max(o.window_rows).clamp(1, 2048);

    // Programmatic dependent launch on Blackwell (`sm_120+`, the GB10 `sm_121`): full mask on those devices, off
    // elsewhere, with the registered `REXL3_GLM_PDL` (`0..=7`) override. Timing only, never a bit.
    // `pdl.cuh` also honors `REXL3_GLM_PDL=0` as an explicit override; no new environment variable is introduced.
    let pdl = pdl_mask_for_env(std::env::var("REXL3_GLM_PDL").ok().as_deref(), gb_cuda::rt::compute_capability());
    if let Err(e) = gb_cuda::exl3_linear::set_pdl_mask(pdl) {
        eprintln!("muse_glimmer: pdl mask {pdl} not set ({e:?}); launches stay serial");
    } else if pdl != 0 {
        eprintln!("rexl3 event=pdl family=muse_glimmer mask={pdl}");
    }

    // `--draft DIR`: the DFlash-2 draft (`--spec copy` and `none` load neither: `serve::draft_dir_for`).
    let draft_dir = crate::serve::draft_dir_for(o.spec, o.draft_dir.clone()).filter(|_| o.drafting && o.spec.uses_mtp());
    let draft_pack = draft_dir.as_deref().map(|d| dflash2::check(d, &cfg)).transpose()?;

    // The target pack: open it, bind its weights against the config's recipe.
    let pack = crate::pack::Pack::open(dir).map_err(|e| ModelError::Config(format!("{}: {e}", dir.display())))?;
    let weights = MuseGlimmerWeights::load(&pack, &cfg, |done, total| {
        if done == total || done % 13 == 0 {
            eprintln!("rexl3 event=weight_load family=muse_glimmer components={done}/{total}");
        }
    })?;
    let mut weight_bytes = weights.bytes as u64;
    let head_bits = weights.lm_head.bits;

    // The vision tower (when the pack carries its 809 BF16 tensors and the server asked for images): load it beside the
    // target weights and allocate its scratch, so the memory model, the KV-mode choice and the prefix arena all plan with
    // the tower's 3.58 GiB + scratch already spent. `--no-vision` or a text-only pack loads nothing.
    let mut vision_tower: Option<MuseGlimmerVisionTower> = None;
    let mut vision_tokens = 0usize;
    if o.vision.is_some() && cfg.vision.is_some() && inventory::pack_has_vision(&shards) {
        let vcfg = cfg.vision.as_ref().expect("checked");
        let cap = vision::image_token_cap(&cfg, o.max_image_tokens);
        let max_patches = cap * vision::PATCHES_PER_TOKEN;
        let t0 = std::time::Instant::now();
        let vw = MuseGlimmerVisionWeights::load(&pack, vcfg, |done, total| {
            if done == total || done % 10 == 0 {
                eprintln!("rexl3 event=weight_load family=muse_glimmer_vision components={done}/{total}");
            }
        })?;
        let weights_gib = vw.bytes as f64 / (1u64 << 30) as f64;
        let scratch_gib = vision::scratch_bytes(max_patches) as f64 / (1u64 << 30) as f64;
        let tower = MuseGlimmerVisionTower::new(vw, vcfg, max_patches)?;
        weight_bytes = weight_bytes.saturating_add(tower.weights.bytes as u64).saturating_add(vision::scratch_bytes(max_patches));
        vision_tokens = cap;
        boot::fact("vision_tower", "vision_muse_glimmer".to_string());
        boot::fact("vision_max_tokens", cap.to_string());
        eprintln!(
            "rexl3 event=muse_vision_loaded weights_gib={:.2} scratch_gib={:.2} max_tokens={} ms={:.1}",
            weights_gib,
            scratch_gib,
            cap,
            t0.elapsed().as_secs_f64() * 1e3
        );
        vision_tower = Some(tower);
    }

    // The DFlash-2 draft loads beside the target weights, before the plan (which reads what memory is left after it).
    let loaded_draft = match (&draft_pack, &draft_dir) {
        (Some(p), Some(d)) => {
            let loaded = dflash2::load(p, &cfg, head_bits, slots, requested_pass_rows)?;
            eprintln!(
                "rexl3 event=dflash2_draft family=muse_glimmer dir={} form={} fingerprint={} declared_bytes={} mem_available_fell={} geometry={}",
                d.display(),
                loaded.form,
                loaded.fingerprint,
                loaded.declared_bytes,
                loaded.total_bytes,
                dflash2::GEOM.name
            );
            weight_bytes = weight_bytes.saturating_add(loaded.total_bytes);
            Some(loaded)
        }
        _ => None,
    };

    // What this boot may still spend on state, scratch and the prefix arena.
    let (cuda_free, _) = gb_cuda::rt::mem_info().map_err(ModelError::Cuda)?;
    let host = crate::hostmem::MemInfo::read();
    let integrated = gb_cuda::rt::device_is_integrated();
    let floor_bytes = crate::serve::floor_bytes_for_device(o.floor_bytes, integrated);
    let planning_free = crate::hostmem::planning_free_on(cuda_free as u64, host.as_ref(), integrated);
    let room = planning_free.saturating_sub(floor_bytes);
    eprintln!("{}", crate::hostmem::memory_view_line_on(cuda_free as u64, host.as_ref(), floor_bytes, integrated));

    let ask = kv_ask_from(std::env::var(KV_DTYPE_ENV).ok().as_deref()).map_err(ModelError::Config)?;
    // Prefill chunk ladder: the requested chunk (`4096` clamps to `2048`), then `1024`, `512` and `MAX_ROWS` (`128`) when
    // VRAM is tighter. A boot whose automatic Q4 draft head can engage reserves its post-KV headroom (only when a draft is
    // loaded, `REXL3_DRAFT_VOCAB` is unset/empty, and the target head is >= 5 bits), so a 24 GB RTX 4090 at 262K Q4 KV
    // takes `2048` when the state + scratch leave that room, else falls back to `1024`, `512` (or `128`).
    let effective_cap = if planning_free >= (40u64 << 30) { PREFILL_CHUNK_CAP } else { 2048.min(PREFILL_CHUNK_CAP) };
    let requested_for_ladder = requested_chunk.min(effective_cap);
    let ladder = prefill_chunk_ladder(requested_for_ladder);
    let vocab_env = std::env::var("REXL3_DRAFT_VOCAB").ok();
    let reserve = qhead_reserve_bytes(loaded_draft.is_some(), vocab_env.as_deref(), head_bits);
    let limit = room.min(planning_free.saturating_sub(reserve));
    let (prefill_chunk, _pass_rows, max_rows) = pick_prefill_chunk(&cfg, slots, max_ctx, o.window_rows, &ladder, ask, limit);
    let (kv_mode, kv_source) = kv_mode_from_ask_with_prefill(&cfg, slots, max_ctx, max_rows, prefill_chunk, ask, room)?;
    eprintln!("rexl3 event=kv_dtype family=muse_glimmer kv={} source={kv_source:?}", kv_name(kv_mode));
    let kv_dtype = kv_mode.to_kv_dtype();

    let scratch = Scratch::alloc_with_prefill(&cfg, max_rows, prefill_chunk)?;
    let state = State::alloc(&cfg, slots, max_ctx, kv_mode)?;
    let state_bytes = state.total_bytes;
    let scratch_bytes = scratch.total_bytes;
    let mut model = MuseGlimmerModel::new(cfg.clone(), weights, state, scratch)?;
    if let Some(d) = loaded_draft {
        model.enable_dflash(d.draft)?;
        // Restricted draft head (`REXL3_DRAFT_VOCAB`): default is FULL vocabulary for Muse-Glimmer because its o200k
        // tokenizer places common technical words across IDs 0..195K (A/B showed restricted subsets hurt acceptance on prose);
        // honor an explicit `REXL3_DRAFT_VOCAB` override when the operator asks for one.
        if let Ok(raw) = std::env::var("REXL3_DRAFT_VOCAB") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let dv = crate::costs::DraftVocab::parse(trimmed)?;
                let ranges_and_min: Option<(Vec<(usize, usize)>, Option<f32>)> = match &dv {
                    crate::costs::DraftVocab::Full => None,
                    crate::costs::DraftVocab::Tf => Some((dflash2::DEFAULT_DRAFT_VOCAB.to_vec(), None)),
                    crate::costs::DraftVocab::Auto => Some((dflash2::DEFAULT_DRAFT_VOCAB.to_vec(), Some(0.95))),
                    crate::costs::DraftVocab::Ranges(v) => Some((v.clone(), None)),
                };
                if let Some((ranges, adaptive_min)) = ranges_and_min {
                    let (cf_sub, _) = gb_cuda::rt::mem_info().map_err(ModelError::Cuda)?;
                    let h_sub = crate::hostmem::MemInfo::read();
                    let sub_room =
                        crate::hostmem::planning_free_on(cf_sub as u64, h_sub.as_ref(), integrated).saturating_sub(floor_bytes);
                    if sub_room > (384 << 20) {
                        match model.restrict_dflash_vocab(&ranges, adaptive_min) {
                            Ok(bytes) => {
                                weight_bytes = weight_bytes.saturating_add(bytes as u64);
                                eprintln!(
                                    "rexl3 event=dflash2_vocab family=muse_glimmer mode={dv:?} extra_mib={:.1} adaptive_min={adaptive_min:?}",
                                    bytes as f64 / 1_048_576.0
                                );
                            }
                            Err(e) => eprintln!("rexl3 level=warn event=dflash2_vocab_skipped family=muse_glimmer reason={e:?}"),
                        }
                    }
                }
            }
        }
        // Draft-only Hadamard-space Q4 `lm_head` is quantized below, AFTER the KV cache, scratch and prefix arena are
        // allocated, from the free memory that is left.
    }
    // Draft trees (`REXL3_MUSE_TREE=0` turns them off on the same binary; `--no-spec-tree` too): the selector's lattice is
    // captured into the proposals and the trunk verifies the best-first tree in one parallel tree window. Needs the
    // DFlash-2 draft and the 32Q/2KV attention shape.
    let trees = model.has_dflash() && o.spec_tree && muse_tree_from_env(std::env::var("REXL3_MUSE_TREE").ok().as_deref());
    let mut tree_bytes = 0u64;
    if trees {
        tree_bytes = model.enable_trees(max_rows)?;
        if let Some(d) = model.dflash.as_mut() {
            d.draft.enable_lattice()?;
            tree_bytes = tree_bytes.saturating_add(d.draft.lattice_scratch_bytes() as u64);
        }
        eprintln!("rexl3 event=muse_trees family=muse_glimmer enabled=true rows_cap={max_rows} bytes={tree_bytes}");
    } else {
        eprintln!("rexl3 event=muse_trees family=muse_glimmer enabled=false");
    }
    weight_bytes = weight_bytes.saturating_add(tree_bytes);
    boot::fact("spec_tree", trees.to_string());
    // P-4: boot-time pre-warm of the FP8 shape cache for the trunk prefill shapes (no cudaEventSynchronize on the first
    // prompt request), and P-6: resident unpacked FP8 weight shadow (25.16 GiB, zero-loss) when the boot has headroom.
    let prewarm_on = std::env::var("REXL3_FP8_PREWARM")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true);
    if prewarm_on && gb_cuda::exl3_linear::prefill_fp8_ok() {
        let shapes = [
            (cfg.hidden, cfg.intermediate),
            (cfg.intermediate, cfg.hidden),
            (cfg.hidden, cfg.q_dim()),
            (cfg.q_dim(), cfg.hidden),
            (cfg.hidden, cfg.kv_dim()),
        ];
        let t0 = std::time::Instant::now();
        match gb_cuda::rt::Stream::new() {
            Ok(st_pw) => match gb_cuda::exl3_linear::prefill_fp8_prewarm(&shapes, &st_pw) {
                Ok(()) => eprintln!(
                    "rexl3 event=exl3_fp8_prewarm family=muse_glimmer n={} ms={:.1}",
                    shapes.len() * 5,
                    t0.elapsed().as_secs_f64() * 1e3
                ),
                Err(e) => eprintln!("rexl3 level=warn event=exl3_fp8_prewarm_skipped family=muse_glimmer reason={e:?}"),
            },
            Err(e) => eprintln!("rexl3 level=warn event=exl3_fp8_prewarm_skipped family=muse_glimmer reason={e:?}"),
        }
    }
    let shadow_env = std::env::var("REXL3_PREFILL_SHADOW").unwrap_or_else(|_| "auto".into());
    let shadow_ask = shadow_env.trim().to_ascii_lowercase();
    let shadow_hybrid_open = matches!(shadow_ask.as_str(), "hybrid" | "mix" | "fp8+fp4" | "nvfp4mlp");
    let shadow_nvfp4_open = matches!(shadow_ask.as_str(), "nvfp4" | "fp4");
    let shadow_forced = matches!(shadow_ask.as_str(), "1" | "fp8" | "on" | "true") || shadow_nvfp4_open || shadow_hybrid_open;
    let shadow_requested = shadow_forced || !matches!(shadow_ask.as_str(), "0" | "off" | "false");
    let (cf_sh, _) = gb_cuda::rt::mem_info().map_err(ModelError::Cuda)?;
    let h_sh = crate::hostmem::MemInfo::read();
    let free_sh = crate::hostmem::planning_free_on(cf_sh as u64, h_sh.as_ref(), integrated);
    let shadow_headroom = 40u64 << 30;
    let shadow_ok = shadow_requested
        && (shadow_forced || free_sh >= shadow_headroom)
        && free_sh >= (30u64 << 30)
        && gb_cuda::exl3_linear::prefill_fp8_ok()
        && prefill_chunk >= gb_cuda::exl3_linear::prefill_fp8_min_rows();
    let mut shadow_built = false;
    if shadow_ok && shadow_hybrid_open && gb_cuda::exl3_linear::prefill_nvfp4_ok() && gb_cuda::exl3_linear::prefill_fp8_ok() {
        // Wave 5C: hybrid resident shadow — FP8 (E4M3, zero-loss) for self_attn (q/gate/k/v/o; the KV cache is written
        // from self_attn so 4-bit there corrupts keys/values) + NVFP4 (packed E2M1, swizzled UE4M3 scales) for MLP
        // (gate/up/down, 82.4% of prefill GEMM FLOPs). On any failure the FP8 zero-loss shadow below is used instead.
        let t0 = std::time::Instant::now();
        let st_sh = gb_cuda::rt::Stream::new().map_err(ModelError::Cuda)?;
        let _ = gb_cuda::exl3_linear::prefill_set_mode(2);
        if prewarm_on {
            let attn_shapes = [(cfg.hidden, cfg.q_dim()), (cfg.q_dim(), cfg.hidden), (cfg.hidden, cfg.kv_dim())];
            let mlp_shapes = [(cfg.hidden, cfg.intermediate), (cfg.intermediate, cfg.hidden)];
            let t0a = std::time::Instant::now();
            match gb_cuda::exl3_linear::prefill_fp8_prewarm(&attn_shapes, &st_sh) {
                Ok(()) => eprintln!(
                    "rexl3 event=exl3_fp8_prewarm family=muse_glimmer n={} ms={:.1}",
                    attn_shapes.len() * 5,
                    t0a.elapsed().as_secs_f64() * 1e3
                ),
                Err(e) => eprintln!("rexl3 level=warn event=exl3_fp8_prewarm_skipped family=muse_glimmer reason={e:?}"),
            }
            let t0m = std::time::Instant::now();
            match gb_cuda::exl3_linear::prefill_nvfp4_prewarm(&mlp_shapes, &st_sh) {
                Ok(()) => eprintln!(
                    "rexl3 event=exl3_fp4_prewarm family=muse_glimmer n={} ms={:.1}",
                    mlp_shapes.len() * 5,
                    t0m.elapsed().as_secs_f64() * 1e3
                ),
                Err(e) => eprintln!("rexl3 level=warn event=exl3_fp4_prewarm_skipped family=muse_glimmer reason={e:?}"),
            }
        }
        match model.build_prefill_shadow_hybrid(&st_sh) {
            Ok(bytes) => {
                weight_bytes = weight_bytes.saturating_add(bytes);
                shadow_built = true;
                eprintln!(
                    "rexl3 event=exl3_prefill_shadow family=muse_glimmer mode=hybrid enabled=1 bytes={} gib={:.2} free_before_gib={:.2} ms={:.1}",
                    bytes,
                    bytes as f64 / (1u64 << 30) as f64,
                    free_sh as f64 / (1u64 << 30) as f64,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            Err(e) => {
                let _ = gb_cuda::exl3_linear::prefill_set_mode(0);
                eprintln!("rexl3 level=warn event=exl3_prefill_shadow family=muse_glimmer mode=hybrid enabled=0 reason={e:?}");
            }
        }
    } else if shadow_ok && shadow_hybrid_open {
        eprintln!(
            "rexl3 level=warn event=exl3_prefill_shadow family=muse_glimmer mode=hybrid enabled=0 reason=hybrid_unsupported"
        );
    }
    if shadow_ok && !shadow_built && !shadow_hybrid_open && shadow_nvfp4_open && gb_cuda::exl3_linear::prefill_nvfp4_ok() {
        // Wave 5B: NVFP4 resident shadow (packed E2M1 + swizzled UE4M3 scales, ~14.16 GB decimal). Opt-in until the
        // quality gates are recorded; on any failure the FP8 zero-loss shadow below is used instead.
        let t0 = std::time::Instant::now();
        let st_sh = gb_cuda::rt::Stream::new().map_err(ModelError::Cuda)?;
        let _ = gb_cuda::exl3_linear::prefill_set_mode(1);
        if prewarm_on {
            let shapes = [
                (cfg.hidden, cfg.intermediate),
                (cfg.intermediate, cfg.hidden),
                (cfg.hidden, cfg.q_dim()),
                (cfg.q_dim(), cfg.hidden),
                (cfg.hidden, cfg.kv_dim()),
            ];
            let t0p = std::time::Instant::now();
            match gb_cuda::exl3_linear::prefill_nvfp4_prewarm(&shapes, &st_sh) {
                Ok(()) => eprintln!(
                    "rexl3 event=exl3_fp4_prewarm family=muse_glimmer n={} ms={:.1}",
                    shapes.len() * 5,
                    t0p.elapsed().as_secs_f64() * 1e3
                ),
                Err(e) => eprintln!("rexl3 level=warn event=exl3_fp4_prewarm_skipped family=muse_glimmer reason={e:?}"),
            }
        }
        match model.build_prefill_shadow_nvfp4(&st_sh) {
            Ok(bytes) => {
                weight_bytes = weight_bytes.saturating_add(bytes);
                shadow_built = true;
                eprintln!(
                    "rexl3 event=exl3_prefill_shadow family=muse_glimmer mode=nvfp4 enabled=1 bytes={} gib={:.2} free_before_gib={:.2} ms={:.1}",
                    bytes,
                    bytes as f64 / (1u64 << 30) as f64,
                    free_sh as f64 / (1u64 << 30) as f64,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            Err(e) => {
                let _ = gb_cuda::exl3_linear::prefill_set_mode(0);
                eprintln!("rexl3 level=warn event=exl3_prefill_shadow family=muse_glimmer mode=nvfp4 enabled=0 reason={e:?}");
            }
        }
    } else if shadow_ok && !shadow_hybrid_open && shadow_nvfp4_open {
        eprintln!("rexl3 level=warn event=exl3_prefill_shadow family=muse_glimmer mode=nvfp4 enabled=0 reason=nvfp4_unsupported");
    }
    if shadow_ok && !shadow_built {
        let t0 = std::time::Instant::now();
        let st_sh = gb_cuda::rt::Stream::new().map_err(ModelError::Cuda)?;
        match model.build_prefill_shadow(&st_sh) {
            Ok(bytes) => {
                weight_bytes = weight_bytes.saturating_add(bytes);
                shadow_built = true;
                eprintln!(
                    "rexl3 event=exl3_prefill_shadow family=muse_glimmer mode={} enabled=1 bytes={} gib={:.2} free_before_gib={:.2} ms={:.1}",
                    if shadow_forced { "fp8" } else { "auto" },
                    bytes,
                    bytes as f64 / (1u64 << 30) as f64,
                    free_sh as f64 / (1u64 << 30) as f64,
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            Err(e) => eprintln!(
                "rexl3 level=warn event=exl3_prefill_shadow family=muse_glimmer mode={shadow_ask} enabled=0 reason={e:?}"
            ),
        }
    } else if !shadow_ok {
        eprintln!(
            "rexl3 event=exl3_prefill_shadow family=muse_glimmer mode={} enabled=0 free_gib={:.2}",
            shadow_ask,
            free_sh as f64 / (1u64 << 30) as f64
        );
    }

    let has_draft = model.has_dflash();
    let mut backend = MuseGlimmerBackend::new(model, prefill_chunk);

    let vision_mem_opts = vision_tower.as_ref().map(|_| VisionOptions {
        max_image_tokens: vision_tokens,
        max_images_per_request: VisionOptions::SERVER_DEFAULT.max_images_per_request,
    });
    // Feature-buffer budget of the images in flight (zero without the tower): held back from the prefix arena and counted
    // in the admission, so the cache can never starve image features.
    let features_reserve =
        vision_mem_opts.map(|v| v.concurrent_images(slots) * vision::feature_bytes(v.max_image_tokens)).unwrap_or(0);
    // The prefix arena is sized from what this boot has left once the weights, the draft, the state and the scratch are
    // allocated, less any auto-Q4-draft-head reserve so the arena cannot starve the draft `lm_head` on a 24 GB GPU.
    let (cuda_free2, _) = gb_cuda::rt::mem_info().map_err(ModelError::Cuda)?;
    let host2 = crate::hostmem::MemInfo::read();
    let free = Some(crate::hostmem::planning_free_on(cuda_free2 as u64, host2.as_ref(), integrated))
        .map(|f| f.saturating_sub(floor_bytes).saturating_sub(reserve).saturating_sub(features_reserve));
    let prefix = prefix_shape(prefix_request(o), &cfg, kv_mode, has_draft, max_ctx, free, PREFIX_MARGIN_BYTES)?;
    let arena_bytes = prefix.map_or(0, |(_, _, b)| b as u64);
    if let Some((snap_slots, cap, bytes)) = prefix {
        backend = backend.with_prefix_cache(&cfg, snap_slots, cap).map_err(ModelError::Config)?;
        eprintln!("{}", prefix_plan_line(snap_slots, cap, bytes));
        boot::fact("prefix_cache_entries", snap_slots.to_string());
    } else if prefix_request(o).is_none() {
        eprintln!("{}", prefix_plan_off_line("off"));
    }

    // Draft-only Hadamard-space Q4 `lm_head`: engage automatically on hosts with at least 1.5 GiB still free AFTER the KV
    // cache, scratch and prefix arena are allocated (the 121 GiB GB10 and a 24 GB RTX 4090 at 262K Q4 KV), and only when
    // the operator has not asked for a restricted draft vocab. The target's 6-bit verification head is untouched; the
    // draft's top-16 candidates come from a coalesced Q4 copy of the already-Hadamard-rotated head (about 755 MiB,
    // `1,140 -> 765 us` per round at `906.8 GB/s` on `sm_89`).
    if backend.model.dflash.is_some() {
        let (cf_q, _) = gb_cuda::rt::mem_info().map_err(ModelError::Cuda)?;
        let h_q = crate::hostmem::MemInfo::read();
        let free_q = crate::hostmem::planning_free_on(cf_q as u64, h_q.as_ref(), integrated);
        let vocab_env = std::env::var("REXL3_DRAFT_VOCAB").ok();
        let head_ov = draft_head_bits_override(std::env::var("REXL3_DRAFT_HEAD_BITS").ok().as_deref());
        if let Some(default_bits) = qhead_auto_bits(vocab_env.as_deref(), head_bits, free_q) {
            let bits = head_ov.unwrap_or(default_bits);
            let t0 = std::time::Instant::now();
            let st_q = gb_cuda::rt::Stream::new().map_err(ModelError::Cuda)?;
            let MuseGlimmerModel { dflash, weights, .. } = &mut backend.model;
            let head = &weights.lm_head;
            let res = match dflash.as_mut() {
                Some(d) => d.quantize_head(head, bits, &st_q),
                None => unreachable!(),
            };
            match res {
                Ok(bytes) => {
                    weight_bytes = weight_bytes.saturating_add(bytes as u64);
                    eprintln!(
                        "rexl3 event=dflash2_qhead family=muse_glimmer bits={bits} bytes={bytes} mib={:.1} ms={:.1}",
                        bytes as f64 / 1_048_576.0,
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
                Err(e) => eprintln!("rexl3 level=warn event=dflash2_qhead_skipped family=muse_glimmer reason={e:?}"),
            }
        }
    }

    // Memory profile and admission: the per-slot context is clamped to `max_ctx`, so a long request never overruns into the
    // next slot's state (each slot owns its own pages and rings).
    let mem_opts = crate::memory::MemoryOptions {
        window_rows: o.window_rows,
        prefill_rows: prefill_chunk,
        max_context: max_ctx,
        mtp: has_draft,
        vision: vision_mem_opts,
        trees: false,
    };
    let profile = memory_profile_for_pack(&cfg, kv_dtype, &mem_opts, ACTIVATION_RESERVE, vision_tower.is_some())
        .map_err(|e| ModelError::Config(e.to_string()))?;
    let mm = ModelMemory::from_profile(&profile, weight_bytes, scratch_bytes);
    let draft_slots_bytes = if has_draft { slots as u64 * DRAFTER_STATE_BYTES_PER_SLOT } else { 0 };
    let extra = arena_bytes.saturating_add(draft_slots_bytes).saturating_add(features_reserve);
    let allocatable =
        weight_bytes.saturating_add(state_bytes).saturating_add(scratch_bytes).saturating_add(extra).saturating_add(floor_bytes);
    let admission = Admission::new(allocatable, floor_bytes, mm, slots)
        .map_err(|e| ModelError::Config(e.to_string()))?
        .with_max_context(max_ctx as u64)
        .with_kv_tokens((slots.saturating_mul(max_ctx)) as u64);

    let source = if has_draft { DraftSource::Dflash2 } else { draft_source(o.drafting, o.spec, false) };
    let drafting = source != DraftSource::Serial;
    let make: Box<dyn Fn() -> Box<dyn Drafter>> = if source == DraftSource::Copy {
        Box::new(|| Box::new(CopyDrafter::new(8, MAX_DRAFTS)) as Box<dyn Drafter>)
    } else {
        Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>)
    };
    // Full `k = MAX_DRAFTS` (15) verification by default: on the memory-bandwidth-bound GB10 the verify step is nearly flat in
    // rows (69.0 ms at 1 row, 75.5 ms at 16), so `Plan`'s pre-draft trim (C1 15 -> 9.7 drafts) costs acceptance without saving
    // latency (measured: B+tree 3.46 -> 4.21 tok/r, PyCode 3.14 -> 3.90 tok/r under `Legacy`). `REXL3_SPEC_BUDGET` still
    // overrides (`legacy`, `curve`, `plan`, `margin`, `scored`).
    let policy = crate::costs::budget_policy_from_env(BudgetPolicy::Legacy)?;
    eprintln!(
        "rexl3 event=spec_budget family=muse_glimmer policy={} drafter={}",
        format!("{policy:?}").to_lowercase(),
        match source {
            DraftSource::Dflash2 => "dflash2",
            DraftSource::Copy => "copy",
            DraftSource::Serial => "serial",
        }
    );
    let pools = Pools::hand_derived("muse_glimmer own boot plan, no MemoryPlan yet", gb_sched::KvPoolSpec::unsized_(), admission);
    let engine = gb_engine::EngineBuilder::new(
        backend,
        pools,
        EngineConfig { max_rows, max_drafts: MAX_DRAFTS, cost: CostModel::from_table(STEP_MS.to_vec()), drafting },
        make,
    )
    .build()
    .with_budget(policy, round_cost());
    let mut engine = engine;
    if trees {
        let mut tree = crate::costs::tree_config_from_env()?;
        tree.fill_cap = env_bool_default("REXL3_TREE_FILL_CAP", true);
        tree.fill_cap_rows = [
            env_usize_default("REXL3_TREE_C1_ROWS", DEFAULT_TREE_FILL_C1_ROWS),
            env_usize_default("REXL3_TREE_C2_ROWS", DEFAULT_TREE_FILL_C2_ROWS),
            env_usize_default("REXL3_TREE_C3_ROWS", DEFAULT_TREE_FILL_C3_ROWS),
            env_usize_default("REXL3_TREE_C4_ROWS", DEFAULT_TREE_FILL_C4_ROWS),
        ];
        boot::fact("spec_tree_fill_cap", tree.fill_cap.to_string());
        boot::fact("spec_tree_c1_rows", tree.fill_cap_rows[0].to_string());
        boot::fact("spec_tree_c2_rows", tree.fill_cap_rows[1].to_string());
        boot::fact("spec_tree_c4_rows", tree.fill_cap_rows[3].to_string());
        boot::fact("spec_tree_nodes", tree.max_nodes.to_string());
        boot::fact("spec_tree_branch", tree.policy.branch.to_string());
        boot::fact("spec_tree_copy", tree.copy_min_match.to_string());
        engine = engine.with_trees(tree);
    }

    boot::fact("kv_dtype", kv_name(kv_mode).to_string());
    boot::fact("slots", slots.to_string());
    boot::fact("max_model_len", max_ctx.to_string());
    boot::fact("kv_tokens", slots.saturating_mul(max_ctx).to_string());
    boot::fact(
        "drafter",
        match source {
            DraftSource::Dflash2 => "dflash2",
            DraftSource::Copy => "copy",
            DraftSource::Serial => "serial",
        },
    );
    boot::fact("activation_reserve_bytes", ACTIVATION_RESERVE.to_string());
    boot::fact("prefix_cache_cap_tokens", PREFIX_SNAPSHOT_CAP_TOKENS.to_string());

    // The tower becomes the server's image encoder only now that the engine is allocated: a request with an image cannot
    // arrive before `build_engine` returns.
    if let (Some(slot), Some(tower)) = (&o.vision, vision_tower) {
        let pp_id = super::image_preprocessor(dir, o)?.map(|p| p.id()).unwrap_or_default();
        let enc = MuseGlimmerEncoder::new(tower, FeatureBudget::new(features_reserve), &pp_id)?;
        let _ = slot.set(std::sync::Arc::new(crate::serve::VisionService::new(Box::new(enc), vision_tokens)));
        boot::fact("vision_encoder", "muse_glimmer".to_string());
    }

    Ok(if prefix.is_some() { engine.with_prefix_cache(crate::serve::prefix_config_from_env_with(CUT_POLICY)?) } else { engine })
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_kv_dtype_variable_parses_and_refuses_other_names() {
        assert_eq!(kv_ask_from(None), Ok(KvAsk::Auto));
        assert_eq!(kv_ask_from(Some("")), Ok(KvAsk::Auto));
        assert_eq!(kv_ask_from(Some(" auto ")), Ok(KvAsk::Auto));
        for v in ["bf16", "BF16", "fp16", "f16", "half"] {
            assert_eq!(kv_ask_from(Some(v)), Ok(KvAsk::Bf16), "{v}");
        }
        for v in ["q4", "Q4", "int4"] {
            assert_eq!(kv_ask_from(Some(v)), Ok(KvAsk::Q4), "{v}");
        }
        let e = kv_ask_from(Some("q8")).unwrap_err();
        assert!(e.contains("REXL3_KV_DTYPE") && e.contains("q4") && e.contains("bf16"), "{e}");
        assert!(kv_ask_from(Some("int8")).is_err());
    }

    #[test]
    fn the_kv_mode_is_q4_when_bf16_does_not_fit_and_bf16_when_it_does() {
        let c = real();
        let (slots, max_ctx, rows) = (1, 262_144, 128);
        let need_bf16 = state_scratch_bytes(&c, slots, max_ctx, KvMode::Bf16, rows);
        let need_q4 = state_scratch_bytes(&c, slots, max_ctx, KvMode::Q4, rows);
        assert!(need_q4 < need_bf16);
        // enough room: auto picks bf16
        assert_eq!(kv_mode_from_ask(&c, slots, max_ctx, rows, KvAsk::Auto, need_bf16).unwrap().0, KvMode::Bf16);
        // room for q4 only: auto (and an explicit bf16 ask) falls back to q4
        assert_eq!(kv_mode_from_ask(&c, slots, max_ctx, rows, KvAsk::Auto, need_q4).unwrap().0, KvMode::Q4);
        assert_eq!(kv_mode_from_ask(&c, slots, max_ctx, rows, KvAsk::Bf16, need_q4).unwrap().0, KvMode::Q4);
        // explicit q4 stays q4 even when bf16 would fit
        assert_eq!(kv_mode_from_ask(&c, slots, max_ctx, rows, KvAsk::Q4, need_bf16).unwrap(), (KvMode::Q4, KV_DTYPE_ENV));
        // too small for either: refused by name
        let e = kv_mode_from_ask(&c, slots, max_ctx, rows, KvAsk::Auto, need_q4 - 1).unwrap_err().to_string();
        assert!(e.contains("muse_glimmer") && e.contains("--kv-dtype q4"), "{e}");
        assert!(kv_mode_from_ask(&c, slots, max_ctx, rows, KvAsk::Q4, need_q4 - 1).is_err());
    }

    #[test]
    fn the_two_serving_working_points_fit_the_planner() {
        let c = real();
        let rows = 128;
        // 24 GB RTX 4090: Q4 KV at 262,144 tokens + DFlash-2; the non-weight residency stays under 20 GiB
        let res_4090 = plan_residency_bytes(&c, 1, 262_144, KvMode::Q4, rows, true, 0);
        assert!(res_4090 < 20 * GIB, "4090 Q4 residency {res_4090} bytes");
        // 121 GB GB10: BF16 KV at 262,144 + DFlash-2 + two window-sized prefix snapshots
        let snap = prefix_snapshot_bytes(&c, KvMode::Bf16, 262_144, true);
        let res_gb10 = plan_residency_bytes(&c, 1, 262_144, KvMode::Bf16, rows, true, 2 * snap);
        assert!(res_gb10 < 121 * GIB, "GB10 BF16 + prefix residency {res_gb10} bytes");
        assert!(res_gb10 > res_4090, "the BF16 global pages and the two snapshots cost more than the Q4 working set");
    }

    #[test]
    fn the_prefix_shape_takes_two_window_snapshots_and_halves_or_refuses_when_short() {
        let c = real();
        let cap = 262_144;
        let snap = prefix_snapshot_bytes(&c, KvMode::Bf16, cap, true);
        let free = Some(2 * snap + PREFIX_MARGIN_BYTES);
        let got = prefix_shape(Some(PrefixAsk::Window), &c, KvMode::Bf16, true, cap, free, PREFIX_MARGIN_BYTES).unwrap();
        assert_eq!(got, Some((2, cap, 2 * snap as usize)));
        // no reading of free memory: the window's two snapshots
        assert_eq!(
            prefix_shape(Some(PrefixAsk::Window), &c, KvMode::Bf16, true, cap, None, PREFIX_MARGIN_BYTES).unwrap().unwrap().1,
            cap
        );
        // a box short of memory halves the reach, and then turns the cache off under 4,096 tokens
        let half = prefix_snapshot_bytes(&c, KvMode::Bf16, cap / 2, true);
        let got = prefix_shape(
            Some(PrefixAsk::Window),
            &c,
            KvMode::Bf16,
            true,
            cap,
            Some(2 * half + PREFIX_MARGIN_BYTES),
            PREFIX_MARGIN_BYTES,
        )
        .unwrap();
        assert_eq!(got.map(|g| (g.0, g.1)), Some((2, cap / 2)));
        assert_eq!(
            prefix_shape(Some(PrefixAsk::Window), &c, KvMode::Bf16, true, cap, Some(PREFIX_MARGIN_BYTES), PREFIX_MARGIN_BYTES)
                .unwrap(),
            None
        );
        // an explicit size below two snapshots is refused; off asks for nothing
        assert!(prefix_shape(Some(PrefixAsk::Mib(1)), &c, KvMode::Bf16, true, cap, None, PREFIX_MARGIN_BYTES).is_err());
        assert_eq!(prefix_shape(None, &c, KvMode::Bf16, true, cap, None, PREFIX_MARGIN_BYTES).unwrap(), None);
    }

    #[test]
    fn the_boot_marker_counts_snapshots_and_says_off() {
        let line = prefix_plan_line(2, 262_144, 7_435_622_400);
        assert!(line.starts_with("rexl3 event=muse_glimmer_prefix_plan entries=2 "), "{line}");
        assert!(line.contains("cap_tokens=262144 bytes=7435622400"));
        let off = prefix_plan_off_line("off");
        assert!(off.contains("entries=0") && off.contains("reason=\"off\""), "{off}");
    }

    #[test]
    fn the_draft_qhead_enables_only_without_a_restricted_vocab_bits_at_least_5_and_1_5_gib_post_kv_free() {
        let gib = QHEAD_MIN_POST_KV_FREE_BYTES;
        assert_eq!(gib, 1536 << 20, "1.5 GiB after KV + scratch + prefix arena");
        assert_eq!(qhead_auto_bits(None, 6, gib), Some(QHEAD_AUTO_BITS));
        assert_eq!(qhead_auto_bits(Some("  "), 6, gib), Some(QHEAD_AUTO_BITS));
        assert_eq!(QHEAD_AUTO_BITS, 4);
        assert_eq!(draft_head_bits_override(Some("4")), Some(4));
        assert_eq!(draft_head_bits_override(Some("3")), Some(3));
        assert_eq!(draft_head_bits_override(Some("2")), None);
        assert_eq!(qhead_auto_bits(Some("tf"), 6, 64 << 30), None, "an explicit restricted vocab keeps the stock head");
        assert_eq!(qhead_auto_bits(None, 4, 64 << 30), None, "below 5-bit head needs no reconstruction");
        assert_eq!(qhead_auto_bits(None, 6, gib - 1), None, "under 1.5 GiB post-KV free stays stock");
        assert_eq!(qhead_auto_bits(None, 5, 121 << 30), Some(QHEAD_AUTO_BITS));
        // the 24 GB RTX 4090 at 262K Q4 KV has ~2.75 GiB free after KV + scratch: the Q3 head engages
        assert_eq!(qhead_auto_bits(None, 6, 2_750 << 20), Some(QHEAD_AUTO_BITS));
    }

    #[test]
    fn the_qhead_reserve_holds_headroom_only_when_the_auto_q4_head_can_engage() {
        let gib = QHEAD_MIN_POST_KV_FREE_BYTES;
        assert_eq!(qhead_reserve_bytes(true, None, 6), gib);
        assert_eq!(qhead_reserve_bytes(true, Some("  "), 5), gib);
        assert_eq!(qhead_reserve_bytes(false, None, 6), 0, "no draft loaded");
        assert_eq!(qhead_reserve_bytes(true, Some("tf"), 6), 0, "explicit restricted vocab keeps the stock head");
        assert_eq!(qhead_reserve_bytes(true, None, 4), 0, "head under 5 bits is not reconstructed");
    }

    #[test]
    fn the_prefill_chunk_ladder_tries_4608_then_2304_then_2048_then_512_then_128_and_picks_what_fits() {
        assert_eq!(prefill_chunk_ladder(4608), vec![4608, 2304, 2048, 512, 128]);
        assert_eq!(prefill_chunk_ladder(4096), vec![4096, 2304, 2048, 512, 128]);
        assert_eq!(prefill_chunk_ladder(2048), vec![2048, 512, 128]);
        assert_eq!(prefill_chunk_ladder(1024), vec![1024, 512, 128]);
        assert_eq!(prefill_chunk_ladder(512), vec![512, 128]);
        assert_eq!(prefill_chunk_ladder(256), vec![256, 128]);
        assert_eq!(prefill_chunk_ladder(128), vec![128]);
        assert_eq!(prefill_chunk_ladder(64), vec![64]);

        let c = real();
        let (slots, max_ctx, window_rows) = (1, 262_144, 128);
        let ladder = prefill_chunk_ladder(4608);
        let need = |chunk: usize| state_scratch_bytes_with_prefill(&c, slots, max_ctx, KvMode::Q4, MAX_ROWS, chunk);
        let need_4608 = need(4608);
        let need_2304 = need(2304);
        let need_2048 = need(2048);
        let need_1024 = need(1024);
        let need_512 = need(512);
        let need_128 = need(128);
        assert!(need_128 < need_512 && need_512 < need_1024 && need_1024 < need_2048);
        assert!(need_2048 < need_2304 && need_2304 < need_4608);
        // huge room (GB10): 4608
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Auto, 121 << 30), (4608, 4608, 128));
        // room for 4608 exactly: 4608
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_4608), (4608, 4608, 128));
        // room for 2304 only: 2304
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_4608 - 1), (2304, 2304, 128));
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_2304), (2304, 2304, 128));
        // room for 2048 only (24 GB 4090): 2048
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_2304 - 1), (2048, 2048, 128));
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_2048), (2048, 2048, 128));
        // room for 1024 only: the 4608 ladder skips 1024, so it falls back to 512
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_2048 - 1), (512, 512, 128));
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_1024), (512, 512, 128));
        // room for 512 only: falls back to 512 (pass_rows 512, decode rows still MAX_ROWS)
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_1024 - 1), (512, 512, 128));
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_512), (512, 512, 128));
        // room for 128 only: falls back to 128
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_512 - 1), (128, 128, 128));
        // nothing fits: narrowest candidate, so the KV-mode refusal names the shortfall
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, 0), (128, 128, 128));
        // kv_mode_from_ask_with_prefill prices the prefill scratch, not the decode-only one
        let q4 = kv_mode_from_ask_with_prefill(&c, slots, max_ctx, MAX_ROWS, 1024, KvAsk::Q4, need_1024).unwrap();
        assert_eq!(q4.0, KvMode::Q4);
        assert!(kv_mode_from_ask_with_prefill(&c, slots, max_ctx, MAX_ROWS, 1024, KvAsk::Q4, need_1024 - 1).is_err());
    }

    #[test]
    fn pdl_defaults_to_all_on_blackwell_respects_the_registered_override_and_stays_off_elsewhere() {
        let all = gb_cuda::exl3_linear::pdl_bits::ALL;
        assert_eq!(all, 15);
        assert_eq!(pdl_mask_for_env(None, Some((12, 0))), all, "sm_120 GB10 gets the full PDL mask");
        assert_eq!(pdl_mask_for_env(None, Some((12, 1))), all, "sm_121 GB10 gets the full PDL mask");
        assert_eq!(pdl_mask_for_env(None, Some((9, 0))), 0, "Hopper stays serial");
        assert_eq!(pdl_mask_for_env(None, Some((8, 9))), 0, "Ada stays serial");
        assert_eq!(pdl_mask_for_env(None, None), 0, "no device: serial");
        assert_eq!(pdl_mask_for_env(Some("0"), Some((12, 1))), 0, "REXL3_GLM_PDL=0 turns PDL off on Blackwell");
        assert_eq!(pdl_mask_for_env(Some(" 3 "), Some((12, 1))), 3, "REXL3_GLM_PDL sets the mask");
        assert_eq!(pdl_mask_for_env(Some("7"), Some((8, 9))), 7, "REXL3_GLM_PDL can force it on an older device");
        assert_eq!(pdl_mask_for_env(Some(""), Some((12, 1))), all, "empty uses the default");
        assert_eq!(pdl_mask_for_env(Some("nope"), Some((12, 1))), all, "unparseable uses the default");
        assert_eq!(pdl_mask_for_env(Some("-1"), Some((12, 1))), all, "masked to all four bits");
    }

    #[test]
    fn the_round_cost_grid_is_monotone_and_anchors_the_measured_verify_windows() {
        let c = round_cost();
        for &(rows, ms) in &[(1usize, 63.376), (16, 75.916), (32, 89.292), (64, 116.044), (128, 169.548)] {
            assert!((c.verify.ms(rows, 1) - ms).abs() < 1e-9, "verify ms at {rows} rows: {}", c.verify.ms(rows, 1));
        }
        let mut prev = 0.0;
        for rows in 1..=128usize {
            let ms = c.verify.ms(rows, 1);
            assert!(ms > prev, "verify ms must rise with rows: {rows} -> {ms} vs {prev}");
            prev = ms;
        }
        // The measured curve is the GB10 4.38 bpw line: 62.54 + 0.836 * rows.
        assert!((c.verify.ms(64, 1) - 116.044).abs() < 1e-6);
        let tree = c.tree_verify.as_ref().expect("tree verify table");
        for &(rows, ms) in TREE_STEP_MS {
            assert!((tree.ms(rows, 1) - ms).abs() < 1e-6, "tree verify ms at {rows} rows: {}", tree.ms(rows, 1));
        }
        let wide8 = TREE_STEP_MS_WIDE_4.iter().find(|p| p.0 == 8).unwrap().1;
        assert!((tree.ms(8, 4) - wide8).abs() < 1e-6, "tree verify at 8 rows x 4 streams: {}", tree.ms(8, 4));
        let c2_16 = TREE_STEP_MS_WIDE_2.iter().find(|p| p.0 == 16).unwrap().1;
        assert!((tree.ms(16, 2) - c2_16).abs() < 1e-6, "tree verify at 16 rows x 2 streams: {}", tree.ms(16, 2));
        // one stream plans up to 64 rows (63 nodes + anchor); multi-stream tree windows stop at 32 rows total
        assert_eq!(c.tree_window_rows(1), 64);
        assert_eq!(c.tree_window_rows(2), TREE_STEP_MS_WIDE_ROWS);
        assert_eq!(c.tree_window_rows(4), TREE_STEP_MS_WIDE_ROWS);
        assert_eq!(c.tree_window_rows(8), TREE_STEP_MS_WIDE_ROWS);
        let draft = c.draft.as_ref().expect("draft cost");
        assert!((draft.ms(1, 15) - (DRAFT_BASE_MS + DRAFT_MS_PER_PICK * 15.0)).abs() < 1e-9);
        assert_eq!(draft.ms(0, 0), 0.0);
    }

    #[test]
    fn the_budget_keeps_full_drafts_at_c1_and_c2_and_a_sensible_depth_at_c4() {
        let c = round_cost();
        let plan = |streams: usize, accept: f64| -> Vec<usize> {
            let demands: Vec<gb_sched::Demand> = (0..streams).map(|_| gb_sched::Demand::geometric(accept, MAX_DRAFTS)).collect();
            gb_sched::plan_round(&c, &demands, MAX_ROWS, false).alloc
        };
        let legacy = |streams: usize, accept: f64| -> Vec<usize> {
            let demands: Vec<gb_sched::Demand> = (0..streams).map(|_| gb_sched::Demand::geometric(accept, MAX_DRAFTS)).collect();
            gb_sched::choose_budget(&CostModel::from_table(STEP_MS.to_vec()), &demands, MAX_ROWS).1
        };
        for accept in [0.8, 0.85, 0.9] {
            // Under the measured GB10 curve (62.54 + 0.836 ms/row) a marginal verify row costs 0.836 ms at every row
            // count, so both the post-draft plan and Legacy trim a few depth levels when the marginal pick's expected
            // token falls below its verify cost: near the full block at C=1, fewer at C=2 and a sensible depth at C=4.
            let (p1, l1, p2, l2, p4, l4) =
                (plan(1, accept), legacy(1, accept), plan(2, accept), legacy(2, accept), plan(4, accept), legacy(4, accept));
            for (label, c1) in [("plan", &p1), ("legacy", &l1)] {
                assert!((10..=MAX_DRAFTS).contains(&c1[0]), "{label} C=1 at accept {accept}: {c1:?}");
            }
            for (label, c2) in [("plan", &p2), ("legacy", &l2)] {
                assert!(c2.iter().all(|&k| (8..=MAX_DRAFTS).contains(&k)), "{label} C=2 at accept {accept}: {c2:?}");
            }
            for (label, c4) in [("plan", &p4), ("legacy", &l4)] {
                assert!(c4.iter().all(|&k| (4..=MAX_DRAFTS).contains(&k)), "{label} C=4 at accept {accept}: {c4:?}");
            }
            // more streams share one verify step, so each gets fewer rows
            assert!(
                p1[0] >= p2[0] && p2[0] >= p4[0],
                "accept {accept}: plan rows must not rise with streams: {p1:?} {p2:?} {p4:?}"
            );
            assert!(
                l1[0] >= l2[0] && l2[0] >= l4[0],
                "accept {accept}: legacy rows must not rise with streams: {l1:?} {l2:?} {l4:?}"
            );
        }
    }

    #[test]
    fn the_drafter_choice_follows_the_spec_and_the_loaded_draft() {
        assert_eq!(draft_source(false, SpecMode::Auto, true), DraftSource::Serial);
        assert_eq!(draft_source(true, SpecMode::Auto, true), DraftSource::Dflash2);
        assert_eq!(draft_source(true, SpecMode::Mtp, true), DraftSource::Dflash2);
        assert_eq!(draft_source(true, SpecMode::Auto, false), DraftSource::Copy);
        assert_eq!(draft_source(true, SpecMode::Copy, false), DraftSource::Copy);
        assert_eq!(draft_source(true, SpecMode::Mtp, false), DraftSource::Serial);
        assert_eq!(draft_source(true, SpecMode::None, false), DraftSource::Serial);
    }
}
