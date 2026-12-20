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
use super::memory::{memory_profile, ACTIVATION_RESERVE, DRAFTER_STATE_BYTES_PER_SLOT, PREFIX_SNAPSHOT_CAP_TOKENS};
use super::model::MuseGlimmerModel;
use super::weights::MuseGlimmerWeights;
use crate::error::ModelError;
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
/// Verify-step ms by rows: measured on GB10 with TC attention + CUDA graphs + raw embed on Stock 4.38bpw + DFlash-2.
/// Rows `1..16` are weight-bandwidth bound (~71.0-72.5 ms, the trunk differs by only ~1.5 ms total); the concurrent
/// `C=2`/`C=4` verify shapes (`32`, `64`, `128` rows) were anchored from the live GB10 trace (~76, ~82, ~96 ms) so the
/// budget policy no longer extrapolates the flat `~0.1 ms/row` slope past 16 rows and backs off sensibly at high
/// concurrency instead of assuming wide rounds are nearly free. With the flat curve under 16 rows,
/// `BudgetPolicy::Legacy` keeps full `k = 15` verification at C1 (trimming C1 on a bandwidth-bound GB10 hurts acceptance
/// without saving latency) and at C2, while keeping a sensible high `k` at C4.
pub const STEP_MS: &[(usize, f64)] =
    &[(1, 71.0), (2, 71.1), (4, 71.3), (8, 71.7), (12, 72.1), (16, 72.5), (32, 76.0), (64, 82.0), (128, 96.0)];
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
/// Free device memory a boot must still have after the weights, draft, state, scratch and prefix arena are allocated for the
/// draft-only Hadamard-space Q4 `lm_head` to engage on its own (`1.5 GiB`; the 121 GiB GB10 and a 24 GB RTX 4090 at 262K Q4
/// KV, where the Q4 head is ~755 MiB and the rest keeps CUDA graphs and the driver comfortable).
pub const QHEAD_MIN_POST_KV_FREE_BYTES: u64 = 1536 << 20;

/// Default bits of the automatic draft-only Hadamard-space `lm_head` ([`qhead_auto_bits`]): Q4 (`4`) for bit-exact
/// safety. A Q3 head stays an explicit `Draft::quantize_head(head, 3, ..)` call, never an environment variable.
pub const QHEAD_AUTO_BITS: u8 = 4;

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
/// GB10 `sm_121` / `sm_120` devices) and `0` on older GPUs (also the no-CUDA stub). Always masked to the three PDL bits.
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
/// [`PREFILL_CHUNK_CAP`] (`2048`), then `1024`, `512` and [`MAX_ROWS`] (`128`) only when they are smaller than the request.
pub fn prefill_chunk_ladder(requested: usize) -> Vec<usize> {
    let req = requested.clamp(1, PREFILL_CHUNK_CAP);
    let mut out = vec![req];
    for step in [PREFILL_CHUNK_CAP, PREFILL_CHUNK_CAP / 2, 512, MAX_ROWS] {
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
    let head: Vec<(usize, f64)> = (1..=MAX_DRAFTS).map(|k| (k, DRAFT_MS_PER_PICK * k as f64)).collect();
    let draft = DraftCost::new(vec![(1, DRAFT_BASE_MS)], head, 0.0)
        .with_depth(DFLASH2_DRAFT_MS_PER_KV_TOKEN, ROW_MS_PER_KV_TOKEN)
        .expect("finite, non-negative depth rates");
    RoundCost {
        verify: StepCost::from_grid(verify),
        tree_verify: None,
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
    let requested_chunk = o.prefill_chunk.clamp(1, PREFILL_CHUNK_CAP);
    // The widest pass the model can run for the draft load: the requested prefill chunk or a verify window (`MAX_ROWS`).
    let requested_pass_rows = requested_chunk.max(o.window_rows).clamp(1, PREFILL_CHUNK_CAP);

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
    let ladder = prefill_chunk_ladder(o.prefill_chunk);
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
    let has_draft = model.has_dflash();
    let mut backend = MuseGlimmerBackend::new(model, prefill_chunk);

    // The prefix arena is sized from what this boot has left once the weights, the draft, the state and the scratch are
    // allocated, less any auto-Q4-draft-head reserve so the arena cannot starve the draft `lm_head` on a 24 GB GPU.
    let (cuda_free2, _) = gb_cuda::rt::mem_info().map_err(ModelError::Cuda)?;
    let host2 = crate::hostmem::MemInfo::read();
    let free = Some(crate::hostmem::planning_free_on(cuda_free2 as u64, host2.as_ref(), integrated))
        .map(|f| f.saturating_sub(floor_bytes).saturating_sub(reserve));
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
        if let Some(bits) = qhead_auto_bits(vocab_env.as_deref(), head_bits, free_q) {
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
        vision: None,
        trees: false,
    };
    let profile = memory_profile(&cfg, kv_dtype, &mem_opts).map_err(|e| ModelError::Config(e.to_string()))?;
    let mm = ModelMemory::from_profile(&profile, weight_bytes, scratch_bytes);
    let draft_slots_bytes = if has_draft { slots as u64 * DRAFTER_STATE_BYTES_PER_SLOT } else { 0 };
    let extra = arena_bytes.saturating_add(draft_slots_bytes);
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
        assert_eq!(qhead_auto_bits(None, 6, gib), Some(4));
        assert_eq!(qhead_auto_bits(Some("  "), 6, gib), Some(4));
        assert_eq!(QHEAD_AUTO_BITS, 4);
        assert_eq!(qhead_auto_bits(Some("tf"), 6, 64 << 30), None, "an explicit restricted vocab keeps the stock head");
        assert_eq!(qhead_auto_bits(None, 4, 64 << 30), None, "below 5-bit head needs no reconstruction");
        assert_eq!(qhead_auto_bits(None, 6, gib - 1), None, "under 1.5 GiB post-KV free stays stock");
        assert_eq!(qhead_auto_bits(None, 5, 121 << 30), Some(4));
        // the 24 GB RTX 4090 at 262K Q4 KV has ~2.75 GiB free after KV + scratch: the Q4 head engages
        assert_eq!(qhead_auto_bits(None, 6, 2_750 << 20), Some(4));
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
    fn the_prefill_chunk_ladder_tries_2048_then_1024_then_512_then_128_and_picks_what_fits() {
        assert_eq!(prefill_chunk_ladder(4096), vec![2048, 1024, 512, 128]);
        assert_eq!(prefill_chunk_ladder(2048), vec![2048, 1024, 512, 128]);
        assert_eq!(prefill_chunk_ladder(1024), vec![1024, 512, 128]);
        assert_eq!(prefill_chunk_ladder(512), vec![512, 128]);
        assert_eq!(prefill_chunk_ladder(256), vec![256, 128]);
        assert_eq!(prefill_chunk_ladder(128), vec![128]);
        assert_eq!(prefill_chunk_ladder(64), vec![64]);

        let c = real();
        let (slots, max_ctx, window_rows) = (1, 262_144, 128);
        let ladder = prefill_chunk_ladder(4096);
        let need = |chunk: usize| state_scratch_bytes_with_prefill(&c, slots, max_ctx, KvMode::Q4, MAX_ROWS, chunk);
        let need_2048 = need(2048);
        let need_1024 = need(1024);
        let need_512 = need(512);
        let need_128 = need(128);
        assert!(need_128 < need_512 && need_512 < need_1024 && need_1024 < need_2048);
        // huge room (GB10): 2048
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Auto, 121 << 30), (2048, 2048, 128));
        // room for 2048 (4090 post-KV Q4 head reserve included): 2048
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_2048), (2048, 2048, 128));
        // room for 1024 only (24 GB 4090 at 262K Q4 KV + Q4 head reserve): falls back to 1024
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_2048 - 1), (1024, 1024, 128));
        assert_eq!(pick_prefill_chunk(&c, slots, max_ctx, window_rows, &ladder, KvAsk::Q4, need_1024), (1024, 1024, 128));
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
        assert_eq!(all, 7);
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
        assert_eq!(pdl_mask_for_env(Some("-1"), Some((12, 1))), all, "masked to 3 bits");
    }

    #[test]
    fn the_round_cost_grid_is_monotone_and_anchors_the_measured_verify_windows() {
        let c = round_cost();
        for &(rows, ms) in &[(1usize, 71.0), (16, 72.5), (32, 76.0), (64, 82.0), (128, 96.0)] {
            assert!((c.verify.ms(rows, 1) - ms).abs() < 1e-9, "verify ms at {rows} rows: {}", c.verify.ms(rows, 1));
        }
        let mut prev = 0.0;
        for rows in 1..=128usize {
            let ms = c.verify.ms(rows, 1);
            assert!(ms > prev, "verify ms must rise with rows: {rows} -> {ms} vs {prev}");
            prev = ms;
        }
        // The concurrent shapes cost more than a flat extrapolation of the 1..16 slope.
        let slope_1_16 = (72.5 - 71.0) / 15.0;
        assert!(c.verify.ms(64, 1) > 71.0 + slope_1_16 * 63.0);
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
            assert_eq!(plan(1, accept), vec![MAX_DRAFTS], "plan C=1 at accept {accept}");
            assert_eq!(plan(2, accept), vec![MAX_DRAFTS; 2], "plan C=2 at accept {accept}");
            assert_eq!(legacy(1, accept), vec![MAX_DRAFTS], "legacy C=1 at accept {accept}");
            assert_eq!(legacy(2, accept), vec![MAX_DRAFTS; 2], "legacy C=2 at accept {accept}");
            for (label, c4) in [("plan", plan(4, accept)), ("legacy", legacy(4, accept))] {
                assert!(c4.iter().all(|&k| (12..=MAX_DRAFTS).contains(&k)), "{label} C=4 at accept {accept}: {c4:?}");
            }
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
