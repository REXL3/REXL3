//! Build a ready-to-serve [`gb_engine::Engine`] around [`super::backend::Inkling2Backend`].

use super::alloc::{KvMode, Scratch, State, MAX_ROWS};
use super::backend::{prefix_snapshot_bytes, recurrent_bytes, Inkling2Backend, PREFIX_CAP_TOKENS};
use super::config::Inkling2Config;
use super::device::DeviceWeights;
use super::dspark;
use super::inventory;
use super::memory::{activation_reserve_from, memory_profile, KvDtype, ACTIVATION_RESERVE, ACTIVATION_RESERVE_ENV};
use super::model::{piece_cap_for, piece_scratch_bytes, rewind_bytes, Inkling2Model};
use super::vision::{Inkling2ImageEncoder, Inkling2VisionTower};
use super::weights::Inkling2Weights;
use super::SIDECAR;
use crate::error::ModelError;
use crate::memory::{MemoryOptions, VisionOptions};
use crate::serve::{FeatureBudget, PrefixCacheOption, ServeOptions, VisionService};
use gb_cuda::inkling2_loop::PAGE_TOKENS;
use gb_cuda::rt::CudaError;
use gb_engine::{BudgetPolicy, Drafter, Engine, EngineConfig, NoDrafts};
use gb_sched::{Admission, CostModel, ModelMemory, RoundCost, StepCost};
use gb_spec::CopyDrafter;
use std::sync::Arc;

/// Verify step ms by rows (one stream, a 36-token context): measured on a GB10 (2026-11-23, 4.23 bpw comparison pack, bf16 KV,
/// `crates/model/tests/inkling2_spec_cost.rs`, median of 9). Past 8 rows (a prompt-sized pass, never a verify window) the slope of the
/// last segment extends it. The terms below add the context depth; rerun the bench when a kernel on the round path changes.
pub const STEP_MS: &[(usize, f64)] =
    &[(1, 19.4), (2, 25.7), (3, 29.4), (4, 30.4), (5, 33.0), (6, 35.4), (7, 36.3), (8, 39.0), (16, 62.0), (64, 190.0)];

/// Extra verify ms per context token of the stream (the one-row step from 19.4 ms at 36 tokens to 62.2 ms at 261,000; same bench, fit
/// over every depth and row count).
pub const VERIFY_MS_PER_KV_TOKEN: f64 = 1.62e-4;

/// Extra ms per draft row and context token: each further verify row's attention over the context (least-squares over the bench's
/// verify steps of 2..8 rows at every depth) plus the draft step's own (none measurable: k = 1..7 add 0.52 ms each at every depth).
pub const ROW_MS_PER_KV_TOKEN: f64 = 1.12e-5;

/// The DSpark draft of `k` picks: 1.96 ms of block layers plus 0.52 ms a pick at a short context (2.4 ms at k = 1, 5.5 at k = 7), plus
/// [`DRAFT_MS_PER_KV_TOKEN`] for the full-attention draft layer over the context (6.3 ms at k = 1 and 261,000 tokens; same bench, with
/// the split drafter attention `gb_cuda::inkling2_loop::dspark_block_attn_split` in its key-per-lane form). Least-squares fit over every
/// (k, depth) cell of the bench: worst cell within 6.3 %.
pub const DRAFT_BASE_MS: f64 = 1.96;
/// Draft ms per pick (the head's rows and the Markov step).
pub const DRAFT_MS_PER_PICK: f64 = 0.52;
/// Draft ms per context token of the drafting stream.
pub const DRAFT_MS_PER_KV_TOKEN: f64 = 1.47e-5;

/// The spec round's cost model: the verify step by rows plus its depth terms, and the draft by picks plus its depth term (see the
/// constants). The budget (`Plan`, this family's default) picks the drafts of each round from it and each stream's measured acceptance,
/// before the draft runs: 0 drafts (a serial step, no draft at all) wherever a round would not beat the serial step.
pub fn round_cost() -> RoundCost {
    round_cost_from(None)
}

/// The DFlash2 draft's attention reads its 2,048-position window whatever the depth: no draft depth term (the verify rows' depth terms are
/// the target's and stay).
pub const DFLASH2_DRAFT_MS_PER_KV_TOKEN: f64 = 0.0;

/// What one boot measured of its own round ([`calibrate_round`]): the pack's weights set the short-context costs (a BF16 drafter
/// sidecar drafts several times slower than an EXL3 one; wider experts make every verify row dearer), while the depth terms are the
/// attention kernels' and do not depend on the pack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundCalibration {
    /// Draft ms of 1 and of [`dspark::MAX_DRAFTS`] picks at an empty context (fastest of the timed runs).
    pub draft1_ms: f64,
    pub draft7_ms: f64,
    /// Verify ms of a 1-row and an 8-row decode window at position 0.
    pub verify1_ms: f64,
    pub verify8_ms: f64,
    /// Wall ms the calibration added to the boot.
    pub boot_ms: f64,
}

/// [`round_cost`] with the short-context terms taken from a boot's own measurement when there is one: the draft's base and
/// per-pick cost from the 1- and 7-pick drafts, and the verify table rescaled so its 1- and 8-row steps are the measured ones (the
/// shape between and past them is the bench's [`STEP_MS`]). The depth terms stay the bench's.
pub fn round_cost_from(cal: Option<RoundCalibration>) -> RoundCost {
    round_cost_for(cal, DRAFT_MS_PER_KV_TOKEN)
}

/// [`round_cost_from`] for a draft whose cost grows by `draft_ms_per_kv_token` a context token ([`DRAFT_MS_PER_KV_TOKEN`] for the DSpark
/// head's full-attention layer, [`DFLASH2_DRAFT_MS_PER_KV_TOKEN`] for the DFlash2 draft's windowed one).
pub fn round_cost_for(cal: Option<RoundCalibration>, draft_ms_per_kv_token: f64) -> RoundCost {
    let (base, per_pick) = match cal {
        Some(c) => {
            let k = dspark::MAX_DRAFTS as f64;
            let per = ((c.draft7_ms - c.draft1_ms) / (k - 1.0)).max(0.01);
            ((c.draft1_ms - per).max(0.05), per)
        }
        None => (DRAFT_BASE_MS, DRAFT_MS_PER_PICK),
    };
    let s1 = STEP_MS[0].1;
    let s8 = STEP_MS.iter().find(|p| p.0 == 8).map_or(s1, |p| p.1);
    let verify: Vec<(usize, usize, f64)> = match cal {
        Some(c) if s8 > s1 && c.verify8_ms > c.verify1_ms && c.verify1_ms > 0.0 => {
            let scale = (c.verify8_ms - c.verify1_ms) / (s8 - s1);
            STEP_MS.iter().map(|&(rows, ms)| (1, rows, c.verify1_ms + (ms - s1) * scale)).collect()
        }
        _ => STEP_MS.iter().map(|&(rows, ms)| (1, rows, ms)).collect(),
    };
    let head: Vec<(usize, f64)> = (1..=dspark::MAX_DRAFTS).map(|k| (k, per_pick * k as f64)).collect();
    let draft = gb_sched::DraftCost::new(vec![(1, base)], head, 0.0)
        .with_depth(draft_ms_per_kv_token, ROW_MS_PER_KV_TOKEN)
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

/// Measure this boot's own round on slot 0 before the engine takes the backend (`REXL3_INKLING2_COST_CALIBRATE=0` skips it): the
/// draft of 1 and 7 picks and the 1- and 8-row decode windows, each run three times at an empty context (the first warms its kernels and
/// graph), the fastest kept; slot 0 is cleared after every run, so the engine starts from an empty slot. `None` when the model has no
/// drafter or a run fails (the bench's constants then price the round). Nothing it runs is a request: no token is committed.
pub fn calibrate_round(model: &mut Inkling2Model) -> Option<RoundCalibration> {
    if !model.has_taps() || model.state.slots == 0 {
        return None;
    }
    let greedy = gb_sampling::Sampling { temperature: 0.0, ..gb_sampling::Sampling::default() };
    let t0 = std::time::Instant::now();
    let vocab = model.vocab_size().max(2000) as u32;
    let toks: Vec<u32> = (0..8u32).map(|i| 1000 + (i * 7919) % (vocab - 1000)).collect();
    let keyed = gb_cuda::inkling2_loop::DraftKeyed::default();
    enum Probe {
        Draft(usize),
        Verify(usize),
    }
    let run = |model: &mut Inkling2Model, what: Probe| -> Result<f64, CudaError> {
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            model.state.clear_slot(0, &model.cfg, &model.stream)?;
            model.quiesce()?;
            let t = std::time::Instant::now();
            match what {
                Probe::Verify(rows) => {
                    model.forward_slot(0, 0, &toks[..rows], &[], 1, true, super::model::PassKind::Decode)?;
                }
                Probe::Draft(k) if model.has_dflash() => {
                    model.propose_dflash(0, toks[0], k, &greedy).map_err(|e| {
                        eprintln!("inkling2: calibration draft: {e}");
                        CudaError(1)
                    })?;
                }
                Probe::Draft(k) => {
                    model.propose(0, toks[0], k, &keyed)?;
                }
            }
            model.quiesce()?;
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        Ok(best)
    };
    let got = (|| -> Result<RoundCalibration, CudaError> {
        let draft1_ms = run(model, Probe::Draft(1))?;
        let draft7_ms = run(model, Probe::Draft(dspark::MAX_DRAFTS))?;
        let verify1_ms = run(model, Probe::Verify(1))?;
        let verify8_ms = run(model, Probe::Verify(8))?;
        Ok(RoundCalibration { draft1_ms, draft7_ms, verify1_ms, verify8_ms, boot_ms: 0.0 })
    })();
    let cleared = model.state.clear_slot(0, &model.cfg, &model.stream).and_then(|_| model.quiesce());
    match (got, cleared) {
        (Ok(mut c), Ok(())) => {
            c.boot_ms = t0.elapsed().as_secs_f64() * 1e3;
            Some(c)
        }
        (g, cl) => {
            eprintln!(
                "inkling2: round calibration skipped ({:?} / {:?}); the bench's constants price the round",
                g.err(),
                cl.err()
            );
            None
        }
    }
}

/// `REXL3_INKLING2_COST_CALIBRATE`: unset or `1` calibrates the round at boot ([`calibrate_round`]), `0` keeps the bench's constants.
pub fn cost_calibrate_from(v: Option<&str>) -> Result<bool, String> {
    match v.map(str::trim) {
        None | Some("") | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(o) => Err(format!("REXL3_INKLING2_COST_CALIBRATE={o:?}: expected 0 or 1")),
    }
}

/// The variable that selects the KV cache's element type (`REXL3_KV_DTYPE`; the server's `--kv-dtype` does not set it for this family: it states bf16 and refuses every other value, `gb_server::kv_dtype`).
pub const KV_DTYPE_ENV: &str = "REXL3_KV_DTYPE";

/// The KV cache's element type, from the environment ([`kv_mode_from`]).
pub(crate) fn kv_mode_from_env() -> Result<(KvMode, &'static str), ModelError> {
    let kv_dtype = std::env::var(KV_DTYPE_ENV).ok();
    let q4_flag = std::env::var(gb_cuda::dsv4_kvq4::KV_FMT_ENV).ok();
    kv_mode_from(kv_dtype.as_deref(), q4_flag.as_deref())
}

/// The KV cache's element type and where the choice came from. BF16 is the default and the one this family is qualified with; q4 (the
/// family's own 68-byte records, `gb_cuda::inkling2_loop::KvFmt::Q4`) is an explicit, experimental opt-in.
///
/// `kv_dtype` is `REXL3_KV_DTYPE`: `bf16`, or `fp16`/`f16`/`half` (older spellings of the 16-bit
/// default kept for a shell that exports them; this family's 16-bit cache is BF16), or `q4`/`int4` (the only way to opt in to q4); `int8` (`--kv-dtype int8`, Nemotron's
/// cache) and anything else are refused by name. `q4_flag` is the variable the server's `--kv-dtype q4` sets
/// (`gb_cuda::dsv4_kvq4::KV_FMT_ENV`, DeepSeek-V4.1's q4 cache format, which a DeepSeek profile also exports), read only when `kv_dtype` is
/// not set: `f16` is the default, `q4` is refused by name, since it cannot say whether this boot asked for q4 or the shell carried
/// DeepSeek's setting, and this family's q4 is a different, unqualified cache.
pub fn kv_mode_from(kv_dtype: Option<&str>, q4_flag: Option<&str>) -> Result<(KvMode, &'static str), ModelError> {
    let refuse = |what: String| {
        ModelError::Config(format!(
            "{what}: inkling2_loop has a bf16 KV cache (the default; --kv-dtype bf16 states it) and an experimental, \
             unqualified q4 one ({KV_DTYPE_ENV}=q4)"
        ))
    };
    let norm = |v: &str| v.trim().to_ascii_lowercase();
    match kv_dtype.map(norm).as_deref() {
        None | Some("") => {}
        Some("bf16" | "fp16" | "f16" | "half") => return Ok((KvMode::Bf16, KV_DTYPE_ENV)),
        Some("q4" | "int4") => return Ok((KvMode::Q4, KV_DTYPE_ENV)),
        Some("int8" | "i8") => {
            return Err(refuse(format!("{KV_DTYPE_ENV}=int8 (--kv-dtype int8 is the Nemotron int8 cache) is not offered")))
        }
        Some(other) => return Err(refuse(format!("{KV_DTYPE_ENV}={other:?} is not a KV type of this family"))),
    }
    match q4_flag.map(gb_cuda::dsv4_kvq4::KvFmt::parse) {
        None => Ok((KvMode::Bf16, "default")),
        Some(Ok(gb_cuda::dsv4_kvq4::KvFmt::Q4)) => Err(refuse(format!(
            "{}=q4 (--kv-dtype q4) is DeepSeek-V4.1's q4 cache and does not select this family's",
            gb_cuda::dsv4_kvq4::KV_FMT_ENV
        ))),
        Some(Ok(gb_cuda::dsv4_kvq4::KvFmt::F16)) => Ok((KvMode::Bf16, "--kv-dtype fp16")),
        Some(Err(e)) => Err(refuse(format!("{}: {e}", gb_cuda::dsv4_kvq4::KV_FMT_ENV))),
    }
}

/// Snapshot slots that fit `mib` MiB when each slot is `snap_bytes` (0 when a slot does not fit at all).
pub fn prefix_slots(mib: u64, snap_bytes: u64) -> usize {
    if snap_bytes == 0 {
        return 0;
    }
    ((mib << 20) / snap_bytes) as usize
}

/// What the operator asked of the prefix cache: nothing (`off`, or `--prefix-cache-mib 0`), window-sized snapshots (`on` and `auto`,
/// sized here from the memory left at boot), or an explicit size in MiB.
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

/// The family's cut policy: [`gb_sched::prefix::CutPolicy::interactive`] (a second question about a document, a tool loop of a few
/// hundred tokens: the default policy serves neither) sized for this tokenizer. A 201,024-token vocabulary packs a tool schema and a
/// loop's turns into about half the tokens the interactive figures were sized on: with them (min_cut 128, tail 64) the gate's 12-turn
/// loop has its first cut at 162 tokens on turn 3 and reads `cached_tokens` 0, 0, 0, 162; with these it reads from turn 2
/// (0, 108, 108, 194, ...), measured on one RTX 3090. The environment's overrides still decide (`REXL3_PREFIX_*`).
pub const CUT_POLICY: gb_sched::prefix::CutPolicy =
    gb_sched::prefix::CutPolicy { min_cut: 64, tail: 32, ghost_min_gain: 256, min_gap: 64 };
/// Window-sized snapshots that `on` / `auto` carve: two, the least a cache is (`PREFIX_CACHE_SIZING.md` keeps two slots).
pub const PREFIX_AUTO_SNAPSHOTS: usize = 2;
/// Device memory kept free beside the prefix arena at boot, over the server's floor: the CUDA graphs, cuBLAS and vision workspaces
/// and the host's own use (each of the latter not priced by the plan yet).
pub const PREFIX_MARGIN_BYTES: u64 = 8 << 30;
/// Under this many tokens of reach the cache is not worth its arena: off, with a boot line saying why (`PREFIX_CACHE_SIZING.md`).
pub const PREFIX_MIN_REACH: usize = 4096;
/// `REXL3_INKLING2_PREFIX_MARGIN_GIB`: unset (the default, the GB10-shaped profile) keeps [`PREFIX_MARGIN_BYTES`] exactly as before. Set to a
/// number of GiB, the margin is that figure, for a card whose after-plan allocations (the CUDA context, library workspaces, captured graphs,
/// the drafter's own buffers) were measured at its own window. Memory only, never a bit (the GLM family's `REXL3_GLM_RESERVE_MARGIN_GIB` is
/// the precedent).
pub const PREFIX_MARGIN_ENV: &str = "REXL3_INKLING2_PREFIX_MARGIN_GIB";

/// The prefix margin in bytes: [`PREFIX_MARGIN_BYTES`], or the figure [`PREFIX_MARGIN_ENV`] names (0.25 to 8 GiB; anything else is refused
/// by name, so a typo cannot become "no margin").
pub fn prefix_margin_from(get: impl Fn(&str) -> Option<String>) -> Result<u64, String> {
    let Some(v) = get(PREFIX_MARGIN_ENV) else { return Ok(PREFIX_MARGIN_BYTES) };
    match v.trim().parse::<f64>() {
        Ok(g) if g.is_finite() && (0.25..=8.0).contains(&g) => Ok((g * (1u64 << 30) as f64) as u64),
        _ => Err(format!("{PREFIX_MARGIN_ENV}={v:?}: expected a margin in GiB from 0.25 to 8 (unset: the 8 GiB blanket)")),
    }
}

/// The prefix cache's shape: `(snapshot slots, cap tokens, arena bytes)`, or `None` when no cache is asked for or none fits.
/// `free` is the memory the boot may still spend (MemAvailable less the floor), measured after the weights, state and scratch.
/// * `Window` (`on`, `auto`): [`PREFIX_AUTO_SNAPSHOTS`] snapshots whose cap is the window (whole pages); when two do not fit `free` less
///   `margin` ([`prefix_margin_from`]) the cap halves until they do, and under [`PREFIX_MIN_REACH`] tokens the cache is off.
/// * `Mib(m)`: snapshots of the window's cap that `m` MiB holds; fewer than two is refused, and so is an arena past `free` less the margin.
pub fn prefix_shape(
    ask: Option<PrefixAsk>,
    cfg: &Inkling2Config,
    kv_mode: KvMode,
    with_drafter: bool,
    max_ctx: usize,
    free: Option<u64>,
    margin: u64,
    extra_snap: u64,
) -> Result<Option<(usize, usize, usize)>, ModelError> {
    let Some(ask) = ask else { return Ok(None) };
    let window_cap = (max_ctx.min(PREFIX_CAP_TOKENS) / PAGE_TOKENS) * PAGE_TOKENS;
    if window_cap == 0 {
        return Ok(None);
    }
    let room = free.map(|f| f.saturating_sub(margin));
    match ask {
        PrefixAsk::Mib(mib) => {
            let snap = prefix_snapshot_bytes(cfg, kv_mode, window_cap, with_drafter) + extra_snap;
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
                let snap = prefix_snapshot_bytes(cfg, kv_mode, cap, with_drafter) + extra_snap;
                let bytes = PREFIX_AUTO_SNAPSHOTS as u64 * snap;
                if room.is_none_or(|r| bytes <= r) {
                    return Ok(Some((PREFIX_AUTO_SNAPSHOTS, cap, bytes as usize)));
                }
                cap = (cap / 2 / PAGE_TOKENS) * PAGE_TOKENS;
                if cap < PREFIX_MIN_REACH {
                    eprintln!(
                        "{}",
                        prefix_plan_off_line(&format!("two snapshots of {PREFIX_MIN_REACH} tokens do not fit the memory left"))
                    );
                    return Ok(None);
                }
            }
        }
    }
}

/// The device bytes a boot plans for `slots` slots of `max_ctx` tokens, before it allocates the state: everything that grows with the
/// slots or the window and is allocated after the scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotPlan {
    /// `State::alloc`: full-attention KV, sliding-window rings, block tables, short-conv states, drafter KV and taps.
    pub state: u64,
    /// The per-piece MoE buffers and the attention scratch, incl. the decode partials (`piece_scratch_bytes`), and the DSpark scratch.
    pub pieces: u64,
    /// Rollback state of a drafting backend: the pre-round copies and the zero-replay windows (`rewind_bytes`).
    pub rounds: u64,
}

impl SlotPlan {
    pub fn total(&self) -> u64 {
        self.state + self.pieces + self.rounds
    }
}

/// [`SlotPlan`] at `slots` x `max_ctx`. `draft_scratch` is the DSpark scratch bytes (0 without a drafter).
#[allow(clippy::too_many_arguments)]
pub fn slot_plan(
    cfg: &Inkling2Config,
    slots: usize,
    max_ctx: usize,
    kv_mode: KvMode,
    has_dspark: bool,
    drafting: bool,
    max_rows: usize,
    draft_scratch: u64,
) -> SlotPlan {
    let max_pages = max_ctx.div_ceil(PAGE_TOKENS).max(1);
    let state = State::planned_bytes(cfg, slots, max_ctx, kv_mode, has_dspark);
    let pieces = piece_scratch_bytes(cfg, piece_cap_for(max_rows), max_pages) as u64 + draft_scratch;
    let rounds =
        if drafting { slots as u64 * recurrent_bytes(cfg, has_dspark) + rewind_bytes(cfg, slots, has_dspark) } else { 0 };
    SlotPlan { state, pieces, rounds }
}

/// The bytes the slots may take: the device's planning free, less the floor its class keeps and less the margin the profile measured
/// (the CUDA context, library workspaces, captured graphs, the drafter's own buffers). Saturating, like every plan figure.
pub fn slot_room(planning_free: u64, floor: u64, margin: u64) -> u64 {
    planning_free.saturating_sub(floor).saturating_sub(margin)
}

/// [`slot_room`] for the device the boot is on: the planning free of its class (`hostmem::planning_free_on`: the card's own free bytes
/// on a discrete GPU, the smaller of those and the host's `MemAvailable`; the host's figure on a unified-memory device), less the floor
/// its class keeps and less the margin. The host's `MemAvailable` alone admitted a 262,144-token slot against 32 GB of RAM beside a
/// 24 GiB card, and refused it against the card.
pub fn slot_room_on(cuda_free: u64, host: Option<&crate::hostmem::MemInfo>, integrated: bool, floor: u64, margin: u64) -> u64 {
    slot_room(crate::hostmem::planning_free_on(cuda_free, host, integrated), floor, margin)
}

/// The most slots of `max_ctx` tokens whose [`slot_plan`] fits `room` bytes, and the longest window (whole pages, at most `max_ctx`)
/// at which `slots` slots fit it. A refusal names both so the operator can pick.
#[allow(clippy::too_many_arguments)]
pub fn slot_fit(
    cfg: &Inkling2Config,
    slots: usize,
    max_ctx: usize,
    kv_mode: KvMode,
    has_dspark: bool,
    drafting: bool,
    max_rows: usize,
    draft_scratch: u64,
    room: u64,
) -> (usize, usize) {
    let plan = |s: usize, ctx: usize| slot_plan(cfg, s, ctx, kv_mode, has_dspark, drafting, max_rows, draft_scratch).total();
    let max_slots = (1..=64).take_while(|&s| plan(s, max_ctx) <= room).last().unwrap_or(0);
    let (mut lo, mut hi) = (0usize, max_ctx.div_ceil(PAGE_TOKENS));
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if plan(slots, mid * PAGE_TOKENS) <= room {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    (max_slots, (lo * PAGE_TOKENS).min(max_ctx))
}

/// The boot marker the baseline gate reads for the prefix cache (`scripts/gates/gb10_baseline.py`,
/// `find_prefix_plan_entries`: `event=<family>prefix_plan entries=N`), in the form every family prints
/// (`docs/PREFIX_CACHE_SIZING.md`): the snapshots the arena holds, its reach in tokens and its bytes.
pub fn prefix_plan_line(entries: usize, cap_tokens: usize, bytes: usize) -> String {
    format!("rexl3 event=inkling2_loop_prefix_plan entries={entries} cap_tokens={cap_tokens} bytes={bytes}")
}

/// The same marker for a cache that did not engage: `entries=0` and why (the gate fails on it, as it should).
pub fn prefix_plan_off_line(reason: &str) -> String {
    format!("rexl3 event=inkling2_loop_prefix_plan entries=0 reason=\"{reason}\"")
}

/// The drafter a run uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftSource {
    /// The DSpark sidecar (`mtp.safetensors`), proposed by the backend.
    Dspark,
    /// The DFlash2 draft (`--draft DIR`, `super::dflash2`), proposed by the backend.
    Dflash2,
    /// The copy drafter alone (no model compute).
    Copy,
    /// No drafting: every round is one serial row per sequence.
    Serial,
}

/// Which drafter a run uses. The DSpark sidecar when the pack has it and the spec allows the MTP head; else the copy drafter when the spec
/// allows it; else serial. `--spec mtp` on a pack without the sidecar is therefore a serial run, and `--spec copy` never uses the sidecar.
pub fn draft_source(drafting: bool, spec: gb_spec::SpecMode, has_dspark: bool) -> DraftSource {
    if !drafting {
        DraftSource::Serial
    } else if has_dspark && spec.uses_mtp() {
        DraftSource::Dspark
    } else if spec.uses_copy() {
        DraftSource::Copy
    } else {
        DraftSource::Serial
    }
}

/// `--kv-tokens` is not read by this family: its pool is one whole window per slot (admission is given `slots x max_ctx` below).
pub fn check_kv_tokens(o: &ServeOptions) -> Result<(), ModelError> {
    crate::plan::refuse_kv_tokens_fixed(
        o.kv_tokens,
        "Inkling-2",
        &format!("one whole window per slot (--slots {} x --max-model-len {})", o.slots.max(1), o.max_model_len),
    )
    .map_err(ModelError::Config)
}

/// The images this boot serves, as the memory model prices them: the per-image token limit (clamped to the tower's 256-token
/// minimum so the profile and the encoder's feature budget agree) and the server's own count of images in one request
/// (`None`: text only, nothing reserved).
pub(crate) fn vision_memory_options(o: &ServeOptions, want_vision: bool) -> Option<VisionOptions> {
    want_vision.then(|| VisionOptions {
        max_image_tokens: o.max_image_tokens.max(256),
        max_images_per_request: o.max_images_per_request,
    })
}

/// The encoder's feature budget: every slot may hold a request of `max_images_per_request` images, so the budget is
/// `feature_bytes(one image) x images x slots`, matching the profile's feature reservation.
pub(crate) fn vision_feature_budget_bytes(cfg: &Inkling2Config, o: &ServeOptions, slots: usize) -> u64 {
    super::memory::vision_feature_bytes(cfg, o.max_image_tokens.max(256))
        .saturating_mul(o.max_images_per_request.max(1) as u64)
        .saturating_mul(slots.max(1) as u64)
}

/// The device room left for slot state after reserving the encoder's feature budget (`0` if the budget alone exceeds the room).
pub(crate) fn slot_room_with_vision(room: u64, vision_feature_bytes: u64) -> u64 {
    room.saturating_sub(vision_feature_bytes)
}

/// Probe, bind, upload and assemble the live CUDA serving engine for an Inkling-2-Mini pack.
pub fn build_engine(o: &ServeOptions) -> Result<Engine<Inkling2Backend>, ModelError> {
    check_kv_tokens(o)?;
    let dir = &o.model_dir;
    let cfg = Inkling2Config::from_dir(dir).map_err(ModelError::Config)?;
    let main = inventory::read_main(dir).map_err(ModelError::Config)?;
    let sidecar_path = dir.join(SIDECAR);
    let sidecar =
        if sidecar_path.is_file() { Some(inventory::read_shard(&sidecar_path).map_err(ModelError::Config)?) } else { None };
    // `--draft DIR`: the DFlash2 draft instead of the DSpark sidecar (`--spec copy` and `none` load neither: `serve::draft_dir_for`)
    let draft_dir = crate::serve::draft_dir_for(o.spec, o.draft_dir.clone()).filter(|_| o.drafting && o.spec.uses_mtp());
    let draft_pack = draft_dir.as_deref().map(|d| super::dflash2::check(d, &cfg)).transpose()?;
    // `--spec copy` is the copy drafter alone: the DSpark sidecar is not loaded for it (`SpecMode::uses_mtp`)
    let want_dspark = o.drafting && o.spec.uses_mtp() && sidecar.is_some() && draft_pack.is_none();
    let want_vision = o.vision.is_some();
    let (kv_mode, kv_source) = kv_mode_from_env()?;
    let kv_name = match kv_mode {
        KvMode::Bf16 => "bf16",
        KvMode::Q4 => "q4",
    };
    eprintln!(
        "rexl3 event=kv_dtype family=inkling2_loop kv={kv_name} source={kv_source:?} qualified={}",
        if kv_mode == KvMode::Bf16 { "yes" } else { "no (experimental opt-in)" }
    );

    let weights_meta = Inkling2Weights::new(&cfg, dir, main, sidecar).map_err(ModelError::Config)?;
    // the bound pack's config carries the LM head's width (a head sidecar pads it to its own multiple of 128)
    let cfg = weights_meta.config().clone();
    let mut dev_weights = DeviceWeights::load(dir, &weights_meta, want_dspark, want_vision).map_err(ModelError::Config)?;

    let slots = o.slots.max(1);
    let max_ctx = o.max_model_len.max(1);
    let prefill_chunk = o.prefill_chunk.clamp(1, MAX_ROWS);
    let max_rows = prefill_chunk.max(o.window_rows).min(MAX_ROWS);

    let mut vision_feat_bytes = 0u64;
    if let (Some(slot), Some(vis_w)) = (&o.vision, dev_weights.vision.take()) {
        let tower = Inkling2VisionTower::new(cfg.clone(), vis_w)?;
        vision_feat_bytes = vision_feature_budget_bytes(&cfg, o, slots);
        let encoder = Inkling2ImageEncoder::new(tower, FeatureBudget::new(vision_feat_bytes));
        let _ = slot.set(Arc::new(VisionService::new(Box::new(encoder), o.max_image_tokens)));
    }

    let mut weight_bytes = dev_weights.total_bytes;
    let has_dspark = dev_weights.dspark.is_some();
    // the DFlash2 draft loads beside the target's weights, before the plan (which reads what MemAvailable has left after it)
    let loaded_draft = match (&draft_pack, &draft_dir) {
        (Some(pack), Some(dir)) => {
            let d = super::dflash2::load(pack, &cfg, dev_weights.unembed.bits, slots, piece_cap_for(max_rows))?;
            eprintln!(
                "rexl3 event=dflash2_draft family=inkling2_loop dir={} form={} fingerprint={} declared_bytes={} mem_available_fell={} geometry={}",
                dir.display(),
                d.form,
                d.fingerprint,
                d.declared_bytes,
                d.total_bytes,
                super::dflash2::GEOM.name
            );
            weight_bytes += d.total_bytes;
            Some(d)
        }
        _ => None,
    };
    // a round of drafts rolls back through the recurrent state it saved, so only a backend with that state may draft. Without the DSpark
    // sidecar only the copy drafter drafts, and `--spec mtp` with no sidecar runs serially (a clean fallback, not an error).
    let source = if loaded_draft.is_some() { DraftSource::Dflash2 } else { draft_source(o.drafting, o.spec, has_dspark) };
    let drafting = source != DraftSource::Serial;

    // The scratch first (it does not grow with the slots or the window), then the plan of everything that does, checked against the
    // memory this boot has left BEFORE the state is allocated: a configuration that cannot fit is refused by name with the slots and
    // the window that would.
    let scratch = Scratch::alloc(&cfg, max_rows)?;
    // the per-pass MoE and split-attention buffers the model allocates beside the scratch are device memory too: priced with it
    // ... and the DSpark head's own scratch (its block, context and fold tables), which `Scratch::total_bytes` does not hold
    let draft_scratch_bytes = if has_dspark { super::dspark::DsparkScratch::bytes(&cfg, max_rows) } else { 0 };
    let plan = slot_plan(&cfg, slots, max_ctx, kv_mode, has_dspark, drafting, max_rows, draft_scratch_bytes);
    let avail_before = crate::serve::mem_available();
    // The room the slots have is the DEVICE's: on a discrete card the state, the pieces and the pool live in VRAM, which the host's
    // MemAvailable says nothing about (a 24 GiB card beside 32 GB of host RAM was admitted against the latter). So the check plans
    // against what the engine itself plans against a few lines below: the planning free of the device class, less its own floor and
    // less the margin the profile measured ([`PREFIX_MARGIN_ENV`]), not the blanket. `mem_available` stays in the message as the host figure.
    let (cuda_free_before, _) = gb_cuda::rt::mem_info().map_err(ModelError::Cuda)?;
    let host_before = crate::hostmem::MemInfo::read();
    let integrated = gb_cuda::rt::device_is_integrated();
    let floor_before = crate::serve::floor_bytes_for_device(o.floor_bytes, integrated);
    let margin_before = prefix_margin_from(|k| std::env::var(k).ok()).map_err(ModelError::Config)?;
    let planning_free_before = crate::hostmem::planning_free_on(cuda_free_before as u64, host_before.as_ref(), integrated);
    let room = slot_room_with_vision(
        slot_room_on(cuda_free_before as u64, host_before.as_ref(), integrated, floor_before, margin_before),
        vision_feat_bytes,
    );
    let plan = slot_plan(&cfg, slots, max_ctx, kv_mode, has_dspark, drafting, max_rows, draft_scratch_bytes);
    if plan.total() > room {
        let (fit_slots, fit_ctx) =
            slot_fit(&cfg, slots, max_ctx, kv_mode, has_dspark, drafting, max_rows, draft_scratch_bytes, room);
        return Err(ModelError::Config(format!(
            "inkling2_loop: {slots} slot(s) of {max_ctx} tokens need {} bytes (state {}, pieces {}, rounds {}) but this boot has {room} \
             bytes left ({planning_free_before} planning free on the device{} less the {floor_before} floor, the {margin_before} margin \
             and the {vision_feat_bytes} vision feature reserve; host MemAvailable {}): at {max_ctx} tokens {fit_slots} slot(s) fit; \
             at {slots} slot(s) a window of {fit_ctx} tokens fits",
            plan.total(),
            plan.state,
            plan.pieces,
            plan.rounds,
            if integrated { "" } else { " (discrete: its VRAM)" },
            avail_before.map_or(0, |a| a)
        )));
    }
    let state = State::alloc(&cfg, slots, max_ctx, kv_mode, has_dspark)?;
    let state_bytes = state.total_bytes;
    debug_assert_eq!(state_bytes, plan.state);
    let scratch_bytes =
        scratch.total_bytes + piece_scratch_bytes(&cfg, piece_cap_for(max_rows), state.max_pages) as u64 + draft_scratch_bytes;
    let mut model = Inkling2Model::new(cfg.clone(), dev_weights, state, scratch)?;
    if let Some(d) = loaded_draft {
        model.enable_dflash(d.draft)?;
    }
    let mut backend = Inkling2Backend::new(model, prefill_chunk);
    if source == DraftSource::Dspark || source == DraftSource::Dflash2 {
        backend.draft_pick = super::backend::draft_noise_from_env().map_err(ModelError::Config)?;
        eprintln!(
            "rexl3 event=draft_noise family=inkling2_loop pick={} (REXL3_INKLING2_DRAFT_NOISE=0|1)",
            if backend.draft_pick.is_keyed() { "keyed" } else { "argmax" }
        );
    }
    backend.batch_decode = super::backend::batch_decode_from(std::env::var("REXL3_INKLING2_BATCH_DECODE").ok().as_deref())
        .map_err(ModelError::Config)?;
    eprintln!(
        "rexl3 event=batch_decode family=inkling2_loop slots={slots} batched={} max_slots_a_pass={} (REXL3_INKLING2_BATCH_DECODE=0|1)",
        backend.batch_decode,
        super::model::BATCH_MAX_SLOTS
    );
    backend.wait_chunk = super::backend::wait_chunk_from(std::env::var("REXL3_INKLING2_WAIT_CHUNK").ok().as_deref())
        .map_err(ModelError::Config)?;
    eprintln!(
        "rexl3 event=prefill_slices family=inkling2_loop chunk={prefill_chunk} while_decoding={} (REXL3_INKLING2_WAIT_CHUNK, 0 = chunk)",
        if backend.wait_chunk > 0 { backend.wait_chunk.min(prefill_chunk) } else { prefill_chunk }
    );
    if drafting {
        backend = backend.with_rounds(&cfg)?;
    }
    // plan == allocations, by measurement: MemAvailable fell by what the plan priced (the state, the pieces, the rounds), give or take
    // the driver's own bookkeeping
    let avail_after = crate::serve::mem_available();
    if let (Some(a), Some(b)) = (avail_before, avail_after) {
        let fell = a.saturating_sub(b);
        eprintln!(
            "rexl3 event=slot_plan family=inkling2_loop slots={slots} max_ctx={max_ctx} planned={} state={} pieces={} rounds={} \
             mem_available_fell={fell} diff={}",
            plan.total(),
            plan.state,
            plan.pieces,
            plan.rounds,
            fell as i64 - plan.total() as i64
        );
    }
    // the prefix arena is sized from what this boot has left once the weights, the state, the scratch and the round buffers are allocated:
    // the host's MemAvailable on a unified-memory device (the GB10, where cudaMalloc takes page cache back on demand), and the smaller of
    // that and the card's own free bytes on a discrete GPU, whose VRAM the host's figure says nothing about; less the floor its class keeps
    let (cuda_free, _) = gb_cuda::rt::mem_info().map_err(ModelError::Cuda)?;
    let host = crate::hostmem::MemInfo::read();
    let integrated = gb_cuda::rt::device_is_integrated();
    let floor_bytes = crate::serve::floor_bytes_for_device(o.floor_bytes, integrated);
    let free = Some(crate::hostmem::planning_free_on(cuda_free as u64, host.as_ref(), integrated))
        .map(|f| f.saturating_sub(floor_bytes));
    eprintln!("{}", crate::hostmem::memory_view_line_on(cuda_free as u64, host.as_ref(), floor_bytes, integrated));
    let prefix_margin = prefix_margin_from(|k| std::env::var(k).ok()).map_err(ModelError::Config)?;
    if prefix_margin != PREFIX_MARGIN_BYTES {
        eprintln!(
            "rexl3 event=prefix_margin source={PREFIX_MARGIN_ENV} margin_gib={:.2}",
            prefix_margin as f64 / (1u64 << 30) as f64
        );
    }
    // a measured activation reserve is a boot fact the same way (an unparsable value is refused by the plan a few lines below)
    if let Ok(reserve) = activation_reserve_from(|k| std::env::var(k).ok()) {
        if reserve != ACTIVATION_RESERVE {
            eprintln!(
                "rexl3 event=activation_reserve source={ACTIVATION_RESERVE_ENV} reserve_gib={:.2}",
                reserve as f64 / (1u64 << 30) as f64
            );
        }
    }
    let ring_snap = backend.model.dflash.as_ref().map_or(0, |d| d.draft.slot_ring_bytes() as u64);
    let prefix = prefix_shape(prefix_request(o), &cfg, kv_mode, has_dspark, max_ctx, free, prefix_margin, ring_snap)?;
    let arena_bytes = prefix.map_or(0, |(_, _, b)| b);
    if let Some((snap_slots, cap, bytes)) = prefix {
        backend = backend.with_prefix_cache(&cfg, snap_slots, cap).map_err(ModelError::Config)?;
        eprintln!("{}", prefix_plan_line(snap_slots, cap, bytes));
    } else if prefix_request(o).is_none() {
        eprintln!("{}", prefix_plan_off_line("off"));
    }

    let mem_opts =
        MemoryOptions { vision: vision_memory_options(o, want_vision), mtp: has_dspark, ..MemoryOptions::serving_defaults() };
    let kv_dtype = match kv_mode {
        KvMode::Bf16 => KvDtype::Bf16,
        KvMode::Q4 => KvDtype::Q4,
    };
    let profile = memory_profile(&cfg, kv_dtype, &mem_opts).map_err(|e| ModelError::Config(e.to_string()))?;
    let mm = ModelMemory::from_profile(&profile, weight_bytes, scratch_bytes);
    // the prefix arena, rollback copies, and reserved vision feature budget are device memory the engine accounts for beside state
    let extra = (arena_bytes as u64).saturating_add(plan.rounds).saturating_add(vision_feat_bytes);
    let allocatable =
        weight_bytes.saturating_add(state_bytes).saturating_add(scratch_bytes).saturating_add(extra).saturating_add(floor_bytes);
    let admission = Admission::new(allocatable, floor_bytes, mm, slots)
        .map_err(|e| ModelError::Config(e.to_string()))?
        .with_max_context(max_ctx as u64)
        .with_kv_tokens((slots * max_ctx) as u64);

    let make: Box<dyn Fn() -> Box<dyn Drafter>> = if source == DraftSource::Copy {
        Box::new(|| Box::new(CopyDrafter::new(8, dspark::MAX_DRAFTS)))
    } else {
        Box::new(|| Box::new(NoDrafts))
    };

    // REXL3_SPEC_BUDGET picks how many drafts ride in a verify window, as for the generic engine (`crate::costs::budget_policy_from_env`);
    // unset is `plan`: the drafts of a round are chosen before the draft runs from the measured round cost ([`round_cost`], depth
    // included) and the stream's measured acceptance by position, so a round that would not beat a serial step is not drafted at all.
    // Every policy changes only how many drafts are verified, never a committed token, so replies are identical across them.
    let policy = crate::costs::budget_policy_from_env(BudgetPolicy::Plan)?;
    eprintln!("rexl3 event=spec_budget family=inkling2_loop policy={}", format!("{policy:?}").to_lowercase());
    // the short-context round costs of THIS pack, measured once at boot (a BF16 drafter sidecar drafts several times slower than an
    // EXL3 one, so constants fit on one pack can make drafts lose on another); budgets never change a committed token
    let cal = if (source == DraftSource::Dspark || source == DraftSource::Dflash2)
        && cost_calibrate_from(std::env::var("REXL3_INKLING2_COST_CALIBRATE").ok().as_deref()).map_err(ModelError::Config)?
    {
        calibrate_round(&mut backend.model)
    } else {
        None
    };
    if let Some(c) = cal {
        eprintln!(
            "rexl3 event=round_calibration family=inkling2_loop draft1_ms={:.2} draft7_ms={:.2} verify1_ms={:.2} verify8_ms={:.2} boot_ms={:.0} \
             (REXL3_INKLING2_COST_CALIBRATE=0 keeps the bench constants)",
            c.draft1_ms, c.draft7_ms, c.verify1_ms, c.verify8_ms, c.boot_ms
        );
    }
    let round_cost =
        round_cost_for(cal, if source == DraftSource::Dflash2 { DFLASH2_DRAFT_MS_PER_KV_TOKEN } else { DRAFT_MS_PER_KV_TOKEN });
    // this family sizes its state by its own boot plan, not `MemoryPlan`: the admission above is its own until X233
    let pools =
        gb_sched::Pools::hand_derived("own boot plan, no MemoryPlan yet; X233", gb_sched::KvPoolSpec::unsized_(), admission);
    let engine = gb_engine::EngineBuilder::new(
        backend,
        pools,
        EngineConfig { max_rows, max_drafts: dspark::MAX_DRAFTS, cost: CostModel::from_table(STEP_MS.to_vec()), drafting },
        make,
    )
    .build()
    .with_budget(policy, round_cost);
    Ok(if prefix.is_some() { engine.with_prefix_cache(crate::serve::prefix_config_from_env_with(CUT_POLICY)?) } else { engine })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mode(kv_dtype: Option<&str>, q4_flag: Option<&str>) -> Result<KvMode, String> {
        kv_mode_from(kv_dtype, q4_flag).map(|(m, _)| m).map_err(|e| e.to_string())
    }

    /// The measured cost model drafts at short depth and turns drafts down at depth when acceptance cannot pay for the round: at
    /// 0.65 a position (the DSpark head's measured rate) it drafts at 36 and 261,000 tokens; at 0.2 it runs serially at 261,000.
    #[test]
    fn the_round_cost_drafts_where_it_pays_and_runs_serially_where_it_does_not() {
        use gb_sched::{plan_round, Demand};
        let rc = round_cost();
        let k = |p: f64, kv: u64| plan_round(&rc, &[Demand::from_conditional(&[p], 7).with_kv_tokens(kv)], 64, false).alloc[0];
        assert!(k(0.65, 36) >= 3, "short context, good acceptance: a deep draft");
        assert!(k(0.65, 261_000) >= 1, "261K, good acceptance: still drafts (split drafter attention)");
        assert_eq!(k(0.2, 261_000), 0, "261K, poor acceptance: serial");
        assert_eq!(k(0.0, 36), 0, "nothing accepted: serial");
        // the model reproduces the bench within 10 % (k = 7, verify 8 rows)
        let at = |kv: u64, d: usize| {
            let s = gb_sched::RoundShape { streams: 1, rows: d + 1, drafting: usize::from(d > 0), head_rows: d, kv_tokens: kv };
            rc.ms(&s, false)
        };
        for (kv, want) in [(36u64, 5.5 + 39.0), (32_000, 6.2 + 46.1), (128_000, 7.6 + 67.8), (261_000, 9.4 + 98.7)] {
            let got = at(kv, 7);
            assert!((got / want - 1.0).abs() < 0.10, "k=7 round at {kv}: model {got:.1} ms, bench {want:.1} ms");
        }
        for (kv, want) in [(36u64, 19.4), (128_000, 41.0), (261_000, 62.2)] {
            let got = at(kv, 0);
            assert!((got / want - 1.0).abs() < 0.05, "serial step at {kv}: model {got:.1} ms, bench {want:.1} ms");
        }
    }

    /// A calibrated draft as slow as a BF16 sidecar's (about 38 ms at k = 7) turns drafts off up to 32K at the drafter's measured
    /// acceptance (at 261K the verify step dominates and drafts still pay); the EXL3 sidecar's measured costs keep them; and a calibration equal to the bench reproduces the bench's plans.
    #[test]
    fn a_calibrated_slow_draft_runs_serially_and_a_calibration_equal_to_the_bench_changes_nothing() {
        use gb_sched::{plan_round, Demand};
        let k = |rc: &RoundCost, p: f64, kv: u64| {
            plan_round(rc, &[Demand::from_conditional(&[p], 7).with_kv_tokens(kv)], 64, false).alloc[0]
        };
        let slow = round_cost_from(Some(RoundCalibration {
            draft1_ms: 33.0,
            draft7_ms: 38.0,
            verify1_ms: 22.0,
            verify8_ms: 44.0,
            boot_ms: 0.0,
        }));
        for kv in [36u64, 2_400, 32_000] {
            assert_eq!(k(&slow, 0.6, kv), 0, "a 38 ms draft does not pay at {kv}");
        }
        // at 261K the 64 ms verify step dominates: even the slow draft pays at 0.6 a position (the model's call, checked served)
        assert!(k(&slow, 0.6, 261_000) > 0);
        let fast = round_cost_from(Some(RoundCalibration {
            draft1_ms: 2.4,
            draft7_ms: 5.5,
            verify1_ms: 19.4,
            verify8_ms: 39.0,
            boot_ms: 0.0,
        }));
        let bench = round_cost();
        for kv in [36u64, 8_000, 261_000] {
            for p in [0.2, 0.5, 0.65] {
                assert_eq!(
                    k(&fast, p, kv),
                    k(&bench, p, kv),
                    "a calibration equal to the bench plans as the bench at {kv}, p {p}"
                );
            }
        }
        assert!(k(&fast, 0.65, 36) >= 3);
    }

    #[test]
    fn kv_tokens_is_refused_by_name_because_the_pool_is_one_window_per_slot() {
        let mut o = crate::serve::ServeOptions::new(std::path::PathBuf::from("/nonexistent"));
        assert!(check_kv_tokens(&o).is_ok());
        o.kv_tokens = Some(65_536);
        let refused = check_kv_tokens(&o).err().expect("--kv-tokens is refused").to_string();
        assert!(refused.contains("--kv-tokens 65536") && refused.contains("Inkling-2"), "{refused}");
    }

    fn real_cfg() -> Inkling2Config {
        super::super::config::tests::real()
    }

    #[test]
    fn the_vision_feature_budget_follows_the_images_per_request_and_the_slots() {
        let cfg = real_cfg();
        let mut o = ServeOptions::new(std::path::PathBuf::from("/nonexistent"));
        o.max_image_tokens = 256;
        assert_eq!(vision_memory_options(&o, false), None, "text only reserves nothing");
        assert_eq!(vision_memory_options(&o, true), Some(VisionOptions { max_image_tokens: 256, max_images_per_request: 4 }));
        let per_image = super::super::memory::vision_feature_bytes(&cfg, 256);
        assert_eq!(vision_feature_budget_bytes(&cfg, &o, 1), per_image * 4);
        assert_eq!(vision_feature_budget_bytes(&cfg, &o, 2), per_image * 8);
        // four times the images per request is four times the budget at either slot count
        o.max_images_per_request = 16;
        assert_eq!(vision_memory_options(&o, true).map(|v| v.max_images_per_request), Some(16));
        assert_eq!(vision_feature_budget_bytes(&cfg, &o, 1), per_image * 16);
        assert_eq!(vision_feature_budget_bytes(&cfg, &o, 2), per_image * 32);
        assert_eq!(vision_feature_budget_bytes(&cfg, &o, 0), per_image * 16, "zero slots plan as one");
    }

    #[test]
    fn on_and_auto_take_two_snapshots_as_long_as_the_window_when_they_fit() {
        let cfg = real_cfg();
        let snap = prefix_snapshot_bytes(&cfg, KvMode::Bf16, 262_144, true);
        let free = Some(2 * snap + PREFIX_MARGIN_BYTES);
        let got = prefix_shape(Some(PrefixAsk::Window), &cfg, KvMode::Bf16, true, 262_144, free, PREFIX_MARGIN_BYTES, 0).unwrap();
        assert_eq!(got, Some((2, 262_144, 2 * snap as usize)), "a prompt as long as the window can snapshot itself");
        // no reading of MemAvailable: the window's two snapshots
        assert_eq!(
            prefix_shape(Some(PrefixAsk::Window), &cfg, KvMode::Bf16, true, 262_144, None, PREFIX_MARGIN_BYTES, 0)
                .unwrap()
                .unwrap()
                .1,
            262_144
        );
    }

    #[test]
    fn a_box_short_of_memory_halves_the_reach_and_turns_the_cache_off_under_4096_tokens() {
        let cfg = real_cfg();
        let half = prefix_snapshot_bytes(&cfg, KvMode::Bf16, 131_072, false);
        let got = prefix_shape(
            Some(PrefixAsk::Window),
            &cfg,
            KvMode::Bf16,
            false,
            262_144,
            Some(2 * half + PREFIX_MARGIN_BYTES),
            PREFIX_MARGIN_BYTES,
            0,
        )
        .unwrap();
        assert_eq!(got.map(|g| (g.0, g.1)), Some((2, 131_072)));
        assert_eq!(
            prefix_shape(
                Some(PrefixAsk::Window),
                &cfg,
                KvMode::Bf16,
                false,
                262_144,
                Some(PREFIX_MARGIN_BYTES),
                PREFIX_MARGIN_BYTES,
                0
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn the_slot_room_is_the_planning_free_less_the_floor_and_the_measured_margin() {
        assert_eq!(slot_room(10 << 30, 1 << 29, 1 << 30), (10 << 30) - (1 << 29) - (1 << 30));
        assert_eq!(slot_room(1 << 29, 1 << 29, 1 << 30), 0, "saturating: a room that cannot exist is zero, never negative");
        // a measured margin of 1 GiB against the 8 GiB blanket is 7 GiB more room on the same device
        assert_eq!(slot_room(20 << 30, 1 << 29, 1 << 30) - slot_room(20 << 30, 1 << 29, 8 << 30), 7 << 30);
    }

    #[test]
    fn the_prefix_margin_is_the_blanket_unless_a_profile_measured_its_own() {
        let of = |v: Option<&str>| prefix_margin_from(|k| (k == PREFIX_MARGIN_ENV).then(|| v.map(String::from)).flatten());
        assert_eq!(of(None), Ok(PREFIX_MARGIN_BYTES), "unset: the blanket, exactly as before");
        assert_eq!(of(Some("1")), Ok(1 << 30));
        assert_eq!(of(Some(" 0.5 ")), Ok(1 << 29));
        for bad in ["", "0", "0.1", "8.5", "-1", "nan", "inf", "1GiB", "auto"] {
            let e = of(Some(bad)).unwrap_err();
            assert!(e.contains(PREFIX_MARGIN_ENV), "{bad:?}: {e}");
        }
        // a card whose margin was measured gets its cache at the window; the same memory under the blanket gets none
        let cfg = real_cfg();
        let snap = prefix_snapshot_bytes(&cfg, KvMode::Bf16, 32_768, true);
        let free = Some(2 * snap + (1 << 30));
        let measured = prefix_shape(Some(PrefixAsk::Window), &cfg, KvMode::Bf16, true, 32_768, free, 1 << 30, 0).unwrap();
        assert_eq!(measured.map(|g| g.1), Some(32_768));
        assert_eq!(
            prefix_shape(Some(PrefixAsk::Window), &cfg, KvMode::Bf16, true, 32_768, free, PREFIX_MARGIN_BYTES, 0).unwrap(),
            None
        );
    }

    #[test]
    fn an_explicit_size_is_window_snapshots_and_is_refused_when_it_holds_fewer_than_two_or_does_not_fit() {
        let cfg = real_cfg();
        let snap = prefix_snapshot_bytes(&cfg, KvMode::Bf16, 262_144, false);
        let mib = (3 * snap).div_ceil(1 << 20);
        let got = prefix_shape(Some(PrefixAsk::Mib(mib)), &cfg, KvMode::Bf16, false, 262_144, None, PREFIX_MARGIN_BYTES, 0)
            .unwrap()
            .unwrap();
        assert_eq!((got.0, got.1), (3, 262_144));
        assert!(
            prefix_shape(Some(PrefixAsk::Mib(1024)), &cfg, KvMode::Bf16, false, 262_144, None, PREFIX_MARGIN_BYTES, 0).is_err(),
            "1 GiB holds no 262K snapshot"
        );
        assert!(
            prefix_shape(Some(PrefixAsk::Mib(mib)), &cfg, KvMode::Bf16, false, 262_144, Some(snap), PREFIX_MARGIN_BYTES, 0)
                .is_err(),
            "past the memory left"
        );
        assert_eq!(prefix_shape(None, &cfg, KvMode::Bf16, false, 262_144, None, PREFIX_MARGIN_BYTES, 0).unwrap(), None);
    }

    #[test]
    fn the_slot_plan_scales_with_the_slots_and_the_fit_names_the_slots_and_the_window_that_fit() {
        let cfg = real_cfg();
        let p = |s: usize, ctx: usize| slot_plan(&cfg, s, ctx, KvMode::Bf16, true, true, 4096, 0);
        let (one, four) = (p(1, 262_144), p(4, 262_144));
        // the state and the rounds are per slot; the pieces (MoE buffers, decode partials) are not
        assert_eq!(four.state, State::planned_bytes(&cfg, 4, 262_144, KvMode::Bf16, true));
        assert_eq!(four.pieces, one.pieces, "the per-pass buffers do not grow with the slots");
        assert!(four.rounds > 3 * one.rounds && four.rounds <= 4 * one.rounds);
        // the decode partials are in the pieces and grow with the window: they set the attention scratch when the prompt passes are
        // short (at 4,096-row passes the prompt scratch, about 1.6 GB, is the larger and already covers them)
        let small = |ctx: usize| slot_plan(&cfg, 1, ctx, KvMode::Bf16, true, true, 256, 0).pieces;
        assert!(small(262_144) > small(65_536), "{} vs {}", small(262_144), small(65_536));
        assert_eq!(p(1, 262_144).pieces, p(1, 65_536).pieces, "4,096-row prompt scratch dominates");
        // 32 KiB of KV a token a slot, 8 GiB at 262,144: about 9.4 GiB a slot with the rings and the drafter
        let per_slot = (four.state - one.state) / 3;
        assert!(per_slot > 9 << 30 && per_slot < 10 << 30, "{per_slot}");
        let room = p(3, 262_144).total();
        let (s, ctx) = slot_fit(&cfg, 4, 262_144, KvMode::Bf16, true, true, 4096, 0, room);
        assert_eq!(s, 3, "three slots of the window fit the room three take");
        assert!(
            ctx < 196_608 && ctx >= 180_000 && ctx % PAGE_TOKENS == 0,
            "four slots fit a shorter window, under 3/4 of it (the rings do not shrink) ({ctx})"
        );
        assert!(p(4, ctx).total() <= room && p(4, ctx + PAGE_TOKENS).total() > room);
        // no drafting: no round state
        assert_eq!(slot_plan(&cfg, 4, 262_144, KvMode::Bf16, true, false, 4096, 0).rounds, 0);
    }

    #[test]
    fn the_default_and_every_16_bit_spelling_are_the_bf16_cache() {
        assert_eq!(kv_mode_from(None, None).unwrap(), (KvMode::Bf16, "default"));
        for v in ["bf16", "BF16", "fp16", "f16", "half", " fp16 "] {
            assert_eq!(mode(Some(v), None), Ok(KvMode::Bf16), "{v}");
        }
        // `--kv-dtype fp16` sets both variables to their 16-bit spelling
        assert_eq!(mode(Some("fp16"), Some("f16")), Ok(KvMode::Bf16));
        assert_eq!(mode(None, Some("f16")), Ok(KvMode::Bf16));
        assert_eq!(mode(Some(""), None), Ok(KvMode::Bf16));
    }

    #[test]
    fn q4_is_an_explicit_opt_in_through_the_familys_own_variable_only() {
        assert_eq!(kv_mode_from(Some("q4"), None).unwrap(), (KvMode::Q4, KV_DTYPE_ENV));
        // `--kv-dtype q4` sets only DeepSeek's q4 carrier, which a DeepSeek profile also exports: refused, naming the opt-in
        let e = mode(None, Some("q4")).unwrap_err();
        assert!(e.contains("DeepSeek-V4.1's q4 cache") && e.contains("REXL3_KV_DTYPE=q4"), "{e}");
        assert_eq!(mode(Some("int4"), None), Ok(KvMode::Q4));
        // REXL3_KV_DTYPE, when set, decides
        assert_eq!(mode(Some("bf16"), Some("q4")), Ok(KvMode::Bf16));
    }

    #[test]
    fn int8_and_unknown_values_are_refused_by_name() {
        let e = mode(Some("int8"), None).unwrap_err();
        assert!(e.contains("int8") && e.contains("Nemotron") && e.contains("REXL3_KV_DTYPE=q4"), "{e}");
        let e = mode(Some("fp8"), None).unwrap_err();
        assert!(e.contains("\"fp8\" is not a KV type of this family"), "{e}");
        let e = mode(None, Some("q8")).unwrap_err();
        assert!(e.contains(gb_cuda::dsv4_kvq4::KV_FMT_ENV), "{e}");
    }

    /// The baseline gate reads the boot marker with `event=([a-z0-9_]*prefix(?:_cache)?_plan) entries=(\d+)`
    /// (`scripts/gates/gb10_baseline.py` `find_prefix_plan_entries`) and fails on a missing marker or `entries=0`; the
    /// parser below mirrors that expression for our own line.
    fn gate_entries(line: &str) -> u32 {
        let rest = line.split_once("event=").expect("an event").1;
        let (name, rest) = rest.split_once(" entries=").expect("entries=");
        assert!(name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'), "{name}");
        assert!(name.ends_with("prefix_plan"), "{name}");
        rest.split(' ').next().expect("a count").parse().expect("digits")
    }

    #[test]
    fn the_prefix_plan_marker_counts_snapshots_and_says_off_or_why() {
        assert_eq!(gate_entries(&prefix_plan_line(2, 32_768, 2_948_272_128)), 2);
        assert!(prefix_plan_line(2, 32_768, 2_948_272_128).contains("cap_tokens=32768 bytes=2948272128"));
        assert_eq!(gate_entries(&prefix_plan_off_line("off")), 0);
        let does_not_fit = prefix_plan_off_line("two snapshots of 512 tokens do not fit the memory left");
        assert_eq!(gate_entries(&does_not_fit), 0);
        assert!(does_not_fit.contains("reason=\"two snapshots"), "{does_not_fit}");
    }

    #[test]
    fn vision_memory_options_and_slot_room_reserve_the_feature_budget() {
        let cfg = Inkling2Config::from_json(&serde_json::from_str(include_str!("testdata/config.json")).unwrap()).unwrap();
        let mut o = ServeOptions::new(std::path::PathBuf::from("/nonexistent"));
        // Even below the 256-token tower minimum, memory_options and the encoder budget agree.
        o.max_image_tokens = 64;
        o.max_images_per_request = 16;
        let vo = vision_memory_options(&o, true).unwrap();
        assert_eq!(vo.max_image_tokens, 256);
        assert_eq!(vo.max_images_per_request, 16);
        assert!(vision_memory_options(&o, false).is_none());

        let prof = memory_profile(&cfg, KvDtype::Bf16, &MemoryOptions { vision: Some(vo), ..MemoryOptions::serving_defaults() })
            .unwrap();
        let expected = prof.vision().unwrap().feature_bytes_per_image * 16 * 4;
        assert_eq!(vision_feature_budget_bytes(&cfg, &o, 4), expected);

        // Deducting the vision feature budget from slot room refuses an oversized image count at boot.
        o.max_image_tokens = 4096;
        o.max_images_per_request = 64;
        let feat_64 = vision_feature_budget_bytes(&cfg, &o, 4);
        assert!(feat_64 > 4 << 30, "64 images x 4 slots should reserve >4 GiB, got {feat_64}");
        let plan = slot_plan(&cfg, 4, 8192, KvMode::Bf16, false, false, 512, 0);
        let tight_room = plan.total() + (1 << 30); // fits without vision, does not fit with 4.7 GiB vision features
        assert!(plan.total() <= slot_room_with_vision(tight_room, 0));
        assert!(plan.total() > slot_room_with_vision(tight_room, feat_64));
    }
}
