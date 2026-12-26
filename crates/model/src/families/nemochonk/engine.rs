//! The NemoChonk boot: the pack's weights onto the device, the slots the box holds at the window, the forward, the drafter, the
//! backend and the engine over it.
//!
//! **Memory.** The forward owns every slot's whole window from the start (its attention pages, its recurrent state), so a slot's cost
//! is fixed: `window x` the family memory model's KV bytes a token (the trunk's sparse-attention rows, and the drafter's rows when it
//! is loaded) plus the recurrent state a sequence holds. The weights are counted, not measured: the loader's arena bytes (the pack's
//! resident tensor bytes when it has no arena), so two boots of one pack plan the same slots; the drop of `MemAvailable` across the
//! load is still logged (`load_drop_gib`). Slots are sized from what is left above the floor and the model's activation reserve; an
//! explicit `--slots` that does not fit is refused by name with the numbers. Admission charges the same per-slot figures, so a request
//! never asks for memory the boot did not set aside.
//!
//! **The prefix cache** (`super::prefix`) is sized from what the boot leaves free once the slots, the drafter and the backend's
//! buffers are allocated (measured: `MemAvailable` above the floor and the activation reserve), less the cache margin, by the window
//! rule (`CacheBudget::fit_pages_first`); `--prefix-cache-mib` asks for a size, refused by name when it does not fit. `on` refuses a
//! boot that cannot hold a cache; `auto` runs without one and says why.
//!
//! **The weights live for the process.** The forward and the drafter borrow them; the boot leaks them once (one allocation for the
//! life of the server, as the device copies are).

use super::backend::{Drafter, NemoChonkBackend};
use super::config::NemoChonkConfig;
use super::forward::{Forward, ForwardError, MAX_ROWS};
use super::memory::{memory_profile, prefix_unit_bytes, ACTIVATION_RESERVE};
use super::mtp_device::DeviceMtp;
use super::weights::{MtpWeights, NemoChonkWeights};
use crate::error::ModelError;
use crate::kvtables::BLOCK_TOKENS;
use crate::loadctx::LoadCtx;
use crate::pack::Pack;
use crate::plan::MemoryPlan;
use crate::serve::{mem_available, memory_options, PrefixCacheOption, ServeOptions};
use gb_engine::{boot, Drafter as EngineDrafter, Engine, EngineConfig, NoDrafts};
use gb_sched::prefix::{cache_margin_bytes, CacheBudget, WindowRule};
use gb_sched::{CostModel, MemoryProfile, ModelMemory};
use gb_spec::CopyDrafter;

/// Drafts a stream may offer a round when the copy drafter is the only one (no MTP block in the pack).
pub const COPY_DRAFTS: usize = 7;

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

fn forward_error(what: &str, e: ForwardError) -> ModelError {
    match e {
        ForwardError::Cuda(c) => ModelError::Cuda(c),
        ForwardError::Shape(s) => ModelError::Config(format!("{what}: {s}")),
    }
}

/// The most rows of a prompt call a boot uses: e55 on a GB10 prefills as fast at 2,048-row calls as at 4,096 (1,201 and 1,192 tok/s
/// over 261,000 tokens, 1,514 and 1,447 at 8,192) with half the call buffers; 1,024-row calls are about 10% slower.
pub const PROMPT_CALL_ROWS: usize = 2048;

/// The rows of a prompt call: `--prefill-chunk`, at least `MAX_ROWS` and at most [`PROMPT_CALL_ROWS`].
pub fn prompt_call_rows(o: &ServeOptions) -> usize {
    o.prefill_chunk.clamp(MAX_ROWS, PROMPT_CALL_ROWS)
}

/// The bytes the weights take, as the boot plans them: the loader's arena (`arena_bytes`, what it allocated for every tensor it
/// placed), or for a load that allocates buffer by buffer (no arena) the pack's tensors the boot loads ([`resident_tensor_bytes`]).
pub fn weight_count(arena_bytes: u64, ck: &gb_exl3::checkpoint::Checkpoint, with_mtp: bool) -> u64 {
    if arena_bytes > 0 {
        arena_bytes
    } else {
        resident_tensor_bytes(ck, with_mtp)
    }
}

/// The bytes of the pack's tensors a boot loads: every group and plain tensor except the vision tower (this profile serves text),
/// and the MTP block only when it drafts with it. Headers only.
pub fn resident_tensor_bytes(ck: &gb_exl3::checkpoint::Checkpoint, with_mtp: bool) -> u64 {
    let keep = |name: &str| {
        !super::inventory::VISION_PREFIXES.iter().any(|p| name.starts_with(p)) && (with_mtp || !name.starts_with("mtp_"))
    };
    let groups: u64 = ck.groups.iter().filter(|(k, _)| keep(k)).map(|(_, g)| g.bytes).sum();
    let plain: u64 = ck.plain.iter().filter(|(k, _)| keep(k)).map(|(_, e)| e.nbytes()).sum();
    groups + plain
}

/// The bytes the slots may take: what was free before the load (`MemAvailable`, read once), less the weights as counted, the
/// floor and the activation reserve.
pub fn boot_room(before: Option<u64>, weights: u64, floor: u64) -> u64 {
    before.unwrap_or(0).saturating_sub(weights).saturating_sub(floor).saturating_sub(ACTIVATION_RESERVE)
}

/// The slots a boot runs: `asked` when they fit in `room` at `per_slot` bytes each, the most that fit when the count was not given
/// (`auto`), a refusal with the numbers otherwise. At most [`MAX_ROWS`] (one row each must fit one call).
pub fn slots_for(asked: usize, auto: bool, room: u64, per_slot: u64) -> Result<usize, String> {
    let fit = (room / per_slot.max(1)).min(MAX_ROWS as u64) as usize;
    let want = asked.clamp(1, MAX_ROWS);
    if want <= fit {
        return Ok(want);
    }
    if auto && fit >= 1 {
        return Ok(fit);
    }
    Err(format!(
        "{want} slots need {:.2} GiB ({:.2} GiB a slot at the window) and {:.2} GiB is free above the floor and the activation \
         reserve: {fit} fit; lower --slots or --max-model-len",
        gib(per_slot * want as u64),
        gib(per_slot),
        gib(room)
    ))
}

/// The memory plan of a boot that has sized its slots and its prefix cache: what the forward allocated, stated in the plan's terms.
/// Each slot owns its whole window from the start, so the pool is `window` positions a slot in pages of [`BLOCK_TOKENS`] and admission
/// may hand out exactly the slots' window and state (`per slot x slots`, the weights and the reserve already taken out by the boot).
/// The prefix cache keeps its own pages (`cache`, the backend's store), on top of the pool. `spare` is what the boot measured free
/// above the floor and the activation reserve once the slots were allocated.
pub fn memory_plan(profile: &MemoryProfile, slots: usize, window: usize, cache: CacheBudget, spare: u64) -> MemoryPlan {
    let kv_tokens = (slots * window) as u64;
    let state = profile.state_bytes_per_slot();
    MemoryPlan {
        kv_blocks: slots * window.div_ceil(BLOCK_TOKENS),
        block_bytes: BLOCK_TOKENS as u64 * profile.kv_bytes_per_token(),
        state_bytes_per_slot: state,
        kv_tokens,
        admit_bytes: kv_tokens * profile.kv_bytes_per_token() + state * slots as u64,
        engine_reserve_bytes: ACTIVATION_RESERVE,
        vision_reserve_bytes: 0,
        cache,
        spare_bytes: spare,
        wq_budget_bytes: 0,
        draft_bytes: 0,
    }
}

pub fn build_engine(o: &ServeOptions) -> Result<Engine<NemoChonkBackend<'static>>, ModelError> {
    boot::checkpoint();
    let cfg = NemoChonkConfig::from_dir(&o.model_dir).map_err(ModelError::Config)?;
    let with_mtp = o.drafting && o.spec.uses_mtp() && cfg.mtp.is_some();
    let profile = memory_profile(&cfg, &memory_options(o, with_mtp)).map_err(|e| ModelError::Config(e.to_string()))?;
    let window = o.max_model_len;
    let per_slot = window as u64 * profile.kv_bytes_per_token() + profile.state_bytes_per_slot();
    crate::shapes::check_driver(&gb_cuda::rt::versions()).map_err(ModelError::Config)?;
    gb_cuda::rt::init_context()?;
    boot::mark("cuda_ready", None);
    crate::serve::boot_checkpoint()?;

    // the weights: what the loader allocates for them (a count, not a reading: two boots of one pack plan the same slots); the
    // drop of MemAvailable across the load is logged beside it (page-cache activity moves it by most of a GiB between boots)
    let before = mem_available();
    let t = std::time::Instant::now();
    let pack = Pack::open(&o.model_dir)?;
    let mut ctx = LoadCtx::from_env();
    let weights = NemoChonkWeights::load(&mut ctx, &pack, &cfg)?;
    let mtp_weights = if with_mtp { MtpWeights::load(&mut ctx, &pack, &cfg)? } else { None };
    let (_, arena_bytes, _) = ctx.arena_stats();
    ctx.finish()?;
    let weights: &'static NemoChonkWeights = Box::leak(Box::new(weights));
    let mtp_weights: Option<&'static MtpWeights> = mtp_weights.map(|m| &*Box::leak(Box::new(m)));
    let after = mem_available();
    let load_drop = match (before, after) {
        (Some(b), Some(a)) => b.saturating_sub(a),
        _ => 0,
    };
    let weight_bytes = weight_count(arena_bytes, &pack.ck, with_mtp);
    boot::mark("target_loaded", Some(gib(weight_bytes)));
    crate::serve::boot_checkpoint()?;

    // the slots the box holds at the window
    let room = boot_room(before, weight_bytes, o.floor_bytes);
    let slots = slots_for(o.slots, o.slots_auto, room, per_slot).map_err(ModelError::Config)?;
    if slots < o.slots {
        eprintln!(
            "rexl3 level=warn event=slots_shrunk requested={} granted={slots} reason=\"{:.2} GiB a slot at a window of {window}\"",
            o.slots,
            gib(per_slot)
        );
    }
    let f = Forward::with_call_rows(&cfg, weights, slots, window, prompt_call_rows(o))
        .map_err(|e| forward_error("the forward", e))?;
    let depth = cfg.mtp.as_ref().map_or(0, |m| m.depth);
    let drafter = match mtp_weights {
        Some(m) => Some(Drafter::new(
            DeviceMtp::new(&cfg, m, &weights.embed, &weights.head, slots, window)
                .map_err(|e| forward_error("the MTP drafter", e))?,
            slots,
            depth,
        )),
        None => None,
    };
    let max_drafts = if drafter.is_some() { depth.min(super::mtp::MAX_DEPTH) } else { COPY_DRAFTS };
    let verify_rows = if o.drafting { (slots * (1 + max_drafts)).min(MAX_ROWS) } else { 0 };
    let mut backend = NemoChonkBackend::new(f, drafter, verify_rows).map_err(|e| forward_error("the backend", e))?;
    // decode steps, verify windows and their commits replayed from CUDA graphs, every bit the eager calls'; `REXL3_GRAPHS=0` runs
    // them eagerly (the switch other families read)
    let graphs = std::env::var("REXL3_GRAPHS").map(|v| v != "0").unwrap_or(true);
    if graphs {
        backend = backend.with_graphs().map_err(|e| forward_error("the decode graphs", e))?;
    }
    boot::fact("graphs", if graphs { "on" } else { "off (REXL3_GRAPHS=0)" });

    // the prefix cache, from what is free now
    let spare = mem_available().unwrap_or(0).saturating_sub(o.floor_bytes).saturating_sub(ACTIVATION_RESERVE);
    // the store's units as the memory model prices them (`memory::prefix_snapshot_lines`, `prefix_page_lines`; the store's test
    // holds its buffers to them)
    let (snapshot_bytes, page_bytes) = prefix_unit_bytes(&cfg, with_mtp);
    let budget = cache_budget(o.prefix_cache, spare, snapshot_bytes, page_bytes, window, slots).map_err(ModelError::Config)?;
    let cached = match budget {
        Some(b) => {
            let ns = crate::serve::prefix_namespace(&pack, None);
            backend = backend
                .with_prefix_cache(ns, b.snapshot_slots, b.page_blocks)
                .map_err(|e| forward_error("the prefix cache", e))?;
            eprintln!(
                "rexl3 event=nemochonk_prefix_cache snapshots={} pages={} snapshot_mib={:.1} page_mib={:.2} cache_gib={:.2} spare_gib={:.2}",
                b.snapshot_slots,
                b.page_blocks,
                snapshot_bytes as f64 / 1048576.0,
                page_bytes as f64 / 1048576.0,
                gib(backend.prefix_bytes()),
                gib(spare)
            );
            boot::fact(
                "prefix_cache",
                format!(
                    "on: {} snapshots, {} pages of 256 positions, {:.2} GiB",
                    b.snapshot_slots,
                    b.page_blocks,
                    gib(backend.prefix_bytes())
                ),
            );
            true
        }
        None => {
            boot::fact("prefix_cache", "off");
            false
        }
    };
    eprintln!(
        "rexl3 event=nemochonk_boot slots={slots} window={window} sublayers={} weights_gib={:.2} slot_gib={:.2} drafter={} \
         verify_rows={verify_rows} topk_mib={:.2} load_s={:.1} load_drop_gib={:.2}",
        cfg.blocks.len(),
        gib(weight_bytes),
        gib(per_slot),
        if backend.has_drafter() {
            "mtp"
        } else if o.drafting {
            "copy"
        } else {
            "none"
        },
        backend.own_bytes() as f64 / 1048576.0,
        t.elapsed().as_secs_f64(),
        gib(load_drop)
    );
    boot::fact("slots", slots.to_string());

    // admission charges what the boot set aside: every slot's window and state (the plan of what the boot allocated)
    let plan = memory_plan(&profile, slots, window, budget.unwrap_or(CacheBudget::NONE), spare);
    let pools =
        plan.pools(ModelMemory::from_profile(&profile, 0, 0), slots, window).map_err(|e| ModelError::Config(e.to_string()))?;
    let drafting = o.drafting;
    let make: Box<dyn Fn() -> Box<dyn EngineDrafter>> = if drafting {
        Box::new(move || Box::new(CopyDrafter::new(8, max_drafts)) as Box<dyn EngineDrafter>)
    } else {
        Box::new(|| Box::new(NoDrafts) as Box<dyn EngineDrafter>)
    };
    // no measured step table yet: flat, so the engine's own budget keeps every draft (drafts change speed, never a token)
    let cost = CostModel::from_table(vec![(1, 1.0), (MAX_ROWS, 1.0)]);
    let max_rows = verify_rows.max(slots).min(MAX_ROWS);
    boot::mark("engine_ready", None);
    let engine =
        gb_engine::EngineBuilder::new(backend, pools, EngineConfig { max_rows, max_drafts, cost, drafting }, make).build();
    Ok(if cached { engine.with_prefix_cache(crate::serve::prefix_config_from_env_with(CUT_POLICY)?) } else { engine })
}

/// What the plan adds to the pack's resident tensor bytes for the load itself: the boot counts the loader's arena bytes
/// ([`weight_count`]), the tensors plus the unused tails of the arena's shared 1 GiB blocks (a tensor over half a block gets its
/// own block; smaller ones are placed first-fit). On a GB10 the e55 pack's arena held 0.06 GiB over its tensors with the drafter
/// (59.50 against 59.44 GiB) and 0.003 GiB without it (57.50 against 57.497); the plan adds one whole block.
pub const LOAD_MARGIN: u64 = 1 << 30;

/// The bytes one slot holds at `window` (its KV rows at the window and its fixed state), as the boot prices it.
pub fn slot_bytes(cfg: &NemoChonkConfig, o: &ServeOptions, with_mtp: bool, window: usize) -> Result<u64, ModelError> {
    let mut opts = memory_options(o, with_mtp);
    opts.max_context = window;
    let profile = memory_profile(cfg, &opts).map_err(|e| ModelError::Config(e.to_string()))?;
    Ok(window as u64 * profile.kv_bytes_per_token() + profile.state_bytes_per_slot())
}

/// One window of the plan: a slot's bytes there, the slots the boot would run (or its refusal), and the largest window the
/// asked slots fit in.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowPlan {
    pub window: usize,
    pub slot_bytes: u64,
    pub slots: Result<usize, String>,
    pub largest_window: Option<usize>,
}

/// The plan of one window given `room` (bytes above the weights, the floor and the activation reserve): [`slots_for`] exactly as
/// the boot calls it, and the largest window (at most `cap`) whose `want` slots fit, by bisection over [`slot_bytes`].
pub fn plan_window(
    window: usize,
    want: usize,
    auto: bool,
    room: Option<u64>,
    cap: usize,
    bytes_at: &dyn Fn(usize) -> Result<u64, ModelError>,
) -> Result<WindowPlan, ModelError> {
    let slot = bytes_at(window)?;
    let Some(room) = room else {
        return Ok(WindowPlan { window, slot_bytes: slot, slots: Err("MemAvailable unreadable".into()), largest_window: None });
    };
    let slots = slots_for(want, auto, room, slot);
    let want = want.clamp(1, MAX_ROWS) as u64;
    let fits = |w: usize| -> Result<bool, ModelError> { Ok(bytes_at(w)?.saturating_mul(want) <= room) };
    let largest_window = if !fits(1)? {
        None
    } else if fits(cap)? {
        Some(cap)
    } else {
        let (mut lo, mut hi) = (1usize, cap);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if fits(mid)? {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    };
    Ok(WindowPlan { window, slot_bytes: slot, slots, largest_window })
}

/// `rexl3-serve --plan` for a NemoChonk pack: the weights the boot would load (the pack's tensor bytes, by header, plus
/// [`LOAD_MARGIN`]), what is free now (`MemAvailable`), and at each window a slot's bytes, the slots the boot would run and the largest
/// window the asked slots fit in. Nothing is loaded and no device is touched. `--plan-expert-bpw` is refused: the family plans the
/// pack as it is.
pub fn boot_plan(o: &ServeOptions, q: &crate::family::PlanQuery<'_>) -> Result<String, ModelError> {
    if !q.expert_bits.is_empty() {
        return Err(ModelError::Config(
            "--plan-expert-bpw: the nemochonk family plans the pack at its own rates; leave the flag out".into(),
        ));
    }
    let cfg = NemoChonkConfig::from_dir(&o.model_dir).map_err(ModelError::Config)?;
    let with_mtp = o.drafting && o.spec.uses_mtp() && cfg.mtp.is_some();
    let ck = gb_exl3::checkpoint::scan(&o.model_dir, false).map_err(|e| ModelError::Config(e.to_string()))?;
    let tensors = resident_tensor_bytes(&ck, with_mtp);
    let weights = tensors + LOAD_MARGIN;
    let available = mem_available();
    let room = available.map(|a| boot_room(Some(a), weights, o.floor_bytes));
    let windows: Vec<usize> = if q.windows.is_empty() { vec![o.max_model_len.max(1)] } else { q.windows.to_vec() };
    let cap = cfg.max_context.max(windows.iter().copied().max().unwrap_or(1));
    let bytes_at = |w: usize| slot_bytes(&cfg, o, with_mtp, w);
    let plans =
        windows.iter().map(|&w| plan_window(w, o.slots, o.slots_auto, room, cap, &bytes_at)).collect::<Result<Vec<_>, _>>()?;
    let drafter = if with_mtp {
        "mtp"
    } else if o.drafting {
        "copy"
    } else {
        "none"
    };
    Ok(render_plan(&o.model_dir.display().to_string(), drafter, tensors, available, o, &plans, q.json))
}

fn render_plan(
    dir: &str,
    drafter: &str,
    tensors: u64,
    available: Option<u64>,
    o: &ServeOptions,
    plans: &[WindowPlan],
    json: bool,
) -> String {
    let want = o.slots.clamp(1, MAX_ROWS);
    if json {
        let windows: Vec<serde_json::Value> = plans
            .iter()
            .map(|p| {
                serde_json::json!({
                    "window": p.window,
                    "slot_bytes": p.slot_bytes,
                    "slots": p.slots.as_ref().ok(),
                    "refusal": p.slots.as_ref().err(),
                    "largest_window_for_slots": p.largest_window,
                })
            })
            .collect();
        return serde_json::json!({
            "family": "nemochonk",
            "model": dir,
            "drafter": drafter,
            "tensor_bytes": tensors,
            "load_margin_bytes": LOAD_MARGIN,
            "mem_available_bytes": available,
            "floor_bytes": o.floor_bytes,
            "activation_reserve_bytes": ACTIVATION_RESERVE,
            "slots_asked": want,
            "slots_auto": o.slots_auto,
            "windows": windows,
        })
        .to_string();
    }
    let mut out = format!(
        "NemoChonk boot plan: {dir}\n  weights: {:.2} GiB of tensors (text, drafter {drafter}; no vision) + {:.2} GiB load margin\n",
        gib(tensors),
        gib(LOAD_MARGIN)
    );
    match available {
        Some(a) => {
            out += &format!(
                "  free now: MemAvailable {:.2} GiB, less the floor {:.2} GiB and the activation reserve {:.2} GiB\n",
                gib(a),
                gib(o.floor_bytes),
                gib(ACTIVATION_RESERVE)
            )
        }
        None => out += "  free now: MemAvailable unreadable; slot bytes only\n",
    }
    let asked = if o.slots_auto { format!("up to {want}, the most that fit") } else { format!("{want}") };
    for p in plans {
        out += &format!("  window {}: {:.2} GiB a slot; slots {asked}: ", p.window, gib(p.slot_bytes));
        out += &match &p.slots {
            Ok(n) => format!("{n}"),
            Err(e) => format!("refused ({e})"),
        };
        if let Some(l) = p.largest_window {
            out += &format!("; {want} slots fit up to a window of {l}");
        }
        out += "\n";
    }
    out
}

/// The prefix cache a boot runs with `spare` bytes free: `None` for no cache (`off`, or `auto` with too little room, which is logged),
/// the window rule's budget for `on` / `auto`, the asked size for `--prefix-cache-mib`. An `on` or a size that cannot be held is
/// refused by name with the numbers.
pub fn cache_budget(
    asked: PrefixCacheOption,
    spare: u64,
    snapshot_bytes: u64,
    page_bytes: u64,
    window: usize,
    slots: usize,
) -> Result<Option<CacheBudget>, String> {
    let rule = WindowRule { window_tokens: window as u64, live_slots: slots };
    let (budget, required) = match asked {
        PrefixCacheOption::Off | PrefixCacheOption::Mib(0) => return Ok(None),
        PrefixCacheOption::Auto | PrefixCacheOption::On => {
            let bytes = spare.saturating_sub(cache_margin_bytes(spare));
            (CacheBudget::fit_pages_first(bytes, snapshot_bytes, page_bytes, rule, false), asked == PrefixCacheOption::On)
        }
        PrefixCacheOption::Mib(m) => {
            let bytes = m << 20;
            if bytes > spare {
                return Err(format!(
                    "a prefix cache of {m} MiB does not fit: {:.2} GiB is free above the floor and the activation reserve once the slots \
                     are allocated; lower --prefix-cache-mib or --slots",
                    gib(spare)
                ));
            }
            (CacheBudget::fit_pages_first(bytes, snapshot_bytes, page_bytes, rule, true), true)
        }
    };
    if budget.enabled() {
        return Ok(Some(budget));
    }
    let why = format!(
        "{:.2} GiB is free above the floor and the activation reserve once the slots are allocated; the least cache is {:.2} GiB \
         ({:.1} MiB a snapshot, {:.2} MiB a page of 256 positions)",
        gib(spare),
        gib(CacheBudget::pages_first_minimum_bytes(snapshot_bytes, page_bytes)),
        snapshot_bytes as f64 / 1048576.0,
        page_bytes as f64 / 1048576.0
    );
    if required {
        return Err(format!("the prefix cache does not fit: {why}; lower --slots or --max-model-len"));
    }
    eprintln!("rexl3 level=warn event=prefix_cache_off family=nemochonk reason=\"{why}\"");
    Ok(None)
}

/// The family's cut policy: [`gb_sched::prefix::CutPolicy::interactive`] sized for this tokenizer. Its chat template packs a tool
/// schema and a loop's turns into few tokens: the baseline gate's 12-turn tool loop opens at 114 tokens and grows by 22 a turn
/// on e55, so with the interactive figures (min_cut 128, tail 64, min_gap 128) the first cut is taken on turn 5 and `cached_tokens`
/// reads 0, 0, 0, 0, 0, 138, ..., 270. With these (the Inkling2 family's figures) it reads 0, 82, 82, 82, 148, ..., 280: a hit from
/// turn 2 and an entry every third turn, measured on a GB10. A snapshot is 27 MiB of the store; the environment's overrides still decide
/// (`REXL3_PREFIX_*`).
pub const CUT_POLICY: gb_sched::prefix::CutPolicy =
    gb_sched::prefix::CutPolicy { min_cut: 64, tail: 32, ghost_min_gain: 256, min_gap: 64 };

#[cfg(test)]
mod tests {
    use super::*;

    /// The boot plans from counts: the weights are the loader's arena bytes (or the pack's resident tensors when it has none), and
    /// the room is what was free before the load less them, so two boots of one pack on one box plan the same slots and the same
    /// admission whatever the page cache did during the load.
    #[test]
    fn two_boots_of_one_pack_plan_the_same() {
        use gb_exl3::checkpoint::{Checkpoint, Entry};
        let mut ck = Checkpoint::default();
        let e = |n: u64| Entry { file: "a".into(), dtype: "BF16".into(), shape: vec![n as usize], offsets: (0, n) };
        for (name, n) in [("tok_embeddings.weight", 1000u64), ("mtp_norm.weight", 7), ("vision_encoder.ln_pre.weight", 500)] {
            ck.plain.insert(name.into(), e(n));
        }
        assert_eq!(resident_tensor_bytes(&ck, true), 1007);
        assert_eq!(resident_tensor_bytes(&ck, false), 1000);
        assert_eq!(weight_count(0, &ck, true), 1007, "a serial load counts the tensors");
        assert_eq!(weight_count(64 << 30, &ck, true), 64 << 30, "a pipelined load counts its arena");
        let gib = 1u64 << 30;
        let plan = |before: u64| {
            let w = weight_count(59 * gib + gib / 2, &ck, true);
            let room = boot_room(Some(before), w, 8 * gib);
            (w, room, slots_for(8, true, room, 3 * gib / 2))
        };
        // the same box, two boots: the same plan (the MemAvailable reading after the load no longer enters it)
        assert_eq!(plan(116 * gib), plan(116 * gib));
        let (w, room, slots) = plan(116 * gib);
        assert_eq!(w, 59 * gib + gib / 2);
        assert_eq!(room, 116 * gib - w - 8 * gib - ACTIVATION_RESERVE);
        assert_eq!(slots, Ok(8));
        assert_eq!(boot_room(None, w, 8 * gib), 0);
    }

    #[test]
    fn the_cache_is_sized_by_the_window_rule_or_refused_with_the_numbers() {
        let (g, m) = (1u64 << 30, 1u64 << 20);
        // 27 MiB a snapshot, 1.3 MiB a page (the full model's figures, rounded)
        let (snap, page) = (27 * m, 1_351_680);
        let off = cache_budget(PrefixCacheOption::Off, 50 * g, snap, page, 262_144, 2).unwrap();
        assert!(off.is_none());
        let auto = cache_budget(PrefixCacheOption::Auto, 50 * g, snap, page, 262_144, 2).unwrap().unwrap();
        assert!(auto.enabled() && auto.bytes() <= 50 * g - cache_margin_bytes(50 * g), "{auto:?}");
        assert!(auto.page_blocks >= 1024, "a full-window entry fits: {auto:?}");
        // too little room: auto runs without, on refuses with the numbers
        assert!(cache_budget(PrefixCacheOption::Auto, m, snap, page, 262_144, 2).unwrap().is_none());
        let e = cache_budget(PrefixCacheOption::On, m, snap, page, 262_144, 2).unwrap_err();
        assert!(e.contains("does not fit") && e.contains("GiB"), "{e}");
        // an asked size: held when it fits, refused when it does not
        let b = cache_budget(PrefixCacheOption::Mib(4096), 10 * g, snap, page, 262_144, 2).unwrap().unwrap();
        assert!(b.enabled() && b.bytes() <= 4096 * m, "{b:?}");
        assert!(cache_budget(PrefixCacheOption::Mib(4096), 2 * g, snap, page, 262_144, 2).unwrap_err().contains("4096 MiB"));
    }

    /// The plan's pools admit exactly what the boot set aside, as the boot's own admission did before the plan: every slot's whole
    /// window and state, the window as the context limit and every slot's window as the pool.
    #[test]
    fn the_memory_plan_admits_the_slots_window_and_state_and_carries_the_cache() {
        let cfg = super::super::config::tests::real();
        let profile = memory_profile(&cfg, &crate::memory::MemoryOptions::serving_defaults()).unwrap();
        let (slots, window) = (8, 262_144);
        let per_slot = window as u64 * profile.kv_bytes_per_token() + profile.state_bytes_per_slot();
        let cache = CacheBudget { snapshot_slots: 16, page_blocks: 2048, snapshot_bytes: 27 << 20, page_bytes: 1_351_680 };
        let plan = memory_plan(&profile, slots, window, cache, 30 << 30);
        let pools = plan.pools(ModelMemory::from_profile(&profile, 0, 0), slots, window).unwrap();
        assert_eq!(pools.admission().capacity(), per_slot * slots as u64);
        assert_eq!(pools.admission().kv_tokens(), Some((slots * window) as u64));
        assert_eq!(pools.admission().request_limit(), Some(window as u64));
        assert_eq!(pools.hand_derived_reason(), None);
        assert_eq!((pools.cache().snapshot_slots, pools.cache().page_blocks), (16, 2048));
        assert_eq!(pools.kv().live_pages(), slots * window / BLOCK_TOKENS);
        assert_eq!(pools.kv().cache_pages(), 2048);
        assert_eq!(
            plan.planned_bytes(slots),
            ACTIVATION_RESERVE + per_slot * slots as u64 + cache.bytes(),
            "the plan prices what the boot allocated"
        );
    }

    #[test]
    fn slots_fit_the_room_or_are_refused_with_the_numbers() {
        let g = 1u64 << 30;
        assert_eq!(slots_for(4, false, 10 * g, 2 * g), Ok(4));
        assert_eq!(slots_for(8, true, 10 * g, 2 * g), Ok(5), "auto takes the most that fit");
        let e = slots_for(8, false, 10 * g, 2 * g).unwrap_err();
        assert!(e.contains("8 slots need 16.00 GiB") && e.contains("5 fit"), "{e}");
        assert!(slots_for(1, true, g, 2 * g).is_err(), "not even one slot fits");
        assert_eq!(slots_for(500, true, 1000 * g, g), Ok(MAX_ROWS), "one call holds every slot's row");
    }
}
