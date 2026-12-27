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
//! **`--prefix-cache pool`** (`super::pool`) is planned before anything is allocated, from the same room ([`pool_plan`]): the slots' windows,
//! a rounding page a slot, the write-ahead reserve and two snapshot slots, by the planner the other families' pool caches use. The cache
//! has no pages of its own; more snapshot slots are bought from what the room has left past `plan::POOL_UNPROVEN_SPARE_BYTES`.
//!
//! **Images** ([`ImageTerms`]). A boot that serves images loads the tower after the text weights and counts what it allocates (its weights
//! and one encode's working memory) with them. Every slot is charged the rows of the images its request may hold beside its window; the
//! encoder may hold no more than that ([`publish_images`]). A boot without images (`--no-vision`, a pack without a tower) has none of these
//! terms, so its plan is the one it had before the family had a tower.
//!
//! **The weights live for the process.** The forward and the drafter borrow them; the boot leaks them once (one allocation for the
//! life of the server, as the device copies are).

use super::backend::{Drafter, NemoChonkBackend};
use super::config::NemoChonkConfig;
use super::forward::{Forward, ForwardError, MAX_ROWS};
use super::memory::{boot_reserve, image_memory, memory_profile, memory_profile_for, prefix_unit_bytes, ACTIVATION_RESERVE};
use super::mtp_device::DeviceMtp;
use super::split::{OneRank, Share};
use super::vision::{ImageTower, TowerOptions};
use super::vision_serve::Encoder;
use super::weights::{MtpWeights, NemoChonkWeights};
use crate::error::ModelError;
use crate::kvtables::BLOCK_TOKENS;
use crate::loadctx::LoadCtx;
use crate::pack::Pack;
use crate::plan::{plan_memory_pool_cached_reserved, pool_write_ahead_pages, MemoryPlan, POOL_UNPROVEN_SPARE_BYTES};
use crate::serve::{mem_available, memory_options, FeatureBudget, PrefixCacheOption, ServeOptions, VisionService};
use gb_cuda::nck_geom::Geom;
use gb_engine::{boot, Drafter as EngineDrafter, Engine, EngineConfig, NoDrafts};
use gb_exl3::loadstats::{self, Stage};
use gb_sched::prefix::{cache_margin_bytes, CacheBudget, WindowRule, MIN_CACHE_SNAPSHOT_SLOTS};
use gb_sched::{CostModel, MemoryProfile, ModelMemory, VisionMemory};
use gb_spec::CopyDrafter;
use std::sync::Arc;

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
    boot_room_with(before, weights, floor, ACTIVATION_RESERVE)
}

/// [`boot_room`] with the reserve of the model and the share ([`boot_reserve_for`]).
pub fn boot_room_with(before: Option<u64>, weights: u64, floor: u64, reserve: u64) -> u64 {
    before.unwrap_or(0).saturating_sub(weights).saturating_sub(floor).saturating_sub(reserve)
}

/// The activation reserve of a boot at `window` ([`boot_reserve`]), its prompt calls at the rows the boot gives them. `share` and
/// `exchange_bytes` are a rank's ([`Share::whole`] and 0 on one node).
pub fn boot_reserve_for(
    cfg: &NemoChonkConfig,
    share: &Share,
    exchange_bytes: u64,
    o: &ServeOptions,
    with_mtp: bool,
    window: usize,
) -> Result<u64, ModelError> {
    let mut opts = memory_options(o, with_mtp);
    (opts.prefill_rows, opts.max_context) = (prompt_call_rows(o), window);
    let profile = memory_profile_for(cfg, share, exchange_bytes, &opts).map_err(|e| ModelError::Config(e.to_string()))?;
    Ok(boot_reserve(cfg, share, &profile))
}

/// The bytes this process has asked the driver for since it began: device memory (`Stage::Malloc`) or pinned host memory (`Stage::Pin`).
fn asked_for(stage: Stage) -> u64 {
    loadstats::snapshot().iter().filter(|r| r.stage == stage).map(|r| r.bytes).sum()
}

/// What serving images takes of a boot's memory. Nothing ([`ImageTerms::default`]) when it serves none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageTerms {
    /// The tower's weights, the working memory of one encode and the encoder's read-back memory: what loading it allocates.
    pub tower: u64,
    /// The rows of the images one request may hold: what each slot is charged beside its window.
    pub rows_per_slot: u64,
    /// The patches of the largest image, which the working memory is sized for.
    pub max_patches: usize,
    /// Host memory in which rank 0 of a group sends a slice's rows ([`ImageTerms::sent`]); nothing on one node.
    pub wire: u64,
}

impl ImageTerms {
    /// The terms of a boot with the options `o`. A group's rank 0 asks for its own; the other rank holds no tower and serves no image.
    pub fn of(cfg: &NemoChonkConfig, o: &ServeOptions) -> Result<Self, ModelError> {
        let (Some(v), Some(limits)) = (&cfg.vision, memory_options(o, false).vision) else { return Ok(Self::default()) };
        let side = super::image_preprocessing(v, limits.max_image_tokens)?.side_cells();
        let m = image_memory(cfg, &limits)?.expect("the pack has a tower");
        Ok(Self::priced(&m, limits.concurrent_images(1), side * side * v.merge * v.merge))
    }

    /// The terms of a tower of the memory `m`, with `images` images a slot of up to `max_patches` patches.
    fn priced(m: &VisionMemory, images: u64, max_patches: usize) -> Self {
        Self {
            tower: m.weight_bytes.unwrap_or(0) + m.encoder_scratch_bytes,
            rows_per_slot: images * m.feature_bytes_per_image,
            max_patches,
            wire: 0,
        }
    }

    /// These terms on a rank that sends the rows of its slices, of up to `call_rows` rows of `dim` values: the rows read back, and the
    /// frame they are written into, which grows by doubling (the old buffer beside one of up to twice the rows).
    pub fn sent(self, call_rows: usize, dim: usize) -> Self {
        let rows = (call_rows * dim * 2) as u64;
        Self { wire: if self.max_patches == 0 { 0 } else { 4 * rows }, ..self }
    }

    /// The rows of the images `slots` slots may hold.
    pub fn rows(&self, slots: usize) -> u64 {
        self.rows_per_slot * slots as u64
    }

    /// Loads the tower these terms are of, `None` when they are nothing. A tower that allocates more is a bug of the plan and refused. What
    /// it allocates is counted where the driver is asked for it, not worked out again; the encoder's pinned memory comes later
    /// ([`Encoder::new`]).
    pub fn load(&self, pack: &Pack, cfg: &NemoChonkConfig, o: &ServeOptions) -> Result<Option<ImageTower>, ModelError> {
        if self.max_patches == 0 {
            return Ok(None);
        }
        let t = std::time::Instant::now();
        let options = TowerOptions { max_patches: self.max_patches, floor_bytes: o.floor_bytes };
        let before = asked_for(Stage::Malloc);
        let tower = ImageTower::load(pack, &o.model_dir, &cfg.geom, &options)?;
        let took = asked_for(Stage::Malloc) - before + super::vision_serve::READ_BACK as u64;
        if took > self.tower {
            return Err(ModelError::Config(format!(
                "the image tower takes {took} bytes and the memory plan says {}",
                self.tower
            )));
        }
        eprintln!(
            "rexl3 event=nemochonk_vision_loaded max_patches={} weights_gib={:.3} scratch_gib={:.3} rows_gib_a_slot={:.3} load_s={:.1}",
            self.max_patches,
            gib(tower.weight_bytes()),
            gib(tower.scratch_bytes()),
            gib(self.rows_per_slot),
            t.elapsed().as_secs_f64()
        );
        boot::mark("vision_loaded", Some(gib(took)));
        Ok(Some(tower))
    }
}

/// Hands the tower to the server as its image encoder, once everything else is allocated: no request with an image arrives before. The
/// rows alive at once are bounded by what the plan set aside for them.
pub fn publish_images(o: &ServeOptions, cfg: &NemoChonkConfig, tower: Option<ImageTower>, rows: u64) -> Result<(), ModelError> {
    if let (Some(slot), Some(v), Some(tower)) = (&o.vision, &cfg.vision, tower) {
        let side = super::image_preprocessing(v, o.max_image_tokens)?.side_cells();
        let encoder = Encoder::new(tower, FeatureBudget::new(rows), cfg.geom.dim, side)?;
        let _ = slot.set(Arc::new(VisionService::new(Box::new(encoder), super::vision_serve::span_tokens((side, side)))));
    }
    Ok(())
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

/// Refuses before the load what the check after it would refuse: [`slots_for`] in the room `weights` bytes leave. A load that can
/// not end in a serving engine must not begin: it fills the node's memory on the way to its refusal, and a GB10 that runs out can
/// hang. `weights` is the least the load takes (the pack's tensors, [`resident_tensor_bytes`]: an arena never holds fewer; a
/// rank's part of them in a group), so a boot refused here would be refused with the weights in memory ([`weight_count`]) as
/// well.
pub fn check_before_load(
    before: Option<u64>,
    weights: u64,
    o: &ServeOptions,
    reserve: u64,
    (per_slot, fixed): (u64, u64),
) -> Result<(), String> {
    let room = boot_room_with(before, weights, o.floor_bytes, reserve).saturating_sub(fixed);
    slots_for(o.slots, o.slots_auto, room, per_slot).map(|_| ()).map_err(|e| {
        format!(
            "nothing was loaded: the weights take {:.2} GiB of the {:.2} GiB this node has free, beside a floor of {:.2} GiB and \
             {:.2} GiB for the calls: {}",
            gib(weights),
            gib(before.unwrap_or(0)),
            gib(o.floor_bytes),
            gib(reserve),
            // fewer slots make no room for the weights
            if room > 0 { e } else { "no slot fits beside them".into() }
        )
    })
}

/// The memory plan of a boot that has sized its slots and its prefix cache: what the forward allocated, stated in the plan's terms.
/// Each slot owns its whole window from the start, so the pool is `window` positions a slot in pages of [`BLOCK_TOKENS`] and admission
/// may hand out exactly the slots' window and state (`per slot x slots`, the weights and the reserve already taken out by the boot).
/// The prefix cache keeps its own pages (`cache`, the backend's store), on top of the pool. `spare` is what the boot measured free
/// above the floor and the activation reserve once the slots were allocated.
pub fn memory_plan(profile: &MemoryProfile, slots: usize, window: usize, cache: CacheBudget, spare: u64) -> MemoryPlan {
    memory_plan_with(profile, ACTIVATION_RESERVE, slots, window, cache, spare)
}

/// [`memory_plan`] with the reserve the boot held back.
pub fn memory_plan_with(
    profile: &MemoryProfile,
    reserve: u64,
    slots: usize,
    window: usize,
    cache: CacheBudget,
    spare: u64,
) -> MemoryPlan {
    let kv_tokens = (slots * window) as u64;
    let state = profile.state_bytes_per_slot();
    MemoryPlan {
        kv_blocks: slots * window.div_ceil(BLOCK_TOKENS),
        block_bytes: BLOCK_TOKENS as u64 * profile.kv_bytes_per_token(),
        state_bytes_per_slot: state,
        kv_tokens,
        admit_bytes: kv_tokens * profile.kv_bytes_per_token() + state * slots as u64,
        engine_reserve_bytes: reserve,
        vision_reserve_bytes: 0,
        cache,
        spare_bytes: spare,
        wq_budget_bytes: 0,
        draft_bytes: 0,
    }
}

/// What a slot takes at `window`, and what a boot takes once whatever its slots: the slot's KV bytes and state (and nothing else) when the
/// slots own their pages; with `--prefix-cache pool` (`pool_snapshot`: the bytes of a snapshot slot) whole pages and the rounding page
/// the pool keeps a slot, and the least snapshot slots, the write-ahead reserve of up to `asked` slots and the pool's guard page.
pub fn slot_terms(profile: &MemoryProfile, window: usize, pool_snapshot: Option<u64>, asked: usize) -> (u64, u64) {
    let state = profile.state_bytes_per_slot();
    match pool_snapshot {
        None => (window as u64 * profile.kv_bytes_per_token() + state, 0),
        Some(snapshot) => {
            let page = profile.kv_page_bytes();
            let reserve = pool_write_ahead_pages(asked.clamp(1, MAX_ROWS)) as u64;
            let fixed = MIN_CACHE_SNAPSHOT_SLOTS * snapshot + (reserve + GUARD_PAGES) * page;
            ((window.div_ceil(BLOCK_TOKENS) as u64 + 1) * page + state, fixed)
        }
    }
}

/// Pages of the pool's buffers beyond the pool ([`gb_cuda::nck_dsa::BlockTable::pooled`]).
const GUARD_PAGES: u64 = 1;

/// The plan of a `--prefix-cache pool` boot of `slots` slots of `window` positions with `room` bytes above the weights, the floor and
/// `reserve`: every slot's window in one pool the cache's entries share, and no pages of the cache's own. The pool's guard page is nobody's
/// to admit, so the plan counts it with the engine's reserve. Refused by name when the pool would hold less than the slots' windows, which
/// [`slots_for`] over [`slot_terms`] rules out.
pub fn pool_plan(
    profile: &MemoryProfile,
    reserve: u64,
    room: u64,
    slots: usize,
    window: usize,
    snapshot_bytes: u64,
) -> Result<MemoryPlan, String> {
    let tokens = (slots * window) as u64;
    let guard = GUARD_PAGES * profile.kv_page_bytes();
    // the planner takes the profile's own engine reserve out of the free bytes; the room has the boot's out already
    let mut plan = plan_memory_pool_cached_reserved(
        profile,
        room.saturating_sub(guard) + profile.engine_reserve_bytes(),
        0,
        slots,
        tokens,
        0,
        snapshot_bytes,
        0,
        window as u64,
        true,
        POOL_UNPROVEN_SPARE_BYTES,
    )
    .map_err(|e| format!("--prefix-cache pool: {e}"))?;
    if plan.kv_tokens < tokens {
        return Err(format!(
            "--prefix-cache pool: a pool of {} tokens for {slots} slots of {window} in {:.2} GiB; lower --slots or --max-model-len",
            plan.kv_tokens,
            gib(room)
        ));
    }
    plan.engine_reserve_bytes = reserve + guard;
    Ok(plan)
}

/// The snapshot slots of a pool-page cache: what the rule wants for the boot's slots and the pool's size, and what
/// [`pool_plan`] granted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolSnapshots {
    pub wanted: u64,
    pub granted: u64,
}

impl PoolSnapshots {
    pub fn of(plan: &MemoryPlan, slots: usize, window: usize) -> Self {
        let rule = WindowRule { window_tokens: window as u64, live_slots: slots };
        let (tokens, bytes) = ((plan.kv_blocks * BLOCK_TOKENS) as u64, plan.kv_blocks as u64 * plan.block_bytes);
        let wanted = rule.pool_wanted_slots(tokens, bytes, plan.cache.snapshot_bytes);
        Self { wanted, granted: plan.cache.snapshot_slots as u64 }
    }
}

/// The line that says the prefix cache is on, printed once a boot (by rank 0 in a group): the entries and the pages it may keep, the
/// KV pool's own `pool_pages` when they live there. The gate and the recipes read `snapshots=N pages=M`.
pub fn prefix_cache_line(b: &CacheBudget, pool_pages: Option<usize>, spare: u64) -> String {
    let mib = |bytes: u64| bytes as f64 / 1048576.0;
    format!(
        "rexl3 event=nemochonk_prefix_cache snapshots={} pages={} mode={} snapshot_mib={:.1} page_mib={:.2} cache_gib={:.2} spare_gib={:.2}",
        b.snapshot_slots,
        pool_pages.unwrap_or(b.page_blocks),
        if pool_pages.is_some() { "pool" } else { "on" },
        mib(b.snapshot_bytes),
        mib(b.page_bytes),
        gib(b.bytes()),
        gib(spare)
    )
}

/// The boot fact of a pool-page cache.
pub fn pool_cache_fact(plan: &MemoryPlan, slots: usize, window: usize) -> String {
    let s = PoolSnapshots::of(plan, slots, window);
    format!(
        "pool: {} snapshots granted of {} wanted ({:.2} GiB), entries in the {} KV pages of 256 positions, none of its own",
        s.granted,
        s.wanted,
        gib(plan.cache.bytes()),
        plan.kv_blocks
    )
}

pub fn build_engine(o: &ServeOptions) -> Result<Engine<NemoChonkBackend<'static>>, ModelError> {
    boot::checkpoint();
    let cfg = NemoChonkConfig::from_dir(&o.model_dir).map_err(ModelError::Config)?;
    let with_mtp = o.drafting && o.spec.uses_mtp() && cfg.mtp.is_some();
    let profile = memory_profile(&cfg, &memory_options(o, with_mtp)).map_err(|e| ModelError::Config(e.to_string()))?;
    let window = o.max_model_len;
    let reserve = boot_reserve_for(&cfg, &Share::whole(&cfg), 0, o, with_mtp, window)?;
    // the store's units as the memory model prices them (`memory::prefix_snapshot_lines`, `prefix_page_lines`; the store's test
    // holds its buffers to them)
    let (snapshot_bytes, page_bytes) = prefix_unit_bytes(&cfg, with_mtp);
    let (slot_bytes, fixed) = slot_terms(&profile, window, o.prefix_pool.then_some(snapshot_bytes), o.slots);
    let images = ImageTerms::of(&cfg, o)?;
    let per_slot = slot_bytes + images.rows_per_slot;
    crate::shapes::check_driver(&gb_cuda::rt::versions()).map_err(ModelError::Config)?;
    gb_cuda::rt::init_context()?;
    boot::mark("cuda_ready", None);
    crate::serve::boot_checkpoint()?;

    // the weights: what the loader allocates for them (a count, not a reading: two boots of one pack plan the same slots); the
    // drop of MemAvailable across the load is logged beside it (page-cache activity moves it by most of a GiB between boots)
    let before = mem_available();
    let t = std::time::Instant::now();
    let pack = Pack::open(&o.model_dir)?;
    let least = resident_tensor_bytes(&pack.ck, with_mtp) + images.tower;
    check_before_load(before, least, o, reserve, (per_slot, fixed)).map_err(|e| {
        let two = if cfg.geom == Geom::FLASH { "; two nodes hold this model: start a rank on each (--tp-ranks 2)" } else { "" };
        ModelError::Config(format!("{e}{two}"))
    })?;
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
    let tower = images.load(&pack, &cfg, o)?;

    // the slots the box holds at the window
    let room = boot_room_with(before, weight_bytes + images.tower, o.floor_bytes, reserve);
    let slots = slots_for(o.slots, o.slots_auto, room.saturating_sub(fixed), per_slot).map_err(ModelError::Config)?;
    let rows = images.rows(slots);
    let pooled = match o.prefix_pool {
        true => Some(
            pool_plan(&profile, reserve, room.saturating_sub(rows), slots, window, snapshot_bytes).map_err(ModelError::Config)?,
        ),
        false => None,
    };
    if slots < o.slots {
        eprintln!(
            "rexl3 level=warn event=slots_shrunk requested={} granted={slots} reason=\"{:.2} GiB a slot at a window of {window}\"",
            o.slots,
            gib(per_slot)
        );
    }
    let one = Arc::new(OneRank::new(&cfg));
    let pool_pages = pooled.as_ref().map(|p| p.kv_blocks);
    let f = Forward::with_pages(&cfg, weights, slots, window, prompt_call_rows(o), one.clone(), pool_pages)
        .map_err(|e| forward_error("the forward", e))?;
    let depth = if mtp_weights.is_some() { super::tp_boot::draft_depth(&cfg)? } else { 0 };
    let drafter = match mtp_weights {
        Some(m) => Some(Drafter::new(
            DeviceMtp::with_table(&cfg, m, &weights.embed, &weights.head, slots, window, one, f.pool_table())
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

    // the prefix cache, from what is free now and not promised to the images' rows
    let spare = mem_available().unwrap_or(0).saturating_sub(o.floor_bytes).saturating_sub(reserve).saturating_sub(rows);
    let budget = match pooled.as_ref() {
        Some(p) => Some(p.cache),
        None => cache_budget(o.prefix_cache, spare, snapshot_bytes, page_bytes, window, slots).map_err(ModelError::Config)?,
    };
    let cached = match budget {
        Some(b) if pooled.is_some() => {
            let ns = crate::serve::prefix_namespace(&pack, None);
            backend = backend.with_pool_prefix_cache(ns, b).map_err(|e| forward_error("the prefix cache", e))?;
            let plan = pooled.as_ref().expect("checked");
            eprintln!("{}", prefix_cache_line(&b, Some(plan.kv_blocks), spare));
            boot::fact("prefix_cache", pool_cache_fact(plan, slots, window));
            true
        }
        Some(b) => {
            let ns = crate::serve::prefix_namespace(&pack, None);
            backend = backend
                .with_prefix_cache(ns, b.snapshot_slots, b.page_blocks)
                .map_err(|e| forward_error("the prefix cache", e))?;
            eprintln!("{}", prefix_cache_line(&b, None, spare));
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
        gib(slot_bytes),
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
    let mut plan =
        pooled.unwrap_or_else(|| memory_plan_with(&profile, reserve, slots, window, budget.unwrap_or(CacheBudget::NONE), spare));
    plan.vision_reserve_bytes = rows;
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
    publish_images(o, &cfg, tower, rows)?;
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
    Ok(boot_slot_terms(cfg, o, with_mtp, window)?.0)
}

/// The memory profile of the boot `o` asks for at `window`.
fn boot_profile(cfg: &NemoChonkConfig, o: &ServeOptions, with_mtp: bool, window: usize) -> Result<MemoryProfile, ModelError> {
    let mut opts = memory_options(o, with_mtp);
    opts.max_context = window;
    memory_profile(cfg, &opts).map_err(|e| ModelError::Config(e.to_string()))
}

/// [`slot_terms`] of the boot `o` asks for.
fn boot_slot_terms(cfg: &NemoChonkConfig, o: &ServeOptions, with_mtp: bool, window: usize) -> Result<(u64, u64), ModelError> {
    let profile = boot_profile(cfg, o, with_mtp, window)?;
    let snapshot = o.prefix_pool.then(|| prefix_unit_bytes(cfg, with_mtp).0);
    Ok(slot_terms(&profile, window, snapshot, o.slots))
}

/// One window of the plan: a slot's bytes there, the slots the boot would run (or its refusal), and the largest window the
/// asked slots fit in. With `--prefix-cache pool`, the cache's snapshot slots at those slots.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowPlan {
    pub window: usize,
    pub slot_bytes: u64,
    pub slots: Result<usize, String>,
    pub largest_window: Option<usize>,
    pub snapshots: Option<PoolSnapshots>,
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
    plan_window_at(window, want, auto, &|_| Ok(room), cap, bytes_at)
}

/// [`plan_window`] where the room depends on the window (the reserve of a boot grows with it, [`boot_reserve_for`]).
pub fn plan_window_at(
    window: usize,
    want: usize,
    auto: bool,
    room_at: &dyn Fn(usize) -> Result<Option<u64>, ModelError>,
    cap: usize,
    bytes_at: &dyn Fn(usize) -> Result<u64, ModelError>,
) -> Result<WindowPlan, ModelError> {
    let slot = bytes_at(window)?;
    let Some(room) = room_at(window)? else {
        let slots = Err("MemAvailable unreadable".into());
        return Ok(WindowPlan { window, slot_bytes: slot, slots, largest_window: None, snapshots: None });
    };
    let slots = slots_for(want, auto, room, slot);
    let want = want.clamp(1, MAX_ROWS) as u64;
    let fits = |w: usize| -> Result<bool, ModelError> { Ok(bytes_at(w)?.saturating_mul(want) <= room_at(w)?.unwrap_or(0)) };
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
    Ok(WindowPlan { window, slot_bytes: slot, slots, largest_window, snapshots: None })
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
    let images = ImageTerms::of(&cfg, o)?;
    let weights = tensors + LOAD_MARGIN + images.tower;
    let available = mem_available();
    let share = Share::whole(&cfg);
    let reserve_at = |w: usize| boot_reserve_for(&cfg, &share, 0, o, with_mtp, w);
    let room_at = |w: usize| -> Result<Option<u64>, ModelError> {
        let (reserve, fixed) = (reserve_at(w)?, boot_slot_terms(&cfg, o, with_mtp, w)?.1);
        Ok(available.map(|a| boot_room_with(Some(a), weights, o.floor_bytes, reserve).saturating_sub(fixed)))
    };
    let windows: Vec<usize> = if q.windows.is_empty() { vec![o.max_model_len.max(1)] } else { q.windows.to_vec() };
    let cap = cfg.max_context.max(windows.iter().copied().max().unwrap_or(1));
    let bytes_at = |w: usize| Ok(slot_bytes(&cfg, o, with_mtp, w)? + images.rows_per_slot);
    let mut plans = windows
        .iter()
        .map(|&w| plan_window_at(w, o.slots, o.slots_auto, &room_at, cap, &bytes_at))
        .collect::<Result<Vec<_>, _>>()?;
    if o.prefix_pool {
        // the cache each boot would get, by the boot's own planner
        let snapshot = prefix_unit_bytes(&cfg, with_mtp).0;
        for p in &mut plans {
            let Ok(slots) = p.slots else { continue };
            let reserve = reserve_at(p.window)?;
            let room = boot_room_with(available, weights, o.floor_bytes, reserve).saturating_sub(images.rows(slots));
            let profile = boot_profile(&cfg, o, with_mtp, p.window)?;
            let plan = pool_plan(&profile, reserve, room, slots, p.window, snapshot).map_err(ModelError::Config)?;
            p.snapshots = Some(PoolSnapshots::of(&plan, slots, p.window));
        }
    }
    // the largest reserve of the windows asked for (the same at every window for Nano)
    let reserve = windows.iter().map(|&w| reserve_at(w)).collect::<Result<Vec<_>, _>>()?.into_iter().max().unwrap_or(0);
    let drafter = if with_mtp {
        "mtp"
    } else if o.drafting {
        "copy"
    } else {
        "none"
    };
    Ok(render_plan(&o.model_dir.display().to_string(), drafter, tensors, images, available, reserve, o, &plans, q.json))
}

#[allow(clippy::too_many_arguments)]
fn render_plan(
    dir: &str,
    drafter: &str,
    tensors: u64,
    images: ImageTerms,
    available: Option<u64>,
    reserve: u64,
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
                    "cache_snapshots_wanted": p.snapshots.map(|s| s.wanted),
                    "cache_snapshots_granted": p.snapshots.map(|s| s.granted),
                })
            })
            .collect();
        let mut plan = serde_json::json!({
            "family": "nemochonk",
            "model": dir,
            "drafter": drafter,
            "tensor_bytes": tensors,
            "load_margin_bytes": LOAD_MARGIN,
            "mem_available_bytes": available,
            "floor_bytes": o.floor_bytes,
            "activation_reserve_bytes": reserve,
            "slots_asked": want,
            "slots_auto": o.slots_auto,
            "windows": windows,
        });
        if images != ImageTerms::default() {
            plan["image_tower_bytes"] = images.tower.into();
            plan["image_rows_bytes_a_slot"] = images.rows_per_slot.into();
        }
        return plan.to_string();
    }
    let vision = if images == ImageTerms::default() { "; no vision" } else { "" };
    let mut out = format!(
        "NemoChonk boot plan: {dir}\n  weights: {:.2} GiB of tensors (text, drafter {drafter}{vision}) + {:.2} GiB load margin\n",
        gib(tensors),
        gib(LOAD_MARGIN)
    );
    if images != ImageTerms::default() {
        out += &format!(
            "  images: {:.2} GiB for the tower and one encode, {:.3} GiB of image rows in every slot below\n",
            gib(images.tower),
            gib(images.rows_per_slot)
        );
    }
    match available {
        Some(a) => {
            out += &format!(
                "  free now: MemAvailable {:.2} GiB, less the floor {:.2} GiB and the activation reserve {:.2} GiB\n",
                gib(a),
                gib(o.floor_bytes),
                gib(reserve)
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
        if let Some(s) = p.snapshots {
            out += &format!("; the cache in the KV pool: {} snapshots granted of {} wanted", s.granted, s.wanted);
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
    use crate::memory::MemoryOptions;
    use gb_sched::prefix::POOL_TOKENS_PER_SNAPSHOT;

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

    /// A model that can not fit is refused before its first byte is read, and never one the check over the loaded weights would
    /// let through: the loader's arena holds the tensors and the unused tails of its blocks.
    #[test]
    fn a_model_that_does_not_fit_is_refused_before_it_is_loaded() {
        let g = 1u64 << 30;
        let mut o = ServeOptions::new("/nonexistent".into());
        (o.slots, o.slots_auto, o.floor_bytes) = (4, false, 5 * g);
        // the Flash pack at the 262K window: the whole of it on one GB10, and a rank's half
        let (reserve, terms) = (7 * g, (2 * g + g / 8, g / 4));
        let e = check_before_load(Some(116 * g), 141 * g, &o, reserve, terms).unwrap_err();
        assert!(e.contains("nothing was loaded: the weights take 141.00 GiB of the 116.00 GiB") && !e.contains("--slots"), "{e}");
        assert!(check_before_load(Some(116 * g), 71 * g, &o, reserve, terms).is_ok());
        let e = check_before_load(Some(90 * g), 71 * g, &o, reserve, terms).unwrap_err();
        assert!(e.contains("3 fit; lower --slots or --max-model-len"), "{e}");
        assert!(check_before_load(None, 0, &o, reserve, terms).is_err(), "nothing is known to be free");
        let mut refused = 0;
        for free in (0..160).step_by(3) {
            for (tensors, tails) in [(0, 0), (8, 1), (59, 0), (59, 1), (71, 3), (141, 1)] {
                for (slots, auto) in [(1, false), (4, false), (8, false), (8, true)] {
                    (o.slots, o.slots_auto) = (slots, auto);
                    let room = boot_room_with(Some(free * g), (tensors + tails) * g, o.floor_bytes, reserve);
                    let after = slots_for(slots, auto, room.saturating_sub(terms.1), terms.0);
                    let before = check_before_load(Some(free * g), tensors * g, &o, reserve, terms);
                    assert!(before.is_ok() || after.is_err(), "{free} GiB free, {tensors} + {tails}, {slots} slots: {before:?}");
                    refused += before.is_err() as usize;
                }
            }
        }
        assert!(refused > 100, "{refused}");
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

    /// `--plan` says what the pool-page cache would be granted of what it wants, in the text and in the JSON, and nothing for another cache.
    #[test]
    fn the_plan_reports_the_snapshots_granted_and_wanted() {
        let o = ServeOptions::new(std::path::PathBuf::from("/nonexistent"));
        let said = |snapshots, json| {
            let p = WindowPlan { window: 262_144, slot_bytes: 1 << 30, slots: Ok(4), largest_window: None, snapshots };
            render_plan("a pack", "mtp", 1 << 30, ImageTerms::default(), Some(100 << 30), 1 << 30, &o, &[p], json)
        };
        let some = Some(PoolSnapshots { wanted: 16, granted: 9 });
        assert!(said(some, false).contains("9 snapshots granted of 16 wanted"), "{}", said(some, false));
        assert!(!said(None, false).contains("snapshots"));
        let window = |snapshots| serde_json::from_str::<serde_json::Value>(&said(snapshots, true)).unwrap()["windows"][0].clone();
        assert_eq!(
            (window(some)["cache_snapshots_wanted"].as_u64(), window(some)["cache_snapshots_granted"].as_u64()),
            (Some(16), Some(9))
        );
        assert!(window(None)["cache_snapshots_wanted"].is_null());
    }

    /// The tower's memory with weights of `weights` GiB and `scratch` MiB for one encode, for a model `dim` wide: the largest image has
    /// 55 x 55 cells.
    fn tower_of(weights: f64, scratch: u64, dim: usize) -> ImageTerms {
        let rows = 55 * 55;
        let m = VisionMemory {
            weight_bytes: Some((weights * (1u64 << 30) as f64) as u64),
            encoder_scratch_bytes: scratch << 20,
            feature_bytes_per_image: (rows * dim * 2) as u64,
        };
        ImageTerms::priced(&m, 4, rows * 4)
    }

    /// What each model's boot counts for images: the bytes its tower's load allocates and the rows of four images a slot; a lower limit an
    /// image shrinks the working memory and the rows, never the weights.
    #[test]
    fn the_terms_of_images_are_the_towers_bytes_and_four_images_a_slot() {
        let mut o = ServeOptions::new("/nonexistent".into());
        o.vision = Some(Default::default());
        for (cfg, weights) in
            [(super::super::config::tests::real(), 3_339_567_104u64), (super::super::config::tests::flash(), 3_394_617_344)]
        {
            o.max_image_tokens = 4096;
            let row = 4 * cfg.geom.dim as u64 * 2;
            let t = ImageTerms::of(&cfg, &o).unwrap();
            let scratch =
                super::super::vision::scratch_bytes(&cfg.geom, 12_100).unwrap() + super::super::vision_serve::READ_BACK as u64;
            assert_eq!(t, ImageTerms { tower: weights + scratch, rows_per_slot: 3_025 * row, max_patches: 12_100, wire: 0 });
            // the ceiling note's figure with the attention's and the feed-forward's buffers in one region
            assert!(scratch <= 428 << 20, "{scratch}");
            let v = image_memory(&cfg, &memory_options(&o, false).vision.unwrap()).unwrap().unwrap();
            assert_eq!(v.reserve_bytes(1, 4).unwrap() + weights, t.tower + t.rows(1), "the planner's own rule");
            // 31 x 31 cells are the largest image of 1,000 tokens
            o.max_image_tokens = 1000;
            let t = ImageTerms::of(&cfg, &o).unwrap();
            assert_eq!((t.rows_per_slot, t.max_patches), (961 * row, 3_844));
            assert!(t.tower > weights && t.tower < weights + 150_000_000, "{t:?}");
        }
    }

    /// The plan against what the driver is asked for, on the pack `REXL3_NCK_VISION_NANO` names: the tower's load and its encoder take the
    /// plan's bytes to the last one, and an image's rows what the plan has for one. Nothing here comes from the plan's own functions.
    #[test]
    fn the_tower_and_an_images_rows_take_what_the_plan_says() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let Some(dir) = std::env::var_os("REXL3_NCK_VISION_NANO").map(std::path::PathBuf::from) else {
            eprintln!("REXL3_NCK_VISION_NANO is not set: not run");
            return;
        };
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let pack = Pack::open(&dir).unwrap();
        let mut o = ServeOptions::new(dir);
        o.vision = Some(Default::default());
        let plan = ImageTerms::of(&cfg, &o).unwrap();
        let free = mem_available().unwrap();
        let (device, pinned) = (asked_for(Stage::Malloc), asked_for(Stage::Pin));
        let tower = plan.load(&pack, &cfg, &o).unwrap().expect("the pack has a tower");
        let device = asked_for(Stage::Malloc) - device;
        // the loader pins its staging too and gives it back; the encoder's memory is the last thing pinned
        let staging = asked_for(Stage::Pin) - pinned;
        let mut encoder = Encoder::new(tower, FeatureBudget::new(plan.rows(1)), cfg.geom.dim, 55).unwrap();
        let read_back = asked_for(Stage::Pin) - pinned - staging;
        eprintln!(
            "device {device} + pinned {read_back} bytes, the plan has {}; MemAvailable fell by {}",
            plan.tower,
            free.saturating_sub(mem_available().unwrap())
        );
        assert_eq!(device + read_back, plan.tower);
        assert!(read_back > 0 && device > 3 << 30);
        let pp = super::super::image_preprocessing(cfg.vision.as_ref().unwrap(), 4096).unwrap();
        let picture = gb_vision::Rgb { width: 1540, height: 1540, data: (0..1540 * 1540 * 3).map(|i| (i % 251) as u8).collect() };
        let picture = gb_vision::preprocessor::ImagePreprocessor::preprocess(&pp, &picture).unwrap();
        for _ in 0..2 {
            let before = asked_for(Stage::Malloc);
            let encoded = crate::serve::ImageEncoder::encode(&mut encoder, &picture).unwrap();
            assert_eq!(encoded.merged, (55, 55));
            assert_eq!(asked_for(Stage::Malloc) - before, plan.rows_per_slot / 4, "one of the four images of a slot");
        }
    }

    /// A boot that serves images pays for them with memory its cache did not use: the caches of the two 262,144-token entries stay what
    /// they are, and only the million-token entry has fewer states. The figures are those of recorded boots (what was free at the start less the
    /// weights, the floor, the reserve and the slots; the counts of states are what the shared pool's rule buys from it), with the least and
    /// the most a tower may take.
    #[test]
    fn images_leave_the_caches_of_the_262k_entries_as_they_are() {
        let (g, near) = ((1u64 << 30) as f64, |a: f64, b: f64| (a - b).abs() < 0.02);
        let cfg = super::super::config::tests::real();
        let (snapshot, page) = prefix_unit_bytes(&cfg, true);
        let (window, slots) = (262_144, 8);
        for (scratch, takes) in [(428, 4.08), (631, 4.28)] {
            let t = tower_of(3.110, scratch, cfg.geom.dim);
            assert!(near((t.tower + t.rows(slots)) as f64 / g, takes), "{t:?}");
            for spare in [27.99, 28.44].map(|s| (s * g) as u64) {
                let held = |spare| cache_budget(PrefixCacheOption::On, spare, snapshot, page, window, slots).unwrap().unwrap();
                let (now, with) = (held(spare), held(spare - t.tower - t.rows(slots)));
                assert_eq!((now.snapshot_slots, now.page_blocks), (32, 2048));
                assert_eq!(now, with);
            }
        }
        let cfg = super::super::config::tests::flash();
        let share = Share::of(&cfg, 0, 2).unwrap();
        let snapshot = super::super::memory::prefix_unit_bytes_of(&cfg, &share, true).0;
        for (window, slots, spare, now, with) in
            [(262_144usize, 4usize, 17.0, 152, 152), (1 << 20, 2, 7.51, 61, 2), (1 << 20, 2, 7.0, 47, 2)]
        {
            let opts =
                MemoryOptions { mtp: true, vision: None, max_context: window, trees: false, ..MemoryOptions::serving_defaults() };
            let p = memory_profile_for(&cfg, &share, 0, &opts).unwrap();
            // what is left once the pool, its reserve and the least states are taken
            let (per_slot, fixed) = slot_terms(&p, window, Some(snapshot), slots);
            let room = slots as u64 * per_slot + fixed + (spare * g) as u64;
            for scratch in [428, 631] {
                let t = tower_of(3.161, scratch, cfg.geom.dim).sent(2048, cfg.geom.dim);
                let of = |room| pool_plan(&p, 0, room, slots, window, snapshot).unwrap();
                let (text, images) = (of(room), of(room - t.tower - t.rows(slots) - t.wire));
                assert_eq!((text.kv_blocks, text.kv_tokens), (images.kv_blocks, images.kv_tokens), "no window shrinks");
                eprintln!(
                    "{window} x {slots}: {} states, {} with images",
                    text.cache.snapshot_slots, images.cache.snapshot_slots
                );
                assert_eq!(
                    (text.cache.snapshot_slots, images.cache.snapshot_slots),
                    (now, with),
                    "{window} x {slots}, {spare} GiB"
                );
            }
        }
    }

    /// Without images nothing of a boot changes: no term is asked of the tower, and the plan is printed as before.
    #[test]
    fn a_boot_without_images_has_no_term_for_them() {
        let mut o = ServeOptions::new(std::path::PathBuf::from("/nonexistent"));
        assert!(o.vision.is_none());
        let none = ImageTerms::default();
        for cfg in [super::super::config::tests::real(), super::super::config::tests::flash()] {
            assert!(cfg.vision.is_some());
            assert_eq!(ImageTerms::of(&cfg, &o).unwrap(), none);
            // a pack cut down to its text model has no tower to ask for
            let text = NemoChonkConfig { vision: None, ..cfg };
            o.vision = Some(Default::default());
            assert_eq!(ImageTerms::of(&text, &o).unwrap(), none);
            o.vision = None;
        }
        assert_eq!((none.tower, none.rows(8), none.max_patches), (0, 0, 0));
        let said = |t, json| {
            let p = WindowPlan { window: 4096, slot_bytes: 1 << 30, slots: Ok(4), largest_window: None, snapshots: None };
            render_plan("a pack", "mtp", 1 << 30, t, Some(100 << 30), 1 << 30, &o, &[p], json)
        };
        assert!(said(none, false).contains("(text, drafter mtp; no vision) + 1.00 GiB load margin"), "{}", said(none, false));
        assert!(!said(none, false).contains("image") && !said(none, true).contains("image"));
        let t = tower_of(3.110, 428, 3072);
        assert!(said(t, false).contains("images: 3.53 GiB for the tower and one encode, 0.069 GiB"), "{}", said(t, false));
        assert!(said(t, true).contains("\"image_tower_bytes\":"));
    }

    /// `--prefix-cache pool` of a Flash rank at the two published shapes: the slots' windows, a rounding page each and no pages of the
    /// cache's own, at two snapshot slots without spare and at the wanted count with it; the default cache at the same room holds a
    /// region of pages besides. `cargo test ... -- --nocapture` prints the bytes.
    #[test]
    fn the_pool_plan_holds_every_window_and_no_pages_of_the_caches_own() {
        use super::super::memory::{memory_profile_for, prefix_unit_bytes_of};
        let cfg = super::super::config::tests::flash();
        let share = Share::of(&cfg, 0, 2).unwrap();
        let (snapshot, page) = prefix_unit_bytes_of(&cfg, &share, true);
        let gib = 1u64 << 30;
        for (window, slots) in [(262_144usize, 4usize), (1 << 20, 1)] {
            let opts =
                MemoryOptions { mtp: true, vision: None, max_context: window, trees: false, ..MemoryOptions::serving_defaults() };
            let p = memory_profile_for(&cfg, &share, 0, &opts).unwrap();
            assert_eq!(p.kv_page_bytes(), page);
            let (per_slot, fixed) = slot_terms(&p, window, Some(snapshot), slots);
            let least = slots as u64 * per_slot + fixed;
            let kv = (slots * (window / BLOCK_TOKENS + 1)) as u64 * page;
            // the slots alone want 8 and 16 snapshots; a pool of 1,048,576 tokens wants more
            let pool_pages = slots * (window / BLOCK_TOKENS + 1);
            let wanted =
                (pool_pages as u64 * page / 2 / snapshot).min((pool_pages * BLOCK_TOKENS) as u64 / POOL_TOKENS_PER_SNAPSHOT);
            assert!(wanted > 16, "{wanted}: past the 8 and 16 the slots alone want");
            for (spare, snapshots) in [(0, 2), (gib, 2), (16 * gib, wanted as usize)] {
                let room = least + spare;
                assert_eq!(slots_for(slots, false, room - fixed, per_slot), Ok(slots));
                let plan = pool_plan(&p, 7, room, slots, window, snapshot).unwrap();
                assert_eq!((plan.kv_blocks, plan.kv_tokens), (slots * (window / BLOCK_TOKENS + 1), (slots * window) as u64));
                assert_eq!((plan.cache.page_blocks, plan.cache.snapshot_slots), (0, snapshots), "{spare} bytes of spare");
                let counts = PoolSnapshots { wanted, granted: snapshots as u64 };
                assert_eq!(PoolSnapshots::of(&plan, slots, window), counts);
                let said = format!("pool: {snapshots} snapshots granted of {} wanted", counts.wanted);
                assert!(pool_cache_fact(&plan, slots, window).starts_with(&said), "{said}");
                let line = prefix_cache_line(&plan.cache, Some(plan.kv_blocks), spare);
                let marker = format!("event=nemochonk_prefix_cache snapshots={snapshots} pages={} mode=pool ", plan.kv_blocks);
                assert!(line.contains(&marker), "{line}: the gate reads {marker}");
                assert_eq!(plan.engine_reserve_bytes, 7 + page, "the boot's reserve, not the profile's, and the guard page");
                let state = slots as u64 * p.state_bytes_per_slot();
                assert_eq!(plan.planned_bytes(slots) - 7, kv + page + state + snapshots as u64 * snapshot);
                assert_eq!(plan.planned_bytes(slots) - 7 + plan.spare_bytes, room, "every byte of the room is accounted for");
                let own = room - slots as u64 * (window as u64 * p.kv_bytes_per_token() + p.state_bytes_per_slot());
                let region = cache_budget(PrefixCacheOption::Auto, own, snapshot, page, window, slots).unwrap();
                eprintln!(
                    "{window} x {slots}, {:.0} GiB over the least: pool mode {} B of KV, {} snapshots, {} B for the cache; the default \
                     cache {} pages, {} snapshots, {} B",
                    spare as f64 / gib as f64,
                    kv,
                    plan.cache.snapshot_slots,
                    plan.cache.bytes() + (slots as u64 + 1) * page,
                    region.map_or(0, |b| b.page_blocks),
                    region.map_or(0, |b| b.snapshot_slots),
                    region.map_or(0, |b| b.bytes()),
                );
            }
            // one page short of the least: the slot count is refused before the pool is planned, and the plan refuses it too
            assert!(slots_for(slots, false, least - fixed - 1, per_slot).is_err());
            assert!(pool_plan(&p, 0, least - 2 * page * slots as u64, slots, window, snapshot).is_err());
        }
    }
}
