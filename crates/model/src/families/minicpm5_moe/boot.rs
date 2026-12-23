//! Fail-closed MiniCPM5-MoE boot.
//!
//! The order is the plan's seven steps: config/geometry, one shard scan and the closed-world bind, fingerprint policy,
//! kernel shape gates, memory admission, weight upload plus KV/scratch allocation, and a field-by-field check that the
//! device allocations are the allocator's bytes. A refusal happens before weight payloads are read whenever the headers
//! or the plan already know the answer.

use super::alloc;
use super::config::{MiniCpm5MoeConfig, MAX_SUPPORTED_CONTEXT};
use super::device::{LoadStats, MiniCpm5Weights};
use super::dspark::DSparkConfig;
use super::inventory;
use super::memory::{self, ACTIVATION_RESERVE};
use super::model::{MiniCpm5MoeModel, ModelBytes, ModelOptions, MAX_PREFILL_ROWS, WINDOW_ROWS};
use super::prefix;
use super::state::{self, ModelState};
use super::weights::WeightMap;
use crate::error::ModelError;
use crate::hostmem::{self, MemInfo};
use crate::memory::MemoryOptions;
use crate::pack::Pack;
use crate::plan::{
    choose_slots, plan_memory_cached_windowed, plan_memory_pool_cached_reserved, MemoryPlan, MIN_TOKENS_PER_SLOT,
    POOL_UNPROVEN_SPARE_BYTES,
};
use crate::serve::{gib, PrefixCacheOption, ServeOptions};
use gb_cuda::exl3_linear;
use gb_cuda::minicpm5_moe::{self, DIMS, KC};
use gb_sched::MemoryProfile;
use std::collections::BTreeSet;
use std::time::Instant;

/// One `(K, N, bits)` shape's kernel evidence at boot.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapePlan {
    pub k: usize,
    pub n: usize,
    pub bits: BTreeSet<usize>,
    pub decode: (usize, usize),
    pub prefill: (u32, u32, u32),
}

/// A DSpark draft a boot loads beside the target (M7): its config, parsed and checked against the target before anything is read,
/// the directory it is loaded from (the bf16 checkpoint, or an EXL3 draft pack should one exist: the loader takes whichever), and
/// the bytes of its shard files (what the resident-weights accounting pays).
#[derive(Clone, Debug)]
pub struct DraftPlan {
    pub cfg: DSparkConfig,
    pub dir: std::path::PathBuf,
    pub weight_bytes: u64,
}

/// The memory and shape plan the boot admitted.
#[derive(Clone, Debug)]
pub struct BootPlan {
    pub slots: usize,
    pub max_context: usize,
    pub prefill_rows: usize,
    /// Tokens admission may hand out across all sequences (the shared planner's figure; the pool holds the rounding
    /// pages and the cache's extra pages on top).
    pub kv_tokens: usize,
    /// Pages of the whole KV pool: the admitted share plus the prefix cache's extra pages (`MemoryPlan::cache`).
    pub kv_pages: usize,
    pub weight_bytes: u64,
    /// Canonical weights plus the expert runtime's pointer tables and duplicated scale stacks.
    pub weight_device_bytes: u64,
    /// Bytes of the whole KV pool as allocated (`kv_pages` pages).
    pub kv_bytes: u64,
    pub model_bytes: ModelBytes,
    pub engine_reserve_bytes: u64,
    pub free_after_weights: u64,
    pub floor_bytes: u64,
    /// The shared planner's admission, KV pool and prefix cache budget, the one value the engine is built from.
    pub memory: MemoryPlan,
    /// The validated memory model the plan was made from (the engine derives `ModelMemory` from it).
    pub profile: MemoryProfile,
    /// The draft this boot loads, whose weights `free_after_weights` already pays for and whose pages and overflow pages the
    /// plan's page and slot sizes carry (`None`: no `--draft`).
    pub draft: Option<DraftPlan>,
}

impl BootPlan {
    /// Bytes beyond the weights that the boot plans to allocate or reserve.
    pub fn beyond_weights(&self) -> u64 {
        self.kv_bytes + self.engine_reserve_bytes
    }
}

/// Seconds spent in each boot phase.
#[derive(Clone, Copy, Debug, Default)]
pub struct PhaseSeconds {
    pub scan_bind: f64,
    pub validate: f64,
    pub cuda_init: f64,
    pub gates: f64,
    pub plan: f64,
    pub weights: f64,
    pub state_model: f64,
    pub total: f64,
}

/// What a boot held.
#[derive(Clone, Debug)]
pub struct BootReport {
    pub pack: String,
    pub tensors: usize,
    pub groups: usize,
    pub fingerprint: String,
    pub validated: Option<&'static str>,
    pub seconds: PhaseSeconds,
    pub weights_planned: u64,
    pub weights_arena_used: u64,
    pub weights_arena_reserved: u64,
    pub weights_payload: usize,
    pub weights_auxiliary: usize,
    pub state_kv: u64,
    pub model_bytes: ModelBytes,
    pub engine_reserve: u64,
    pub slots: usize,
    pub kv_pages: usize,
    pub kv_tokens: usize,
    pub shapes: Vec<ShapePlan>,
    pub host_before: Option<MemInfo>,
    pub host_after: Option<MemInfo>,
    pub cuda_free_before: u64,
    pub cuda_free_after: u64,
}

impl BootReport {
    pub fn line(&self) -> String {
        format!(
            "minicpm5 boot: {} tensors / {} groups, weights {:.2} GiB (arena {:.2}), KV {} pages ({:.2} GiB), scratch {:.2} GiB, slots {}, {:.2} s",
            self.tensors,
            self.groups,
            self.weights_payload as f64 / (1 << 30) as f64,
            self.weights_arena_used as f64 / (1 << 30) as f64,
            self.kv_pages,
            self.state_kv as f64 / (1 << 30) as f64,
            self.model_bytes.total() as f64 / (1 << 30) as f64,
            self.slots,
            self.seconds.total
        )
    }
}

/// A booted serial model. The weights and KV pools are inside `model`; there are no separate copies.
pub struct LoadedModel {
    pub cfg: MiniCpm5MoeConfig,
    pub model: MiniCpm5MoeModel,
    pub plan: BootPlan,
    pub report: BootReport,
}

impl LoadedModel {
    pub fn weights(&self) -> &MiniCpm5Weights {
        &self.model.w
    }
}

fn refusal(errs: &[String]) -> ModelError {
    let head: Vec<&str> = errs.iter().take(8).map(String::as_str).collect();
    ModelError::Config(format!("MiniCPM5-MoE pack: {} problems: {}", errs.len(), head.join("; ")))
}

fn check_boot_options(o: &ServeOptions) -> Result<(), ModelError> {
    if o.slots == 0 {
        return Err(ModelError::Config("--slots must be at least 1".into()));
    }
    if o.max_model_len == 0 || o.max_model_len > MAX_SUPPORTED_CONTEXT {
        return Err(ModelError::Config(format!(
            "--max-model-len {} outside MiniCPM5-MoE's verified 1..={MAX_SUPPORTED_CONTEXT} context cap",
            o.max_model_len
        )));
    }
    if o.prefill_chunk == 0 || o.prefill_chunk > MAX_PREFILL_ROWS {
        return Err(ModelError::Config(format!("--prefill-chunk must be 1..={MAX_PREFILL_ROWS}, not {}", o.prefill_chunk)));
    }
    if o.window_rows == 0 || o.window_rows > WINDOW_ROWS {
        return Err(ModelError::Config(format!(
            "--window-rows must be 1..={WINDOW_ROWS} for MiniCPM5-MoE, not {}",
            o.window_rows
        )));
    }
    if o.vision.is_some() {
        return Err(ModelError::Config("MiniCPM5-MoE is text-only: --vision is not built".into()));
    }
    if o.tp.as_ref().is_some_and(|tp| tp.ranks != 1) {
        return Err(ModelError::Config("MiniCPM5-MoE tensor parallelism is not built".into()));
    }
    Ok(())
}

/// The DSpark draft this run loads, if any: `--draft DIR` with drafting on and a `--spec` that allows a model drafter (`--spec copy`
/// leaves the pack unloaded, `--spec none` and `--no-drafts` run no drafter). The draft's config is read and refused by name, before a
/// payload is read, when it is not the target's draft; so is a draft whose tensors the recipe cannot account for.
pub fn draft_for(o: &ServeOptions, cfg: &MiniCpm5MoeConfig) -> Result<Option<DraftPlan>, ModelError> {
    if !o.drafting || !o.spec.drafts() {
        return Ok(None);
    }
    let Some(dir) = crate::serve::draft_dir_for(o.spec, o.draft_dir.clone()) else { return Ok(None) };
    let dc = DSparkConfig::from_dir(&dir).map_err(|e| ModelError::Config(format!("--draft {}: {e}", dir.display())))?;
    super::dspark::check_pairing(&dc, cfg).map_err(|e| ModelError::Config(format!("--draft {}: {e}", dir.display())))?;
    let problems = super::dspark::config_problems(&dc, cfg.vocab, cfg.layers);
    if !problems.is_empty() {
        return Err(ModelError::Config(format!("--draft {}: draft config: {}", dir.display(), problems.join("; "))));
    }
    let pack = Pack::open(&dir).map_err(|e| ModelError::Config(format!("--draft {}: {e}", dir.display())))?;
    // every tensor of the recipe is there, in its shape (the headers only): a draft with a missing or misshapen tensor is refused here,
    // not after the target's 15 GiB have been read
    let mut tensors = crate::pack_layout::Tensors::new();
    for (name, e) in &pack.ck.plain {
        tensors.insert(name.clone(), (e.dtype.clone(), e.shape.clone()));
    }
    for (prefix, g) in &pack.ck.groups {
        for suffix in ["trellis", g.in_scales, g.out_scales, g.codebook.name()] {
            let name = format!("{prefix}.{suffix}");
            if let Some(e) = pack.ck.part(&name) {
                tensors.insert(name, (e.dtype.clone(), e.shape.clone()));
            }
        }
    }
    let errs = inventory::check_draft(&dc, &tensors);
    if !errs.is_empty() {
        let head: Vec<&str> = errs.iter().take(6).map(String::as_str).collect();
        return Err(ModelError::Config(format!(
            "--draft {}: {} tensors of the DSpark recipe are wrong or missing: {}{}",
            dir.display(),
            errs.len(),
            head.join("; "),
            if errs.len() > 6 { format!(" (and {} more)", errs.len() - 6) } else { String::new() }
        )));
    }
    let weight_bytes = pack
        .shard_files()
        .iter()
        .map(|f| {
            let path = dir.join(f);
            std::fs::metadata(&path).map(|m| m.len()).map_err(|e| ModelError::Config(format!("{}: {e}", path.display())))
        })
        .sum::<Result<u64, _>>()?;
    Ok(Some(DraftPlan { cfg: dc, dir, weight_bytes }))
}

/// The kernel gates over every `(K,N,bits)` shape the pack uses, before one weight payload is read.
pub fn kernel_gates(shapes: &BTreeSet<(usize, usize, usize)>, prefill_rows: usize) -> Result<Vec<ShapePlan>, ModelError> {
    if DIMS.hidden != 2048 || DIMS.inter != 512 || DIMS.experts != 160 || DIMS.topk != 16 {
        return Err(ModelError::Config("the MiniCPM5 MoE kernel dimensions are not the production shape".into()));
    }
    if minicpm5_moe::decode_workspace_bytes_for(WINDOW_ROWS, DIMS.topk, DIMS.hidden, DIMS.inter, KC) == 0
        || minicpm5_moe::MoePrefillScratch::bytes_for(&DIMS, prefill_rows).unwrap_or(0) == 0
    {
        return Err(ModelError::Config("the MiniCPM5 MoE kernels have no decode/prefill workspace at the serving shape".into()));
    }
    exl3_linear::prefill_init()?;
    let rows = {
        let mut v = vec![1usize, 17, prefill_rows];
        v.sort_unstable();
        v.dedup();
        v
    };
    let mut by_shape: std::collections::BTreeMap<(usize, usize), BTreeSet<usize>> = Default::default();
    for &(k, n, bits) in shapes {
        by_shape.entry((k, n)).or_default().insert(bits);
    }
    let mut out = Vec::new();
    for ((k, n), bits) in by_shape {
        let decode = exl3_linear::decode_plan(k, n)
            .map_err(|e| ModelError::Config(format!("EXL3 linear {k} x {n}: the decode kernel has no plan ({e})")))?;
        let prefill = exl3_linear::prefill_pin_for(k, n)
            .map_err(|e| ModelError::Config(format!("EXL3 linear {k} x {n}: no pinned prefill GEMM is defined ({e})")))?;
        // lm_head is never prefill-GEMMed by the serial forward, but checking it here is still useful evidence that the
        // shape itself is implemented; every other shape is on the row-invariant prefill path and must run exactly.
        for &m in &rows {
            exl3_linear::prefill_pin_check(m, k, n).map_err(|e| {
                ModelError::Config(format!(
                    "the pinned prefill GEMM does not run {m} x {k} x {n} here ({e}); row-invariant prefill cannot be guaranteed"
                ))
            })?;
        }
        out.push(ShapePlan { k, n, bits, decode, prefill });
    }
    Ok(out)
}

fn plan_boot(
    cfg: &MiniCpm5MoeConfig,
    o: &ServeOptions,
    map: &WeightMap,
    cuda_free: u64,
    host: Option<&MemInfo>,
    integrated: bool,
) -> Result<BootPlan, ModelError> {
    let max_supported = cfg.max_supported_context();
    if o.max_model_len == 0 || o.max_model_len > max_supported {
        return Err(ModelError::Config(format!(
            "--max-model-len {} outside MiniCPM5-MoE's verified 1..={max_supported} context cap",
            o.max_model_len
        )));
    }
    let draft = draft_for(o, cfg)?;
    let memopts = MemoryOptions {
        window_rows: WINDOW_ROWS,
        prefill_rows: o.prefill_chunk,
        max_context: o.max_model_len,
        mtp: false,
        vision: None,
        trees: false,
    };
    // with a draft the memory model prices its pages too: the shared page of the pool carries the draft's K and V planes
    // (5,120 B a token over its five layers), and each slot carries the draft's private overflow page
    let profile = memory::memory_profile_with_draft(cfg, draft.as_ref().map(|d| &d.cfg), &memopts)
        .map_err(|e| ModelError::Config(e.to_string()))?;
    // The expert runtime's pointer tables and duplicated scale stacks are a fixed function of the production geometry;
    // price them with the canonical weights rather than hiding them in the activation reserve.
    let weight_bytes = map.upload_bytes().saturating_add(alloc::expert_auxiliary_bytes(cfg));
    // the draft's weights are paid for like the target's; its pages are inside the plan's page size and its overflow page in the
    // per-slot state (the memory model above)
    let draft_bytes = draft.as_ref().map_or(0, |d| d.weight_bytes);
    let resident = weight_bytes.saturating_add(draft_bytes);
    let planning_free = hostmem::planning_free_on(cuda_free, host, integrated);
    if resident.saturating_add(o.floor_bytes) >= planning_free {
        return Err(ModelError::Config(format!(
            "MiniCPM5-MoE weights do not fit: {:.2} GiB planned{} + {:.2} GiB floor, {:.2} GiB available",
            gib(resident),
            if draft_bytes > 0 { format!(" ({:.2} GiB of draft included)", gib(draft_bytes)) } else { String::new() },
            gib(o.floor_bytes),
            gib(planning_free)
        )));
    }
    // what the planner is given: the free memory less the weights (the floor comes out inside the planner, exactly once)
    let free_after_weights = planning_free - resident;
    // the KV pool: `--kv-tokens` (up to `--slots` full contexts, one context by default) plus the co-tenancy headroom
    let base_cap = crate::plan::requested_kv_tokens_for_window(o.kv_tokens, o.slots, o.max_model_len, o.max_model_len)
        .map_err(ModelError::Config)?;
    let headroom = o.kv_headroom_tokens as u64;
    let cap = base_cap
        .checked_add(headroom)
        .ok_or_else(|| ModelError::Config(format!("--kv-headroom-tokens {headroom} overflows the KV pool")))?;
    if cap == 0 {
        return Err(ModelError::Config("--kv-tokens must provide at least one token".into()));
    }
    // the scratch the serial forward allocates is the allocator mirror's exact figure; it must fit the profile's engine
    // reserve, which is what the shared planner subtracts before sizing the pool
    let mopts = ModelOptions { slots: o.slots, kv_pages: 1, max_context: o.max_model_len, prefill_rows: o.prefill_chunk };
    let model_bytes = alloc::model_bytes(cfg, &mopts);
    if model_bytes.total() > profile.engine_reserve_bytes() {
        return Err(ModelError::Config(format!(
            "MiniCPM5-MoE model scratch {} B exceeds the memory profile's engine reserve {} B",
            model_bytes.total(),
            profile.engine_reserve_bytes()
        )));
    }
    // a snapshot slot is host bookkeeping only (pure attention, zero recurrent state): the one-byte sentinel the shared
    // planners require. `--prefix-cache pool` keeps entries in the KV pool's idle pages; a region cache's pages are
    // carved out of the allocatable bytes by the window rule (`plan_memory_cached_windowed`).
    let snapshot_bytes = prefix::SNAPSHOT_BYTES;
    let window = o.max_model_len as u64;
    let plan_at = |slots: usize| {
        if o.prefix_pool {
            plan_memory_pool_cached_reserved(
                &profile,
                free_after_weights,
                o.floor_bytes,
                slots,
                cap,
                0,
                snapshot_bytes,
                0,
                window,
                true,
                POOL_UNPROVEN_SPARE_BYTES,
            )
        } else {
            plan_memory_cached_windowed(
                &profile,
                free_after_weights,
                o.floor_bytes,
                slots,
                cap,
                0,
                o.prefix_cache.request(),
                snapshot_bytes,
                0,
                window,
            )
        }
    };
    let choice = choose_slots(o.slots, o.slots_auto, cap, plan_at).map_err(|e| {
        ModelError::Config(format!(
            "MiniCPM5-MoE memory plan: {e}; MemAvailable after the {:.2} GiB of weights {:.1} GiB, floor {:.1} GiB",
            gib(weight_bytes),
            gib(free_after_weights),
            gib(o.floor_bytes)
        ))
    })?;
    if choice.plan.kv_tokens < (choice.slots as u64 * MIN_TOKENS_PER_SLOT).min(cap) {
        return Err(ModelError::Config(format!(
            "MiniCPM5-MoE KV pool too small for {} slots: {} tokens planned, {} needed ({} a slot)",
            choice.slots,
            choice.plan.kv_tokens,
            (choice.slots as u64 * MIN_TOKENS_PER_SLOT).min(cap),
            MIN_TOKENS_PER_SLOT
        )));
    }
    // `--prefix-cache on` is a requirement, not a wish: a box whose spare holds no cache is a refusal, never a silent
    // uncached serve (`Auto` on the same box runs without one and says so; the pool mode always carves its slots)
    if o.prefix_cache == PrefixCacheOption::On && !o.prefix_pool && !choice.plan.cache.enabled() {
        return Err(ModelError::Config(format!(
            "--prefix-cache on: the box has no spare memory for two entries after the KV pool ({:.1} GiB spare); \
             drop --prefix-cache on for the automatic cache, or carve one out of the pool with --prefix-cache-mib",
            gib(choice.plan.spare_bytes)
        )));
    }
    let kv_pages = choice.plan.kv_blocks + choice.plan.cache.page_blocks;
    let kv_bytes = state::kv_bytes_per_page(cfg) * kv_pages as u64;
    Ok(BootPlan {
        slots: choice.slots,
        max_context: o.max_model_len,
        prefill_rows: o.prefill_chunk,
        kv_tokens: choice.plan.kv_tokens as usize,
        kv_pages,
        weight_bytes,
        weight_device_bytes: weight_bytes,
        kv_bytes,
        model_bytes,
        engine_reserve_bytes: profile.engine_reserve_bytes().max(ACTIVATION_RESERVE),
        free_after_weights,
        floor_bytes: o.floor_bytes,
        memory: choice.plan,
        profile,
        draft,
    })
}

fn verify_weights(map: &WeightMap, w: &MiniCpm5Weights, stats: &LoadStats) -> Result<(), ModelError> {
    if stats.report.is_some() && stats.arena_used != map.upload_bytes() {
        return Err(ModelError::Config(format!(
            "MiniCPM5-MoE weights plan and allocation disagree: the arena carved {} B, the load plan has {} B",
            stats.arena_used,
            map.upload_bytes()
        )));
    }
    if w.payload_bytes as u64 != map.payload_bytes() {
        return Err(ModelError::Config(format!(
            "MiniCPM5-MoE weight payload mismatch: device {} B, plan {} B",
            w.payload_bytes,
            map.payload_bytes()
        )));
    }
    if w.bytes != w.payload_bytes + w.auxiliary_bytes {
        return Err(ModelError::Config("MiniCPM5-MoE weight byte accounting does not add up".into()));
    }
    Ok(())
}

/// Boot the pack named by `o.model_dir` as a serial text model.
pub fn boot(o: &ServeOptions) -> Result<LoadedModel, ModelError> {
    let t_total = Instant::now();
    let mut seconds = PhaseSeconds::default();
    check_boot_options(o)?;

    // 1. config and geometry.
    let cfg = MiniCpm5MoeConfig::from_dir(&o.model_dir).map_err(ModelError::Config)?;
    cfg.check_shapes().map_err(ModelError::Config)?;

    // 2. one scan and the closed-world bind; every missing/stray/misshapen tensor is named before payloads are read.
    let t = Instant::now();
    let pack = Pack::open(&o.model_dir).map_err(|e| ModelError::Config(format!("{}: {e}", o.model_dir.display())))?;
    let map = WeightMap::from_checkpoint(&pack.ck, &cfg).map_err(|errs| refusal(&errs))?;
    seconds.scan_bind = t.elapsed().as_secs_f64();

    // 3. fingerprint policy (there is no validated MiniCPM5 pack yet; an unlisted pack needs the operator's flag). With a draft
    // the PAIR is what the validated list names (target and draft), as for every family.
    let t = Instant::now();
    let draft_pack = match draft_for(o, &cfg)? {
        Some(d) => Some(Pack::open(&d.dir).map_err(|e| ModelError::Config(format!("--draft {}: {e}", d.dir.display())))?),
        None => None,
    };
    let draft_fingerprint = draft_pack.as_ref().map(|p| crate::fingerprint::fingerprint(&p.ck));
    let fingerprint = crate::serve::check_packs(&o.model_dir, &pack, draft_pack.as_ref(), o.allow_unvalidated_pack)?;
    let validated = crate::fingerprint::validated_pack(&fingerprint, draft_fingerprint.as_deref());
    seconds.validate = t.elapsed().as_secs_f64();

    // 4. kernel gates before weight reads.
    let t = Instant::now();
    crate::shapes::check_driver(&gb_cuda::rt::versions()).map_err(ModelError::Config)?;
    gb_cuda::rt::init_context()?;
    seconds.cuda_init = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let shapes: BTreeSet<(usize, usize, usize)> =
        map.groups.values().map(|g| (g.k, g.n, (g.bits.twice() / 2) as usize)).collect();
    let shape_plans = kernel_gates(&shapes, o.prefill_chunk)?;
    seconds.gates = t.elapsed().as_secs_f64();

    // 5. memory admission from what the box reports now.
    let t = Instant::now();
    let cuda_free = gb_cuda::rt::mem_info()?.0 as u64;
    let host_before = MemInfo::read();
    let integrated = hostmem::device_integrated();
    eprintln!("{}", hostmem::memory_view_line_on(cuda_free, host_before.as_ref(), o.floor_bytes, integrated));
    let mut plan = plan_boot(&cfg, o, &map, cuda_free, host_before.as_ref(), integrated)?;
    seconds.plan = t.elapsed().as_secs_f64();

    // 6. upload weights, then allocate the KV pools and serial-forward scratch.
    let t = Instant::now();
    let (weights, stats) = MiniCpm5Weights::load_from(&pack, &map, &cfg, |_, _| {}).map_err(|e| {
        crate::serve::allocation_error(
            "MiniCPM5-MoE weights",
            e,
            plan.weight_bytes.saturating_add(plan.beyond_weights()),
            o.floor_bytes,
            host_before.as_ref(),
        )
    })?;
    verify_weights(&map, &weights, &stats)?;
    if weights.auxiliary_bytes as u64 != alloc::expert_auxiliary_bytes(&cfg) {
        return Err(ModelError::Config(format!(
            "MiniCPM5-MoE expert auxiliary plan {} B, device {} B",
            alloc::expert_auxiliary_bytes(&cfg),
            weights.auxiliary_bytes
        )));
    }
    if weights.bytes as u64 != map.payload_bytes().saturating_add(alloc::expert_auxiliary_bytes(&cfg)) {
        return Err(ModelError::Config("MiniCPM5-MoE weight device bytes do not equal payload plus expert auxiliaries".into()));
    }
    plan.weight_device_bytes = weights.bytes as u64;
    seconds.weights = t.elapsed().as_secs_f64();

    let t = Instant::now();
    let mopts = ModelOptions {
        slots: plan.slots,
        kv_pages: plan.kv_pages,
        max_context: plan.max_context,
        prefill_rows: plan.prefill_rows,
    };
    let state = ModelState::alloc(&cfg, plan.slots, plan.kv_pages).map_err(|e| {
        crate::serve::allocation_error(
            "MiniCPM5-MoE KV pool",
            e,
            plan.weight_device_bytes.saturating_add(plan.beyond_weights()),
            o.floor_bytes,
            host_before.as_ref(),
        )
    })?;
    let held_kv = state.bytes().kv_target;
    let kv_diffs = state::compare_with_plan(&state.bytes(), &cfg, plan.kv_pages);
    if !kv_diffs.is_empty() {
        return Err(ModelError::Config(format!("MiniCPM5-MoE KV plan and allocation disagree: {}", kv_diffs.join("; "))));
    }
    let model = MiniCpm5MoeModel::new(cfg.clone(), weights, state, mopts).map_err(|e| {
        crate::serve::allocation_error(
            "MiniCPM5-MoE forward scratch",
            e,
            plan.weight_device_bytes.saturating_add(plan.beyond_weights()),
            o.floor_bytes,
            host_before.as_ref(),
        )
    })?;
    seconds.state_model = t.elapsed().as_secs_f64();

    // 7. the allocations are the allocator's bytes and fit inside the profile reserve.
    let want_model = alloc::model_bytes(&cfg, &mopts);
    let diffs = alloc::compare_model_bytes(&want_model, &model.bytes());
    if !diffs.is_empty() {
        return Err(ModelError::Config(format!("MiniCPM5-MoE scratch plan and allocation disagree: {}", diffs.join("; "))));
    }
    if model.bytes().total() > plan.engine_reserve_bytes {
        return Err(ModelError::Config(format!(
            "MiniCPM5-MoE scratch {} B exceeds the engine reserve {} B",
            model.bytes().total(),
            plan.engine_reserve_bytes
        )));
    }

    seconds.total = t_total.elapsed().as_secs_f64();
    let report = BootReport {
        pack: o.model_dir.display().to_string(),
        tensors: map.slots.len(),
        groups: map.groups.len(),
        fingerprint,
        validated,
        seconds,
        weights_planned: map.upload_bytes(),
        weights_arena_used: stats.arena_used,
        weights_arena_reserved: stats.arena_reserved,
        weights_payload: model.w.payload_bytes,
        weights_auxiliary: model.w.auxiliary_bytes,
        state_kv: held_kv,
        model_bytes: model.bytes(),
        engine_reserve: plan.engine_reserve_bytes,
        slots: plan.slots,
        kv_pages: plan.kv_pages,
        kv_tokens: plan.kv_tokens,
        shapes: shape_plans,
        host_before,
        host_after: MemInfo::read(),
        cuda_free_before: cuda_free,
        cuda_free_after: gb_cuda::rt::mem_info().map(|m| m.0 as u64).unwrap_or(0),
    };
    eprintln!("{}", report.line());
    Ok(LoadedModel { cfg, model, plan, report })
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::super::inventory;
    use super::*;

    #[test]
    fn memory_refusals_name_the_shortfall_before_weights_are_read() {
        let cfg = real();
        let tensors = inventory::layout(&cfg).tensors_at(1);
        let map = WeightMap::bind(&cfg, &tensors).unwrap();
        let mut o = ServeOptions::new(std::path::PathBuf::from("/synthetic"));
        o.max_model_len = 4096;
        o.prefill_chunk = 512;
        o.slots = 1;
        o.floor_bytes = 1 << 30;
        o.prefix_cache = PrefixCacheOption::Off;
        let host = MemInfo { total: 8 << 30, free: 1 << 30, available: 3 << 30, cached: 1 << 30 };
        let e = plan_boot(&cfg, &o, &map, 3 << 30, Some(&host), true).unwrap_err().to_string();
        assert!(e.contains("weights do not fit") && e.contains("GiB available"), "{e}");

        let host = MemInfo { available: 6 << 30, ..host };
        let e = plan_boot(&cfg, &o, &map, 6 << 30, Some(&host), true).unwrap_err().to_string();
        assert!(e.contains("MiniCPM5-MoE memory plan") && e.contains("not enough memory"), "{e}");

        o.kv_tokens = Some(o.slots * o.max_model_len + 1);
        let host = MemInfo { available: 90 << 30, ..host };
        let e = plan_boot(&cfg, &o, &map, 90 << 30, Some(&host), true).unwrap_err().to_string();
        assert!(e.contains("--kv-tokens"), "{e}");
    }

    #[test]
    fn boot_option_refusals_name_the_unbuilt_parts() {
        // the window is adjustable inside the row-invariant range the forward tests prove (1..=64); 0 and 65 are not
        let mut o = ServeOptions::new(std::path::PathBuf::from("/no/such/pack"));
        o.window_rows = 32;
        assert!(check_boot_options(&o).is_ok());
        for bad in [0usize, 65] {
            let mut o = ServeOptions::new(std::path::PathBuf::from("/no/such/pack"));
            o.window_rows = bad;
            assert!(check_boot_options(&o).unwrap_err().to_string().contains("--window-rows must be 1..=64"), "{bad}");
        }
        let mut o = ServeOptions::new(std::path::PathBuf::from("/no/such/pack"));
        o.vision = Some(Default::default());
        assert!(check_boot_options(&o).unwrap_err().to_string().contains("text-only"));
        // `--draft` is built (M7): the option check passes, and the draft's own config is what refuses a directory that holds none
        let mut o = ServeOptions::new(std::path::PathBuf::from("/no/such/pack"));
        o.draft_dir = Some(std::path::PathBuf::from("/no/such/draft"));
        assert!(check_boot_options(&o).is_ok());
    }

    #[test]
    fn the_shared_planner_sizes_the_pool_and_the_cache_from_the_window_rule() {
        let cfg = real();
        let tensors = inventory::layout(&cfg).tensors_at(1);
        let map = WeightMap::bind(&cfg, &tensors).unwrap();
        let mut o = ServeOptions::new(std::path::PathBuf::from("/synthetic"));
        o.max_model_len = 4096;
        o.prefill_chunk = 512;
        o.slots = 2;
        o.floor_bytes = 1 << 30;
        o.prefix_cache = PrefixCacheOption::Off;
        let host = MemInfo { total: 96 << 30, free: 90 << 30, available: 90 << 30, cached: 1 << 30 };
        let plan = plan_boot(&cfg, &o, &map, 90 << 30, Some(&host), true).unwrap();
        // one full context by default, plus one rounding page a slot, in 256-token pages
        assert_eq!(plan.memory.kv_tokens, 4096);
        assert_eq!(plan.kv_pages, 4096usize.div_ceil(256) + 2);
        assert!(!plan.memory.cache.enabled(), "off: no cache");
        assert_eq!(plan.kv_bytes, 7_340_032 * plan.kv_pages as u64);
        assert_eq!(plan.memory.block_bytes, 7_340_032);

        // `--prefix-cache-mib`: pages first under the window rule; the pool still holds the admitted share, and the
        // cache's pages come on top of it
        o.prefix_cache = PrefixCacheOption::Mib(512);
        let plan = plan_boot(&cfg, &o, &map, 90 << 30, Some(&host), true).unwrap();
        assert!(plan.memory.cache.enabled(), "512 MiB holds two entries of host-bookkeeping snapshots");
        assert!(plan.memory.cache.page_blocks > 0);
        assert_eq!(plan.memory.cache.snapshot_bytes, super::prefix::SNAPSHOT_BYTES);
        assert_eq!(plan.kv_pages, plan.memory.kv_blocks + plan.memory.cache.page_blocks);
        assert!(plan.memory.cache.bytes() <= 512u64 << 20);

        // pool mode: no pages of the cache's own, at least the minimum snapshot slots, the same admitted pool
        o.prefix_cache = PrefixCacheOption::On;
        o.prefix_pool = true;
        let pooled = plan_boot(&cfg, &o, &map, 90 << 30, Some(&host), true).unwrap();
        assert!(pooled.memory.cache.enabled());
        assert_eq!(pooled.memory.cache.page_blocks, 0);
        assert!(pooled.memory.cache.snapshot_slots as u64 >= gb_sched::prefix::MIN_CACHE_SNAPSHOT_SLOTS);
        assert_eq!(pooled.kv_pages, pooled.memory.kv_blocks);
    }

    #[test]
    fn context_cap_accepts_up_to_262144_and_refuses_longer_requests() {
        let cfg = real();
        assert_eq!(cfg.max_position_embeddings, 524_288);
        assert_eq!(cfg.max_supported_context(), 262_144);
        let tensors = inventory::layout(&cfg).tensors_at(1);
        let map = WeightMap::bind(&cfg, &tensors).unwrap();
        let host = MemInfo { total: 96 << 30, free: 90 << 30, available: 90 << 30, cached: 1 << 30 };

        // Default ServeOptions (omitted --max-model-len = 262,144) and explicit <= 262,144 both succeed.
        let default_opts = ServeOptions::new(std::path::PathBuf::from("/synthetic"));
        assert_eq!(default_opts.max_model_len, 262_144);
        check_boot_options(&default_opts).unwrap();
        let mut o = default_opts;
        o.slots = 1;
        o.prefill_chunk = 512;
        o.floor_bytes = 1 << 30;
        o.prefix_cache = PrefixCacheOption::Off;
        let plan = plan_boot(&cfg, &o, &map, 90 << 30, Some(&host), true).unwrap();
        assert_eq!(plan.max_context, 262_144);
        assert_eq!(plan.memory.kv_tokens, 262_144);

        for ok in [1usize, 4096, 262_144] {
            let mut o = o.clone();
            o.max_model_len = ok;
            check_boot_options(&o).unwrap();
            let plan = plan_boot(&cfg, &o, &map, 90 << 30, Some(&host), true).unwrap();
            assert_eq!(plan.max_context, ok);
        }

        // Requests outside 1..=262_144 (0, 262_145, 524_288) are refused with a clear context-cap error.
        for bad in [0usize, 262_145, 524_288] {
            let mut o = o.clone();
            o.max_model_len = bad;
            let e_opt = check_boot_options(&o).unwrap_err().to_string();
            assert!(
                e_opt.contains("--max-model-len") && e_opt.contains("262144") && e_opt.contains("context cap"),
                "bad={bad}: {e_opt}"
            );
            let e_plan = plan_boot(&cfg, &o, &map, 90 << 30, Some(&host), true).unwrap_err().to_string();
            assert!(
                e_plan.contains("--max-model-len") && e_plan.contains("262144") && e_plan.contains("context cap"),
                "bad={bad}: {e_plan}"
            );
        }
    }
}
