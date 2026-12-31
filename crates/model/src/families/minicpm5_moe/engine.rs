//! Build a serving engine around a booted MiniCPM5-MoE model.
//!
//! `boot::boot` has already scanned and bound the pack, priced and uploaded the weights, allocated the exact KV pool
//! (including a region cache's extra pages) and verified the model-owned scratch. This final step is small by design:
//! move the model into the backend, attach the prefix arena the plan sized, derive admission and the pool from the same
//! `MemoryPlan`, and install the drafter.
//!
//! A draft (M7): `--draft DIR` loads the DSpark draft after the target (`spec::SpecRig`: the weights are paid for in the
//! plan's weights, its pages and overflow pages in the plan's page and slot sizes, its scratch, tap buffer and rings in
//! the engine reserve), attaches it to the model (`MiniCpm5MoeModel::attach_spec`) and runs the engine with 7 drafts a
//! stream, the measured cost grid below and the `Scored` budget policy reading the draft's calibrated confidences
//! (`Proposal::accept`). Without `--draft` the engine is M6's: the copy drafter of the engine core and no tap export.

use super::backend::MiniCpm5Backend;
use super::boot::{boot, BootPlan, LoadedModel};
use super::memory;
use super::model::WINDOW_ROWS;
use super::spec::SpecRig;
use crate::error::ModelError;
use crate::plan::{prefix_reach_tokens, prefix_reach_warning, CacheRequest};
use crate::serve::{gib, ServeOptions};
use gb_engine::{BudgetPolicy, Drafter, Engine, EngineConfig, NoDrafts};
use gb_sched::{CostModel, DraftCost, ModelMemory, RoundCost, StepCost};
use gb_spec::CopyDrafter;

/// Copy-drafter block: eight positions are read, of which seven can be drafts.
pub const MAX_DRAFTS: usize = 7;

/// Milliseconds of one verify step by total rows, borrowed from MiniCPM-V-4.7's E3 table as the closest relative until
/// MiniCPM5 has its own bench. This number schedules drafts; it never changes a bit of output.
pub const STEP_MS: &[(usize, f64)] = &[(1, 15.0), (2, 17.7), (4, 20.8), (8, 25.3), (16, 33.5), (32, 53.1), (64, 77.8)];

/// The verify step by (streams, rows of all streams together): the engine's budget reads it when a draft is attached, so the
/// number of drafts that ride in a window follows what a window costs and not a guess. UNMEASURED FOR MINICPM5 in M7: borrowed
/// from MiniCPM-V-4.7's measured grid (`minicpmv4_7::engine::STEP_GRID`), the closest relative — both are attention-heavy
/// windows of the same 64-row ceiling. It schedules drafts only; correctness never depends on it. Replace with this model's
/// own bench when one exists.
pub const STEP_GRID: &[(usize, usize, f64)] = &[
    (1, 1, 15.33),
    (1, 2, 17.67),
    (1, 3, 19.32),
    (1, 4, 20.59),
    (1, 5, 21.90),
    (1, 6, 22.82),
    (1, 8, 24.99),
    (2, 2, 18.83),
    (2, 4, 21.71),
    (2, 6, 24.29),
    (2, 8, 26.46),
    (2, 10, 28.77),
    (2, 12, 30.56),
    (2, 16, 34.69),
    (3, 3, 21.69),
    (3, 6, 25.32),
    (3, 9, 28.88),
    (3, 12, 32.02),
    (3, 15, 35.19),
    (3, 18, 40.03),
    (3, 24, 45.94),
    (4, 4, 25.62),
    (4, 8, 29.35),
    (4, 12, 34.28),
    (4, 16, 38.05),
    (4, 20, 42.63),
    (4, 24, 45.78),
    (4, 32, 53.68),
    (6, 6, 31.11),
    (6, 12, 37.11),
    (6, 18, 41.97),
    (6, 24, 48.12),
    (6, 30, 53.43),
    (6, 36, 57.57),
    (6, 48, 65.96),
    (8, 8, 33.04),
    (8, 16, 40.70),
    (8, 24, 47.72),
    (8, 32, 53.76),
    (8, 40, 61.23),
    (8, 48, 65.77),
    (8, 64, 79.25),
];

/// One draft round by streams: the batched absorb of the rows each stream committed since its last round, the block's five
/// layers, the head over the block's rows, the Markov walk and the confidence head. UNMEASURED FOR MINICPM5 in M7: 60% of
/// MiniCPM-V-4.7's measured table (`minicpmv4_7::engine::DRAFT_ROUND_MS`) — the drafts share the 5-layer 2048-hidden
/// transformer, and this one's block is 7 rows of head_dim 128 against its 15 rows of head_dim 256, so the round scales
/// with roughly half the row-pixels; 0.6 keeps the estimate slightly conservative. It schedules drafts only; correctness
/// never depends on it.
pub const DRAFT_ROUND_MS: &[(usize, f64)] = &[(1, 2.30), (2, 2.53), (3, 2.79), (4, 3.03), (6, 3.98), (8, 4.58)];

/// Extra milliseconds of a round per context token the streams hold, borrowed from MiniCPM-V-4.7's measurement (the KV bytes
/// a token are the same order: 28 KiB here against 20 KiB there). The draft's own block needs no term: it reads at most
/// [`super::dspark::MAX_VIEW`] keys whatever the context. It schedules drafts only.
pub const KV_MS_PER_TOKEN: f64 = 0.00012;

/// The most positions a round writes past the admitted tokens (the native draft's block, the largest drafts) is within the planner's reserve
const _: () = assert!(
    super::dspark::BLOCK <= crate::plan::POOL_WRITE_AHEAD_MAX_TOKENS && MAX_DRAFTS <= crate::plan::POOL_WRITE_AHEAD_MAX_TOKENS
);

/// Streams of one draft round the draft batcher groups (the cost model's group width).
pub const DRAFT_GROUP: usize = 8;

/// The cost of a round with the DSpark draft, as the budget policies read it.
pub fn round_cost() -> RoundCost {
    RoundCost {
        verify: StepCost::from_grid(STEP_GRID.to_vec()),
        tree_verify: None,
        draft: Some(DraftCost::new(DRAFT_ROUND_MS.to_vec(), vec![(1, 0.001), (128, 0.001)], 0.0).with_group(DRAFT_GROUP)),
        kv_ms_per_token: KV_MS_PER_TOKEN,
        kv_pass_ms_per_token: 0.0,
        fixed_ms: 0.0,
    }
}

/// The serving engine of the pack at `o.model_dir`.
pub fn build_engine(o: &ServeOptions) -> Result<Engine<MiniCpm5Backend>, ModelError> {
    engine_from(boot(o)?, o)
}

fn check_plan_pool(plan: &BootPlan) -> Result<(), ModelError> {
    let want = plan.memory.kv_blocks + plan.memory.cache.page_blocks;
    if plan.kv_pages != want {
        return Err(ModelError::Config(format!(
            "MiniCPM5-MoE engine plan disagreement: the model holds {} KV pages, the memory plan has {want} ({} live + {} cache)",
            plan.kv_pages, plan.memory.kv_blocks, plan.memory.cache.page_blocks
        )));
    }
    if plan.kv_tokens as u64 != plan.memory.kv_tokens {
        return Err(ModelError::Config(format!(
            "MiniCPM5-MoE engine plan disagreement: {} admitted KV tokens, the memory plan has {}",
            plan.kv_tokens, plan.memory.kv_tokens
        )));
    }
    Ok(())
}

/// The engine around a booted model. The backend, the allocated KV pool and admission all come from the one boot plan.
pub fn engine_from(loaded: LoadedModel, o: &ServeOptions) -> Result<Engine<MiniCpm5Backend>, ModelError> {
    let LoadedModel { cfg, model, plan, report } = loaded;
    check_plan_pool(&plan)?;
    let mut model = model;
    // the DSpark draft (M7): loaded after the target, its pool compared with what the plan priced, then attached to the model
    if let Some(dp) = &plan.draft {
        let want_pool = memory::draft_pool_bytes(&cfg, &dp.cfg, plan.kv_pages, plan.slots);
        let rig = SpecRig::new(&dp.cfg, &dp.dir, model.spec_sizes()).map_err(|e| {
            crate::serve::allocation_error(
                "MiniCPM5-MoE DSpark draft",
                e,
                plan.weight_device_bytes.saturating_add(dp.weight_bytes).saturating_add(plan.beyond_weights()),
                o.floor_bytes,
                report.host_before.as_ref(),
            )
        })?;
        let b = rig.bytes();
        if b.pool != want_pool {
            return Err(ModelError::Config(format!(
                "MiniCPM5-MoE plan and allocation disagree: the draft's pool holds {} B, the plan prices {want_pool} B ({} pages and {} overflow pages)",
                b.pool, plan.kv_pages, plan.slots
            )));
        }
        // the shard file is a few KB over what is uploaded (headers); more than that is a plan that under-priced the weights
        if b.weights > dp.weight_bytes + (4 << 20) {
            return Err(ModelError::Config(format!(
                "MiniCPM5-MoE plan and allocation disagree: the draft's weights hold {} B, its files are {} B",
                b.weights, dp.weight_bytes
            )));
        }
        eprintln!(
            "rexl3 event=minicpm5_draft kind={:?} weights_mib={:.1} pool_mib={:.1} scratch_mib={:.1} taps_mib={:.1} ring_mib={:.1} \
             k_top={} taps={:?}",
            rig.draft.weight_kind(),
            b.weights as f64 / (1 << 20) as f64,
            b.pool as f64 / (1 << 20) as f64,
            b.scratch as f64 / (1 << 20) as f64,
            b.taps as f64 / (1 << 20) as f64,
            b.ring as f64 / (1 << 20) as f64,
            rig.k_top,
            dp.cfg.target_layer_ids
        );
        model.attach_spec(rig)?;
    }
    // the plan == allocations of the working set: what the forward allocated beyond the pages (and the draft's scratch, tap buffer
    // and rings) is inside the engine reserve the planner held back (the model scratch itself was compared field by field at boot)
    let spec_reserve = model.spec().map_or(0, |sp| sp.bytes().engine_reserve());
    if model.bytes().total() + spec_reserve > plan.engine_reserve_bytes {
        return Err(ModelError::Config(format!(
            "MiniCPM5-MoE working set {:.3} GiB (model scratch {:.3}, draft {:.3}) exceeds the plan's engine reserve of {:.3} GiB; \
             lower --prefill-chunk or --max-model-len",
            gib(model.bytes().total() + spec_reserve),
            gib(model.bytes().total()),
            gib(spec_reserve),
            gib(plan.engine_reserve_bytes)
        )));
    }
    if plan.slots < o.slots {
        eprintln!(
            "rexl3 level=warn event=slots_shrunk requested={} granted={} (pass --slots N to pin the count)",
            o.slots, plan.slots
        );
    }
    gb_engine::boot::fact("slots", plan.slots.to_string());
    let mut backend = MiniCpm5Backend::new(model, o.prefill_chunk);
    if plan.memory.cache.enabled() {
        let fingerprint = report.fingerprint.as_str();
        backend = if o.prefix_pool {
            backend.with_pool_prefix_cache(plan.memory.cache, fingerprint)?
        } else {
            backend.with_prefix_cache(plan.memory.cache, fingerprint)?
        };
        // a pool-page cache reaches the whole pool (`prefix_reach_tokens`), and no reach warning is due for it
        let reach = prefix_reach_tokens(&plan.memory, o.prefix_pool);
        eprintln!(
            "rexl3 event=prefix_cache_plan entries={} pages={} gib={:.2} spare_gib={:.1} reach_tokens={} window={} mode={}",
            plan.memory.cache.snapshot_slots,
            plan.memory.cache.page_blocks,
            gib(plan.memory.cache.bytes()),
            gib(plan.memory.spare_bytes),
            reach,
            o.max_model_len,
            if o.prefix_pool { "pool" } else { "region" }
        );
        gb_engine::boot::fact(
            "prefix_cache",
            format!("{} entries, {:.2} GiB", plan.memory.cache.snapshot_slots, gib(plan.memory.cache.bytes())),
        );
        gb_engine::boot::fact("prefix_cache_reach_tokens", reach.to_string());
        if o.prefix_pool {
            gb_engine::boot::fact("prefix_cache_mode", "pool");
        }
        if let Some(note) = prefix_reach_warning(reach, o.prefix_pool, o.max_model_len as u64) {
            eprintln!(
                "rexl3 level=warn event=prefix_cache_reach reach_tokens={reach} window={} note=\"{note}\"",
                o.max_model_len
            );
        }
    } else {
        // the request was `Off`, or `Auto` on a box with no spare memory: say which, so an operator is not left guessing
        let why = match o.prefix_cache.request() {
            CacheRequest::Off => "off",
            _ => "no spare memory for two entries after the KV pool (pass --prefix-cache-mib to carve one out of it)",
        };
        eprintln!("rexl3 event=prefix_cache_plan entries=0 reason=\"{why}\" spare_gib={:.1}", gib(plan.memory.spare_bytes));
        gb_engine::boot::fact("prefix_cache", why);
    }

    let mm = ModelMemory::from_profile(&plan.profile, 0, 0);
    let pools = plan.memory.pools(mm, plan.slots, plan.max_context).map_err(|e| ModelError::Config(e.to_string()))?;
    let cost = CostModel::from_table(STEP_MS.to_vec());
    let drafting = o.drafting && o.spec.drafts();
    let native = backend.m.has_draft();
    // with the DSpark draft the engine's drafter of last resort is none: a stream the draft cannot serve decodes plainly (the
    // budget's cost grid is the draft's, and a copy drafter's rounds would be priced as the draft's)
    let make: Box<dyn Fn() -> Box<dyn Drafter>> = if drafting && !native && o.spec.uses_copy() {
        Box::new(|| Box::new(CopyDrafter::new(8, MAX_DRAFTS)) as Box<dyn Drafter>)
    } else {
        Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>)
    };
    let max_drafts = if native { super::dspark::BLOCK } else { MAX_DRAFTS };
    let max_rows = o.window_rows.clamp(1, WINDOW_ROWS);
    let engine =
        gb_engine::EngineBuilder::new(backend, pools, EngineConfig { max_rows, max_drafts, cost, drafting }, make).build();
    let engine = engine.with_prefix_cache(crate::serve::interactive_prefix_config_from_env()?);
    if !native {
        return Ok(engine);
    }
    // the draft's calibrated confidences (`Proposal::accept`) trim each round's window, and the draft is asked for its whole block
    // whenever the stream is worth a draft round at all: the block runs whole, so a shorter ask saves nothing and only holds back
    // picks the confidences would have kept. REXL3_SPEC_BUDGET picks another policy.
    let policy = crate::costs::budget_policy_from_env(BudgetPolicy::Scored)?;
    let learn = crate::costs::spec_learn_from_env()?;
    eprintln!("rexl3 event=spec_budget policy={} learn={learn} family=minicpm5_moe", format!("{policy:?}").to_lowercase());
    Ok(engine.with_budget(policy, round_cost()).with_learning(learn))
}
