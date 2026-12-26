//! Starting the Nemotron Decision engine: check the checkpoint, load it, plan memory, build the backend.
//!
//! The order is the one every family keeps: nothing is loaded before the whole checkpoint layout stands
//! (`weights::plan_weights`), and the memory plan is made from what is free after the weights are resident, so a boot
//! the box cannot hold is refused by name before a request can fail in an allocation.
//!
//! # The CPU reference
//!
//! `REXL3_DECISION_HOST=1` starts the same engine over `trunk::HostOps` instead of the device: the forward as the host
//! twins of the kernels, on the real weights. It needs no GPU and is slow (a scalar reference, minutes for a long
//! read); it exists so that a device run can be compared with the arithmetic it is meant to be, question by question,
//! on the box that has the checkpoint. It is never chosen silently: without the variable a machine with no CUDA device
//! refuses to start.

use super::backend::{decision_read_rows, DecisionBackend};
use super::config::{DecisionMetadata, NemotronDecisionConfig};
use super::device::{CudaOps, DeviceWeights};
use super::trunk::{Geometry, HostOps, HostSink, HostWeights, TrunkOps};
use super::weights::{self, Checkpoint};
use super::yarn;
use crate::error::ModelError;
use crate::family::FamilyPlan;
use crate::hostmem::{self, MemInfo};
use crate::plan::{plan_memory, requested_kv_tokens, MemoryPlan};
use crate::serve::{gib, ServeOptions};
use gb_engine::{boot, Drafter, EngineBuilder, EngineConfig, NoDrafts, ServeEngine};
use gb_sched::{CostModel, MemoryProfile, ModelMemory};

/// Set to `1` to serve from the CPU reference forward instead of the device.
pub const HOST_ENV: &str = "REXL3_DECISION_HOST";

/// Rows of a step the engine's cost table covers. A decision read is one prefill; the engine never runs a decode
/// window for this family, so the table only has to exist.
const STEP_ROWS: usize = 8;

fn config(e: String) -> ModelError {
    ModelError::Config(e)
}

/// The longest read this server takes: `--max-model-len`, the sidecar's `max_input_tokens` and the trunk's positions.
pub fn max_read_tokens(o: &ServeOptions, cfg: &NemotronDecisionConfig, meta: &DecisionMetadata) -> usize {
    o.max_model_len.min(meta.max_input_tokens).min(cfg.max_position_embeddings)
}

/// What a boot refuses for this family by name, before anything is read.
pub fn refuse_options(o: &ServeOptions) -> Result<(), ModelError> {
    if o.draft_dir.is_some() {
        return Err(ModelError::Config(
            "nemotron_decision: --draft has no use here: a decision read generates no token to draft".into(),
        ));
    }
    if o.vision.is_some() {
        return Err(ModelError::Config("nemotron_decision: the checkpoint is text-only; start with --no-vision".into()));
    }
    Ok(())
}

/// The plan for `slots` requests in flight and reads of at most `max_tokens` tokens, from the bytes that are free once
/// the weights are resident.
pub fn plan_for(
    profile: &MemoryProfile,
    free: u64,
    floor: u64,
    o: &ServeOptions,
    max_tokens: usize,
) -> Result<MemoryPlan, ModelError> {
    let cap = requested_kv_tokens(o.kv_tokens, o.slots, max_tokens).map_err(config)?;
    let plan = plan_memory(profile, free, floor, o.slots, cap, 0).map_err(|e| {
        ModelError::Config(format!(
            "nemotron_decision: the memory plan for {} slots and reads of {max_tokens} tokens: {e}",
            o.slots
        ))
    })?;
    if plan.kv_tokens == 0 {
        return Err(ModelError::Config(format!(
            "nemotron_decision: {:.1} GiB free after the weights holds no read at all ({} bytes a token)",
            gib(free),
            profile.kv_bytes_per_token()
        )));
    }
    Ok(plan)
}

fn engine_over<O: TrunkOps + 'static>(
    ops: O,
    cfg: &NemotronDecisionConfig,
    profile: &MemoryProfile,
    plan: &MemoryPlan,
    o: &ServeOptions,
    max_tokens: usize,
) -> Result<Box<dyn ServeEngine>, ModelError> {
    // one read is at most what the pool holds and what the server takes
    let max_rows = max_tokens.min(plan.kv_tokens as usize);
    let backend = DecisionBackend::new(ops, cfg.rope, max_rows);
    let pools = plan
        .pools(ModelMemory::from_profile(profile, 0, 0), o.slots, max_tokens)
        .map_err(|e| ModelError::Config(e.to_string()))?;
    boot::fact("slots", o.slots.to_string());
    boot::fact("kv_tokens", plan.kv_tokens.to_string());
    boot::fact("decision_max_read_tokens", max_rows.to_string());
    let engine = EngineBuilder::new(
        backend,
        pools,
        EngineConfig {
            max_rows: STEP_ROWS,
            max_drafts: 0,
            cost: CostModel::from_table(vec![(1, 1.0), (STEP_ROWS, 2.0)]),
            drafting: false,
        },
        Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>),
    )
    .build();
    Ok(Box::new(engine))
}

/// Start the engine of the checkpoint at `o.model_dir`.
pub fn build(plan: &FamilyPlan, o: &ServeOptions) -> Result<Box<dyn ServeEngine>, ModelError> {
    refuse_options(o)?;
    let cfg = NemotronDecisionConfig::from_dir(&o.model_dir).map_err(config)?;
    cfg.check_shapes().map_err(config)?;
    let meta = DecisionMetadata::from_dir(&o.model_dir).map_err(config)?;
    let geometry = Geometry::of(&cfg);
    geometry.check().map_err(config)?;
    let ck = if cfg.exl3 {
        None
    } else {
        let ck = Checkpoint::open(&o.model_dir).map_err(config)?;
        let weight_plan = weights::plan_weights(&cfg, &ck).map_err(config)?;
        let (fp8, nvfp4, bf16) = weight_plan.counts();
        eprintln!(
            "rexl3 event=nemotron_decision_weights projections_fp8={fp8} projections_nvfp4={nvfp4} projections_bf16={bf16} device_gib={:.2}",
            gib(weight_plan.device_bytes(&cfg))
        );
        Some((ck, weight_plan))
    };
    boot::mark("packs_checked", None);
    // The window stays `max_read_tokens`. One read is capped so it cannot outlast the default prefill budget.
    let max_tokens = decision_read_rows(max_read_tokens(o, &cfg, &meta));
    if max_tokens == 0 {
        return Err(ModelError::Config("nemotron_decision: --max-model-len leaves no room for a read".into()));
    }
    let profile = plan.memory_profile(&crate::serve::memory_options(o, false)).map_err(|e| ModelError::Config(e.to_string()))?;
    let (cos, sin) = yarn::rope_tables(&cfg.rope, cfg.head_dim, max_tokens).map_err(config)?;
    if std::env::var(HOST_ENV).as_deref() == Ok("1") {
        return build_host(&cfg, geometry, ck.as_ref().map(|(c, _)| c), &profile, cos, sin, o, max_tokens);
    }
    if !gb_cuda::device_available() {
        return Err(ModelError::Config(format!(
            "nemotron_decision: no CUDA device (this build has {}); {HOST_ENV}=1 starts the slow CPU reference instead",
            if gb_cuda::rt::kernels_built() { "the kernels" } else { "no kernels: it was built without nvcc" }
        )));
    }
    gb_cuda::rt::init_context()?;
    if cfg.exl3 {
        gb_cuda::exl3_linear::prefill_init()
            .map_err(|e| ModelError::Config(format!("nemotron_decision: exl3 prefill init: {e}")))?;
        if max_tokens > super::device::DECODE_CROSSOVER_ROWS {
            let m = max_tokens.min(super::device::EXL3_PREFILL_ROWS);
            for (k, n) in [
                (geometry.hidden, geometry.q_width()),
                (geometry.hidden, geometry.kv_width()),
                (geometry.q_width(), geometry.hidden),
                (geometry.hidden, geometry.intermediate),
                (geometry.intermediate, geometry.hidden),
            ] {
                gb_cuda::exl3_linear::prefill_pin_check(m, k, n)
                    .map_err(|e| ModelError::Config(format!("nemotron_decision: exl3 prefill pin check ({m}x{k}x{n}): {e}")))?;
            }
        }
    }
    boot::mark("cuda_ready", None);
    let integrated = hostmem::device_integrated();
    let floor = crate::serve::floor_bytes_for_device(o.floor_bytes, integrated);
    let mut sink = DeviceWeights::new(geometry);
    match &ck {
        Some((ck, weight_plan)) => weights::load_weights(&cfg, ck, weight_plan, &mut sink).map_err(config)?,
        None => weights::load_exl3_weights(&cfg, &o.model_dir, &mut sink).map_err(config)?,
    }
    if cfg.exl3 {
        eprintln!("rexl3 event=nemotron_decision_weights format=exl3 device_gib={:.2}", gib(sink.bytes()));
    }
    let mut ops = CudaOps::new(sink, &cos, &sin).map_err(config)?;
    boot::mark("weights_loaded", Some(gib(ops.weight_bytes())));
    // the weights are resident: what is free now is what the reads' buffers come out of
    let cuda_free = gb_cuda::rt::mem_info()?.0 as u64;
    let host = MemInfo::read();
    let free = hostmem::planning_free_on(cuda_free, host.as_ref(), integrated);
    eprintln!("{}", hostmem::memory_view_line_on(cuda_free, host.as_ref(), floor, integrated));
    let memory_plan = plan_for(&profile, free, floor, o, max_tokens)?;
    let rows = max_tokens.min(memory_plan.kv_tokens as usize);
    eprintln!(
        "rexl3 event=nemotron_decision_plan weights_gib={:.2} free_gib={:.2} read_tokens={rows} read_gib={:.2}",
        gib(ops.weight_bytes()),
        gib(free),
        gib(rows as u64 * geometry.row_bytes())
    );
    ops.reserve(rows).map_err(|e| {
        crate::serve::allocation_error(
            "the decision read's buffers",
            ModelError::Config(e),
            memory_plan.planned_bytes(o.slots),
            floor,
            host.as_ref(),
        )
    })?;
    boot::mark("kv_planned", Some(gib(memory_plan.kv_tokens * profile.kv_bytes_per_token())));
    engine_over(ops, &cfg, &profile, &memory_plan, o, max_tokens)
}

#[allow(clippy::too_many_arguments)]
fn build_host(
    cfg: &NemotronDecisionConfig,
    geometry: Geometry,
    ck: Option<&Checkpoint>,
    profile: &MemoryProfile,
    cos: Vec<f32>,
    sin: Vec<f32>,
    o: &ServeOptions,
    max_tokens: usize,
) -> Result<Box<dyn ServeEngine>, ModelError> {
    eprintln!(
        "rexl3 level=warn event=nemotron_decision_host_reference ({HOST_ENV}=1: the CPU reference forward serves this run; it is a scalar oracle, not the engine's speed)"
    );
    boot::fact("decision_forward", "host reference (REXL3_DECISION_HOST=1)");
    let mut loaded = HostWeights::new(&geometry);
    {
        let mut sink = HostSink { geometry: &geometry, weights: &mut loaded };
        match ck {
            Some(ck) => {
                let weight_plan = weights::plan_weights(cfg, ck).map_err(config)?;
                weights::load_weights(cfg, ck, &weight_plan, &mut sink).map_err(config)?;
            }
            None => weights::load_exl3_weights(cfg, &o.model_dir, &mut sink).map_err(config)?,
        }
    }
    let ops = HostOps::new(geometry, loaded, cos, sin).map_err(config)?;
    // host memory: what the OS says is available where it says so, else room for one full read
    let one_read =
        (max_tokens as u64).saturating_mul(profile.kv_bytes_per_token()).saturating_add(profile.engine_reserve_bytes());
    let free = MemInfo::read().map_or(one_read.saturating_mul(2), |m| m.available);
    let memory_plan = plan_for(profile, free, 0, o, max_tokens)?;
    engine_over(ops, cfg, profile, &memory_plan, o, max_tokens)
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{reference_config, reference_metadata};
    use super::super::memory;
    use super::*;
    use crate::memory::MemoryOptions;

    fn options() -> ServeOptions {
        ServeOptions::new(std::path::PathBuf::from("/nonexistent"))
    }

    #[test]
    fn the_longest_read_is_the_smallest_of_the_three_limits() {
        let (cfg, meta) = (reference_config(), reference_metadata());
        let mut o = options();
        o.max_model_len = 32_768;
        assert_eq!(max_read_tokens(&o, &cfg, &meta), 32_768);
        o.max_model_len = 1 << 20;
        assert_eq!(max_read_tokens(&o, &cfg, &meta), 131_072, "the sidecar's max_input_tokens");
    }

    #[test]
    fn the_plan_gives_a_full_read_where_it_fits_and_a_shorter_limit_where_it_does_not() {
        let cfg = reference_config();
        let profile =
            memory::memory_profile(&cfg, &MemoryOptions { max_context: 131_072, ..MemoryOptions::serving_defaults() }).unwrap();
        let mut o = options();
        o.slots = 4;
        o.max_model_len = 131_072;
        // 100 GiB free after the weights: one full-length read's buffers (28.5 GiB) fit
        let plan = plan_for(&profile, 100 << 30, 4 << 30, &o, 131_072).unwrap();
        assert_eq!(plan.kv_tokens, 131_072);
        // 12 GiB free: the pool is what fits, and admission's limit is that many tokens, never an allocation failure later
        let small = plan_for(&profile, 12 << 30, 2 << 30, &o, 131_072).unwrap();
        assert!(small.kv_tokens > 16_384 && small.kv_tokens < 131_072, "{}", small.kv_tokens);
        assert!(small.planned_bytes(o.slots) <= 10 << 30);
        // nothing free: refused by name
        let e = plan_for(&profile, 1 << 30, 1 << 30, &o, 131_072).unwrap_err();
        assert!(e.to_string().contains("nemotron_decision"), "{e}");
    }

    #[test]
    fn options_a_decision_read_cannot_use_are_refused_by_name() {
        let mut o = options();
        refuse_options(&o).unwrap();
        o.draft_dir = Some("/some/draft".into());
        assert!(refuse_options(&o).unwrap_err().to_string().contains("--draft"));
    }
}

/// Boot admits one read only up to the family's row cap; the window function itself is unchanged.
#[cfg(test)]
mod read_cap_tests {
    use super::super::backend::{decision_read_rows, DECISION_READ_ROW_CAP};
    use super::super::config::tests::{reference_config, reference_metadata};
    use super::*;

    fn options() -> ServeOptions {
        ServeOptions::new(std::path::PathBuf::from("/nonexistent"))
    }

    #[test]
    fn boot_caps_one_read_without_changing_the_window() {
        let (cfg, meta) = (reference_config(), reference_metadata());
        let mut o = options();
        o.max_model_len = 1 << 20;
        assert_eq!(max_read_tokens(&o, &cfg, &meta), 131_072, "the sidecar's max_input_tokens");
        assert_eq!(decision_read_rows(max_read_tokens(&o, &cfg, &meta)), DECISION_READ_ROW_CAP);
        o.max_model_len = 4_096;
        assert_eq!(decision_read_rows(max_read_tokens(&o, &cfg, &meta)), 4_096);
    }
}
