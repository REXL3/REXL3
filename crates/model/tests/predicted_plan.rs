//! The planner from predicted bytes (`plan::plan_from_predicted`): a pack that does not exist yet, sized for a box without booting it,
//! gets exactly the plan the family's boot would make. Each case runs the family's own boot plan function, so nothing here restates a
//! family's arithmetic. CPU only. The GPU half of plan == allocations (the buffers a boot allocates against the plan, item by item) is
//! the families' existing GPU tests (`glm_full::allocations_equal_the_plan`, `minicpmv4_7_dspark::plan_equals_allocation`,
//! `nemotron_omni_prefix_gpu::allocations_equal_the_plan_with_the_cache`, ...); this file does not repeat them.

use gb_model::config::QwenConfig;
use gb_model::families::bailing_moe_v3::backend::snapshot_fixed_bytes;
use gb_model::families::bailing_moe_v3::config::BailingConfig;
use gb_model::families::bailing_moe_v3::engine::{
    family_floor_bytes, plan_after_weights, post_alloc_reserve_bytes, BOOT_OVERHEAD_BYTES,
};
use gb_model::families::minicpmv4_7::boot::plan_boot_with;
use gb_model::families::minicpmv4_7::config::MiniCpmConfig;
use gb_model::families::{bailing_moe_v3, qwen};
use gb_model::hostmem::{planning_free, planning_free_exact, MemInfo};
use gb_model::memory::MemoryOptions;
use gb_model::plan::{
    choose_slots, plan_from_predicted, plan_memory_cached_windowed, AvailableReading, CacheRequest, PlanError,
    PredictedResidency, AUTO_CACHE_CAP_BYTES,
};
use gb_model::serve::{PrefixCacheOption, ServeOptions};
use gb_model::snapshot::SnapPool;

const QWEN_CONFIG: &str = include_str!("../../../testdata/qwen38/config.json");
const LING_CONFIG: &str = include_str!("../../../testdata/ling31-flash-1019/config.json");
const MINICPM_CONFIG: &str = include_str!("../../../testdata/minicpmv4_7/config.json");
const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
const AUTO: CacheRequest = CacheRequest::Auto { cap_bytes: AUTO_CACHE_CAP_BYTES };

fn host(available: u64) -> MemInfo {
    MemInfo { available, ..Default::default() }
}

fn qwen_cfg() -> QwenConfig {
    QwenConfig::from_json(&serde_json::from_str(QWEN_CONFIG).unwrap()).unwrap()
}

/// Qwen3.8's boot plan (`serve::start_qwen`): the measured free bytes after the weights into `plan_memory_cached_windowed` with the window
/// rule, no vision reserve, no `W_q` budget, the default 262,144-token window.
fn qwen_plan_at(free: u64, slots: usize) -> Result<gb_model::plan::MemoryPlan, PlanError> {
    let cfg = qwen_cfg();
    let profile = qwen::memory_profile(&cfg, &MemoryOptions::serving_defaults()).unwrap();
    let w = 262_144u64;
    plan_memory_cached_windowed(&profile, free, 2 * GIB, slots, w, 0, AUTO, SnapPool::bytes_per_slot(&cfg, true), 0, w)
}

#[test]
fn a_predicted_qwen_plan_is_the_plan_the_boot_makes_from_the_same_free_bytes() {
    // a 17.3 GiB pack on a box with 119.6 GiB available before the load: the boot measures 119 GiB (rounded) less the weights
    let r = PredictedResidency {
        available_bytes: 119 * GIB + 600 * MIB,
        resident_bytes: 17 * GIB + 300 * MIB,
        reading: AvailableReading::Quantum,
    };
    let measured = planning_free(0, Some(&host(r.available_bytes))) - r.resident_bytes;
    assert_eq!(measured, 119 * GIB - (17 * GIB + 300 * MIB));
    for (slots, auto) in [(1, false), (4, false), (8, true), (64, true)] {
        let p = plan_from_predicted(r, slots, auto, 262_144, qwen_plan_at).unwrap();
        let boot = choose_slots(slots, auto, 262_144, |s| qwen_plan_at(measured, s)).unwrap();
        assert_eq!(p.free_after_weights, measured, "{slots} slots");
        assert_eq!(p.choice, boot, "{slots} slots (auto {auto}): the predicted plan is the boot's");
    }
}

#[test]
fn a_predicted_plan_never_asks_for_more_than_the_box_has() {
    // every resident size from a 1 GiB pack to one that fills the box, at one and eight slots: what the boot holds plus the floor
    // stays within what it read as available, and a pack the box cannot hold is refused, never planned
    let available = 119 * GIB + 512 * MIB;
    let read = 119 * GIB;
    for step in 0..=240u64 {
        let resident = GIB + step * GIB / 2;
        let r = PredictedResidency { available_bytes: available, resident_bytes: resident, reading: AvailableReading::Quantum };
        for slots in [1, 8] {
            match plan_from_predicted(r, slots, false, 262_144, qwen_plan_at) {
                Ok(p) => assert!(p.total_bytes() + 2 * GIB <= read, "{resident} resident, {slots} slots"),
                Err(PlanError::NoRoom { .. }) => {}
                Err(e) => panic!("{resident} resident, {slots} slots: {e}"),
            }
        }
    }
    let over = PredictedResidency { available_bytes: available, resident_bytes: 120 * GIB, reading: AvailableReading::Quantum };
    assert_eq!(
        plan_from_predicted(over, 1, false, 262_144, qwen_plan_at).unwrap_err(),
        PlanError::NoRoom { allocatable: read, needed: 120 * GIB }
    );
}

/// Ling-3.1's boot plan (`bailing_moe_v3::engine::build_engine`): the exact `MemAvailable` after the weights less the boot overhead, then
/// `plan_after_weights` with the post-allocation reserve, the profile's 32,768-token window, one slot, MTP and the cache on.
fn ling_plan_at(free: u64, slots: usize) -> Result<gb_model::plan::MemoryPlan, PlanError> {
    let c = BailingConfig::from_json(&serde_json::from_str(LING_CONFIG).unwrap()).unwrap();
    let o =
        MemoryOptions { prefill_rows: 4096, max_context: 32_768, mtp: true, vision: None, ..MemoryOptions::serving_defaults() };
    let profile = bailing_moe_v3::memory::memory_profile(&c, &bailing_moe_v3::memory::engine_options(&o)).unwrap();
    let reserve = post_alloc_reserve_bytes(&c, slots, true, true, 32_768);
    let free = free.saturating_sub(BOOT_OVERHEAD_BYTES);
    plan_after_weights(
        &profile,
        free,
        reserve,
        family_floor_bytes(3 * GIB),
        slots,
        32_768,
        0, // no vision tower on a text plan
        AUTO,
        snapshot_fixed_bytes(&c, true),
        32_768,
    )
    .map(|(plan, _)| plan)
}

#[test]
fn a_predicted_ling_plan_reads_the_available_bytes_exactly_as_its_boot_does() {
    // Ling plans from the exact `MemAvailable`, not a rounded one: the predicted entry reads it the same way
    let r = PredictedResidency {
        available_bytes: 117 * GIB + 700 * MIB,
        resident_bytes: 106 * GIB + 200 * MIB,
        reading: AvailableReading::Exact,
    };
    let measured = planning_free_exact(0, Some(&host(r.available_bytes))) - r.resident_bytes;
    assert_eq!(measured, 11 * GIB + 500 * MIB);
    let p = plan_from_predicted(r, 1, false, 32_768, ling_plan_at).unwrap();
    assert_eq!(p.free_after_weights, measured);
    assert_eq!(p.choice.plan, ling_plan_at(measured, 1).unwrap(), "the predicted plan is the boot's");
    // the rounded reading would have lost 700 MiB of a plan that is a few GiB wide
    let rounded = PredictedResidency { reading: AvailableReading::Quantum, ..r };
    assert_eq!(rounded.free_after_weights().unwrap(), measured - 700 * MIB);
}

#[test]
fn minicpm_boots_from_the_free_bytes_the_predicted_entry_gives() {
    // MiniCPM-V-4.7 plans before the load (`boot::plan_boot_with`): it takes the weights off the rounded `MemAvailable` itself, so the
    // predicted entry must give the planner the same figure for the same pack and box
    let cfg = MiniCpmConfig::from_json(&serde_json::from_str(MINICPM_CONFIG).unwrap()).unwrap();
    let mut o = ServeOptions::new("/nonexistent".into());
    o.slots = 4;
    o.prefill_chunk = 512;
    o.prefix_cache = PrefixCacheOption::Off;
    for (avail, weights) in [(113 * GIB + 300 * MIB, 18 * GIB + 77 * MIB), (90 * GIB, 30 * GIB), (60 * GIB + 999 * MIB, 17 * GIB)]
    {
        let boot = plan_boot_with(&cfg, &o, None, weights, 0, Some(&host(avail))).unwrap();
        let r = PredictedResidency { available_bytes: avail, resident_bytes: weights, reading: AvailableReading::Quantum };
        assert_eq!(boot.free_after_weights, r.free_after_weights().unwrap(), "{avail} available, {weights} of weights");
        assert!(weights + boot.memory.planned_bytes(boot.slots) + o.floor_bytes <= boot.planning_free);
    }
}
