//! The pool-page prefix cache (`--prefix-cache pool`) of the paged families that keep it at any slot count: dense Qwen3.8, Nemotron Omni,
//! MiniCPM-V-4.7 and NemoChonk (one rank of NemoChonk-Flash's two, with its MTP block). Host only: no GPU, no weights. Each family's memory model comes from its own config under `testdata/`, the planner is
//! `plan::plan_memory_pool_cached_reserved` with the purchase on (the call each family's boot makes for this mode), and the engine's pool
//! room runs on the mock backend.
//!
//! * `the_tight_pool_holds_the_full_window_for_each_paged_family_at_one_two_four_and_sixteen_slots`: the regression the mode exists for.
//!   The memory a 262,144-token window takes leaves 256 MiB spare (inside the 192 to 400 MiB the regression names). The pool keeps the window
//!   whole with no pages of its own, the reach is the window, and the boot warns about nothing.
//! * `every_paged_family_plans_the_pool_at_any_slot_count`: one to 32 slots, with the write-ahead reserve and no cache pages.
//! * `generous_spare_buys_snapshot_slots_for_each_paged_family_at_eight_and_sixteen_slots`: the same pool with 80 GiB more spare: the
//!   snapshot slots reach the pool's wanted count (`WindowRule::pool_wanted_slots`) from the spare the minimum plan left, and the pool does not move.
//! * `concurrent_conversations_evict_the_pool_without_out_of_pages_for_each_family`: conversations that share prefixes, then unrelated
//!   churn, on a mock pool sized by each family's planner at the same 256 MiB spare. No capture is dropped for want of room, no restore
//!   fails, every page is accounted for, and no request fails for `OutOfPages`.
//! * `the_pool_room_is_the_page_table_and_its_write_ahead` and `a_pool_budget_holds_no_pages_of_its_own`: the room a live slot is owed, and
//!   the check that a pool-page budget holds no pages of its own.
//! * `the_paged_families_keep_the_pool_cache_and_deepseek_refuses_it`: the family flags the serve gate reads.
//!
//! The 256 MiB spare is the planner's arithmetic on each family's profile, not a 24 GB device: the full-window bf16 pool does not fit 24 GB
//! for these families, so the tight budget here is the spare the regression is about, on the memory model the boot uses.

use gb_engine::mock::{Fault, MockBackend, PrefixFault};
use gb_engine::{CutPolicy, Drafter, Engine, EngineConfig, NoDrafts, Output, PoolRoom, PrefixConfig, Request};
use gb_model::config::QwenConfig;
use gb_model::families::deepseek_v41::DeepseekV41Family;
use gb_model::families::lfm3::Lfm3Family;
use gb_model::families::minicpmv4_7::config::MiniCpmConfig;
use gb_model::families::minicpmv4_7::memory as minicpm_memory;
use gb_model::families::minicpmv4_7::prefix as minicpm_prefix;
use gb_model::families::minicpmv4_7::MiniCpmFamily;
use gb_model::families::nemochonk::config::NemoChonkConfig;
use gb_model::families::nemochonk::memory as nemochonk_memory;
use gb_model::families::nemochonk::split::Share;
use gb_model::families::nemochonk::NemoChonkFamily;
use gb_model::families::nemotron_h_omni::config::OmniConfig;
use gb_model::families::nemotron_h_omni::memory::NemotronMemory;
use gb_model::families::nemotron_h_omni::NemotronOmniFamily;
use gb_model::families::qwen;
use gb_model::families::qwen::QwenFamily;
use gb_model::family::MemorySource;
use gb_model::family::ModelFamily;
use gb_model::kvtables::{refuse_own_pages, KvTables, BLOCK_TOKENS};
use gb_model::memory::MemoryOptions;
use gb_model::plan::{
    plan_memory_pool_cached, plan_memory_pool_cached_reserved, pool_write_ahead_pages, prefix_reach_tokens, prefix_reach_warning,
    MemoryPlan, POOL_UNPROVEN_SPARE_BYTES, POOL_WRITE_AHEAD_MAX_TOKENS,
};
use gb_model::snapshot::SnapPool;
use gb_sampling::Sampling;
use gb_sched::prefix::{CacheBudget, WindowRule, MIN_CACHE_SNAPSHOT_SLOTS};
use gb_sched::{Admission, CostModel, MemoryProfile, ModelMemory};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
/// The window the regression is about: 262,144 tokens, 1,024 pages.
const WINDOW: usize = 262_144;
/// The floor a boot keeps for the OS and the driver.
const FLOOR: u64 = GIB / 4;
/// The spare the window leaves: 256 MiB, inside the 192 to 400 MiB the regression names.
const SPARE: u64 = 256 * MIB;
const VOCAB: usize = 512;
const TAIL: usize = 8;
const POLICY_MIN_CUT: usize = 64;
const PAGE: usize = BLOCK_TOKENS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Paged {
    Qwen,
    Nemotron,
    MiniCpm,
    NemoChonk,
}

const FAMILIES: [Paged; 4] = [Paged::Qwen, Paged::Nemotron, Paged::MiniCpm, Paged::NemoChonk];

/// The family's memory profile at `max_context`, as its boot prices it (the window rows and prefill rows of the shipped serving options),
/// and the bytes of one snapshot slot (the draft's window included for the dense member, which boots with a draft).
fn family_profile(f: Paged, max_context: usize) -> (MemoryProfile, u64) {
    match f {
        Paged::Qwen => {
            let cfg = QwenConfig::from_json(&serde_json::from_str(include_str!("../../../testdata/qwen38/config.json")).unwrap())
                .unwrap();
            let opts = MemoryOptions { max_context, ..MemoryOptions::serving_defaults() };
            (qwen::memory_profile(&cfg, &opts).unwrap(), SnapPool::bytes_per_slot(&cfg, true))
        }
        Paged::Nemotron => {
            let cfg = OmniConfig::from_json(
                &serde_json::from_str(include_str!("../../../testdata/nemotron_omni/config.json")).unwrap(),
            )
            .unwrap();
            let mem = NemotronMemory::new(&cfg, 0);
            let opts = MemoryOptions { window_rows: 64, prefill_rows: 64, max_context, mtp: false, vision: None, trees: false };
            (mem.profile(&opts).unwrap(), mem.snapshot_bytes(false))
        }
        Paged::MiniCpm => {
            let cfg = MiniCpmConfig::from_json(
                &serde_json::from_str(include_str!("../../../testdata/minicpmv4_7/config.json")).unwrap(),
            )
            .unwrap();
            let opts = MemoryOptions { window_rows: 64, prefill_rows: 64, max_context, mtp: false, vision: None, trees: false };
            (minicpm_memory::memory_profile(&cfg, None, &opts).unwrap(), minicpm_prefix::snapshot_bytes(&cfg))
        }
        Paged::NemoChonk => {
            let cfg = NemoChonkConfig::from_json(
                &serde_json::from_str(include_str!("../../../testdata/nemochonk/params_flash.json")).unwrap(),
            )
            .unwrap();
            let share = Share::of(&cfg, 0, 2).unwrap();
            let opts = MemoryOptions { max_context, vision: None, ..MemoryOptions::serving_defaults() };
            let profile = nemochonk_memory::memory_profile_for(&cfg, &share, 0, &opts).unwrap();
            (profile, nemochonk_memory::prefix_unit_bytes_of(&cfg, &share, true).0)
        }
    }
}

/// The free memory after the weights that leaves exactly [`SPARE`] once a pool of `pool_pages` pages, `slots` slot states, the two
/// minimum snapshot slots and the floor are planned.
fn tight_free(p: &MemoryProfile, snap: u64, slots: usize, pool_pages: usize) -> u64 {
    p.engine_reserve_bytes()
        + p.state_bytes_per_slot() * slots as u64
        + pool_pages as u64 * p.kv_page_bytes()
        + MIN_CACHE_SNAPSHOT_SLOTS as u64 * snap
        + FLOOR
        + SPARE
}

#[test]
fn the_tight_pool_holds_the_full_window_for_each_paged_family_at_one_two_four_and_sixteen_slots() {
    for f in FAMILIES {
        let (p, snap) = family_profile(f, WINDOW);
        for slots in [1usize, 2, 4, 16] {
            let tag = format!("{f:?} at {slots} slots");
            // the window's pages, one rounding page per slot and the write-ahead reserve: the pool the planner has to size
            let pool_pages = WINDOW / PAGE + slots + pool_write_ahead_pages(slots);
            let free = tight_free(&p, snap, slots, pool_pages);
            let plan = plan_memory_pool_cached_reserved(
                &p,
                free,
                FLOOR,
                slots,
                WINDOW as u64,
                0,
                snap,
                0,
                WINDOW as u64,
                true,
                POOL_UNPROVEN_SPARE_BYTES,
            )
            .unwrap_or_else(|e| panic!("{tag}: the pool is planned: {e}"));
            assert_eq!(plan.cache.page_blocks, 0, "{tag}: the cache keeps no pages of its own");
            assert_eq!(plan.cache.snapshot_slots as u64, MIN_CACHE_SNAPSHOT_SLOTS as u64, "{tag}");
            assert_eq!((plan.kv_tokens, plan.kv_blocks), (WINDOW as u64, pool_pages), "{tag}: the whole window, in the pool");
            assert_eq!(plan.spare_bytes, SPARE, "{tag}: the spare the regression names is what is left");
            assert!(plan.planned_bytes(slots) + FLOOR <= free, "{tag}: nothing planned beyond what was given");
            // zero reach drops: the reach is the window and the boot warns about nothing
            let reach = prefix_reach_tokens(&plan, true);
            assert_eq!((reach, prefix_reach_warning(reach, true, WINDOW as u64)), (WINDOW as u64, None), "{tag}");
        }
    }
}

#[test]
fn every_paged_family_plans_the_pool_at_any_slot_count() {
    for f in FAMILIES {
        let (p, snap) = family_profile(f, WINDOW);
        for slots in [1usize, 2, 3, 4, 8, 16, 17, 18, 32] {
            let tag = format!("{f:?} at {slots} slots");
            let free = 60 * GIB;
            let plan = plan_memory_pool_cached_reserved(
                &p,
                free,
                FLOOR,
                slots,
                WINDOW as u64,
                0,
                snap,
                0,
                WINDOW as u64,
                true,
                POOL_UNPROVEN_SPARE_BYTES,
            )
            .unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert_eq!((plan.cache.page_blocks, plan.kv_tokens), (0, WINDOW as u64), "{tag}");
            assert_eq!(
                plan.kv_blocks,
                WINDOW / PAGE + slots + pool_write_ahead_pages(slots),
                "{tag}: window, rounding and write-ahead reserve"
            );
            assert!(plan.planned_bytes(slots) + FLOOR <= free, "{tag}");
        }
        // the reserve covers the largest write-ahead the families' drafts can make, and is zero up to 17 slots at 256-token pages
        assert_eq!((pool_write_ahead_pages(16), pool_write_ahead_pages(17)), (0, 0), "{f:?}");
        assert!(POOL_WRITE_AHEAD_MAX_TOKENS >= 15, "{f:?}: the largest dspark block is 15 rows");
    }
}

/// The purchase past the minimum, for each paged family's boot: at eight and sixteen streams a generous box (80 GiB more spare than the
/// tight pool) buys snapshot slots up to the pool's wanted count, from the spare the minimum plan left. The pool does not move.
#[test]
fn generous_spare_buys_snapshot_slots_for_each_paged_family_at_eight_and_sixteen_slots() {
    for f in FAMILIES {
        let (p, snap) = family_profile(f, WINDOW);
        for slots in [8usize, 16] {
            let tag = format!("{f:?} at {slots} slots");
            let pool_pages = WINDOW / PAGE + slots + pool_write_ahead_pages(slots);
            let rule = WindowRule { window_tokens: WINDOW as u64, live_slots: slots };
            let wanted = rule.pool_wanted_slots((pool_pages * PAGE) as u64, pool_pages as u64 * p.kv_page_bytes(), snap);
            assert!(wanted >= 4 * slots as u64, "{tag}: never under the window rule's own count");
            let free = tight_free(&p, snap, slots, pool_pages) + 80 * GIB;
            let minimum =
                plan_memory_pool_cached(&p, free, FLOOR, slots, WINDOW as u64, 0, snap, 0, WINDOW as u64, false).unwrap();
            let plan = plan_memory_pool_cached_reserved(
                &p,
                free,
                FLOOR,
                slots,
                WINDOW as u64,
                0,
                snap,
                0,
                WINDOW as u64,
                true,
                POOL_UNPROVEN_SPARE_BYTES,
            )
            .unwrap();
            assert_eq!(plan.cache.snapshot_slots as u64, wanted, "{tag}: the spare buys the wanted count");
            assert_eq!(
                (plan.kv_tokens, plan.kv_blocks, plan.cache.page_blocks),
                (minimum.kv_tokens, minimum.kv_blocks, 0),
                "{tag}: the same pool, with no pages of the cache's own"
            );
            assert_eq!(minimum.spare_bytes - plan.spare_bytes, (wanted - 2) * snap, "{tag}: the purchase is what it takes");
            assert!(plan.planned_bytes(slots) + FLOOR <= free, "{tag}: nothing planned beyond what was given");
        }
    }
}

/// The engine's prefix policy of the mock runs: the same cut policy as the Flash-Next pool suite (`CutPolicy`), with one-token tails.
fn policy() -> PrefixConfig {
    PrefixConfig {
        policy: CutPolicy { min_cut: POLICY_MIN_CUT, tail: TAIL, ghost_min_gain: 256, min_gap: 0 },
        ghost_blocks: 1 << 12,
        ..Default::default()
    }
}

fn engine_config() -> EngineConfig {
    EngineConfig {
        max_rows: 64,
        max_drafts: 7,
        cost: CostModel::from_table(vec![(1, 70.0), (16, 74.0), (32, 110.0), (64, 190.0)]),
        drafting: false,
    }
}

fn no_drafter() -> Box<dyn Fn() -> Box<dyn Drafter>> {
    Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>)
}

/// An engine of `slots` slots whose pool is the family's planner for a `window`-token context at the tight spare: the mock holds exactly
/// the plan's pages (`MockBackend::with_pool_prefix_cache`), so a room step that keeps too little panics at once.
fn pooled(f: Paged, slots: usize, window: usize) -> (Engine<MockBackend>, MemoryPlan) {
    let (p, snap) = family_profile(f, window);
    let pool_pages = window / PAGE + slots + pool_write_ahead_pages(slots);
    let free = tight_free(&p, snap, slots, pool_pages);
    let plan = plan_memory_pool_cached_reserved(
        &p,
        free,
        FLOOR,
        slots,
        window as u64,
        0,
        snap,
        0,
        window as u64,
        true,
        POOL_UNPROVEN_SPARE_BYTES,
    )
    .unwrap();
    assert_eq!((plan.kv_tokens, plan.kv_blocks), (window as u64, pool_pages), "{f:?} at {slots} slots");
    let admission = plan.admission(ModelMemory::from_profile(&p, 0, 0), slots, window).unwrap();
    let backend = MockBackend::new(VOCAB, slots, Fault::None).with_glm_shape().with_pool_prefix_cache(
        plan.cache.snapshot_slots,
        plan.kv_blocks,
        PrefixFault::None,
    );
    (Engine::new(backend, admission, engine_config(), no_drafter()).with_prefix_cache(policy()), plan)
}

fn toks(seed: u64, n: usize) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            1 + (x % (VOCAB as u64 - 1)) as u32
        })
        .collect()
}

fn request(prompt: Vec<u32>, max_new: usize, seed: u64) -> Request {
    Request {
        prompt,
        sampling: Sampling { seed, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 },
        max_new,
        stop: vec![],
        draft: false,
        images: vec![],
        cache: true,
    }
}

/// The tokens a request gives alone and uncached on a plain one-slot engine: the reference a cached run must equal.
fn reference(r: &Request) -> Output {
    let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1, state_bytes_per_slot: MIB, activation_reserve: 0 };
    let backend = MockBackend::new(VOCAB, 1, Fault::None).with_glm_shape().with_paged_kv(64);
    let admission = Admission::new(1 << 40, 0, mm, 1).unwrap().with_max_context(4096);
    let mut e = Engine::new(backend, admission, engine_config(), no_drafter());
    let id = e.submit(Request { cache: false, ..r.clone() }).unwrap();
    e.run().unwrap();
    let mut outs = e.take_outputs();
    outs.retain(|o| o.id == id);
    outs.remove(0)
}

/// Admits `r` once the engine has the room for it. `submit_deferred` fails closed rather than queue, so the test waits by stepping the
/// engine; an idle engine that still refuses the request would never make room, and is a failure.
fn admit_when_room(e: &mut Engine<MockBackend>, r: Request) -> u64 {
    let mut steps = 0;
    while let Err(why) = e.would_admit(&r) {
        assert!(e.busy(), "an idle engine refuses the request: {why:?}");
        e.step().unwrap();
        steps += 1;
        assert!(steps < 100_000, "no room came: a deadlock");
    }
    e.submit_deferred(r).unwrap()
}

/// `streams` conversations of `turns` turns, each turn of every stream in flight together. A turn's prompt is the conversation so far: the
/// previous prompt, its reply and a new user message. Every reply must equal its uncached run.
fn converse(e: &mut Engine<MockBackend>, streams: usize, turns: usize, user: usize, max_new: usize) -> usize {
    let mut history: Vec<Vec<u32>> = (0..streams).map(|s| toks(s as u64 + 1, user)).collect();
    let mut checked = 0;
    for turn in 0..turns {
        let mut sent = Vec::new();
        for (s, prompt) in history.iter().enumerate() {
            let r = request(prompt.clone(), max_new, (s * 31 + turn) as u64 + 1);
            let id = admit_when_room(e, r.clone());
            sent.push((s, id, r));
        }
        e.run().unwrap();
        let outs = e.take_outputs();
        for (s, id, r) in sent {
            let out = outs.iter().find(|o| o.id == id).expect("every turn finishes: no request fails for OutOfPages");
            assert_eq!(out.tokens, reference(&r).tokens, "stream {s} turn {turn}: exact to the uncached run");
            let h = &mut history[s];
            h.extend_from_slice(&out.tokens);
            h.extend(toks(1000 + (s * 31 + turn) as u64, user));
            checked += 1;
        }
    }
    checked
}

/// Unrelated uncached requests, one per entry of `sizes` (the tokens each reserves: prompt plus `max_new`). They share nothing with the
/// conversations and leave no entry of their own (a capture would take a conversation's snapshot slot, and its pages with it), so the pages
/// they lack come from the idle entries the conversations left, which the room step evicts. A request claims pages as it writes them, so
/// `max_new` must keep each one running until all of them have written what they reserved.
fn churn(e: &mut Engine<MockBackend>, sizes: &[usize], max_new: usize) {
    let mut sent = Vec::new();
    for (s, &size) in sizes.iter().enumerate() {
        let r = Request { cache: false, ..request(toks(7_000 + s as u64, size - max_new), max_new, 9_000 + s as u64) };
        let id = admit_when_room(e, r.clone());
        sent.push((id, r));
    }
    e.run().unwrap();
    let outs = e.take_outputs();
    for (id, r) in sent {
        let out = outs.iter().find(|o| o.id == id).expect("every request finishes: no request fails for OutOfPages");
        assert_eq!(out.tokens, reference(&r).tokens, "an unrelated request: exact to the uncached run");
    }
}

#[test]
fn concurrent_conversations_evict_the_pool_without_out_of_pages_for_each_family() {
    // (slots, streams, user tokens per message, the unrelated load's reservations). Each load fills the admitted budget of 4,096 tokens,
    // and with 4 and 8 streams every stream but one takes a page more than its tokens fill: the live slots need the pages the
    // conversations' idle entries hold, and the room step evicts them.
    let cases: [(usize, usize, usize, Vec<usize>); 4] = [
        (1, 1, 96, vec![4096]),
        (2, 2, 400, vec![2049, 2047]),
        (4, 4, 200, [vec![1025; 3], vec![1021]].concat()),
        (8, 8, 120, [vec![513; 7], vec![257]].concat()),
    ];
    for f in FAMILIES {
        for (slots, streams, user, sizes) in cases.clone() {
            let tag = format!("{f:?} at {slots} slots");
            assert_eq!(sizes.len(), streams, "{tag}: one unrelated request per stream");
            assert!(sizes.iter().sum::<usize>() <= 4096, "{tag}: the unrelated load fits the admitted budget");
            let (mut e, plan) = pooled(f, slots, 4096);
            assert_eq!(converse(&mut e, streams, 3, user, 16), streams * 3, "{tag}");
            churn(&mut e, &sizes, 128);
            let st = e.prefix_stats();
            assert_eq!(
                (st.no_room, st.restore_failures),
                (0, 0),
                "{tag}: no capture dropped for want of room, no restore failed"
            );
            // the entries are as many as the snapshot slots (the planner's minimum for this mode): a stream they cover resumes from its
            // entry, a stream past them loses its entry to a newer one before its follow-up turn
            if streams <= plan.cache.snapshot_slots {
                assert!(st.hits > 0, "{tag}: a follow-up turn resumed from its entry");
            }
            assert!(st.evicted_for_pages > 0, "{tag}: the pool's pages were evicted for live slots ({})", st.evicted_for_pages);
            // idle, the pages in use are exactly the index's, and every other page of the planner's pool is free
            assert_eq!(e.backend.pages_in_use(), st.pages_held as usize, "{tag}");
            assert_eq!(e.backend.free_pages() + e.backend.pages_in_use(), plan.kv_blocks, "{tag}: every page accounted for");
            assert_eq!(e.backend.snapshots_in_use(), st.entries as usize, "{tag}");
        }
    }
}

#[test]
fn the_pool_room_is_the_page_table_and_its_write_ahead() {
    // slot 0 holds two pages of 256 tokens, slot 1 none, of a pool of ten pages
    let mut kv = KvTables::new(10, 2, 8);
    kv.ensure(0, 300).unwrap();
    let room = gb_model::kvtables::pool_room_of(&kv, POOL_WRITE_AHEAD_MAX_TOKENS);
    assert_eq!(
        room,
        PoolRoom { page_tokens: PAGE, pool_pages: 10, free_pages: 8, slot_pages: vec![2, 0], write_ahead_tokens: 16 }
    );
}

#[test]
fn a_pool_budget_holds_no_pages_of_its_own() {
    let pool = CacheBudget { snapshot_slots: 2, page_blocks: 0, snapshot_bytes: 1 << 20, page_bytes: 1 << 16 };
    assert!(refuse_own_pages(&pool).is_ok());
    let region = CacheBudget { page_blocks: 4, ..pool };
    let e = refuse_own_pages(&region).unwrap_err().to_string();
    assert!(e.contains("no pages of its own") && e.contains("plan_memory_pool_cached"), "{e}");
}

#[test]
fn the_paged_families_keep_the_pool_cache_and_deepseek_refuses_it() {
    assert!(QwenFamily.prefix_cache_in_pool());
    assert!(NemotronOmniFamily.prefix_cache_in_pool());
    assert!(MiniCpmFamily.prefix_cache_in_pool());
    assert!(NemoChonkFamily.prefix_cache_in_pool());
    assert!(Lfm3Family.prefix_cache_in_pool());
    assert!(!DeepseekV41Family.prefix_cache_in_pool());
}
