//! The pool-page prefix cache (`--prefix-cache pool`) of Qwen3.8-Flash-Next and Qwen4-MoE, on the host: no GPU, no pack.
//!
//! * `the_tight_pool_holds_the_full_window_at_one_two_and_sixteen_slots`: the regression the pool mode exists for. The memory a 262,144-token
//!   window takes, live KV included, leaves 256 MiB spare (inside the 192 to 400 MiB the regression names). A region cache collapses there;
//!   a pool-page cache keeps the window whole at 1, 2 and 16 slots, with no pages of its own, and the spare buys no snapshot slot beyond the
//!   minimum two. The bytes are this profile's bf16 pool, not a 24 GB card's: the 262,144-token window does not fit a 24 GB card in bf16,
//!   and the smaller KV format is a separate change.
//! * `generous_spare_buys_snapshot_slots_to_the_wanted_count_at_eight_and_sixteen_slots`: the same pool with 80 GiB more spare. The purchase
//!   reaches the wanted count of the pool (`WindowRule::pool_wanted_slots`: at least 32 snapshot slots at eight slots, 64 at sixteen), the pool and its reach do not change, and the
//!   purchase is exactly what it takes from the spare.
//! * `concurrent_streams_share_and_evict_the_pool_without_running_it_dry`: conversations that share prefixes, on the pool the planner sizes for
//!   their slot count, give the tokens of uncached runs, with no page the pool cannot give, no capture dropped for want of room, and every
//!   stream resumed from its entry at a follow-up turn (the snapshot slots cover the streams).
//! * `the_pool_cache_reaches_the_pool_and_warns_only_for_a_region` and `the_pool_room_is_the_page_table_and_its_write_ahead`: the reach a
//!   boot reports, and the room a live slot is owed.

use gb_engine::mock::{Fault, MockBackend, PrefixFault};
use gb_engine::PoolRoom;
use gb_engine::{CutPolicy, Drafter, Engine, EngineConfig, NoDrafts, Output, PrefixConfig, Request};
use gb_model::families::qwen_flash_next::config::FlashNextConfig;
use gb_model::families::qwen_flash_next::engine::{plan_for_slots, prefix_reach_tokens, prefix_reach_warning};
use gb_model::families::qwen_flash_next::memory::memory_profile;
use gb_model::families::qwen_flash_next::model::{pool_room_of, POOL_WRITE_AHEAD_TOKENS};
use gb_model::families::qwen_flash_next::prefix::snapshot_bytes_with;
use gb_model::kvtables::KvTables;
use gb_model::memory::MemoryOptions;
use gb_model::plan::{
    choose_slots, plan_memory_cached_windowed, plan_memory_pool_cached, pool_write_ahead_pages, CacheRequest, MemoryPlan,
    AUTO_CACHE_CAP_BYTES,
};
use gb_sampling::Sampling;
use gb_sched::prefix::WindowRule;
use gb_sched::{Admission, CostModel, MemoryProfile, ModelMemory};
use std::path::PathBuf;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const PAGE: usize = 256;
/// The window the regression is about: 262,144 tokens, 1,024 pages.
const WINDOW: usize = 262_144;
/// The floor a boot keeps for the OS and the driver.
const FLOOR: u64 = GIB / 4;
/// The spare the window leaves: 256 MiB, inside the 192 to 400 MiB the regression names.
const SPARE: u64 = 256 * MIB;
/// The extra spare of the generous case: a GB10-sized box after the window's pool.
const GENEROUS: u64 = 80 * GIB;
const VOCAB: usize = 512;
const TAIL: usize = 8;

/// A testdata pack's memory profile at `max_context`, and the bytes of one snapshot slot with a DFlash2 draft's window in it (no MTP layer).
fn profile(dir: &str, max_context: usize) -> (MemoryProfile, u64) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata").join(dir);
    let cfg = FlashNextConfig::from_dir(&path).unwrap();
    let opts = MemoryOptions { window_rows: 64, prefill_rows: 512, max_context, mtp: false, vision: None, trees: false };
    (memory_profile(&cfg, &opts).unwrap(), snapshot_bytes_with(&cfg, false, true))
}

/// The free memory after the weights that holds `pool_pages` pages at `slots` slots, the snapshot slots and the floor, with `SPARE` left over.
fn free_for(p: &MemoryProfile, snap: u64, slots: usize, pool_pages: usize) -> u64 {
    p.engine_reserve_bytes()
        + p.state_bytes_per_slot() * slots as u64
        + pool_pages as u64 * p.kv_page_bytes()
        + 2 * snap
        + FLOOR
        + SPARE
}

#[test]
fn the_tight_pool_holds_the_full_window_at_one_two_and_sixteen_slots() {
    for dir in ["qwen4_moe", "qwen_flash_next"] {
        let (p, snap) = profile(dir, WINDOW);
        for slots in [1usize, 2, 16] {
            let tag = format!("{dir} at {slots} slots");
            // the window's pages, one rounding page per slot and the write-ahead reserve: the pool the planner has to size
            let pool_pages = WINDOW / PAGE + slots + pool_write_ahead_pages(slots);
            let free = free_for(&p, snap, slots, pool_pages);
            let plan =
                plan_for_slots(&p, free, FLOOR, slots, WINDOW as u64, CacheRequest::Off, snap, WINDOW as u64, true).unwrap();
            assert_eq!((plan.kv_tokens, plan.kv_blocks), (WINDOW as u64, pool_pages), "{tag}: the whole window, in the pool");
            assert_eq!(plan.cache.page_blocks, 0, "{tag}: the cache keeps no pages of its own");
            assert_eq!(
                plan.cache.snapshot_slots as u64,
                gb_sched::prefix::MIN_CACHE_SNAPSHOT_SLOTS,
                "{tag}: a tight spare buys no slot"
            );
            assert_eq!(plan.spare_bytes, SPARE, "{tag}: the spare the regression names is what is left");
            assert!(plan.planned_bytes(slots) + FLOOR <= free, "{tag}: nothing planned beyond what was given");
            // zero reach-cap drops: the reach is the window, so the boot warns about nothing
            let reach = prefix_reach_tokens(&plan, true);
            assert_eq!((reach, prefix_reach_warning(reach, true, WINDOW as u64)), (WINDOW as u64, None), "{tag}");
            // the same budget as a region cache: the window is still in the pool, but the cache's own reach collapses under the spare
            let region = plan_memory_cached_windowed(
                &p,
                free,
                FLOOR,
                slots,
                WINDOW as u64,
                0,
                CacheRequest::Auto { cap_bytes: AUTO_CACHE_CAP_BYTES },
                snap,
                0,
                WINDOW as u64,
            )
            .unwrap();
            assert_eq!(region.kv_tokens, WINDOW as u64, "{tag}");
            let r = prefix_reach_tokens(&region, false);
            assert!(
                r < WINDOW as u64 && prefix_reach_warning(r, false, WINDOW as u64).is_some(),
                "{tag}: a region cache reaches {r} tokens"
            );
        }
    }
}

#[test]
fn sixteen_slots_are_granted_at_the_tight_budget_not_shrunk() {
    let (p, snap) = profile("qwen4_moe", WINDOW);
    let free = free_for(&p, snap, 16, WINDOW / PAGE + 16 + pool_write_ahead_pages(16));
    let granted = choose_slots(16, false, WINDOW as u64, |s| {
        plan_for_slots(&p, free, FLOOR, s, WINDOW as u64, CacheRequest::Off, snap, WINDOW as u64, true)
    })
    .unwrap();
    assert_eq!((granted.requested, granted.slots, granted.shrunk()), (16, 16, false));
}

#[test]
fn generous_spare_buys_snapshot_slots_to_the_wanted_count_at_eight_and_sixteen_slots() {
    for dir in ["qwen4_moe", "qwen_flash_next"] {
        let (p, snap) = profile(dir, WINDOW);
        for slots in [8usize, 16] {
            let tag = format!("{dir} at {slots} slots");
            // the tight pool, with the spare a generous box has left after it
            let pool_pages = WINDOW / PAGE + slots + pool_write_ahead_pages(slots);
            let rule = WindowRule { window_tokens: WINDOW as u64, live_slots: slots };
            let wanted = rule.pool_wanted_slots((pool_pages * PAGE) as u64, pool_pages as u64 * p.kv_page_bytes(), snap);
            assert!(wanted >= 4 * slots as u64, "{tag}: never under the window rule's own count");
            let free = free_for(&p, snap, slots, pool_pages) - SPARE + GENEROUS;
            let plan =
                plan_for_slots(&p, free, FLOOR, slots, WINDOW as u64, CacheRequest::Off, snap, WINDOW as u64, true).unwrap();
            assert_eq!(plan.cache.snapshot_slots as u64, wanted, "{tag}: the spare buys the wanted count");
            assert_eq!(
                (plan.kv_tokens, plan.kv_blocks, plan.cache.page_blocks),
                (WINDOW as u64, pool_pages, 0),
                "{tag}: the pool is the tight one, with no pages of the cache's own"
            );
            assert_eq!(prefix_reach_tokens(&plan, true), WINDOW as u64, "{tag}");
            assert!(plan.planned_bytes(slots) + FLOOR <= free, "{tag}: nothing planned beyond what was given");
            // the purchase is exactly what it took from the spare the minimum plan left
            let minimum =
                plan_memory_pool_cached(&p, free, FLOOR, slots, WINDOW as u64, 0, snap, 0, WINDOW as u64, false).unwrap();
            assert_eq!((minimum.kv_blocks, minimum.kv_tokens), (plan.kv_blocks, plan.kv_tokens), "{tag}: the same pool");
            assert_eq!(minimum.spare_bytes - plan.spare_bytes, (wanted - 2) * snap, "{tag}: the purchase is what it takes");
        }
    }
}

const POLICY_MIN_CUT: usize = 64;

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

/// An engine of `slots` slots whose pool is the planner's for a `window`-token context, with the cache in pool mode: the mock backend holds
/// exactly the plan's pages (`MockBackend::with_pool_prefix_cache`), so a room step that keeps too little panics at once.
fn pooled(slots: usize, window: usize) -> (Engine<MockBackend>, MemoryPlan) {
    let (p, snap) = profile("qwen_flash_next", window);
    let plan = plan_for_slots(&p, 60 * GIB, FLOOR, slots, window as u64, CacheRequest::Off, snap, window as u64, true).unwrap();
    assert_eq!(plan.kv_tokens, window as u64, "{slots} slots: a context-sized pool, the window admitted");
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

/// The tokens a request gives alone and uncached on a plain one-slot engine of the same context: the reference a cached run must equal.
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

/// Admits `r` once the engine has the room for it. `submit_deferred` fails closed rather than queue (the serving loop retries), so the test
/// waits by stepping the engine; an idle engine that still refuses the request would never make room, and is a failure.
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

/// `streams` conversations of `turns` turns, each turn of every stream in flight together (the admission queues what does not fit). A turn's
/// prompt is the conversation so far: the previous prompt, its reply and a new user message. Every reply must equal its uncached run.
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
            let out = outs.iter().find(|o| o.id == id).expect("every turn finishes");
            assert_eq!(out.tokens, reference(&r).tokens, "stream {s} turn {turn}: exact to the uncached run");
            let h = &mut history[s];
            h.extend_from_slice(&out.tokens);
            h.extend(toks(1000 + (s * 31 + turn) as u64, user));
            checked += 1;
        }
    }
    checked
}

/// Unrelated requests, one per entry of `sizes` (the tokens each reserves: prompt plus `max_new`). Their prompts share nothing with the
/// conversations, so their pages come from the idle entries the conversations left, which the room step evicts. Every reply must equal
/// its uncached run.
fn churn(e: &mut Engine<MockBackend>, sizes: &[usize], max_new: usize) {
    let mut sent = Vec::new();
    for (s, &size) in sizes.iter().enumerate() {
        let r = request(toks(7_000 + s as u64, size - max_new), max_new, 9_000 + s as u64);
        let id = admit_when_room(e, r.clone());
        sent.push((id, r));
    }
    e.run().unwrap();
    let outs = e.take_outputs();
    for (id, r) in sent {
        let out = outs.iter().find(|o| o.id == id).expect("every request finishes");
        assert_eq!(out.tokens, reference(&r).tokens, "an unrelated request: exact to the uncached run");
    }
}

#[test]
fn concurrent_streams_share_and_evict_the_pool_without_running_it_dry() {
    // (slots, streams, user tokens per message, the unrelated load's reservations). Each load fills the admitted budget of 4,096 tokens, and
    // with 8 and 16 streams every stream but one takes a page more than its tokens fill: the live slots need the pages the conversations'
    // idle entries hold, and the room step evicts them.
    let cases: [(usize, usize, usize, Vec<usize>); 4] = [
        (1, 1, 96, vec![4096]),
        (2, 2, 400, vec![2049, 2047]),
        (8, 8, 120, [vec![513; 7], vec![257]].concat()),
        (16, 16, 80, [vec![257; 15], vec![241]].concat()),
    ];
    for (slots, streams, user, sizes) in cases {
        assert_eq!(sizes.len(), streams, "{slots} slots: one unrelated request per stream");
        assert!(sizes.iter().sum::<usize>() <= 4096, "{slots} slots: the unrelated load fits the admitted budget");
        let (mut e, plan) = pooled(slots, 4096);
        assert_eq!(converse(&mut e, streams, 3, user, 16), streams * 3, "{slots} slots");
        churn(&mut e, &sizes, 16);
        let st = e.prefix_stats();
        assert_eq!(
            (st.no_room, st.restore_failures),
            (0, 0),
            "{slots} slots: no capture dropped for want of room, no restore failed"
        );
        // at a generous spare the planner buys the wanted count, so the entries cover every stream: a stream resumes from its entry at its
        // follow-up turn, and every stream does so at least once
        assert!(
            streams <= plan.cache.snapshot_slots,
            "{slots} slots: {} snapshot slots cover {streams} streams",
            plan.cache.snapshot_slots
        );
        assert!(
            st.hits >= streams as u64,
            "{slots} slots: every stream resumed from its entry at a follow-up turn ({} hits)",
            st.hits
        );
        assert!(
            st.evicted_for_pages > 0,
            "{slots} slots: the pool's pages were evicted for live slots, {} evictions",
            st.evicted_for_pages
        );
        // idle, the pages in use are exactly the index's, and every other page of the planner's pool is free
        assert_eq!(e.backend.pages_in_use(), st.pages_held as usize, "{slots} slots");
        assert_eq!(e.backend.free_pages() + e.backend.pages_in_use(), plan.kv_blocks, "{slots} slots: every page accounted for");
        assert_eq!(e.backend.snapshots_in_use(), st.entries as usize, "{slots} slots");
    }
}

#[test]
fn the_pool_cache_reaches_the_pool_and_warns_only_for_a_region() {
    let (p, snap) = profile("qwen_flash_next", WINDOW);
    let pool = plan_for_slots(&p, 60 * GIB, FLOOR, 1, WINDOW as u64, CacheRequest::Off, snap, WINDOW as u64, true).unwrap();
    assert_eq!(prefix_reach_tokens(&pool, true), pool.kv_tokens);
    assert_eq!(prefix_reach_warning(pool.kv_tokens, true, WINDOW as u64), None);
    // a region cache reaches its own pages, and a reach short of the window is warned about by name
    let region =
        plan_for_slots(&p, 60 * GIB, FLOOR, 1, WINDOW as u64, CacheRequest::Fixed(GIB), snap, WINDOW as u64, false).unwrap();
    let reach = prefix_reach_tokens(&region, false);
    assert_eq!(reach, region.cache.reach_tokens());
    assert!(
        reach < WINDOW as u64
            && prefix_reach_warning(reach, false, WINDOW as u64).is_some_and(|w| w.contains("--prefix-cache-mib"))
    );
}

#[test]
fn the_pool_room_is_the_page_table_and_its_write_ahead() {
    // slot 0 holds two pages of 256 tokens, slot 1 none, of a pool of ten pages
    let mut kv = KvTables::new(10, 2, 8);
    kv.ensure(0, 300).unwrap();
    let room = pool_room_of(&kv, POOL_WRITE_AHEAD_TOKENS);
    assert_eq!(
        room,
        PoolRoom { page_tokens: PAGE, pool_pages: 10, free_pages: 8, slot_pages: vec![2, 0], write_ahead_tokens: 16 }
    );
}
