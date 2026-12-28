//! `--prefix-cache pool` of the GLM family, on the host: no GPU, no pack.
//!
//! * `a_group_builds_the_fewest_states_any_rank_can_hold`: two nodes with different free memory plan different counts of saved states. The
//!   group takes the smaller one, whichever rank has it, instead of refusing to start; a separate cache (`--prefix-cache-mib`) is still
//!   refused by name.
//! * `the_pool_keeps_a_state_for_each_conversation_it_can_hold_when_memory_is_left`: a roomy node keeps one saved state per 16,384 tokens
//!   of the pool (at most half of the pool's bytes), a tight one the eight it always had. The KV pool is the same.
//! * `the_rank_that_drafts_pays_for_the_drafts_window_in_every_state`: what rank 0 buys always leaves the windows' bytes spare, so no start is
//!   refused for them afterwards.

use gb_engine::CacheBudget;
use gb_model::draft::Draft;
use gb_model::families::glm::config::GlmConfig;
use gb_model::families::glm::engine::pool_plan;
use gb_model::families::glm::tp::{gate, GlmCall, GlmFacts};
use gb_model::families::glm::tp_boot::{group_slots, rank_pool_plan};
use gb_model::families::glm::{memory, model::ModelOptions, prefix};
use gb_model::lockstep::{admit_links, handshake, Link, Role, TpTimeouts};
use gb_model::memory::MemoryOptions;
use gb_model::plan::PlanError;
use std::time::Duration;

const GIB: u64 = 1 << 30;

fn facts(request: &str, slots: usize) -> GlmFacts {
    let budget = CacheBudget { snapshot_slots: slots, page_blocks: 0, snapshot_bytes: 73_828_352, page_bytes: 1 << 20 };
    GlmFacts::local(288, 2).with_cache(request.into(), &budget)
}

/// The group's count when rank 0 planned `own` saved states and rank 1 `theirs`, through the Hellos a boot exchanges.
fn agreed(request: &str, own: usize, theirs: usize) -> Result<usize, String> {
    let (leader, mut follower) = Link::<GlmCall>::pair(Duration::from_secs(2)).unwrap();
    let mo = ModelOptions { slots: 1, kv_blocks: 4097, max_context: 1 << 20, layers: 45 };
    let hello = |slots, rank| gate("pack".into(), &mo, 512, facts(request, slots)).at(rank, 2);
    let theirs = hello(theirs, 1);
    let rank1 = std::thread::spawn(move || handshake(&mut follower, Role::Follower, &theirs, Duration::from_secs(5)).is_ok());
    let links = admit_links(vec![leader], &hello(own, 0), &TpTimeouts::default());
    assert_eq!(rank1.join().unwrap(), links.is_ok(), "both ranks reach the same verdict");
    links.and_then(|l| group_slots(own, &l)).map_err(|e| e.to_string())
}

#[test]
fn a_group_builds_the_fewest_states_any_rank_can_hold() {
    assert_eq!(agreed("pool", 64, 8), Ok(8), "rank 1 is the tight one");
    assert_eq!(agreed("pool", 8, 64), Ok(8), "rank 0 is");
    assert_eq!(agreed("pool", 64, 64), Ok(64));
    let e = agreed("pool", 64, 0).unwrap_err();
    assert!(e.contains("rank 0 planned 64, rank 1 can hold only 0"), "{e}");
    // a cache with pages of its own keeps the refusal it had
    let e = agreed("mib=13440", 5, 4).unwrap_err();
    assert!(e.contains("rank 0 planned 5, rank 1 can hold only 4"), "{e}");
    // a link whose follower never said its facts is not a rank that can hold as many as rank 0
    let (unknown, _far) = Link::<GlmCall>::pair(Duration::from_secs(2)).unwrap();
    assert!(group_slots(8, &[unknown]).unwrap_err().to_string().contains("is not known"));
}

#[test]
fn the_pool_keeps_a_state_for_each_conversation_it_can_hold_when_memory_is_left() {
    if !gb_cuda::rt::kernels_built() {
        eprintln!("not run: this build has no CUDA kernels (no nvcc), so the kernels' workspace sizes are not known");
        return;
    }
    let json = include_str!("../../../testdata/glm53/config.json");
    let one = GlmConfig::from_json(&serde_json::from_str(json).unwrap()).unwrap();
    let opts = memory::engine_options(&MemoryOptions { mtp: true, vision: None, ..MemoryOptions::serving_defaults() });
    let (window, plenty) = (1u64 << 20, 200 * GIB);
    // half of the pool's bytes pay for 92 on a rank of a pair, which holds half of every state, and for 46 whole ones on one node: both
    // fewer than one per 4,096 tokens (256).
    for (cfg, wanted) in [(one.with_kda_rank(0, 2).unwrap(), 92), (one, 46)] {
        let (p, snap) = (memory::memory_profile(&cfg, &opts).unwrap(), prefix::snapshot_bytes(&cfg, true).unwrap());
        let at = |free, slots, buy| pool_plan(&p, free, 4 * GIB, slots, window, 0, snap, window, buy);
        let roomy = at(plenty, 1, true).unwrap();
        assert_eq!((roomy.cache.snapshot_slots, roomy.cache.page_blocks), (wanted, 0), "states of {snap} bytes");
        // from no spare to plenty: never fewer than the eight a tight node had, more only with 4 GiB still free, and one pool throughout
        let tightest = plenty - roomy.spare_bytes - (wanted as u64 - 2) * snap;
        let mut last = 0;
        for step in 0..=56 {
            let plan = at(tightest + step * GIB / 4, 1, true).unwrap();
            let n = plan.cache.snapshot_slots;
            assert_eq!(plan.kv_blocks, roomy.kv_blocks);
            assert!(n >= last && (n <= 8 || plan.spare_bytes >= 4 * GIB), "{n} states, {} bytes spare", plan.spare_bytes);
            last = n;
        }
        assert_eq!(last, wanted);
        assert_eq!(at(tightest, 1, true).unwrap().cache.snapshot_slots, 2);
        assert_eq!(
            at(tightest + 2 * GIB, 1, true).unwrap().cache.snapshot_slots,
            8,
            "what a spare under the reserve always bought"
        );
        assert_eq!(at(plenty, 1, false).unwrap().cache.snapshot_slots, 2, "nothing is bought when the boot prices its extras");
        assert_eq!(at(plenty, 2, true).unwrap_err(), PlanError::PoolCacheNeedsOneSlot { slots: 2 });
    }
}

#[test]
fn the_rank_that_drafts_pays_for_the_drafts_window_in_every_state() {
    if !gb_cuda::rt::kernels_built() {
        eprintln!("not run: this build has no CUDA kernels (no nvcc), so the kernels' workspace sizes are not known");
        return;
    }
    let json = include_str!("../../../testdata/glm53/config.json");
    let cfg = GlmConfig::from_json(&serde_json::from_str(json).unwrap()).unwrap().with_kda_rank(0, 2).unwrap();
    // a DFlash2 draft drafts, so no rank loads the NextN layer
    let opts = memory::engine_options(&MemoryOptions { mtp: false, vision: None, ..MemoryOptions::serving_defaults() });
    let (p, snap) = (memory::memory_profile(&cfg, &opts).unwrap(), prefix::snapshot_bytes(&cfg, false).unwrap());
    let (window, draft) = (1u64 << 20, Draft::window_snapshot_bytes());
    let at = |free, draft| rank_pool_plan(&p, free, 4 * GIB, 1, window, 0, snap, draft, window, true);
    let roomy = at(200 * GIB, draft).unwrap();
    // down to the last start a rank without a draft makes: two states and nothing else
    let least = 200 * GIB - roomy.spare_bytes - (roomy.cache.snapshot_slots as u64 - 2) * snap;
    let (mut counts, mut smaller) = (Vec::new(), 0);
    for step in 0..=80 {
        let free = least + step * 128 * (1 << 20);
        let (with, without) = (at(free, draft).unwrap(), at(free, 0).unwrap());
        assert_eq!(with.cache.snapshot_bytes, snap, "a slot's size is the group's");
        // the windows of the two states every start has come first: where they do not fit beside the whole pool, rank 0 plans a smaller one
        // (its follower loads with rank 0's size), and everywhere else the pool is the same
        let beside_two = without.spare_bytes + (without.cache.snapshot_slots as u64 - 2) * snap;
        if beside_two >= 2 * draft {
            assert_eq!(with.kv_blocks, without.kv_blocks, "{beside_two} bytes beside the pool and two states");
        } else {
            assert!(with.kv_blocks < without.kv_blocks, "{beside_two} bytes beside the pool and two states");
            smaller += 1;
        }
        assert!(with.cache.snapshot_slots <= without.cache.snapshot_slots);
        assert!(with.spare_bytes >= with.cache.snapshot_slots as u64 * draft, "{} states", with.cache.snapshot_slots);
        counts.push(with.cache.snapshot_slots);
    }
    assert!(counts.is_sorted() && counts[0] < 8 && *counts.last().unwrap() > 8, "{counts:?}");
    assert!((1..4).contains(&smaller), "{smaller} starts with a smaller pool: only the ones within two windows of the tightest");
}
