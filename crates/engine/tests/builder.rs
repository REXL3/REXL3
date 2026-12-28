//! `EngineBuilder` builds the engine `Engine::new` builds (same replies, same admission), says what the backend declared, and only warns
//! where a declaration and the pool disagree.

use gb_engine::mock::{Fault, MockBackend, PrefixFault};
use gb_engine::{Engine, EngineBuilder, EngineConfig, NoDrafts, Request, ServeEngine};
use gb_sched::prefix::CacheBudget;
use gb_sched::{Admission, CostModel, ModelMemory, PlannedPool, Pools};

fn mm() -> ModelMemory {
    ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1, state_bytes_per_slot: 1, activation_reserve: 0 }
}
fn cfg() -> EngineConfig {
    EngineConfig { max_rows: 16, max_drafts: 0, drafting: false, cost: CostModel::from_table(vec![(1, 1.0), (16, 2.0)]) }
}
fn backend() -> MockBackend {
    MockBackend::new(256, 2, Fault::None).with_path_dependent_state().with_prefill_slice(512)
}
fn planned(cache: CacheBudget) -> Pools {
    Pools::planned(PlannedPool { admit_bytes: 1 << 24, kv_tokens: 8192, kv_blocks: 32, page_tokens: 256, cache }, mm(), 2, 4096)
        .unwrap()
}
fn request(n: u32) -> Request {
    Request {
        prompt: (0..n).map(|i| (i * 7 % 255) as u32).collect(),
        sampling: Default::default(),
        max_new: 24,
        stop: vec![],
        draft: false,
        images: vec![],
        cache: false,
    }
}
fn replies<E: ServeEngine>(e: &mut E, mut step: impl FnMut(&mut E), busy: impl Fn(&E) -> bool) -> Vec<Vec<u32>> {
    while busy(e) {
        step(e);
    }
    let mut out = e.take_outputs();
    out.sort_by_key(|o| o.id);
    out.into_iter().map(|o| o.tokens).collect()
}

#[test]
fn the_builder_builds_the_engine_the_constructor_builds() {
    // the admission of the pool is the one `MemoryPlan::admission` has always made, so the two engines admit and reply alike
    let old = Admission::new(1 << 24, 0, mm(), 2).unwrap().with_max_context(4096).with_kv_tokens(8192);
    let mut a = Engine::new(backend(), old, cfg(), Box::new(|| Box::new(NoDrafts)));
    let mut b = EngineBuilder::new(backend(), planned(CacheBudget::NONE), cfg(), Box::new(|| Box::new(NoDrafts))).quiet().build();
    for n in [40, 700, 3000] {
        assert_eq!(
            a.submit_deferred(request(n)).is_ok(),
            b.submit_deferred(request(n)).is_ok(),
            "admission of a {n}-token prompt"
        );
    }
    // past the context limit and past the pool: refused by both, for the same reason
    for n in [4097, 9000] {
        assert_eq!(
            format!("{:?}", a.would_admit(&request(n))),
            format!("{:?}", b.would_admit(&request(n))),
            "the refusal of a {n}-token prompt"
        );
    }
    let ra = replies(
        &mut a,
        |e| {
            e.step().unwrap();
        },
        |e| e.busy(),
    );
    let rb = replies(
        &mut b,
        |e| {
            e.step().unwrap();
        },
        |e| e.busy(),
    );
    assert!(!ra.is_empty() && ra.iter().all(|t| !t.is_empty()));
    assert_eq!(ra, rb);
}

#[test]
fn the_declaration_line_names_each_answer() {
    let b = EngineBuilder::new(backend(), planned(CacheBudget::NONE), cfg(), Box::new(|| Box::new(NoDrafts)));
    assert_eq!(
        b.declared().line(),
        "step_budget=borrowed:qwen graphs=none prefix=off(mock built without a prefix cache) free_pages=not_reported(the loose mock pool never runs out) full_rows=unsupported(mock: full rows off (--mock full_rows=1))"
    );
    assert!(b.findings().is_empty());
}

#[test]
fn a_pool_and_a_store_that_disagree_are_a_warning_and_the_engine_is_built() {
    let cache = CacheBudget { snapshot_slots: 4, page_blocks: 16, snapshot_bytes: 1 << 10, page_bytes: 1 << 8 };
    // the plan reserved a cache and the backend was built without one
    let b = EngineBuilder::new(backend(), planned(cache), cfg(), Box::new(|| Box::new(NoDrafts)));
    assert_eq!(b.findings().len(), 1, "{:?}", b.findings());
    assert!(b.findings()[0].contains("the backend has none"));
    let mut e = b.quiet().build();
    assert!(e.submit_deferred(request(100)).is_ok());

    // a store of another size than the plan's
    let other = CacheBudget { page_blocks: 8, ..cache };
    let b = EngineBuilder::new(
        backend().with_prefix_cache(other, PrefixFault::None),
        planned(cache),
        cfg(),
        Box::new(|| Box::new(NoDrafts)),
    );
    assert!(b.findings()[0].contains("is not the plan's"), "{:?}", b.findings());

    // the same store and plan: nothing to say; a hand-sized pool gives nothing to compare with
    let b = EngineBuilder::new(
        backend().with_prefix_cache(cache, PrefixFault::None),
        planned(cache),
        cfg(),
        Box::new(|| Box::new(NoDrafts)),
    );
    assert!(b.findings().is_empty(), "{:?}", b.findings());
    // a group of nodes that took fewer slots than this one planned: the pools say the count the backend was given
    let group = CacheBudget { snapshot_slots: 2, ..cache };
    let b = EngineBuilder::new(
        backend().with_prefix_cache(group, PrefixFault::None),
        planned(cache).with_snapshot_slots(2),
        cfg(),
        Box::new(|| Box::new(NoDrafts)),
    );
    assert!(b.findings().is_empty(), "{:?}", b.findings());
    let by_hand = Pools::for_tests(Admission::new(1 << 24, 0, mm(), 2).unwrap());
    let b = EngineBuilder::new(
        backend().with_prefix_cache(cache, PrefixFault::None),
        by_hand,
        cfg(),
        Box::new(|| Box::new(NoDrafts)),
    );
    assert!(b.findings().is_empty());
}
