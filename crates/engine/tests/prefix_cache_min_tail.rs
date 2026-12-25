//! The prefix cache's minimum tail (`Backend::prefix_min_tail`) at engine level, on the CPU mock: a restore leaves at least that many tokens
//! of the prompt to prefill, backs off to the longest entry that does, and changes nothing for a backend that keeps the default (one
//! token, the strict-prefix rule). Every reply is compared with the same request on an engine without a cache.

use gb_engine::mock::{Fault, MockBackend, PrefixFault};
use gb_engine::{Backend, CacheBudget, CutPolicy, Drafter, Engine, EngineConfig, NoDrafts, Output, PrefixConfig, Request};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};
use std::time::Duration;

const VOCAB: usize = 512;
const SLOTS: usize = 4;
/// The end cut of a prompt sits this many tokens before its end: a prompt of 300 tokens stores the entry 292.
const TAIL: usize = 8;
/// The tail a warm restore must leave to prefill (the HY4-Flash family's value).
const MIN_TAIL: usize = 64;

fn admission() -> Admission {
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 65536,
        state_bytes_per_slot: 150 << 20,
        activation_reserve: 1 << 30,
    };
    Admission::new(64 << 30, 6 << 30, mm, SLOTS).unwrap()
}

fn engine_config() -> EngineConfig {
    EngineConfig {
        max_rows: 64,
        max_drafts: 0,
        cost: CostModel::from_table(vec![(1, 70.0), (16, 74.0), (32, 110.0), (64, 190.0)]),
        drafting: false,
    }
}

fn no_drafts() -> Box<dyn Fn() -> Box<dyn Drafter>> {
    Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>)
}

fn policy() -> PrefixConfig {
    PrefixConfig {
        policy: CutPolicy { min_cut: 64, tail: TAIL, ghost_min_gain: 256, min_gap: 0 },
        ghost_blocks: 1 << 12,
        ..Default::default()
    }
}

fn budget() -> CacheBudget {
    CacheBudget { snapshot_slots: 8, page_blocks: 64, snapshot_bytes: 1 << 20, page_bytes: 1 << 16 }
}

/// An engine with a prefix cache whose warm restores leave `min_tail` tokens to prefill.
fn cached(min_tail: usize) -> Engine<MockBackend> {
    let b = MockBackend::new(VOCAB, SLOTS, Fault::None)
        .with_path_dependent_state()
        .with_prefix_cache(budget(), PrefixFault::None)
        .with_prefix_min_tail(min_tail);
    Engine::new(b, admission(), engine_config(), no_drafts()).with_prefix_cache(policy())
}

fn plain() -> Engine<MockBackend> {
    let b = MockBackend::new(VOCAB, SLOTS, Fault::None).with_path_dependent_state().with_paged_kv(SLOTS * 64);
    Engine::new(b, admission(), engine_config(), no_drafts())
}

/// Deterministic tokens that are not degenerate.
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

fn request(prompt: Vec<u32>) -> Request {
    Request {
        prompt,
        sampling: Sampling { seed: 7, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 },
        max_new: 4,
        stop: vec![],
        draft: false,
        images: vec![],
        cache: true,
    }
}

/// Submit, prefill and run to the end; the finished output.
fn one<B: Backend>(e: &mut Engine<B>, r: Request) -> Output {
    let id = e.submit(r).unwrap();
    e.run().unwrap();
    let mut outs = e.take_outputs();
    outs.retain(|o| o.id == id);
    assert_eq!(outs.len(), 1);
    outs.remove(0)
}

/// The reply of `r` on an engine without a cache, alone: what a cached reply must equal.
fn reference(r: &Request) -> Output {
    one(&mut plain(), Request { cache: false, ..r.clone() })
}

fn same_reply(a: &Output, b: &Output) -> Result<(), String> {
    if a.tokens != b.tokens {
        return Err(format!("tokens differ ({} vs {})", a.tokens.len(), b.tokens.len()));
    }
    if (a.finish, a.stopped) != (b.finish, b.stopped) {
        return Err(format!("finish {:?} vs {:?}", a.finish, b.finish));
    }
    Ok(())
}

/// Runs `r` on `e`, checks its reply against the uncached reference, and returns the cached tokens it was served from.
fn served(e: &mut Engine<MockBackend>, r: Request) -> usize {
    let want = reference(&r);
    let got = one(e, r);
    same_reply(&got, &want).expect("a restored reply equals the uncached reply");
    got.cached_tokens
}

#[test]
fn prefix_cache_min_tail_restores_a_hit_that_leaves_exactly_the_tail_and_refuses_one_token_less() {
    // the entry is 292 (a prompt of 300, tail 8): a prompt of 356 leaves 64 tokens after it, one of 355 leaves 63
    let base = toks(1, 300);
    let mut e = cached(MIN_TAIL);
    assert_eq!(served(&mut e, request(base.clone())), 0, "the first prompt is cold");
    let mut at_tail = base.clone();
    at_tail.extend(toks(2, 56));
    assert_eq!(served(&mut e, request(at_tail)), 292, "a tail of exactly 64 is restored");

    let mut e = cached(MIN_TAIL);
    served(&mut e, request(base.clone()));
    let mut short = base.clone();
    short.extend(toks(2, 55));
    assert_eq!(served(&mut e, request(short)), 0, "a tail of 63 is not: the prompt prefills cold");
}

#[test]
fn prefix_cache_min_tail_backs_off_to_the_longest_entry_that_leaves_the_tail() {
    // entries 292 (from 300 tokens) and 392 (from 400 tokens, which extends the first prompt); a prompt of 410 that extends the second
    // by 10 tokens leaves only 18 after 392, so its hit is 292 (118 tokens follow it)
    let first = toks(3, 300);
    let mut second = first.clone();
    second.extend(toks(4, 100));
    let mut third = second.clone();
    third.extend(toks(5, 10));
    let mut e = cached(MIN_TAIL);
    assert_eq!(served(&mut e, request(first)), 0);
    assert_eq!(served(&mut e, request(second)), 292, "the second prompt restores 292: 108 tokens follow it");
    assert_eq!(served(&mut e, request(third)), 292, "392 leaves 18 tokens: the hit backs off to 292");
    assert!(e.prefix_stats().hits >= 2);
}

#[test]
fn prefix_cache_min_tail_one_keeps_the_strict_prefix_rule_the_default_backend_has() {
    // the same three prompts on a backend that keeps the default (one token): the longest entry, 392, is restored
    let first = toks(3, 300);
    let mut second = first.clone();
    second.extend(toks(4, 100));
    let mut third = second.clone();
    third.extend(toks(5, 10));
    let mut e = cached(1);
    assert_eq!(served(&mut e, request(first)), 0);
    assert_eq!(served(&mut e, request(second)), 292);
    assert_eq!(served(&mut e, request(third)), 392, "the default restores the longest strict prefix");
}

#[test]
fn prefix_cache_min_tail_keeps_every_restored_reply_equal_to_the_uncached_reply() {
    // a conversation that grows by tails of many lengths, some just under and just over the minimum, and a prompt of a different prefix
    let mut prompt = toks(6, 200);
    let mut e = cached(MIN_TAIL);
    let mut hits = 0usize;
    for (i, grow) in [70usize, 63, 64, 1, 130, 65, 200, 9].into_iter().enumerate() {
        prompt.extend(toks(10 + i as u64, grow));
        hits += usize::from(served(&mut e, request(prompt.clone())) > 0);
    }
    let other = toks(99, 500);
    served(&mut e, request(other));
    assert!(hits >= 3, "the conversation resumes from its earlier turns ({hits} hits)");
}

#[test]
fn prefix_cache_min_tail_is_what_the_floor_estimate_peeks_at() {
    // a backend that states a prefill floor of 1 ms a token: the floor of a request that a restore would serve is lower only when the
    // restore leaves the minimum tail
    let b = MockBackend::new(VOCAB, SLOTS, Fault::None)
        .with_path_dependent_state()
        .with_prefix_cache(budget(), PrefixFault::None)
        .with_prefix_min_tail(MIN_TAIL)
        .with_prefill_floor(Duration::from_millis(1));
    let mut e = Engine::new(b, admission(), engine_config(), no_drafts()).with_prefix_cache(policy());
    let base = toks(7, 300);
    served(&mut e, request(base.clone()));
    let mut at_tail = base.clone();
    at_tail.extend(toks(8, 55));
    let cold = e.prefill_floor(&request(at_tail.clone())).expect("the mock states a floor");
    assert_eq!(cold, Duration::from_millis(355), "63 tokens follow the entry: nothing is restored");
    let mut served_from_cache = base.clone();
    served_from_cache.extend(toks(8, 56));
    let warm = e.prefill_floor(&request(served_from_cache)).expect("the mock states a floor");
    assert_eq!(warm, Duration::from_millis(64), "64 tokens follow the entry: the floor is the 64 that remain");
}
