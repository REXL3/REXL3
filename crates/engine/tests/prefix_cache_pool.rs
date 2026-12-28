//! The pool-page prefix cache at engine level on the CPU mock in its GLM shape (`MockBackend::with_pool_prefix_cache`): the entries keep the KV
//! pool's IDLE pages (no pages of their own, `page_blocks == 0`), and the engine's room step (`Engine::pool_room`) evicts them, least recently used
//! first and never a pinned one, only for the pages a live sequence is about to write beyond what it holds, the pages a hit shares with it
//! credited.
//!
//! The pool here is what the planner gives one slot: the window's pages plus the slot's one page of rounding (`plan_memory_pool_cached`). The
//! mock panics on a page the pool cannot give, so a room step that keeps too little fails these tests at once, and one that evicts too much
//! (the cache gone exactly where it matters: a follow-up turn longer than half the pool) fails their hit counts.

use gb_engine::mock::{Fault, MockBackend, PrefixFault, MOCK_PAGE};
use gb_engine::{CutPolicy, Drafter, Engine, EngineConfig, Output, PrefixConfig, Request};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};

const VOCAB: usize = 512;
const TAIL: usize = 8;
/// The window and the pool of one slot: 16 pages of tokens, 17 pages.
const WINDOW: usize = 16 * MOCK_PAGE;
const POOL_PAGES: usize = WINDOW / MOCK_PAGE + 1;

fn admission(kv_tokens: usize) -> Admission {
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 12_000,
        state_bytes_per_slot: 141 << 20,
        activation_reserve: 1 << 30,
    };
    Admission::new(64 << 30, 6 << 30, mm, 1).unwrap().with_max_context(kv_tokens as u64).with_kv_tokens(kv_tokens as u64)
}

fn engine_config() -> EngineConfig {
    EngineConfig {
        max_rows: 64,
        max_drafts: 7,
        cost: CostModel::from_table(vec![(1, 70.0), (16, 74.0), (32, 110.0), (64, 190.0)]),
        drafting: true,
    }
}

fn no_native_drafter() -> Box<dyn Fn() -> Box<dyn Drafter>> {
    Box::new(|| Box::new(gb_engine::NoDrafts) as Box<dyn Drafter>)
}

fn policy() -> PrefixConfig {
    PrefixConfig {
        policy: CutPolicy { min_cut: 64, tail: TAIL, ghost_min_gain: 256, min_gap: 0 },
        ghost_blocks: 1 << 12,
        ..Default::default()
    }
}

fn pooled(snapshot_slots: usize) -> Engine<MockBackend> {
    let b = MockBackend::new(VOCAB, 1, Fault::None).with_glm_shape().with_pool_prefix_cache(
        snapshot_slots,
        POOL_PAGES,
        PrefixFault::None,
    );
    Engine::new(b, admission(WINDOW), engine_config(), no_native_drafter()).with_prefix_cache(policy())
}

fn plain() -> Engine<MockBackend> {
    let b = MockBackend::new(VOCAB, 1, Fault::None).with_glm_shape().with_paged_kv(64);
    Engine::new(b, admission(WINDOW), engine_config(), no_native_drafter())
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

fn request(prompt: Vec<u32>, max_new: usize, seed: u64, temperature: f64) -> Request {
    Request {
        prompt,
        sampling: Sampling { seed, temperature, top_k: 20, top_p: 0.95, min_p: 0.0 },
        max_new,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: true,
    }
}

fn greedy(prompt: Vec<u32>, max_new: usize) -> Request {
    request(prompt, max_new, 7, 0.0)
}

fn one(e: &mut Engine<MockBackend>, r: Request) -> Output {
    let id = e.submit(r).unwrap();
    e.run().unwrap();
    let mut outs = e.take_outputs();
    outs.retain(|o| o.id == id);
    assert_eq!(outs.len(), 1);
    outs.remove(0)
}

fn same(a: &Output, b: &Output) -> Result<(), String> {
    if a.tokens != b.tokens {
        let at = a.tokens.iter().zip(&b.tokens).position(|(x, y)| x != y).unwrap_or(a.tokens.len().min(b.tokens.len()));
        return Err(format!("tokens differ at {at} ({} vs {} tokens)", a.tokens.len(), b.tokens.len()));
    }
    if (a.finish, a.stopped) != (b.finish, b.stopped) {
        return Err(format!("finish {:?} vs {:?}", a.finish, b.finish));
    }
    if (a.drafted, a.accepted, a.rounds) != (b.drafted, b.accepted, b.rounds) {
        return Err("speculation counters differ".into());
    }
    Ok(())
}

fn reference(r: &Request) -> Output {
    one(&mut plain(), Request { cache: false, ..r.clone() })
}

/// With nothing running, the pages in use are exactly the pages the index holds, and the pool's free pages are the rest.
fn no_leaks(e: &Engine<MockBackend>) {
    let st = e.prefix_stats();
    assert_eq!(e.backend.pages_in_use(), st.pages_held as usize, "pages in use vs held by the index");
    assert_eq!(e.backend.free_pages() + e.backend.pages_in_use(), POOL_PAGES, "the pool's pages are all accounted for");
    assert_eq!(e.backend.snapshots_in_use(), st.entries as usize);
    // the budget is what the boot reserved, the snapshot slots: the pages the entries refer to are the KV pool's and none of it
    let snapshot = st.bytes_budget / st.snapshot_slots;
    assert_eq!(st.bytes_held, st.entries * snapshot, "{st:?}");
}

fn end_cut(total: usize) -> usize {
    total - TAIL
}

/// The tester's case: a follow-up turn whose prompt is above `(pool - max_new) / 2` reserves more pages than the pool has free beside its own
/// entry. Crediting the pages the hit shares, it needs none of them evicted: the turn resumes from its entry, and replies as the uncached run.
#[test]
fn a_follow_up_turn_longer_than_half_the_pool_keeps_its_own_entry() {
    let mut e = pooled(4);
    let a_prompt = toks(1, 3000);
    let a = greedy(a_prompt.clone(), 24);
    let oa = one(&mut e, a.clone());
    same(&oa, &reference(&a)).unwrap();
    no_leaks(&e);
    let mut b_prompt = a_prompt;
    b_prompt.extend(toks(2, 300));
    assert!(b_prompt.len() > (POOL_PAGES * MOCK_PAGE - 60) / 2, "the case: a prompt above half the pool");
    let b = request(b_prompt, 60, 5, 0.8);
    let ob = one(&mut e, b.clone());
    same(&ob, &reference(&b)).unwrap();
    assert_eq!(ob.cached_tokens, end_cut(3000), "the follow-up resumed from its own entry");
    assert_eq!(e.prefix_stats().evicted_for_pages, 0, "nothing had to go: the hit's pages are the turn's own");
    no_leaks(&e);
}

/// The pool full of entries when a hit's restore needs its one fresh page (the copy of the partial last page): the room step evicts another
/// entry, never the hit, which the lookup pinned (by recency alone the hit, the older entry, would have gone first).
#[test]
fn the_hit_stays_pinned_while_the_pool_makes_room_for_its_copy() {
    let mut e = pooled(4);
    let a_prompt = toks(11, 3000);
    one(&mut e, greedy(a_prompt.clone(), 24));
    // an unrelated prompt fills the rest of the pool with its own entry
    let u = greedy(toks(12, 1100), 4);
    let ou = one(&mut e, u.clone());
    same(&ou, &reference(&u)).unwrap();
    assert_eq!(e.backend.free_pages(), 0, "the two entries hold the whole pool");
    let mut b_prompt = a_prompt;
    b_prompt.extend(toks(13, 300));
    let b = request(b_prompt, 60, 5, 0.8);
    let ob = one(&mut e, b.clone());
    same(&ob, &reference(&b)).unwrap();
    assert_eq!(ob.cached_tokens, end_cut(3000), "the pinned hit was not evicted");
    assert!(e.prefix_stats().evicted_for_pages >= 1, "the unrelated entry made the room");
    no_leaks(&e);
}

/// A prompt of the whole window (prompt + max_new = the window) with entries in the way: they are evicted for it, and it replies as uncached.
#[test]
fn a_full_window_prompt_evicts_what_it_needs_and_replies_as_uncached() {
    let mut e = pooled(4);
    one(&mut e, greedy(toks(21, 3000), 24));
    let c = greedy(toks(22, WINDOW - 96), 96);
    let oc = one(&mut e, c.clone());
    same(&oc, &reference(&c)).unwrap();
    assert_eq!(oc.cached_tokens, 0);
    assert!(e.prefix_stats().evicted_for_pages >= 1);
    no_leaks(&e);
}

/// The full-window repeat at one slot with a pool of the window: the second request is served from the first one's entry (its end cut), which
/// holds nearly the whole pool, and replies as uncached. A cache with a region of its own would need a second window of pages for this.
#[test]
fn a_full_window_repeat_is_served_from_the_cache_at_one_slot() {
    let mut e = pooled(4);
    let p = toks(31, WINDOW - 96);
    let r1 = greedy(p.clone(), 96);
    let o1 = one(&mut e, r1.clone());
    same(&o1, &reference(&r1)).unwrap();
    no_leaks(&e);
    let r2 = request(p, 96, 9, 0.7);
    let o2 = one(&mut e, r2.clone());
    same(&o2, &reference(&r2)).unwrap();
    assert_eq!(o2.cached_tokens, end_cut(WINDOW - 96), "the repeat resumed from the cache");
    no_leaks(&e);
    // and a third turn still finds an entry of its own conversation
    let r3 = greedy(toks(31, WINDOW - 96), 96);
    assert_eq!(one(&mut e, r3).cached_tokens, end_cut(WINDOW - 96));
    no_leaks(&e);
}

/// An uncached request (`"prefix_cache": false`) still gets its pages: the room step runs for it too, and the entries it displaces are evicted,
/// not leaked.
#[test]
fn an_uncached_request_gets_its_pages_from_idle_entries() {
    let mut e = pooled(4);
    one(&mut e, greedy(toks(41, 3000), 24));
    let c = Request { cache: false, ..greedy(toks(42, WINDOW - 96), 96) };
    let oc = one(&mut e, c.clone());
    same(&oc, &reference(&c)).unwrap();
    no_leaks(&e);
}

/// A conversation of many turns in a pool of the window: every turn after the first resumes from the previous turn's prompt, and replies as
/// uncached, while the entries keep only idle pages.
#[test]
fn a_long_conversation_resumes_every_turn_from_its_last_entry() {
    let mut e = pooled(4);
    let mut prompt = toks(51, 600);
    let mut cases = 0;
    for turn in 0..8u64 {
        let r = request(prompt.clone(), 40, 100 + turn, if turn % 2 == 0 { 0.0 } else { 0.8 });
        let o = one(&mut e, r.clone());
        same(&o, &reference(&r)).unwrap_or_else(|m| panic!("turn {turn}: {m}"));
        if turn > 0 {
            assert!(o.cached_tokens > 0, "turn {turn} missed");
        }
        no_leaks(&e);
        prompt.extend(&o.tokens);
        prompt.extend(toks(200 + turn, 300));
        cases += 1;
        if prompt.len() + 40 > WINDOW {
            break;
        }
    }
    assert!(cases >= 5, "{cases} turns");
}

/// Two conversations taking turns on one slot, each request naming a length limit of `limit` tokens (the rest of the window when `None`, as
/// a client that sends a huge `max_tokens` gets) and stopping after a few: the tokens each turn after the first took from the cache.
fn alternating(limit: Option<usize>) -> Vec<(usize, usize)> {
    let mut e = pooled(8);
    let mut texts = [toks(21, 700), toks(22, 700)];
    let mut hits = Vec::new();
    for turn in 0..4 {
        for (who, text) in texts.iter_mut().enumerate() {
            let short = reference(&greedy(text.clone(), 8));
            let stop = *short.tokens.last().unwrap();
            let max_new = limit.unwrap_or(WINDOW - text.len());
            let r = Request { stop: vec![stop], ..greedy(text.clone(), max_new) };
            let before = e.prefix_stats().tokens_saved;
            let out = one(&mut e, r.clone());
            same(&out, &reference(&r)).unwrap();
            no_leaks(&e);
            if turn > 0 {
                hits.push((text.len(), (e.prefix_stats().tokens_saved - before) as usize));
            }
            text.extend(&out.tokens);
            text.extend(toks(100 + 10 * turn as u64 + who as u64, 40));
        }
    }
    hits
}

/// What a request MAY generate must not cost another conversation its entry: only the pages it does write may.
#[test]
fn a_huge_length_limit_does_not_evict_the_other_conversation() {
    let named = alternating(Some(64));
    let huge = alternating(None);
    eprintln!("limit 64: {named:?}\nlimit = window: {huge:?}");
    assert!(named.iter().all(|&(_, hit)| hit > 0), "{named:?}");
    assert_eq!(huge, named);
}

/// Twelve short conversations taking turns with 16 snapshot slots, and pages to spare: a slot each is enough, because the entry a turn has
/// resumed from is the first to go once that turn has stored its own. Every later turn resumes, with the uncached reply.
#[test]
fn many_short_conversations_need_a_snapshot_each_and_not_one_a_turn() {
    let mut e = pooled_streams(4, 16);
    let mut chats: Vec<Vec<u32>> = (0..12).map(|i| toks(300 + i, 200)).collect();
    for turn in 0..4u64 {
        for (who, text) in chats.iter_mut().enumerate() {
            let r = greedy(text.clone(), 8);
            let out = one(&mut e, r.clone());
            same(&out, &reference(&r)).unwrap_or_else(|m| panic!("turn {turn} of {who}: {m}"));
            assert!(turn == 0 || out.cached_tokens > 0, "turn {turn} of {who} found nothing: {:?}", e.prefix_stats());
            text.extend(&out.tokens);
            text.extend(toks(1000 + 100 * turn + who as u64, 60));
        }
    }
    let st = e.prefix_stats();
    assert_eq!((st.hits, st.evicted_for_pages), (36, 0), "{st:?}");
    assert!(st.evicted_for_slots > 0, "the slots ran out, or this shows nothing: {st:?}");
}

/// `slots` streams over the pool the planner gives them: each slot's window, its page of rounding, and a page for the write-ahead.
fn pooled_streams(slots: usize, snapshot_slots: usize) -> Engine<MockBackend> {
    let pages = slots * POOL_PAGES + 1;
    let b = MockBackend::new(VOCAB, slots, Fault::None).with_glm_shape().with_pool_prefix_cache(
        snapshot_slots,
        pages,
        PrefixFault::None,
    );
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 12_000,
        state_bytes_per_slot: 141 << 20,
        activation_reserve: 1 << 30,
    };
    let a = Admission::new(64 << 30, 6 << 30, mm, slots).unwrap();
    let a = a.with_max_context(WINDOW as u64).with_kv_tokens((slots * WINDOW) as u64);
    Engine::new(b, a, engine_config(), no_native_drafter()).with_prefix_cache(policy())
}

/// Requests admitted together each resume from their own entry: one that has not begun claims nothing, so the first to begin does not evict
/// for it the entry it is about to use.
#[test]
fn requests_admitted_together_each_keep_the_entry_they_resume_from() {
    let mut e = pooled_streams(4, 16);
    let mut texts: Vec<Vec<u32>> = (0..4).map(|i| toks(40 + i, 2600)).collect();
    for t in &mut texts {
        let out = one(&mut e, greedy(t.clone(), 8));
        t.extend(out.tokens);
        t.extend(toks(t.len() as u64, 40));
    }
    let before = e.prefix_stats();
    let ids: Vec<u64> = texts.iter().map(|t| e.submit_deferred(greedy(t.clone(), WINDOW - t.len())).unwrap()).collect();
    while e.prefix_stats().lookups < before.lookups + 4 {
        e.step().unwrap();
    }
    assert_eq!(e.prefix_stats().hits, before.hits + 4, "{:?}", e.prefix_stats());
    e.run().unwrap();
    let outs = e.take_outputs();
    for (t, id) in texts.iter().zip(ids) {
        let out = outs.iter().find(|o| o.id == id).unwrap();
        assert_eq!(
            out.tokens,
            reference(&greedy(t.clone(), WINDOW - t.len())).tokens,
            "to the end of the window, beside three others"
        );
    }
}

/// Streams that come, grow, stop and are cancelled at random, every length limit the whole rest of the window: the mock panics on a page the
/// pool cannot give, every reply is the uncached one, and at the end every page is free or an entry's.
fn random_streams(seed: u64, slots: usize, steps: usize) {
    let mut e = pooled_streams(slots, 4 * slots);
    let mut rng = toks(900 + seed, 8 * steps).into_iter().map(|t| t as usize);
    let mut texts: Vec<Vec<u32>> =
        (0..2 * slots as u64).map(|i| toks(1000 * seed + i, 1500 + (331 * i as usize) % 1700)).collect();
    let mut live: Vec<(u64, usize, Request)> = Vec::new();
    for _ in 0..steps {
        let who = rng.next().unwrap() % texts.len();
        let room = WINDOW - texts[who].len();
        if live.len() < slots && live.iter().all(|l| l.1 != who) {
            // about every fourth request runs long, the others stop early on a token of their own reply
            let long = rng.next().unwrap() % 4 == 0;
            let stop = if long { vec![] } else { vec![*reference(&greedy(texts[who].clone(), 20)).tokens.last().unwrap()] };
            let r = Request { stop, ..greedy(texts[who].clone(), if long { room.min(700) } else { room }) };
            live.push((e.submit_deferred(r.clone()).unwrap(), who, r));
        }
        e.step().unwrap();
        if rng.next().unwrap() % 40 == 0 && !live.is_empty() {
            let (id, _, _) = live.swap_remove(rng.next().unwrap() % live.len());
            e.cancel(id);
        }
        for out in e.take_outputs() {
            let Some(at) = live.iter().position(|l| l.0 == out.id) else { continue };
            let (_, who, r) = live.swap_remove(at);
            assert_eq!(out.tokens, reference(&r).tokens, "seed {seed}");
            texts[who].extend(&out.tokens);
            texts[who].extend(toks(out.id, 30));
            if texts[who].len() + 200 > WINDOW {
                texts[who].truncate(1500);
            }
        }
    }
    e.run().unwrap();
    let st = e.prefix_stats();
    assert_eq!(e.backend.pages_in_use(), st.pages_held as usize, "pages no slot and no entry holds");
    eprintln!(
        "{slots} slots, seed {seed}: {} hits of {} lookups, {} entries evicted for pages",
        st.hits, st.lookups, st.evicted_for_pages
    );
    assert!(st.hits > 5 && st.evicted_for_pages > 5, "the run must reach both: {st:?}");
}

#[test]
fn random_streams_with_huge_limits_never_run_out_of_pages_at_two_slots() {
    random_streams(1, 2, 600);
}

#[test]
fn random_streams_with_huge_limits_never_run_out_of_pages_at_four_slots() {
    random_streams(2, 4, 240);
}

#[test]
fn random_streams_with_huge_limits_never_run_out_of_pages_at_four_slots_again() {
    random_streams(3, 4, 240);
}

#[test]
fn random_streams_with_huge_limits_never_run_out_of_pages_at_eight_slots() {
    random_streams(4, 8, 240);
}
