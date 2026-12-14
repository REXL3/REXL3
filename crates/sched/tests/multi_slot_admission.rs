//! Multi-slot admission scenarios through the public API: page-based admission with hold and resume, and backfill that
//! is bounded in time and keeps the head's room. The unit tests beside the code check single transitions. These run whole
//! workloads and check what the design rests on: 16 concurrent 32K-generation requests in a 262K pool, zero dropped tokens
//! and zero leaked pages under growth pressure and cancels, and no head-of-line blocking behind a 128K prompt, with the
//! overtakes limited by the reservation and the window.

use gb_sched::backfill::{may_overtake, pick, Backfill, HeadAging};
use gb_sched::pages::{Bookkeeping, PagePool, SeqState, KV_PAGE_TOKENS};
use gb_sched::{Admission, ModelMemory};
use std::collections::VecDeque;

const TOKENS_262K: usize = 262_144;

/// Worst-case admission for `kv_tokens` at 1 KiB per token, the way the engine charges `prompt + max_new`.
fn worst_case(kv_tokens: usize, slots: usize) -> Admission {
    Admission::new(
        kv_tokens as u64 * 1024,
        0,
        ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 0, activation_reserve: 0 },
        slots,
    )
    .unwrap()
    .with_kv_tokens(kv_tokens as u64)
}

/// A deterministic xorshift generator for the randomized churn. The crate has no dependencies.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// The headline: 16 requests of max_new 32768 into a 262K pool. The worst-case reservation admits the number whose whole
/// `prompt + max_new` fits. The paged pool admits by the pages each request holds now.
#[test]
fn sixteen_concurrent_max_new_32768_fit_where_worst_case_admits_six() {
    let (prompt, max_new) = (8192, 32768);
    let mut worst = worst_case(TOKENS_262K, 16);
    let mut worst_admitted = 0;
    while worst.admit((prompt + max_new) as u64).is_ok() {
        worst_admitted += 1;
    }
    let mut paged = PagePool::new(TOKENS_262K, KV_PAGE_TOKENS, 16);
    let mut paged_admitted = 0;
    while paged.admit(prompt, max_new).is_ok() {
        paged_admitted += 1;
    }
    assert_eq!(worst_admitted, 6, "262,144 / 40,960 = 6");
    assert_eq!(paged_admitted, 16, "16 slots; 16 x 33 pages = 528 of 1024");
    paged.audit().unwrap();
}

/// Decode 16 sequences of 8192 prompt + 32768 new in a pool that cannot hold them all at full length. Growth holds the
/// youngest, nothing is dropped, the oldest live sequence is never held, and no page leaks.
#[test]
fn decode_growth_holds_youngest_and_resumes_with_zero_dropped_tokens_and_zero_leaks() {
    let (prompt, max_new, n) = (8192usize, 32768usize, 16usize);
    let mut p = PagePool::new(TOKENS_262K, KV_PAGE_TOKENS, n).with_store(Bookkeeping);
    let mut generated = vec![0usize; n]; // by admission age; slot i is age i here
    let mut slot_of: Vec<Option<usize>> = (0..n).map(|_| Some(p.admit(prompt, max_new).unwrap())).collect();
    let mut held_steps = 0u64;
    let mut steps = 0u64;
    while slot_of.iter().any(|s| s.is_some()) {
        steps += 1;
        assert!(steps < 1_000_000, "the pool must make progress");
        for i in 0..n {
            let Some(slot) = slot_of[i] else { continue };
            if p.state(slot) != Some(SeqState::Active) {
                continue;
            }
            let oldest = slot_of.iter().position(|s| s.is_some()).and_then(|j| slot_of[j]);
            let g = p.ensure_context(slot, prompt + generated[i] + 1).unwrap();
            assert!(oldest.is_none_or(|o| !g.held.contains(&o)), "the oldest live sequence is never held");
            if g.granted {
                generated[i] += 1;
            }
        }
        if p.held() > 0 {
            held_steps += 1;
        }
        p.audit().unwrap();
        for i in 0..n {
            if let Some(slot) = slot_of[i] {
                if generated[i] == max_new {
                    p.release(slot);
                    slot_of[i] = None;
                    p.audit().unwrap();
                }
            }
        }
    }
    assert!(generated.iter().all(|&g| g == max_new), "every stream emitted its full budget: no dropped tokens");
    assert!(held_steps > 0, "the pool was oversubscribed, so holds happened");
    assert_eq!(p.free_pages(), p.total_pages(), "every page returned: zero leaks");
    assert_eq!(p.live(), 0);
    assert_eq!(p.stats().holds, p.stats().resumes, "every hold resumed");
    assert_eq!(
        (p.stats().saves, p.stats().restores),
        (p.stats().holds, p.stats().resumes),
        "every hold saved, every resume restored"
    );
    assert!(p.stats().resumes > 0);
    println!(
        "decode_growth: 16 x (8192+32768) in 262K pool: steps={steps} steps_with_a_held_sequence={held_steps} holds={} resumes={}",
        p.stats().holds,
        p.stats().resumes
    );
}

/// The same pressure, with a third of the sequences cancelled at token 3000, whether active or held. Cancels leak nothing,
/// and the survivors still emit their full budget.
#[test]
fn cancels_of_active_and_held_sequences_leak_nothing() {
    let (prompt, max_new, n) = (8192usize, 32768usize, 16usize);
    let mut p = PagePool::new(TOKENS_262K, KV_PAGE_TOKENS, n).with_store(Bookkeeping);
    let mut generated = vec![0usize; n];
    let mut cancelled = vec![false; n];
    let mut slot_of: Vec<Option<usize>> = (0..n).map(|_| Some(p.admit(prompt, max_new).unwrap())).collect();
    let mut steps = 0u64;
    while slot_of.iter().any(|s| s.is_some()) {
        steps += 1;
        assert!(steps < 1_000_000);
        for i in 0..n {
            if let Some(slot) = slot_of[i] {
                if p.state(slot) == Some(SeqState::Active) {
                    let g = p.ensure_context(slot, prompt + generated[i] + 1).unwrap();
                    if g.granted {
                        generated[i] += 1;
                    }
                }
            }
        }
        for i in 0..n {
            let Some(slot) = slot_of[i] else { continue };
            let cancel_now = i % 3 == 0 && generated[i] == 3000 && !cancelled[i];
            if cancel_now {
                cancelled[i] = true;
                p.release(slot);
                slot_of[i] = None;
            } else if generated[i] == max_new {
                p.release(slot);
                slot_of[i] = None;
            }
        }
        p.audit().unwrap();
    }
    for i in 0..n {
        if !cancelled[i] {
            assert_eq!(generated[i], max_new, "survivor {i} emitted its full budget");
        }
    }
    assert!(cancelled.iter().any(|&c| c));
    assert_eq!(p.free_pages(), p.total_pages(), "cancelled and finished sequences returned every page");
}

/// Random admissions, growth, finishes and priorities over 40 seeds. The audit runs after every operation, and the pool
/// must come back whole.
#[test]
fn randomized_churn_keeps_every_invariant_and_leaks_nothing() {
    for seed in 1..=40u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut p = PagePool::new(64 * KV_PAGE_TOKENS, KV_PAGE_TOKENS, 12).with_store(Bookkeeping);
        let mut live: Vec<usize> = Vec::new();
        for _ in 0..4000 {
            match rng.below(10) {
                0..=2 => {
                    let prompt = 1 + rng.below(6000) as usize;
                    let max_new = 1 + rng.below(20_000) as usize;
                    let prio = rng.below(3) as u8;
                    if let Ok(s) = p.admit_with_priority(prompt, max_new, prio) {
                        live.push(s);
                    }
                }
                3..=7 => {
                    if !live.is_empty() {
                        let s = live[rng.below(live.len() as u64) as usize];
                        if p.state(s) == Some(SeqState::Active) {
                            let ctx = p.context_of(s).unwrap() + 1 + rng.below(300) as usize;
                            if ctx <= p.budget_of(s).unwrap() {
                                p.ensure_context(s, ctx).unwrap();
                            }
                        }
                    }
                }
                _ => {
                    if !live.is_empty() {
                        let s = live.swap_remove(rng.below(live.len() as u64) as usize);
                        p.release(s);
                    }
                }
            }
            p.audit().unwrap();
            live.retain(|&s| p.state(s).is_some());
        }
        for s in live.drain(..) {
            p.release(s);
        }
        p.audit().unwrap();
        assert_eq!(p.free_pages(), p.total_pages(), "seed {seed}: no leaked pages");
        assert_eq!(p.live(), 0);
    }
}

/// Prints the admission table for the write-up. Asserts only that paged admission never admits fewer than the worst case.
#[test]
fn concurrency_gain_table_at_262k() {
    println!("prompt  max_new  worst_case  paged   (262,144-token pool, 16 slots)");
    for &prompt in &[1024usize, 4096, 8192, 16_384, 32_768, 65_536, 131_072] {
        let max_new = 32_768;
        let mut worst = worst_case(TOKENS_262K, 16);
        let mut worst_n = 0;
        while worst.admit((prompt + max_new) as u64).is_ok() {
            worst_n += 1;
        }
        let mut p = PagePool::new(TOKENS_262K, KV_PAGE_TOKENS, 16);
        let mut paged_n = 0;
        while p.admit(prompt, max_new).is_ok() {
            paged_n += 1;
        }
        assert!(paged_n >= worst_n);
        println!("{prompt:>6}  {max_new:>7}  {worst_n:>10}  {paged_n:>5}");
    }
}

/// Shorts cost 1 and run three rounds, and two arrive each round. A resident of cost 4 runs until round 6. The head needs
/// 8 of the 10 units, so the room the head does not need is 2 units: the overtakers may hold at most 2 between them while
/// they run (`may_overtake`). Returns the round the head was admitted (None if never, within the horizon) and how many
/// shorts were admitted past the blocked head.
fn simulate(policy: Backfill, rounds: u64) -> (Option<u64>, u32) {
    const CAPACITY: u64 = 10;
    const HEAD_COST: u64 = 8;
    const RESIDENT_COST: u64 = 4;
    const RESIDENT_ENDS: u64 = 6;
    const SHORT_COST: u64 = 1;
    const SHORT_RUN: u64 = 3;
    const HEAD: u64 = 0;
    let mut free = CAPACITY - RESIDENT_COST;
    let mut queue: VecDeque<(u64, u64)> = VecDeque::from([(HEAD, HEAD_COST)]);
    let mut next_id = 1u64;
    let mut running: Vec<(u64, u64, bool)> = Vec::new(); // (round it ends, cost, admitted past the head)
    let mut aging = HeadAging::default();
    let mut overtakes = 0;
    let mut head_round = None;
    for r in 0..rounds {
        if r == RESIDENT_ENDS {
            free += RESIDENT_COST;
        }
        running.retain(|&(end, cost, _)| {
            if end == r {
                free += cost;
                false
            } else {
                true
            }
        });
        for _ in 0..2 {
            queue.push_back((next_id, SHORT_COST));
            next_id += 1;
        }
        loop {
            let Some(&(head_id, head_cost)) = queue.front() else { break };
            let head_fits = head_cost <= free;
            let overtaken: u64 = running.iter().filter(|x| x.2).map(|x| x.1).sum();
            let costs: Vec<u64> = queue.iter().map(|&(_, c)| c).collect();
            let Some(i) = pick(policy, &mut aging, head_id, r, queue.len(), head_fits, |i| {
                costs[i] <= free && may_overtake(CAPACITY, HEAD_COST, overtaken, costs[i])
            }) else {
                break;
            };
            let (id, cost) = queue.remove(i).unwrap();
            free -= cost;
            if id == HEAD {
                head_round = Some(r);
            } else {
                let past_head = head_round.is_none() && i > 0;
                if past_head {
                    overtakes += 1;
                }
                running.push((r + SHORT_RUN, cost, past_head));
            }
        }
        if head_round.is_some() {
            break;
        }
    }
    (head_round, overtakes)
}

#[test]
fn default_policy_waits_for_the_resident_and_admits_no_one_past_the_head() {
    assert_eq!(simulate(Backfill::default(), 60), (Some(6), 0));
}

#[test]
fn the_time_bound_stops_overtakes_once_the_head_has_waited_its_window() {
    // The head is first blocked at round 0. With a window of 2 rounds, only the two shorts of round 0 pass it. A window of 5
    // lets the shorts that finish at round 3 free room for two more. The head is admitted at round 6 in every case.
    assert_eq!(simulate(Backfill { max_wait_rounds: 2 }, 60), (Some(6), 2));
    assert_eq!(simulate(Backfill { max_wait_rounds: 5 }, 60), (Some(6), 4));
}

#[test]
fn the_reservation_keeps_the_head_on_time_however_long_the_window_is() {
    // Unbounded overtaking cannot starve the head: the room it needs is never handed to a short, so the head still goes at
    // round 6, the round the resident leaves.
    assert_eq!(simulate(Backfill { max_wait_rounds: u64::MAX }, 60), (Some(6), 4));
}

/// Admit from the queue through the worst-case admission the engine uses today, the way the server's admit hook does.
/// `overtaken` is the tokens of the requests admitted past the head; they stay running throughout this test.
fn drain(
    policy: Backfill,
    aging: &mut HeadAging,
    round: u64,
    queue: &mut VecDeque<(u64, u64)>,
    pool: &mut Admission,
    admitted: &mut Vec<u64>,
    overtaken: &mut u64,
) {
    let capacity = TOKENS_262K as u64;
    loop {
        let Some(&(head, head_tokens)) = queue.front() else { return };
        let head_fits = pool.can_admit(head_tokens).is_ok();
        let costs: Vec<u64> = queue.iter().map(|&(_, t)| t).collect();
        let charged = *overtaken;
        let Some(i) = pick(policy, aging, head, round, queue.len(), head_fits, |i| {
            pool.can_admit(costs[i]).is_ok() && may_overtake(capacity, head_tokens, charged, costs[i])
        }) else {
            return;
        };
        let (id, tokens) = queue.remove(i).expect("pick returns a queued position");
        pool.admit(tokens).expect("pick said the request fits");
        if i > 0 {
            *overtaken += tokens;
        }
        admitted.push(id);
    }
}

/// A 262,144-token pool with 200,000 tokens running leaves 62,144: a 128K-prompt head (132,096 tokens) does not fit, and the
/// shorts behind it do. Strict FIFO admits nothing. With a window, the shorts pass the head, and the reservation keeps the
/// head's room: the head needs 132,096, so the shorts may hold 130,048 tokens between them, and all four fit in it. A short
/// that arrives after the window has closed waits behind the head, though it fits. When the running request ends, the head
/// goes first.
#[test]
fn backfill_passes_the_shorts_behind_a_128k_head_and_keeps_the_heads_room() {
    let mut pool = worst_case(TOKENS_262K, 8);
    let running = pool.admit(199_488 + 512).unwrap();
    let mut queue: VecDeque<(u64, u64)> = VecDeque::from([(1, 131_072 + 1_024), (2, 2_560), (3, 2_560), (4, 2_560), (5, 2_560)]);
    let mut admitted = Vec::new();
    let mut aging = HeadAging::default();
    let mut overtaken = 0;

    drain(Backfill::default(), &mut aging, 0, &mut queue, &mut pool, &mut admitted, &mut overtaken);
    assert!(admitted.is_empty(), "strict FIFO: nothing passes the blocked head");

    let policy = Backfill { max_wait_rounds: 5 };
    drain(policy, &mut aging, 1, &mut queue, &mut pool, &mut admitted, &mut overtaken);
    assert_eq!(admitted, vec![2, 3, 4, 5], "all four shorts pass the blocked head: no count bounds them");
    assert_eq!(overtaken, 10_240);
    assert_eq!(queue.iter().map(|&(id, _)| id).collect::<Vec<_>>(), vec![1], "the head waits");

    queue.push_back((6, 2_560));
    drain(policy, &mut aging, 6, &mut queue, &mut pool, &mut admitted, &mut overtaken);
    assert_eq!(admitted.len(), 4, "the window has closed: a short that fits waits behind the head");

    pool.release(running);
    drain(policy, &mut aging, 7, &mut queue, &mut pool, &mut admitted, &mut overtaken);
    assert_eq!(admitted, vec![2, 3, 4, 5, 1, 6], "the head goes first at the first chance after the resident ends");
    assert!(queue.is_empty());
}
