//! Tests of the NemoChonk backend (`super`): the engine harness, the drafter through the engine, the prefix cache and the real
//! truncated pack. A child module of `backend.rs`, kept in its own file.

use super::super::forward::tests::{dim, ids, pooled, small, Rng, VOCAB, WINDOW};
use super::super::graph::fault::{self, Fault};
use super::*;
use gb_engine::harness::{chunked_prefill_equals_whole, rollback_equals_replay, row_invariance};

#[test]
fn host_top_orders_as_the_device_kernel_does() {
    let row = [1.0f32, f32::NAN, 3.0, -0.0, 3.0, 0.0, f32::NEG_INFINITY, f32::NAN, 2.0];
    let t = host_top(&row, 9);
    // values descending, ties to the lowest id, -0.0 == +0.0, NaN after -inf with the lowest id first
    assert_eq!(t.ids, vec![2, 4, 8, 0, 3, 5, 6, 1, 7]);
    assert_eq!(t.values[4].to_bits(), (-0.0f32).to_bits(), "the stored bits are kept");
    // a shorter list is the longer list's head, bit for bit
    for n in 1..9 {
        let s = host_top(&row, n);
        assert_eq!(s.ids, t.ids[..n]);
        assert!(s.values.iter().zip(&t.values).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert_eq!(host_top(&row, 100).ids.len(), 9);
}

const SLOTS: usize = 4;
const COUNT: usize = 28;

fn backend<'w>(
    cfg: &super::super::config::NemoChonkConfig,
    w: &'w super::super::weights::NemoChonkWeights,
) -> NemoChonkBackend<'w> {
    backend_over(cfg, w, None, MAX_ROWS, pooled())
}

/// The pages of a test pool: every slot's window and a rounding page each, as the boot plans them.
const POOL_PAGES: usize = pool_pages(SLOTS);

const fn pool_pages(slots: usize) -> usize {
    slots * (WINDOW / 256 + 1)
}

/// A backend of [`SLOTS`] slots whose prompt calls take `call_rows`, with the MTP drafter over `mtp` when given, over the page pool
/// (`pool`) or slots that own their pages.
fn backend_over<'w>(
    cfg: &super::super::config::NemoChonkConfig,
    w: &'w super::super::weights::NemoChonkWeights,
    mtp: Option<&'w super::super::weights::MtpWeights>,
    call_rows: usize,
    pool: bool,
) -> NemoChonkBackend<'w> {
    backend_of(SLOTS, cfg, w, mtp, call_rows, pool)
}

/// [`backend_over`] with `slots` slots.
fn backend_of<'w>(
    slots: usize,
    cfg: &super::super::config::NemoChonkConfig,
    w: &'w super::super::weights::NemoChonkWeights,
    mtp: Option<&'w super::super::weights::MtpWeights>,
    call_rows: usize,
    pool: bool,
) -> NemoChonkBackend<'w> {
    let one = std::sync::Arc::new(super::super::split::OneRank::new(cfg));
    let f = Forward::with_pages(cfg, w, slots, WINDOW, call_rows, one.clone(), pool.then_some(pool_pages(slots))).unwrap();
    let d = mtp.map(|m| {
        let mtp = DeviceMtp::with_table(cfg, m, &w.embed, &w.head, slots, WINDOW, one, f.pool_table()).unwrap();
        Drafter::new(mtp, slots, 3)
    });
    NemoChonkBackend::new(f, d, 64).unwrap()
}

/// `b` with a prefix cache of `snapshots`: of its pool's pages when it has one, else of `pages` pages of its own.
fn cached(b: NemoChonkBackend<'_>, namespace: u64, snapshots: usize, pages: usize) -> NemoChonkBackend<'_> {
    if !b.f.pooled() {
        return b.with_prefix_cache(namespace, snapshots, pages).unwrap();
    }
    let budget = CacheBudget {
        snapshot_slots: snapshots,
        page_blocks: 0,
        snapshot_bytes: SnapshotStore::snapshot_bytes(&b.f),
        page_bytes: SnapshotStore::page_bytes(&b.f, b.drafter.as_ref().map(|d| d.mtp.kv_rows())),
    };
    b.with_pool_prefix_cache(namespace, budget).unwrap()
}

/// The device top-k and the host fallback give the same candidates for the same row (the engine cuts a wider list to a
/// stream's own count, so the head of every list must be the same bits).
#[test]
fn device_and_host_candidates_agree() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut b = backend(&cfg, &w);
    let mut r = Rng(0x6e6d_6801);
    let p = ids(&mut r, 37);
    let dev = b.prefill(0, 0, &p, DEVICE_CANDIDATES);
    let host = b.prefill(1, 0, &p, VOCAB);
    assert!(b.take_error().is_none());
    assert_eq!(dev.ids, host.ids[..DEVICE_CANDIDATES]);
    assert!(dev.values.iter().zip(&host.values).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(dev.values.iter().all(|v| v.is_finite()));
}

/// The engine's harness checks through the backend on the synthetic trunk (every piece of the model: Gated DeltaProduct with
/// a dense feed-forward, one alone, sparse attention with the latent MoE): row invariance (one row a step == the same rows in
/// one window, several sequences in either order), chunked prefill == whole, and rollback == replay for every keep.
#[test]
fn the_harness_contracts_hold_on_the_synthetic_trunk() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let make = || backend(&cfg, &w);
    let mut r = Rng(0x6e6d_6802);
    let cases: Vec<(Vec<u32>, Vec<u32>)> =
        vec![(ids(&mut r, 41), ids(&mut r, 5)), (ids(&mut r, 3), ids(&mut r, 8)), (ids(&mut r, 130), ids(&mut r, 1))];
    row_invariance(&make, &cases, COUNT).unwrap();
    let prompt = ids(&mut r, 300);
    let s = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    for cuts in [vec![1], vec![5, 6, 7], vec![127, 128], vec![128, 129, 200, 299]] {
        chunked_prefill_equals_whole(&make, &prompt, &cuts, &s, 6).unwrap_or_else(|e| panic!("cuts {cuts:?}: {e}"));
    }
    let (ctx, window, next) = (ids(&mut r, 45), ids(&mut r, 5), ids(&mut r, 3));
    for keep in 1..=window.len() {
        rollback_equals_replay(&make, &ctx, &window, keep, &next, COUNT).unwrap_or_else(|e| panic!("keep {keep}: {e}"));
    }
}

/// A drafter that always offers a few tokens (the stream's last token, then the ones after it in the vocabulary), so every round
/// runs a verify window and its commit; a random model accepts some and rejects most.
///
/// When the stream is one of `known` (a prompt and the tokens a serial run gave it), it offers the true continuation with the third
/// token wrong, so windows are partly accepted: keeps of 1 to 3 rows.
struct Guess(Known);
type Known = std::sync::Arc<Vec<(Vec<u32>, Vec<u32>)>>;
impl gb_engine::Drafter for Guess {
    fn propose(&mut self, tokens: &[u32], _: &gb_sampling::Sampling, max: usize) -> Vec<u32> {
        let n = max.min(3);
        for (p, o) in self.0.iter() {
            let k = tokens.len().wrapping_sub(p.len());
            if tokens.len() >= p.len() && k <= o.len() && tokens[..p.len()] == p[..] && tokens[p.len()..] == o[..k] {
                let mut d: Vec<u32> = o[k..].iter().take(n).copied().collect();
                if let Some(x) = d.get_mut(2) {
                    *x = (*x + 1) % VOCAB as u32;
                }
                return d;
            }
        }
        let last = *tokens.last().expect("a stream has tokens");
        (0..n as u32).map(|i| (last + i) % VOCAB as u32).collect()
    }
}

/// The engine over this backend (a drafter that always drafts when `drafting`), on admission sized for every slot's window.
fn engine<'w>(
    cfg: &super::super::config::NemoChonkConfig,
    w: &'w super::super::weights::NemoChonkWeights,
    drafting: bool,
) -> gb_engine::Engine<NemoChonkBackend<'w>> {
    engine_with(cfg, w, None, drafting, false, false, Known::default())
}

/// The synthetic MTP block (the shapes `mtp_device`'s own tests use).
fn mtp_weights(r: &mut Rng, cfg: &super::super::config::NemoChonkConfig) -> super::super::weights::MtpWeights {
    use super::super::forward::tests::{dsa_weights, exl3, f32_buf, mtp_moe_weights};
    super::super::weights::MtpWeights {
        linear: exl3(r, 2 * dim(), dim(), if dim() == 3072 { 4 } else { 6 }).into(),
        norm_e: f32_buf(r, dim(), 0.5, 1.5),
        norm_h: f32_buf(r, dim(), 0.5, 1.5),
        norm_out: f32_buf(r, dim(), 0.5, 1.5),
        attention: dsa_weights(r),
        moe: mtp_moe_weights(r, cfg),
    }
}

/// [`engine`] with the MTP drafter over `mtp` when given (the test drafter `Guess` stays the per-stream fallback).
fn engine_with<'w>(
    cfg: &super::super::config::NemoChonkConfig,
    w: &'w super::super::weights::NemoChonkWeights,
    mtp: Option<&'w super::super::weights::MtpWeights>,
    drafting: bool,
    cache: bool,
    graphs: bool,
    known: Known,
) -> gb_engine::Engine<NemoChonkBackend<'w>> {
    // without a cache the slots own their pages, so a pooled run is compared with one that has no pool
    let mut b = backend_over(cfg, w, mtp, MAX_ROWS, cache && pooled());
    if cache {
        b = cached(b, 9, 8, 64);
    }
    if graphs {
        b = b.with_graphs().unwrap();
    }
    engine_from(cfg, b, drafting, known)
}

/// The engine over `b`, with the prefix cache when `b` has one.
fn engine_from<'w>(
    cfg: &super::super::config::NemoChonkConfig,
    b: NemoChonkBackend<'w>,
    drafting: bool,
    known: Known,
) -> gb_engine::Engine<NemoChonkBackend<'w>> {
    use gb_engine::{Drafter as EngineDrafter, EngineConfig, NoDrafts};
    let profile = super::super::memory::memory_profile(cfg, &crate::memory::MemoryOptions::serving_defaults()).unwrap();
    let make: Box<dyn Fn() -> Box<dyn EngineDrafter>> = if drafting {
        Box::new(move || Box::new(Guess(known.clone())) as Box<dyn EngineDrafter>)
    } else {
        Box::new(|| Box::new(NoDrafts) as Box<dyn EngineDrafter>)
    };
    let cost = gb_sched::CostModel::from_table(vec![(1, 1.0), (MAX_ROWS, 1.0)]);
    let max_drafts = if b.drafter.is_some() { 3 } else { 7 };
    let (slots, cache) = (b.slots, b.prefix.is_some());
    // the boot's own plan over these slots and this window, with the cache the backend holds
    let budget = match gb_engine::Backend::prefix_store(&b) {
        gb_engine::PrefixStore::On(caps) => caps.budget,
        gb_engine::PrefixStore::Off(_) => gb_sched::prefix::CacheBudget::NONE,
    };
    let plan = if b.f.pooled() {
        // the pool's pages are the same with a cache and without one, whose snapshots are priced at a slot's state
        let snapshot = budget.snapshot_bytes.max(profile.state_bytes_per_slot());
        let mut p = super::super::engine::pool_plan(&profile, 0, 64 << 30, slots, WINDOW, snapshot).unwrap();
        assert_eq!(p.kv_blocks, pool_pages(slots), "the pool the boot plans");
        p.cache = budget;
        p
    } else {
        super::super::engine::memory_plan(&profile, slots, WINDOW, budget, 0)
    };
    let pools = plan.pools(gb_sched::ModelMemory::from_profile(&profile, 0, 0), slots, WINDOW).unwrap();
    let e = gb_engine::EngineBuilder::new(b, pools, EngineConfig { max_rows: 64, max_drafts, cost, drafting }, make).build();
    if cache {
        e.with_prefix_cache(gb_engine::PrefixConfig::default())
    } else {
        e
    }
}

/// Through the engine: several streams decoded together == each alone, and drafted (drafts that are partly right, verified in
/// windows and partly accepted, with streams finishing mid-round and their windows settled at keep 0) == serial.
#[test]
fn the_engine_over_the_backend_batches_and_drafts_exactly() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    use gb_engine::harness::{drafted_equals_serial, serial_batched_equals_solo};
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_6805);
    // greedy and sampled streams of different lengths
    let rep = |r: &mut Rng, n: usize, k: usize| -> Vec<u32> {
        let unit = ids(r, k);
        unit.iter().cycle().take(n).copied().collect()
    };
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let sampled = gb_sampling::Sampling { seed: 7, temperature: 0.8, top_k: 20, top_p: 0.95, min_p: 0.0 };
    let req = |prompt: Vec<u32>, sampling, max_new| gb_engine::Request {
        prompt,
        sampling,
        max_new,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: false,
    };
    let reqs = vec![
        req(rep(&mut r, 60, 6), greedy, 40),
        req(rep(&mut r, 9, 3), greedy, 23),
        req(ids(&mut r, 150), sampled, 31),
        req(rep(&mut r, 130, 11), sampled, 17),
    ];
    let serial = serial_batched_equals_solo(&|d: bool| engine(&cfg, &w, d), &reqs).unwrap();
    // what a serial run gives each stream, for the drafter that knows it
    let mut e = engine(&cfg, &w, false);
    let order: Vec<u64> = reqs.iter().map(|q| e.submit(q.clone()).unwrap()).collect();
    e.run().unwrap();
    let mut outs = e.take_outputs();
    outs.sort_by_key(|o| order.iter().position(|&i| i == o.id));
    drop(e);
    let known: Known = std::sync::Arc::new(reqs.iter().zip(outs).map(|(q, o)| (q.prompt.clone(), o.tokens)).collect());
    let make = |d: bool| engine_with(&cfg, &w, None, d, false, false, known.clone());
    let drafted = drafted_equals_serial(&make, &reqs).unwrap();
    eprintln!(
        "engine: serial {} tokens in {} rounds; drafted {} tokens in {} rounds, {} drafted, {} accepted",
        serial.tokens, serial.rounds, drafted.tokens, drafted.rounds, drafted.drafted, drafted.accepted
    );
    assert!(drafted.accepted > 0 && drafted.accepted < drafted.drafted, "windows partly accepted: {drafted:?}");
}

/// The MTP drafter after windows that keep 1 to 4 rows (the engine's drafts are rarely accepted on random weights, so the backend
/// is driven here with windows of the serial run's true tokens and wrong ones): every row a window keeps has the serial run's bits,
/// and the block serves every ask after every keep (its cursor follows the committed rows).
#[test]
fn the_mtp_drafter_follows_windows_that_keep_any_number_of_rows() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_680a);
    let mw = mtp_weights(&mut r, &cfg);
    let prompt = ids(&mut r, 200);
    let truth = {
        let mut b0 = backend(&cfg, &w);
        run_cut(&mut b0, 0, &prompt, 0, &[], 40).0
    };
    let g: Vec<u32> = truth.iter().map(|x| x.0[0]).collect();
    let mut b = backend_over(&cfg, &w, Some(&mw), MAX_ROWS, pooled());
    let mut done = 0;
    let mut row = None;
    while done < prompt.len() {
        let s = b.prefill_slice(1, &prompt, &[], done, COUNT);
        assert!(b.take_error().is_none());
        done = s.done;
        row = s.row;
    }
    assert_eq!(bits(&row.unwrap()), truth[0]);
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let mut keeps = [2usize, 4, 3, 1, 4, 2, 1, 3].iter().cycle();
    let (mut i, mut served) = (0, 0);
    while i + 4 < g.len() {
        let seq: Vec<u32> = prompt.iter().chain(&g[..=i]).copied().collect();
        let p = b.draft_batch(&[ProposeRequest { slot: 1, tokens: &seq, sampling: &greedy, max: 3 }]);
        assert!(b.take_error().is_none());
        assert!(p[0].as_ref().is_some_and(|p| !p.tokens.is_empty()), "the block drafts at generated token {i}");
        served += 1;
        let keep = *keeps.next().unwrap();
        let win: Vec<u32> = (0..4).map(|k| if k < keep { g[i + k] } else { (g[i + k] + 1) % VOCAB as u32 }).collect();
        let at = b.f.position(1) as u64;
        let o = b.step(&[RowRequest { slot: 1, tokens: win, first_position: at }], COUNT);
        assert!(b.take_error().is_none());
        for k in 0..keep {
            assert_eq!(bits(&o[0][k]), truth[i + k + 1], "row {k} of the window at generated token {i}");
        }
        b.commit_many(&[(1, keep)]);
        assert!(b.take_error().is_none());
        i += keep;
    }
    let s = b.drafter_stats().unwrap();
    eprintln!("mtp keeps: {served} rounds served; drafter {s:?}");
    assert_eq!(s.unmatched, 0);
    assert!(served >= 12);
}

/// The MTP drafter through the engine (`Backend::draft_batch`, the drafter fed from prefill chunks and committed windows):
/// drafted == serial for greedy and sampled streams, every ask served by the block itself (none unmatched), and a stream that
/// drafts nothing for a while has its rows fed in bounded batches. The random block's drafts are rarely accepted; partial keeps
/// are `the_mtp_drafter_follows_windows_that_keep_any_number_of_rows`'.
#[test]
fn the_mtp_drafter_through_the_engine_is_exact_and_fed_in_step() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    use gb_engine::harness::drafted_equals_serial;
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_6806);
    let mw = mtp_weights(&mut r, &cfg);
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let sampled = gb_sampling::Sampling { seed: 11, temperature: 0.7, top_k: 20, top_p: 0.9, min_p: 0.0 };
    let req = |prompt: Vec<u32>, sampling, max_new| gb_engine::Request {
        prompt,
        sampling,
        max_new,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: false,
    };
    let reqs = vec![req(ids(&mut r, 140), greedy, 30), req(ids(&mut r, 5), sampled, 21), req(ids(&mut r, 300), greedy, 12)];
    let make = |d: bool| engine_with(&cfg, &w, Some(&mw), d, false, false, Known::default());
    let rep = drafted_equals_serial(&make, &reqs).unwrap();
    // one drafted run again, to read the drafter's books
    let mut e = make(true);
    for q in &reqs {
        e.submit(q.clone()).unwrap();
    }
    e.run().unwrap();
    let outs = e.take_outputs();
    assert_eq!(outs.len(), reqs.len());
    let s = e.backend.drafter_stats().expect("the drafter is loaded");
    eprintln!(
        "mtp engine: {} tokens in {} rounds, {} drafted, {} accepted; drafter {s:?}",
        rep.tokens, rep.rounds, rep.drafted, rep.accepted
    );
    assert!(s.rounds > 0 && s.proposals > 0, "the block drafted");
    assert_eq!(s.unmatched, 0, "every ask matched what the drafter was fed");
    // every prompt row but each prompt's last is fed during the prefill
    assert!(s.fed_rows >= (140 - 1 + 5 - 1 + 300 - 1) as u64, "{s:?}");
}

type Bits = (Vec<u32>, Vec<u32>);

fn bits(r: &RowOutput) -> Bits {
    (r.ids.clone(), r.values.iter().map(|v| v.to_bits()).collect())
}

/// `prompt` from `done` through `prefill_slice_cuts`, then `gen` greedy one-row steps: the candidates of the prompt's last row and of
/// every step, as bits, and the snapshots the slices took.
fn run_cut(
    b: &mut NemoChonkBackend,
    slot: usize,
    prompt: &[u32],
    mut done: usize,
    cuts: &[usize],
    gen: usize,
) -> (Vec<Bits>, Vec<Captured>) {
    let mut caps = Vec::new();
    let mut row = None;
    while done < prompt.len() {
        let s = b.prefill_slice_cuts(slot, prompt, &[], done, COUNT, cuts);
        assert!(b.take_error().is_none());
        caps.extend(s.captured);
        done = s.step.done;
        row = s.step.row;
    }
    let row = row.expect("the last slice gives the prompt's row");
    let mut out = vec![bits(&row)];
    let mut tok = row.ids[0];
    for _ in 0..gen {
        let at = b.f.position(slot) as u64;
        let o = b.step(&[RowRequest { slot, tokens: vec![tok], first_position: at }], COUNT);
        assert!(b.take_error().is_none());
        b.commit_many(&[(slot, 1)]);
        out.push(bits(&o[0][0]));
        tok = o[0][0].ids[0];
    }
    (out, caps)
}

/// A restore puts a slot where the prefill of the cached prefix left it: the same prompt resumed from a hit, and another prompt that
/// shares the prefix, give the cold prompt's bits, at cuts on a page boundary, inside a page, at the first token and past the
/// indexer's 2,048-key selection. Cuts move no bit, and the store's books balance.
#[test]
fn a_prefix_cache_hit_continues_as_the_cold_prompt() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_6807);
    let p = ids(&mut r, 2600);
    let mut b = cached(backend(&cfg, &w), 7, 6, 64);
    // a pooled store counts no pages of its own; the pool's own count is checked at the end
    let pages = |n: usize| (!pooled()).then_some(n);
    assert!(b.prefix_store().caps().is_some_and(|c| c.budget.enabled()));
    let (cold, none) = run_cut(&mut b, 0, &p, 0, &[], 6);
    assert!(none.is_empty());
    let cuts = [1, 300, 512, 2100, 2599];
    let (cut, caps) = run_cut(&mut b, 1, &p, 0, &cuts, 6);
    assert_eq!(cut, cold, "cuts move no bit");
    assert_eq!(caps.iter().map(|c| c.len).collect::<Vec<_>>(), cuts);
    assert_eq!(caps.iter().map(|c| c.handle.pages.len()).collect::<Vec<_>>(), [1, 2, 2, 9, 11]);
    assert_eq!((b.prefix_free_snapshots(), b.prefix_free_pages().reported()), (1, pages(64 - 25)));
    for c in &caps {
        b.prefix_restore(2, &c.handle, c.len).unwrap();
        let (hit, _) = run_cut(&mut b, 2, &p, c.len, &[], 6);
        assert_eq!(hit, cold, "a hit at {} tokens", c.len);
    }
    // another prompt that shares 2,100 tokens, into a slot that held another sequence
    let mut q = p[..2100].to_vec();
    q.extend(ids(&mut r, 333));
    let (q_cold, _) = run_cut(&mut b, 3, &q, 0, &[], 6);
    b.prefix_restore(0, &caps[3].handle, 2100).unwrap();
    let (q_hit, _) = run_cut(&mut b, 0, &q, 2100, &[], 6);
    assert_eq!(q_hit, q_cold, "a shared prefix of 2,100 tokens");
    assert_ne!(q_cold, cold);
    // a full store skips a capture; a wrong length is refused and leaves the slot empty
    let (_, more) = run_cut(&mut b, 3, &q, 0, &[700, 2433], 0);
    assert_eq!(more.len(), 1, "one snapshot slot was free");
    assert!(b.prefix_restore(3, &caps[1].handle, 600).is_err());
    assert_eq!(b.f.position(3), 0);
    for c in caps.into_iter().chain(more) {
        b.prefix_release(c.handle);
    }
    assert!(b.take_error().is_none());
    assert_eq!((b.prefix_free_snapshots(), b.prefix_free_pages().reported()), (6, pages(64)));
    b.prefix_release(PrefixHandle { snap: 0, pages: vec![0] });
    assert!(b.take_error().is_some_and(|e| !e.fatal), "a handle released twice is refused");
    if let Some(room) = b.prefix_pool_room() {
        let held: std::collections::BTreeSet<usize> = (0..SLOTS).flat_map(|s| page_ids(&b.f, s)).collect();
        assert_eq!(room.free_pages + held.len(), POOL_PAGES, "the slots alone hold pages: {room:?}");
        (0..SLOTS).for_each(|s| b.release(s));
        assert_eq!(b.prefix_pool_room().unwrap().free_pages, POOL_PAGES);
    }
}

/// One round's drafts: ids, and the confidence of each as bits.
type Drafts = (Vec<u32>, Vec<u32>);

/// Greedy decode of `n` tokens in `slot` (its prompt prefilled, `first` the token its last row gave) with the block's drafts: each
/// round drafts, verifies the window and keeps the drafts the window's own rows agree with. The tokens, and each round's drafts as
/// ids and confidence bits.
fn drafted_decode(b: &mut NemoChonkBackend, slot: usize, prompt: &[u32], first: u32, n: usize) -> (Vec<u32>, Vec<Drafts>) {
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let mut seq = prompt.to_vec();
    seq.push(first);
    let mut out = vec![first];
    let mut drafts = Vec::new();
    while out.len() < n {
        let p = b.draft_batch(&[ProposeRequest { slot, tokens: &seq, sampling: &greedy, max: 3 }]);
        assert!(b.take_error().is_none());
        let (d, conf) =
            p[0].as_ref().map_or((Vec::new(), Vec::new()), |p| (p.tokens.clone(), p.conf.iter().map(|c| c.to_bits()).collect()));
        drafts.push((d.clone(), conf));
        let mut win = vec![*seq.last().unwrap()];
        win.extend(&d);
        let at = b.f.position(slot) as u64;
        let o = b.step(&[RowRequest { slot, tokens: win.clone(), first_position: at }], COUNT);
        assert!(b.take_error().is_none());
        let mut keep = 1;
        while keep < win.len() && o[0][keep - 1].ids[0] == win[keep] {
            keep += 1;
        }
        let next = o[0][keep - 1].ids[0];
        b.commit_many(&[(slot, keep)]);
        assert!(b.take_error().is_none());
        for &t in win[1..keep].iter().chain([&next]) {
            seq.push(t);
            out.push(t);
        }
    }
    out.truncate(n);
    (out, drafts)
}

/// After a restore the MTP block drafts as it does for a cold prompt: a stream resumed from a snapshot inside a page and past the
/// 2,048-key selection gets the same drafts (ids and confidence, every bit) and the same tokens as the cold stream, and those are
/// the serial run's tokens.
#[test]
fn a_restored_stream_drafts_with_the_block_as_a_cold_one() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_680b);
    let mw = mtp_weights(&mut r, &cfg);
    let prompt = ids(&mut r, 2300);
    let serial: Vec<u32> = {
        let mut b0 = backend(&cfg, &w);
        run_cut(&mut b0, 0, &prompt, 0, &[], 29).0.iter().map(|x| x.0[0]).collect()
    };
    let mut b = cached(backend_over(&cfg, &w, Some(&mw), MAX_ROWS, pooled()), 5, 4, 64);
    let prefill = |b: &mut NemoChonkBackend, slot: usize, mut done: usize, cuts: &[usize]| {
        let mut caps = Vec::new();
        let mut row = None;
        while done < prompt.len() {
            let s = b.prefill_slice_cuts(slot, &prompt, &[], done, COUNT, cuts);
            assert!(b.take_error().is_none());
            caps.extend(s.captured);
            done = s.step.done;
            row = s.step.row;
        }
        (row.unwrap().ids[0], caps)
    };
    let (first, caps) = prefill(&mut b, 0, 0, &[2100]);
    assert_eq!(caps.len(), 1);
    // the snapshot keeps on the host what the memory model prices: one waiting row and its token
    let priced = super::super::memory::prefix_snapshot_host_bytes(&super::super::forward::tests::model(), true);
    assert_eq!(b.prefix.as_ref().unwrap().2.host_bytes(), priced);
    let (cold, cold_drafts) = drafted_decode(&mut b, 0, &prompt, first, 30);
    assert_eq!(cold, serial, "drafted == serial");
    b.prefix_restore(1, &caps[0].handle, 2100).unwrap();
    let (first_hit, _) = prefill(&mut b, 1, 2100, &[]);
    assert_eq!(first_hit, first);
    let (hit, hit_drafts) = drafted_decode(&mut b, 1, &prompt, first_hit, 30);
    assert_eq!(hit, serial, "restored, drafted == serial");
    assert_eq!(hit_drafts, cold_drafts, "the block drafts after a restore as for the cold prompt");
    let s = b.drafter_stats().unwrap();
    eprintln!("mtp restore: {} rounds; drafter {s:?}", cold_drafts.len());
    assert!(cold_drafts.iter().all(|(d, _)| !d.is_empty()), "the block drafted every round");
    assert_eq!((s.restored_with_block, s.restored, s.unmatched), (1, 0, 0));
}

/// The engine with the prefix cache over the backend (and the MTP drafter): replies to prompts that hit a stored prefix, past the
/// 2,048-key selection and at once with other streams, are the replies of an engine without a cache, and the hits happened.
#[test]
fn cached_replies_through_the_engine_equal_cold_replies() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_6808);
    let mw = mtp_weights(&mut r, &cfg);
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let sampled = gb_sampling::Sampling { seed: 5, temperature: 0.8, top_k: 20, top_p: 0.95, min_p: 0.0 };
    let req = |prompt: Vec<u32>, sampling, max_new| gb_engine::Request {
        prompt,
        sampling,
        max_new,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: true,
    };
    let doc = ids(&mut r, 2600);
    let with = |tail: Vec<u32>| -> Vec<u32> { doc.iter().copied().chain(tail).collect() };
    let first = vec![req(with(ids(&mut r, 40)), greedy, 12)];
    let second =
        vec![req(with(ids(&mut r, 90)), greedy, 20), req(with(ids(&mut r, 7)), sampled, 16), req(ids(&mut r, 700), greedy, 10)];
    let run = |cached: bool| -> (Vec<Vec<u32>>, Vec<usize>, Option<DrafterStats>) {
        let mut e = engine_with(&cfg, &w, Some(&mw), true, cached, false, Known::default());
        let mut tokens = Vec::new();
        let mut cached_tokens = Vec::new();
        for wave in [&first, &second, &first] {
            let ids: Vec<u64> = wave.iter().map(|q| e.submit(q.clone()).unwrap()).collect();
            e.run().unwrap();
            let mut outs = e.take_outputs();
            outs.sort_by_key(|o| ids.iter().position(|&i| i == o.id));
            for o in outs {
                tokens.push(o.tokens);
                cached_tokens.push(o.cached_tokens);
            }
        }
        (tokens, cached_tokens, e.backend.drafter_stats())
    };
    let (cold, cold_cached, _) = run(false);
    let (warm, warm_cached, stats) = run(true);
    eprintln!("prefix engine: cached tokens {warm_cached:?}; drafter {stats:?}");
    assert!(cold_cached.iter().all(|&c| c == 0));
    assert_eq!(warm, cold, "cached replies == cold replies");
    // the second wave's two document prompts prefill together: one takes the shared cut, the other hits it (or both hit); the
    // first request asked again hits its own end cut
    assert!(warm_cached[1].max(warm_cached[2]) >= 2048, "a second-wave document prompt hit: {warm_cached:?}");
    assert!(warm_cached[4] >= 2048, "the first request asked again hit: {warm_cached:?}");
    assert!(stats.is_some_and(|s| s.restored_with_block >= 2 && s.restored == 0 && s.unmatched == 0), "{stats:?}");
}

/// On a real pack (`NEMOCHONK_TRUNC7_PACK_GPU` names it; a GPU and about 6 GB of device memory, run under the build node's
/// GPU lock): greedy decode through the backend gives the tokens and logits the forward gives when driven directly, and the
/// harness's row invariance, chunked prefill and rollback checks hold on the real weights. Prints the greedy tokens of a fixed
/// prompt (`nemochonk_greedy ids=...`) for the comparison with the served reply.
#[test]
fn a_real_pack_decodes_through_the_backend_as_through_the_forward() {
    let Some(dir) = std::env::var_os("NEMOCHONK_TRUNC7_PACK_GPU") else {
        eprintln!("NEMOCHONK_TRUNC7_PACK_GPU is not set: not run");
        return;
    };
    use super::super::config::NemoChonkConfig;
    use super::super::weights::NemoChonkWeights;
    use crate::loadctx::LoadCtx;
    use crate::pack::Pack;
    let dir = std::path::PathBuf::from(dir);
    let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
    let pack = Pack::open(&dir).unwrap();
    let mut ctx = LoadCtx::from_env();
    let w = NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
    ctx.finish().unwrap();
    let vocab = w.head.n;
    const GEN: usize = 24;
    // `<s>[INST]` then a few ordinary ids and `[/INST]`, as the chat format starts a prompt
    let mut prompt: Vec<u32> = vec![1, 3];
    let mut r = Rng(0x6e6d_6804);
    prompt.extend((0..300).map(|_| 1000 + (r.next() % 60_000) as u32));
    prompt.push(4);
    // the forward alone: whole prompt in calls of 128, then one row a call, argmax of the fp32 logits
    let st = Stream::new().unwrap();
    let (want_tokens, want_rows) = {
        let mut f = Forward::new(&cfg, &w, 1, 4096).unwrap();
        let mut last = vec![];
        for c in prompt.chunks(MAX_ROWS) {
            f.advance(&st, c, &[c.len()], &[0]).unwrap();
            st.sync().unwrap();
            last = f.logits().to_vec::<f32>().unwrap()[(c.len() - 1) * vocab..c.len() * vocab].to_vec();
        }
        let (mut toks, mut rows) = (vec![], vec![]);
        for _ in 0..GEN {
            let t = host_top(&last, 1).ids[0];
            toks.push(t);
            rows.push(last.clone());
            f.advance(&st, &[t], &[1], &[0]).unwrap();
            st.sync().unwrap();
            last = f.logits().to_vec::<f32>().unwrap()[..vocab].to_vec();
        }
        (toks, rows)
    };
    assert!(want_rows.iter().flatten().all(|v| v.is_finite()));
    // the backend: prefill in slices, decode one row a step with commits, the engine's way
    let mut b = NemoChonkBackend::new(Forward::new(&cfg, &w, 2, 4096).unwrap(), None, 16).unwrap();
    let mut done = 0;
    let mut row = None;
    while row.is_none() {
        let s = b.prefill_slice(1, &prompt, &[], done, COUNT);
        assert!(b.take_error().is_none());
        done = s.done;
        row = s.row;
    }
    let mut got = vec![];
    let mut row = row.unwrap();
    for (k, want) in want_rows.iter().enumerate() {
        let t = row.ids[0];
        assert_eq!(row.values[0].to_bits(), host_top(want, 1).values[0].to_bits(), "generated token {k}: the top logit differs");
        got.push(t);
        let out = b.step(&[RowRequest { slot: 1, tokens: vec![t], first_position: (prompt.len() + k) as u64 }], COUNT);
        b.commit_many(&[(1, 1)]);
        assert!(b.take_error().is_none());
        row = out[0][0].clone();
    }
    assert_eq!(got, want_tokens, "greedy tokens through the backend == through the forward");
    eprintln!("nemochonk_greedy prompt={prompt:?} ids={got:?}");
    // the harness on the real weights
    let make = || NemoChonkBackend::new(Forward::new(&cfg, &w, 3, 4096).unwrap(), None, 32).unwrap();
    let cases: Vec<(Vec<u32>, Vec<u32>)> =
        vec![(prompt[..200].to_vec(), want_tokens[..5].to_vec()), (prompt[..7].to_vec(), want_tokens[3..11].to_vec())];
    row_invariance(&make, &cases, COUNT).unwrap();
    let s = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    chunked_prefill_equals_whole(&make, &prompt, &[1, 130, 257], &s, 4).unwrap();
    for keep in [1, 3, 5] {
        rollback_equals_replay(&make, &prompt[..60], &want_tokens[..5], keep, &want_tokens[5..7], COUNT)
            .unwrap_or_else(|e| panic!("keep {keep}: {e}"));
    }
}

/// A window the engine does not commit (its stream finished) is settled with keep 0 before the slot is used again, and the
/// backend's refusals (a one-row step rolled back, a step at the wrong position, two windows' worth of rows) are recoverable
/// errors that leave the other streams' state untouched.
#[test]
fn uncommitted_windows_settle_and_refusals_are_recoverable() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_6803);
    let (pa, pb, win, next) = (ids(&mut r, 20), ids(&mut r, 9), ids(&mut r, 4), ids(&mut r, 2));
    // reference: b alone, then its window committed with keep 2, then the next row
    let want = {
        let mut b = backend(&cfg, &w);
        b.prefill(1, 0, &pb, COUNT);
        b.step(&[RowRequest { slot: 1, tokens: win.clone(), first_position: pb.len() as u64 }], COUNT);
        b.commit_many(&[(1, 2)]);
        b.step(&[RowRequest { slot: 1, tokens: next.clone(), first_position: (pb.len() + 2) as u64 }], COUNT)
    };
    let mut b = backend(&cfg, &w);
    b.prefill(0, 0, &pa, COUNT);
    b.prefill(1, 0, &pb, COUNT);
    let reqs = [
        RowRequest { slot: 0, tokens: win.clone(), first_position: pa.len() as u64 },
        RowRequest { slot: 1, tokens: win.clone(), first_position: pb.len() as u64 },
    ];
    b.step(&reqs, COUNT);
    // slot 0 finished: only slot 1 is committed, then slot 0 is released
    assert!(b.commit_many(&[(1, 2)]).iter().all(Option::is_none));
    b.release(0);
    assert!(b.take_error().is_none());
    assert_eq!(b.f.position(0), pa.len(), "the uncommitted stream kept none of its window");
    let got = b.step(&[RowRequest { slot: 1, tokens: next.clone(), first_position: (pb.len() + 2) as u64 }], COUNT);
    assert!(got[0].iter().zip(&want[0]).all(|(g, w)| g.bits_eq(w)), "the committed stream is unchanged");
    // refusals: a one-row step's row is in the state, so it cannot be rolled back
    b.commit_many(&[(1, next.len())]);
    let at = b.f.position(1) as u64;
    b.step(&[RowRequest { slot: 1, tokens: vec![5], first_position: at }], COUNT);
    b.commit(1, 0);
    assert!(b.take_error().is_some_and(|e| !e.fatal && e.message.contains("one-row step")));
    let wrong = b.step(&[RowRequest { slot: 1, tokens: vec![1], first_position: 3 }], COUNT);
    assert!(wrong[0][0].values[0].is_nan());
    assert!(b.take_error().is_some_and(|e| !e.fatal && e.message.contains("step starts at 3")));
    let (wide, at) = (vec![7u32; 65], b.f.position(1) as u64);
    b.step(&[RowRequest { slot: 1, tokens: wide, first_position: at }], COUNT);
    assert!(b.take_error().is_some_and(|e| !e.fatal && e.message.contains("verifies up to 64")));
    // and the stream still decodes from where it was
    let p = b.f.position(1) as u64;
    let ok = b.step(&[RowRequest { slot: 1, tokens: vec![5], first_position: p }], COUNT);
    assert!(b.take_error().is_none() && ok[0][0].values.iter().all(|v| v.is_finite()));
}

/// Every wave's requests submitted together and run to the end: each request's tokens in order, and its cached tokens.
fn run_waves(e: &mut gb_engine::Engine<NemoChonkBackend<'_>>, waves: &[&Vec<gb_engine::Request>]) -> (Vec<Vec<u32>>, Vec<usize>) {
    let (mut tokens, mut cached) = (Vec::new(), Vec::new());
    for wave in waves {
        let ids: Vec<u64> = wave.iter().map(|q| e.submit(q.clone()).unwrap()).collect();
        e.run().unwrap();
        let mut outs = e.take_outputs();
        outs.sort_by_key(|o| ids.iter().position(|&i| i == o.id));
        for o in outs {
            tokens.push(o.tokens);
            cached.push(o.cached_tokens);
        }
    }
    (tokens, cached)
}

/// The backend's steps, windows and commits replayed from CUDA graphs serve what the eager calls serve, every token: plain
/// decode, windows of partly right drafts, the MTP drafter, and prompts resumed from the prefix cache past 2,048.
#[test]
fn graphed_steps_serve_what_eager_steps_serve() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_680c);
    let mw = mtp_weights(&mut r, &cfg);
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let sampled = gb_sampling::Sampling { seed: 9, temperature: 0.8, top_k: 20, top_p: 0.95, min_p: 0.0 };
    let req = |prompt: Vec<u32>, sampling, max_new| gb_engine::Request {
        prompt,
        sampling,
        max_new,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: true,
    };
    let doc = ids(&mut r, 2100);
    let with = |tail: Vec<u32>| -> Vec<u32> { doc.iter().copied().chain(tail).collect() };
    let first = vec![req(with(ids(&mut r, 30)), greedy, 24), req(ids(&mut r, 50), sampled, 30)];
    let second =
        vec![req(with(ids(&mut r, 60)), greedy, 20), req(ids(&mut r, 9), greedy, 26), req(ids(&mut r, 300), sampled, 12)];
    let waves = [&first, &second, &first];
    // the oracle drafter needs the streams' true continuations: the eager serial run gives them
    let serial = run_waves(&mut engine_with(&cfg, &w, None, false, false, false, Known::default()), &waves).0;
    let known: Known =
        std::sync::Arc::new(waves.iter().flat_map(|v| v.iter()).map(|q| q.prompt.clone()).zip(serial.iter().cloned()).collect());
    let cases: [(&str, Option<&super::super::weights::MtpWeights>, bool, bool); 4] = [
        ("plain decode", None, false, false),
        ("oracle drafts", None, true, false),
        ("MTP drafts", Some(&mw), true, false),
        ("MTP drafts, prefix cache", Some(&mw), true, true),
    ];
    for (name, mtp, drafting, cache) in cases {
        let mut eager = engine_with(&cfg, &w, mtp, drafting, cache, false, known.clone());
        let mut graphed = engine_with(&cfg, &w, mtp, drafting, cache, true, known.clone());
        let (e_tok, e_cached) = run_waves(&mut eager, &waves);
        let (g_tok, g_cached) = run_waves(&mut graphed, &waves);
        let counters = graphed.backend.graph_counters();
        eprintln!("graphed {name}: cached {g_cached:?}; {counters:?}");
        assert_eq!(g_tok, e_tok, "{name}: graphed == eager");
        assert_eq!(g_cached, e_cached, "{name}: the same prefix hits");
        if mtp.is_none() {
            assert_eq!(g_tok, serial, "{name}: == serial (greedy and seeded streams)");
        }
        let gb_engine::GraphTelemetry::Counted(c) = counters else { panic!("{name}: no graph counters") };
        assert!(c.replays > c.captures && c.captures > 0 && c.eager_windows == 0, "{name}: {c:?}");
        if cache {
            assert!(g_cached.iter().any(|&c| c >= 2048), "{name}: a hit past 2,048: {g_cached:?}");
        }
    }
}

/// Graphs the runtime refuses to record cost no request: with every capture refused, and with only some, the plain and the
/// drafted streams get the eager backend's tokens, nothing is recorded as an error, and the counters name the refusals.
#[test]
fn refused_graphs_cost_no_request() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_6811);
    let mw = mtp_weights(&mut r, &cfg);
    // replies of three lengths, so that streams without a drafter too have calls of more than one shape
    let reqs: Vec<gb_engine::Request> = [(40usize, 30), (9, 20), (300, 10)]
        .iter()
        .map(|&(n, max_new)| gb_engine::Request {
            prompt: ids(&mut r, n),
            sampling: gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() },
            max_new,
            stop: vec![],
            draft: true,
            images: vec![],
            cache: true,
        })
        .collect();
    for mtp in [None, Some(&mw)] {
        let mut eager = engine_with(&cfg, &w, mtp, mtp.is_some(), false, false, Known::default());
        let want = run_waves(&mut eager, &[&reqs]).0;
        for (refused, every) in [(Fault::EveryCapture, true), (Fault::Capture, false)] {
            let mut graphed = engine_with(&cfg, &w, mtp, mtp.is_some(), false, true, Known::default());
            fault::set(refused);
            let what = format!("drafter {}, {refused:?}", mtp.is_some());
            assert_eq!(run_waves(&mut graphed, &[&reqs, &reqs]).0, [&want[..], &want[..]].concat(), "{what}");
            assert_eq!(graphed.backend.recorded, Vec::<String>::new(), "{what}");
            let gb_engine::GraphTelemetry::Counted(c) = graphed.backend.graph_counters() else { panic!("{what}: no counters") };
            assert!(c.eager_windows > 0, "{what}: {c:?}");
            if every {
                assert_eq!((c.captures, c.replays, c.draft_captures, c.draft_replays), (0, 0, 0, 0), "{what}: {c:?}");
                // one refusal a shape: a refused shape is not tried again
                assert!(c.capture_failures > 1 && c.eager_windows + c.draft_eager > 2 * c.capture_failures, "{what}: {c:?}");
                assert!(mtp.is_none() || graphed.backend.fused_stats().served > 0, "{what}: no fused step was served");
            } else {
                assert!(c.capture_failures == 1 && c.replays > 0, "{what}: {c:?}");
            }
        }
    }
    fault::clear();
}

/// What leaves the forward unable to go on ends the backend with a fatal error, whatever kind of error it was: the engine would
/// otherwise fail one request after another on it. A window whose commit is refused, and a step that stopped half way without a
/// graph.
#[test]
fn a_forward_that_can_not_go_on_ends_the_backend() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_6812);
    let (prompt, win) = (ids(&mut r, 20), ids(&mut r, 4));
    let start = || {
        let mut b = backend(&cfg, &w).with_graphs().unwrap();
        b.prefill(0, 0, &prompt, COUNT);
        assert!(b.take_error().is_none());
        b
    };
    let row = |tokens: Vec<u32>, at: usize| [RowRequest { slot: 0, tokens, first_position: at as u64 }];

    let mut b = start();
    b.step(&row(win.clone(), prompt.len()), COUNT);
    fault::set(Fault::Argument);
    b.commit_many(&[(0, 2)]);
    assert!(b.take_error().is_some_and(|e| e.fatal && e.message.contains("settling the last window")));

    let mut b = start();
    fault::set(Fault::Capture);
    b.step(&row(vec![5], prompt.len()), COUNT);
    assert!(b.take_error().is_none(), "the refused capture ran without its graph");
    fault::set(Fault::Launch);
    b.step(&row(vec![6], prompt.len() + 1), COUNT);
    assert!(b.take_error().is_some_and(|e| e.fatal && e.message.contains("a launch refused by the test")));
}

/// The pages of `slot`'s positions, in position order: the pool's, or the identity table's row.
fn page_ids(f: &Forward, slot: usize) -> Vec<usize> {
    let row = WINDOW / gb_cuda::nck_dsa::PAGE;
    match &f.pool {
        Some(p) => p.kv.blocks_of(slot).iter().map(|&b| b as usize).collect(),
        None => (slot * row..(slot + 1) * row).collect(),
    }
}

/// The committed state of `slot`: every Gated DeltaProduct block's recurrence state and conv history, and every sparse-attention
/// layer's KV row and indexer key at the positions the slot holds (rows past them are a window's scratch). The last round's commit must
/// have run: with fused steps it waits for the next call, and until then the state is the round's before (`Backend::quiesce` runs it).
fn committed_bytes(b: &NemoChonkBackend, slot: usize) -> Vec<u8> {
    use gb_cuda::nck_dsa;
    assert!(b.window.is_none() && b.fused.is_none(), "a round's commit is still open: settle it before its state is read");
    b.st.sync().unwrap();
    let f = &b.f;
    let (sb, cb) = (f.share.state_elems() * 4, f.share.history_elems() * 2);
    let (kvb, ikb, page) = (nck_dsa::KV_PAGE_BYTES, nck_dsa::IK_PAGE_BYTES, nck_dsa::PAGE);
    let pos = f.pos[slot];
    let pages = pos.div_ceil(page);
    let held = page_ids(f, slot);
    let take = |buf: &DevBuf, off: usize, n: usize| {
        let mut v = vec![0u8; n];
        buf.download_range(off, &mut v).unwrap();
        v
    };
    let mut out = Vec::new();
    for blk in &f.blocks {
        if let Some((s, c)) = &blk.gdp_pools {
            out.extend(take(s, slot * sb, sb));
            out.extend(take(c, slot * cb, cb));
        }
        if let Some(d) = &blk.dsa {
            let all = |buf: &DevBuf, n: usize| held[..pages].iter().flat_map(|&p| take(buf, p * n, n)).collect::<Vec<u8>>();
            let (kv, ik) = (all(&d.kv_pages, kvb), all(&d.ik_pages, ikb));
            for p in 0..pos {
                let (pg, r) = (p / page, p % page);
                out.extend(&kv[pg * kvb + r * nck_dsa::KV_ROW..pg * kvb + (r + 1) * nck_dsa::KV_ROW]);
                out.extend(&ik[pg * ikb + r * nck_dsa::ID..pg * ikb + (r + 1) * nck_dsa::ID]);
                out.extend(&ik[pg * ikb + page * nck_dsa::ID + r * 4..pg * ikb + page * nck_dsa::ID + r * 4 + 4]);
            }
        }
    }
    out
}

/// What [`fused_script`] saw: each round's drafts (ids and margin bits) and step rows (as bits), every stream's tokens, the
/// committed state of the slots it ends with, and the drafter's books.
struct ScriptRun {
    drafts: Vec<Vec<Drafts>>,
    rows: Vec<Vec<Vec<Bits>>>,
    tokens: Vec<Vec<u32>>,
    state: Vec<Vec<u8>>,
    stats: DrafterStats,
}

/// Two streams decoded with the block's drafts, round by round as the engine drives a backend, with the calls between rounds the
/// fused steps must settle around: windows the engine trims (every fifth round, one draft for the second stream), a round that
/// verifies only the first stream after both drafted (round 6), a prompt prefilled between a round's drafting and its step (round
/// 9: a fused window open across another call), and a stream released after its last commit (round 11, its commit still recorded).
fn fused_script(b: &mut NemoChonkBackend, prompts: &[Vec<u32>; 3]) -> ScriptRun {
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let prefill = |b: &mut NemoChonkBackend, slot: usize, p: &[u32]| -> u32 {
        let mut done = 0;
        let mut row = None;
        while done < p.len() {
            let s = b.prefill_slice(slot, p, &[], done, COUNT);
            assert!(b.take_error().is_none());
            done = s.done;
            row = s.row;
        }
        row.unwrap().ids[0]
    };
    let mut streams: Vec<(usize, Vec<u32>)> = Vec::new();
    for (slot, p) in [(0usize, &prompts[0]), (2, &prompts[1])] {
        let first = prefill(b, slot, p);
        let mut seq = p.clone();
        seq.push(first);
        streams.push((slot, seq));
    }
    let mut tokens = vec![vec![], vec![]];
    let (mut all_drafts, mut all_rows) = (Vec::new(), Vec::new());
    let mut live = vec![0usize, 1];
    for round in 0..16 {
        let reqs: Vec<ProposeRequest> = live
            .iter()
            .map(|&i| ProposeRequest { slot: streams[i].0, tokens: &streams[i].1, sampling: &greedy, max: 3 })
            .collect();
        let props = b.draft_batch(&reqs);
        assert!(b.take_error().is_none(), "round {round}: drafting");
        drop(reqs);
        if round == 9 {
            // another call between the round's drafting and its step
            let c = prefill(b, 1, &prompts[2]);
            tokens.push(vec![c]);
        }
        let mut drafts = Vec::new();
        let mut windows = Vec::new();
        for (k, &i) in live.iter().enumerate() {
            let (mut d, m) = props[k]
                .as_ref()
                .map_or((vec![], vec![]), |p| (p.tokens.clone(), p.margin.iter().map(|x| x.to_bits()).collect()));
            drafts.push((d.clone(), m));
            if round % 5 == 2 && i == 1 {
                d.truncate(1);
            }
            let mut win = vec![*streams[i].1.last().unwrap()];
            win.extend(d);
            windows.push((i, win));
        }
        if round == 6 {
            windows.truncate(1);
        }
        let step: Vec<RowRequest> = windows
            .iter()
            .map(|(i, win)| RowRequest {
                slot: streams[*i].0,
                tokens: win.clone(),
                first_position: b.f.position(streams[*i].0) as u64,
            })
            .collect();
        let o = b.step(&step, COUNT);
        assert!(b.take_error().is_none(), "round {round}: step");
        all_rows.push(o.iter().map(|rows| rows.iter().map(bits).collect()).collect());
        all_drafts.push(drafts);
        let mut commits = Vec::new();
        for ((i, win), rows) in windows.iter().zip(&o) {
            let mut keep = 1;
            while keep < win.len() && rows[keep - 1].ids[0] == win[keep] {
                keep += 1;
            }
            let next = rows[keep - 1].ids[0];
            commits.push((streams[*i].0, keep));
            for &t in win[1..keep].iter().chain([&next]) {
                streams[*i].1.push(t);
                tokens[*i].push(t);
            }
        }
        b.commit_many(&commits);
        assert!(b.take_error().is_none(), "round {round}: commit");
        if round == 11 {
            b.release(streams[1].0);
            assert!(b.take_error().is_none());
            live.retain(|&i| i != 1);
        }
    }
    b.quiesce().unwrap();
    let state = [0usize, 1].iter().map(|&s| committed_bytes(b, s)).collect();
    ScriptRun { drafts: all_drafts, rows: all_rows, tokens, state, stats: b.drafter_stats().unwrap() }
}

/// A request that runs to the last row of its window, drafting, with graphs, alone and beside others: the rounds a full window no longer
/// fits are drafted by the phase-one path, as deep as fits. No round records an error, steps were fused before the end, and the replies
/// are those of the eager calls. Slots that own their pages, and the page pool.
#[test]
fn a_reply_to_the_last_row_of_its_window_is_drafted_without_an_error() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7010);
    let mw = mtp_weights(&mut r, &cfg);
    let request = |prompt: Vec<u32>, max_new| gb_engine::Request {
        prompt,
        sampling: gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() },
        max_new,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: true,
    };
    // every reply ends at the window's end; the replies' lengths differ, so the streams reach it in different rounds
    let reqs: Vec<_> = [40usize, 61, 83].iter().map(|&n| request(ids(&mut r, WINDOW - n), n)).collect();
    let run = |pool: bool, graphs: bool, reqs: &[gb_engine::Request]| {
        let mut b = backend_over(&cfg, &w, Some(&mw), MAX_ROWS, pool);
        if graphs {
            b = b.with_graphs().unwrap();
        }
        let mut e = engine_from(&cfg, b, true, Known::default());
        let outs = super::super::churn::serve(&mut e, reqs, |_| ());
        assert_eq!(e.backend.recorded, Vec::<String>::new(), "pool {pool}, graphs {graphs}");
        (outs.into_iter().map(|o| (o.tokens, o.finish)).collect::<Vec<_>>(), e.backend.fused_stats())
    };
    for reqs in [&reqs[..1], &reqs[..]] {
        let (want, _) = run(false, false, reqs);
        assert!(want.iter().zip(reqs).all(|(o, q)| o.0.len() == q.max_new), "every reply runs to its window's end");
        for pool in [false, true] {
            let (got, fused) = run(pool, true, reqs);
            assert_eq!(got, want, "pool {pool}, {} streams", reqs.len());
            assert!(fused.served > 0 && fused.shape > 0, "fused steps, and rounds too near the end for one: {fused:?}");
        }
    }
}

/// The fused speculative steps serve what the phase-one graphed calls and the eager calls serve: the same drafts and rows round
/// by round, the same tokens, and the same committed state, through trimmed windows, a round that verifies another set of
/// streams, another call between drafting and the step, and a release with a commit recorded. The round that verifies only one
/// stream after both drafted leaves the second stream's books as its commit left them: the fused backend drafts for it in the next
/// round, where the phase-one round has nothing to draft from (it counts one unmatched ask) and the engine falls back to the
/// stream's own drafter; drafts never change a token, so the rounds after it compare tokens and state.
#[test]
fn fused_steps_serve_what_phase_one_and_eager_calls_serve() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_680d);
    let mw = mtp_weights(&mut r, &cfg);
    let prompts = [ids(&mut r, 140), ids(&mut r, 2300), ids(&mut r, 60)];
    let make = |graphs: bool, fused: bool| {
        // the eager reference keeps its pages in slots; the graphed runs are over the pool when the test is
        let mut b = backend_over(&cfg, &w, Some(&mw), MAX_ROWS, graphs && pooled());
        if graphs {
            b = b.with_graphs().unwrap();
            b.set_fused_steps(fused).unwrap();
        }
        b
    };
    let (mut e, mut p1, mut fz) = (make(false, false), make(true, false), make(true, true));
    let eager = fused_script(&mut e, &prompts);
    let phase_one = fused_script(&mut p1, &prompts);
    let fused = fused_script(&mut fz, &prompts);
    let s = fz.fused_stats();
    eprintln!("fused steps: {s:?}; drafter {:?}; graphs {:?}", fused.stats, fz.graph_counters());
    for (name, run) in [("phase one", &phase_one), ("fused", &fused)] {
        assert_eq!(run.tokens, eager.tokens, "{name}: tokens");
        assert!(run.state == eager.state, "{name}: the committed state differs");
        assert_eq!(run.drafts[..7], eager.drafts[..7], "{name}: drafts through the round that verifies one stream");
        assert_eq!(run.rows[..7], eager.rows[..7], "{name}: rows through the round that verifies one stream");
    }
    assert_eq!(phase_one.drafts, eager.drafts, "phase one: every draft");
    assert_eq!(phase_one.rows, eager.rows, "phase one: every row");
    assert_eq!((eager.stats.unmatched, phase_one.stats.unmatched, fused.stats.unmatched), (1, 1, 0));
    assert!(s.rounds >= 4 && s.served >= 2 && s.discarded >= 2 && s.widened >= 1 && s.phase_one >= 1, "{s:?}");
    let gb_engine::GraphTelemetry::Counted(c) = fz.graph_counters() else { panic!("no graph counters") };
    assert_eq!((c.draft_replays + c.draft_captures, c.draft_eager), (s.rounds, s.phase_one), "{c:?}");
    assert_eq!(s.settled + s.other_streams + s.shape + s.books, s.phase_one, "every phase-one round has its reason: {s:?}");
}

/// `reqs` through the engine with more requests than slots, as a server's queue drives it: each request is admitted
/// (`submit_deferred`, its prompt sliced between rounds) as soon as the engine has room, while the others decode; request `cancel.0`
/// is cancelled before round `cancel.1`. Every request's output, in `reqs` order.
fn drive(
    e: &mut gb_engine::Engine<NemoChonkBackend<'_>>,
    reqs: &[gb_engine::Request],
    cancel: Option<(usize, usize)>,
) -> Vec<gb_engine::Output> {
    let mut ids: Vec<Option<u64>> = vec![None; reqs.len()];
    let (mut next, mut outs) = (0, Vec::new());
    for round in 0.. {
        while next < reqs.len() {
            match e.submit_deferred(reqs[next].clone()) {
                Ok(id) => {
                    ids[next] = Some(id);
                    next += 1;
                }
                Err(gb_engine::SubmitError::Admit(_)) => break,
                Err(err) => panic!("request {next}: {err:?}"),
            }
        }
        if let Some((k, at)) = cancel {
            if round == at {
                // (a stream that already finished is not running: the cancel is then a no-op)
                e.cancel(ids[k].expect("admitted by then"));
            }
        }
        e.step().unwrap();
        outs.extend(e.take_outputs());
        if next == reqs.len() && outs.len() == reqs.len() {
            break;
        }
        assert!(round < 20_000, "the engine stopped making progress");
    }
    outs.sort_by_key(|o| ids.iter().position(|&i| i == Some(o.id)));
    outs
}

/// Through the engine, the fused steps serve what the eager calls serve, around every event that reads a stream between rounds:
/// greedy and sampled streams, a stop token found in a window's accepted rows, `max_new` reached mid-window, more requests than
/// slots (each admitted while the others decode), prompts that share a prefix past 2,048 (snapshots taken and restored while others
/// decode), a cancel mid-decode, and a shutdown with streams in flight (`abort_all`, then `quiesce`).
#[test]
fn fused_steps_through_the_engine_serve_what_eager_steps_serve() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_680e);
    let mw = mtp_weights(&mut r, &cfg);
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let sampled = gb_sampling::Sampling { seed: 5, temperature: 0.8, top_k: 20, top_p: 0.95, min_p: 0.0 };
    let req = |prompt: Vec<u32>, sampling, max_new, stop: Vec<u32>| gb_engine::Request {
        prompt,
        sampling,
        max_new,
        stop,
        draft: true,
        images: vec![],
        cache: true,
    };
    let doc = ids(&mut r, 2100);
    let with = |tail: Vec<u32>| -> Vec<u32> { doc.iter().copied().chain(tail).collect() };
    let mut reqs = vec![
        req(with(ids(&mut r, 30)), greedy, 40, vec![]),
        req(ids(&mut r, 50), sampled, 30, vec![]),
        req(ids(&mut r, 90), greedy, 37, vec![]),
        req(ids(&mut r, 12), greedy, 7, vec![]),
        req(ids(&mut r, 45), greedy, 26, vec![]),
        req(ids(&mut r, 300), sampled, 18, vec![]),
    ];
    // a second wave, after the first finished: the first stream's prompt again (restored from its snapshot past 2,048 while the
    // other decodes) and a prompt that shares its 2,100-token prefix
    let again = vec![req(reqs[0].prompt.clone(), sampled, 26, vec![]), req(with(ids(&mut r, 9)), greedy, 21, vec![])];
    let make = |graphs: bool| engine_with(&cfg, &w, Some(&mw), true, true, graphs, Known::default());
    // a stop token the third stream meets mid-decode: its eager run's 12th token
    let full = {
        let mut e = make(false);
        let mut o = drive(&mut e, &reqs, None);
        o.extend(drive(&mut e, &again, None));
        o
    };
    reqs[2].stop = vec![full[2].tokens[11]];
    let tail = vec![req(ids(&mut r, 70), greedy, 60, vec![]), req(with(ids(&mut r, 8)), sampled, 60, vec![])];
    let run = |e: &mut gb_engine::Engine<NemoChonkBackend<'_>>| {
        // the second stream cancelled before round 8
        let mut outs = drive(e, &reqs, Some((1, 8)));
        outs.extend(drive(e, &again, None));
        // a shutdown with two streams in flight
        for q in &tail {
            e.submit_deferred(q.clone()).unwrap();
        }
        for _ in 0..6 {
            e.step().unwrap();
        }
        let aborted = e.abort_all();
        e.backend.quiesce().unwrap();
        assert!(e.backend.take_error().is_none());
        (outs, aborted)
    };
    let (mut eager, mut fused) = (make(false), make(true));
    let (e_outs, e_aborted) = run(&mut eager);
    let (f_outs, f_aborted) = run(&mut fused);
    let s = fused.backend.fused_stats();
    eprintln!("fused engine: {s:?}; {:?}", fused.backend.graph_counters());
    assert_eq!(e_aborted, f_aborted);
    for (k, (e, f)) in e_outs.iter().zip(&f_outs).enumerate() {
        if k == 1 {
            // cancelled: what each run had generated by then is its own; both are the stream's tokens so far
            assert!(full[1].tokens.starts_with(&e.tokens) && full[1].tokens.starts_with(&f.tokens), "the cancelled stream");
            continue;
        }
        assert_eq!(f.tokens, e.tokens, "stream {k}: fused == eager");
        assert_eq!((f.stopped, f.finish, f.cached_tokens), (e.stopped, e.finish, e.cached_tokens), "stream {k}");
        if k != 2 {
            assert_eq!(e.tokens, full[k].tokens, "stream {k}: == the run with no cancel and no stop");
        }
    }
    assert!(e_outs[2].stopped && e_outs[2].tokens.len() <= 12, "the stop token ended the third stream");
    assert!(
        e_outs[reqs.len()].cached_tokens >= 2048,
        "the repeated prompt's hit past 2,048: {}",
        e_outs[reqs.len()].cached_tokens
    );
    assert!(s.rounds > 0 && s.served > 0, "the engine's rounds ran fused: {s:?}");
    assert_eq!(s.settled + s.other_streams + s.shape + s.books, s.phase_one, "every phase-one round has its reason: {s:?}");
}

/// Prompt slices of up to 1,024 and 4,096 rows (the forward's call rows) serve what 128-row slices serve: the prompt's last row and
/// the decoded rows (`run_cut`), the snapshots at cuts inside a slice and the hits that resume from them, and the MTP block fed every
/// prompt row's hidden row from the long slices (each round's drafts, every bit, and the tokens), past the 2,048-key selection.
#[test]
fn prompt_slices_of_up_to_4096_rows_serve_what_128_row_slices_serve() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    use super::super::forward::PREFILL_MAX_ROWS;
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_680e);
    let mw = mtp_weights(&mut r, &cfg);
    let prompt = ids(&mut r, 3000);
    let cuts = [700, 2100, 2999];
    let make = |rows: usize| cached(backend_over(&cfg, &w, Some(&mw), rows, pooled()), 5, 4, 64);
    let serve = |b: &mut NemoChonkBackend| {
        let (cold, caps) = run_cut(b, 0, &prompt, 0, &cuts, 0);
        let first = cold[0].0[0];
        let (tokens, drafts) = drafted_decode(b, 0, &prompt, first, 24);
        let mut hits = Vec::new();
        for c in &caps {
            b.prefix_restore(1, &c.handle, c.len).unwrap();
            hits.push(run_cut(b, 1, &prompt, c.len, &[], 4).0);
        }
        for c in caps {
            b.prefix_release(c.handle);
        }
        assert!(b.take_error().is_none());
        let s = b.drafter_stats().unwrap();
        (cold, tokens, drafts, hits, (s.fed_rows, s.unmatched))
    };
    let mut want_b = make(MAX_ROWS);
    let want = serve(&mut want_b);
    assert!(want.2.iter().all(|(d, _)| !d.is_empty()), "the block drafted every round");
    for rows in [1024, PREFILL_MAX_ROWS] {
        let mut b = make(rows);
        assert_eq!(b.slice_rows(), rows);
        let got = serve(&mut b);
        assert_eq!(got.0, want.0, "{rows}-row slices: the prompt's last row");
        assert_eq!(got.1, want.1, "{rows}-row slices: drafted tokens");
        assert_eq!(got.2, want.2, "{rows}-row slices: the block's drafts");
        assert_eq!(got.3, want.3, "{rows}-row slices: hits at {cuts:?}");
        assert_eq!(got.4, want.4, "{rows}-row slices: rows fed to the block");
    }
}

/// Every field of a readout's records as bits (NaN included), for an exact comparison.
fn record_bits(r: &gb_engine::score::RowRecords) -> (usize, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let b = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    (r.k, b(&r.lse), b(&r.chosen), r.top_ids.clone(), b(&r.top_logits))
}

/// The host reduction of a readout's rows is the engine's own (`RowRecords::from_rows`) bit for bit: ties among the top
/// entries, a NaN, `+inf`, a row of `-inf`, the last row with no next token, and rows split over calls.
#[test]
fn readout_records_are_the_engines_reduction() {
    let (rows, vocab) = (9, 1000);
    let mut r = Rng(0x5c0e);
    let mut logits: Vec<Vec<f32>> =
        (0..rows).map(|_| (0..vocab).map(|_| ((r.next() % 64) as f32 - 40.0) * 0.25).collect()).collect();
    logits[2][17] = f32::NAN;
    logits[3][900] = f32::INFINITY;
    logits[4].iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
    let prompt: Vec<u32> = (0..rows).map(|_| (r.next() % vocab as u64) as u32).collect();
    let want = gb_engine::score::RowRecords::from_rows(&logits, &prompt);
    let mut got = gb_engine::score::RowRecords::new(want.k);
    for (a, b) in [(0, 4), (4, 5), (5, rows)] {
        let flat: Vec<f32> = logits[a..b].iter().flatten().copied().collect();
        let chosen: Vec<Option<u32>> = (a..b).map(|i| prompt.get(i + 1).copied()).collect();
        push_row_records(&mut got, &flat, vocab, &chosen);
    }
    assert_eq!(want.k, gb_engine::score::RECORD_TOP);
    assert_eq!(record_bits(&got), record_bits(&want));
}

/// The `prompt_logprobs` readout through the engine (graphs, the MTP drafter and the prefix cache on, as served): each prompt's
/// records equal the engine's reduction of the forward's own rows for it (run in other chunks: rows do not depend on them), for
/// prompts of one call and of several, two at a time; and a reply generated in the same engine after them equals a fresh
/// engine's.
#[test]
fn the_prompt_readout_is_the_forwards_rows() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x5c0f);
    let mw = mtp_weights(&mut r, &cfg);
    let prompts = [ids(&mut r, 300), ids(&mut r, 97), ids(&mut r, 2)];
    // the forward's rows of each prompt, in calls of 37 rows
    let mut f = Forward::new(&cfg, &w, SLOTS, WINDOW).unwrap();
    let st = Stream::new().unwrap();
    let want: Vec<_> = prompts
        .iter()
        .map(|p| {
            f.reset_slot(&st, 0).unwrap();
            let mut rows = Vec::new();
            for part in p.chunks(37) {
                f.advance(&st, part, &[part.len()], &[0]).unwrap();
                st.sync().unwrap();
                let mut l = vec![0f32; part.len() * VOCAB];
                f.logits().download_range(0, &mut l).unwrap();
                rows.extend(l.chunks(VOCAB).map(<[f32]>::to_vec));
            }
            gb_engine::score::RowRecords::from_rows(&rows, p)
        })
        .collect();
    drop(f);
    let reply = gb_engine::Request {
        prompt: ids(&mut r, 150),
        sampling: gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() },
        max_new: 24,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: true,
    };
    let fresh = {
        let mut e = engine_with(&cfg, &w, Some(&mw), true, true, true, Known::default());
        e.submit(reply.clone()).unwrap();
        e.run().unwrap();
        e.take_outputs().remove(0).tokens
    };
    let mut e = engine_with(&cfg, &w, Some(&mw), true, true, true, Known::default());
    assert!(e.score_rows_supported());
    let score = |p: &Vec<u32>| gb_engine::score::ScoreRequest { prompt: p.clone(), cache: true, all_rows: true };
    let mut ids_of = Vec::new();
    for pair in [&prompts[..2], &prompts[2..]] {
        for p in pair {
            ids_of.push(e.score_submit(score(p)).unwrap());
        }
        e.run().unwrap();
    }
    let mut scored = e.take_scores();
    scored.sort_by_key(|(id, _)| ids_of.iter().position(|i| i == id));
    assert_eq!(scored.len(), prompts.len());
    for (k, ((_, s), want)) in scored.iter().zip(&want).enumerate() {
        let got = s.records.as_ref().expect("the readout's records");
        assert_eq!(got.rows(), prompts[k].len(), "prompt {k}: a record a row");
        assert_eq!(record_bits(got), record_bits(want), "prompt {k}: records == the forward's rows");
    }
    e.submit(reply).unwrap();
    e.run().unwrap();
    assert_eq!(e.take_outputs().remove(0).tokens, fresh, "a reply after the readouts == a fresh engine's");
    assert!(e.backend.take_error().is_none());
}

/// The drafter's host path reads back only a call's own rows (one vocab row at a time for the head): each row of a long call,
/// across a partial last call, gets the bits it gets alone.
#[test]
fn the_drafters_host_reads_give_each_row_its_own_bits() {
    use super::super::mtp::MtpOps;
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_6811);
    let mw = mtp_weights(&mut r, &cfg);
    let mut d = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, 1, WINDOW).unwrap();
    let n = 2 * MAX_ROWS + 37;
    let toks = ids(&mut r, n);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let x = d.embed_norm(&toks);
    assert_eq!(x.len(), n * dim());
    let picks = d.head(&x);
    let cat: Vec<f32> = x.chunks(dim()).flat_map(|row| row.iter().chain(row.iter()).copied()).collect();
    let lin = d.mtp_linear(&cat);
    assert_eq!((picks.len(), lin.len()), (n, n * dim()));
    for i in [0, 1, MAX_ROWS - 1, MAX_ROWS, MAX_ROWS + 5, 2 * MAX_ROWS, n - 1] {
        let one = d.embed_norm(&toks[i..i + 1]);
        assert_eq!(bits(&one), bits(&x[i * dim()..(i + 1) * dim()]), "row {i}: embed + norm");
        let p = d.head(&one);
        assert_eq!((p[0].0, p[0].1.to_bits()), (picks[i].0, picks[i].1.to_bits()), "row {i}: head pick and margin");
        assert_eq!(
            bits(&d.mtp_linear(&cat[i * 2 * dim()..(i + 1) * 2 * dim()])),
            bits(&lin[i * dim()..(i + 1) * dim()]),
            "row {i}: linear"
        );
    }
}

/// `cached_tokens` a turn of the baseline gate's tool loop reads under `policy`: the prompt lengths measured on e55, every turn's
/// prompt extending the one before; the hit is the longest stored entry under the prompt, the cuts are the engine's plan.
fn tool_loop_hits(policy: &gb_sched::prefix::CutPolicy) -> Vec<usize> {
    use gb_sched::prefix::{plan_cuts, BLOCK_TOKENS};
    let totals: Vec<usize> = (0..13).map(|t| 114 + 22 * t).collect();
    let mut stored: Vec<usize> = Vec::new();
    let mut hits = Vec::new();
    let mut prev = 0;
    for &total in &totals {
        let hit = stored.iter().copied().filter(|&c| c < total).max().unwrap_or(0);
        let ghost = prev.min(total) / BLOCK_TOKENS;
        stored.extend(plan_cuts(policy, total, hit, ghost, &|len| stored.contains(&len)));
        hits.push(hit);
        prev = total;
    }
    hits
}

#[test]
fn a_short_tool_loop_hits_the_cache_from_its_second_turn() {
    use super::super::engine::CUT_POLICY;
    // the gate's reading with the interactive figures, reproduced on a GB10, and with the family's
    assert_eq!(
        tool_loop_hits(&gb_sched::prefix::CutPolicy::interactive()),
        [0, 0, 0, 0, 0, 138, 138, 138, 138, 138, 138, 270, 270]
    );
    let hits = tool_loop_hits(&CUT_POLICY);
    assert_eq!(hits, [0, 82, 82, 82, 148, 148, 148, 214, 214, 214, 280, 280, 280]);
    assert!(hits[1..].iter().all(|&h| h > 0) && hits.windows(2).all(|w| w[0] <= w[1]));
    // the boot's config is the family's policy when no override is set
    assert_eq!(crate::serve::prefix_config_from_with(CUT_POLICY, &|_| None).unwrap().policy, CUT_POLICY);
}

/// `--plan`: the window plan runs the boot's slot rule.
#[test]
fn the_plan_window_runs_the_boots_slot_rule_and_bisects_the_largest_window() {
    use super::super::engine::{plan_window, slots_for};
    use crate::error::ModelError;
    // a slot holds 1000 bytes a token and 5000 of state
    let bytes_at = |w: usize| -> Result<u64, ModelError> { Ok(w as u64 * 1000 + 5000) };
    let room = 4 * (8192 * 1000 + 5000) + 999;
    let p = plan_window(8192, 4, false, Some(room), 1 << 20, &bytes_at).unwrap();
    assert_eq!(p.slot_bytes, 8192 * 1000 + 5000);
    assert_eq!(p.slots, Ok(4));
    assert!(p.largest_window.unwrap() >= 8192);
    // five asked do not fit: refused with the boot's own message; auto takes the four that fit
    let e = plan_window(8192, 5, false, Some(room), 1 << 20, &bytes_at).unwrap().slots.unwrap_err();
    assert_eq!(e, slots_for(5, false, room, 8192 * 1000 + 5000).unwrap_err());
    assert_eq!(plan_window(8192, 5, true, Some(room), 1 << 20, &bytes_at).unwrap().slots, Ok(4));
    // the largest window for 5 slots: 5 * (w * 1000 + 5000) <= room
    let l = plan_window(8192, 5, false, Some(room), 1 << 20, &bytes_at).unwrap().largest_window.unwrap();
    assert!(5 * (l as u64 * 1000 + 5000) <= room && 5 * ((l as u64 + 1) * 1000 + 5000) > room, "{l}");
    // capped at the model's context; nothing when one token does not fit; unknown room says so
    assert_eq!(plan_window(10, 1, false, Some(u64::MAX / 2), 4096, &bytes_at).unwrap().largest_window, Some(4096));
    assert_eq!(plan_window(10, 1, false, Some(100), 4096, &bytes_at).unwrap().largest_window, None);
    assert!(plan_window(10, 1, false, None, 4096, &bytes_at).unwrap().slots.is_err());
}

/// `--plan`: the weights a NemoChonk boot loads.
#[test]
fn the_resident_bytes_leave_out_the_vision_tower_and_the_unused_mtp_block() {
    use super::super::engine::resident_tensor_bytes;
    use gb_exl3::checkpoint::{Checkpoint, Entry};
    let mut ck = Checkpoint::default();
    let e = |n: u64| Entry { file: "a".into(), dtype: "BF16".into(), shape: vec![n as usize], offsets: (0, n) };
    for (name, n) in [
        ("tok_embeddings.weight", 1000),
        ("norm.weight", 10),
        ("mtp_norm.weight", 7),
        ("mtp_layers.0.attention_norm.weight", 3),
        ("vision_encoder.ln_pre.weight", 500),
        ("patch_merger.w", 40),
        ("pre_mm_projector_norm.weight", 4),
        ("vision_language_adapter.w", 60),
    ] {
        ck.plain.insert(name.into(), e(n));
    }
    assert_eq!(resident_tensor_bytes(&ck, true), 1020);
    assert_eq!(resident_tensor_bytes(&ck, false), 1010);
}

/// A prompt call feeds the drafter on the device ([`Drafter::feed_call`]): calls of 1, 2, 127 to 129, 300, 700 and 2,048 rows
/// on two slots, in turn, leave the block's cache byte for byte as the host path's push and feed leave it, and the same cursor,
/// waiting token and carried hidden row; more than one waiting row is left to the host path.
#[test]
fn a_prompt_call_feeds_the_drafter_on_the_device_with_the_host_paths_cache() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_6812);
    let mw = mtp_weights(&mut r, &cfg);
    let st = Stream::new().unwrap();
    let mut host = Drafter::new(DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, SLOTS, WINDOW).unwrap(), SLOTS, 3);
    let mut dev = Drafter::new(DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, SLOTS, WINDOW).unwrap(), SLOTS, 3);
    let bf16 = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    for (k, &(slot, n)) in
        [(1, 1), (2, 300), (1, 128), (2, 129), (1, 2), (1, 127), (2, 700), (1, 2048), (2, 1)].iter().enumerate()
    {
        let tokens = ids(&mut r, n);
        let raw: Vec<u16> = (0..n * dim()).map(|_| bf16(r.uniform(-2.0, 2.0))).collect();
        let mut hidden = DevBuf::zeroed(raw.len() * 2).unwrap();
        hidden.upload(&raw).unwrap();
        host.push(slot, &tokens, &widen_bf16(&raw));
        host.feed(slot, 2);
        assert!(dev.feed_call(&st, slot, &tokens, &hidden, None).unwrap(), "call {k}: fed on the device");
        st.sync().unwrap();
        let what = format!("call {k} ({n} rows, slot {slot})");
        assert_eq!(dev.cursors[slot].done, host.cursors[slot].done, "{what}: cursor");
        assert_eq!(dev.tokens[slot], host.tokens[slot], "{what}: waiting token");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert_eq!(bits(&dev.pending[slot]), bits(&host.pending[slot]), "{what}: carried row");
        assert!(dev.mtp.cache_bytes().unwrap() == host.mtp.cache_bytes().unwrap(), "{what}: the block's cache");
        assert_eq!(dev.stats.fed_rows, host.stats.fed_rows, "{what}: rows fed");
    }
    // two rows waiting on the host: the call is left to the host path, untouched
    let (slot, t) = (3, ids(&mut r, 2));
    dev.push(slot, &t, &vec![0.5; 2 * dim()]);
    let before = dev.mtp.cache_bytes().unwrap();
    let hidden = DevBuf::zeroed(4 * dim() * 2).unwrap();
    assert!(!dev.feed_call(&st, slot, &ids(&mut r, 4), &hidden, None).unwrap());
    assert!(dev.mtp.cache_bytes().unwrap() == before && dev.tokens[slot] == t && dev.cursors[slot].done == 0);
}

/// The served MTP drafter against the teacher's MTP steps (a measurement, run by hand): `NEMOCHONK_MTP_PACK` (a pack with the
/// block), `NEMOCHONK_MTP_TEACHER` (the teacher's `mtp-steps-fp8` folder: `hidden.f32` `[tokens][dim]`, `step{1,2,3}/`
/// `logits.f32` `[positions][vocab]` and `meta.json`), `NEMOCHONK_MTP_TABLE` (where the summary JSON goes). The device drafter
/// is fed the teacher's hidden rows (rounded to BF16, as the trunk hands them over) and the row's tokens, one position a round,
/// and drafts depth k; its depth-k head logits are compared with the teacher's step k: KL(teacher || drafter) in f64 over the
/// whole vocabulary, top-1 agreement, and top-1 accuracy of each against the token k+1 on. Steps 2 and 3 run on each one's own
/// picks, as served; they are also reported on the positions where every earlier pick agreed. Where a step's `logits.f32` is
/// absent the KL is left out and the rest is reported from `meta.json`. `digest` hashes the drafter's head logits of every
/// position (FNV-1a over the f32 bits), so two builds whose digests match drafted the same bits and share one measured table.
#[test]
#[ignore]
fn the_served_drafter_against_the_teachers_steps() {
    let (Some(pack_dir), Some(tdir)) = (std::env::var_os("NEMOCHONK_MTP_PACK"), std::env::var_os("NEMOCHONK_MTP_TEACHER")) else {
        eprintln!("NEMOCHONK_MTP_PACK and NEMOCHONK_MTP_TEACHER are not set: not run");
        return;
    };
    use super::super::config::NemoChonkConfig;
    use super::super::mtp_device::DeviceJob;
    use super::super::weights::{MtpWeights, NemoChonkWeights};
    use crate::loadctx::LoadCtx;
    use crate::pack::Pack;
    use std::io::{Read, Seek, SeekFrom};
    let (pack_dir, tdir) = (std::path::PathBuf::from(pack_dir), std::path::PathBuf::from(tdir));
    let cfg = NemoChonkConfig::from_dir(&pack_dir).unwrap();
    let pack = Pack::open(&pack_dir).unwrap();
    let mut ctx = LoadCtx::from_env();
    let w = NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
    let mw = MtpWeights::load(&mut ctx, &pack, &cfg).unwrap().expect("a pack with the MTP block");
    ctx.finish().unwrap();
    let vocab = w.head.n;
    let meta = |k: usize| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(tdir.join(format!("step{k}/meta.json"))).unwrap()).unwrap()
    };
    let m1 = meta(1);
    let ints = |v: &serde_json::Value, key: &str| -> Vec<i64> {
        v[key].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
    };
    let (source, fed) = (ints(&m1, "source"), ints(&m1, "fed"));
    assert_eq!(m1["vocab"].as_u64().unwrap() as usize, vocab);
    let n = source.len();
    // rows: runs of consecutive sources; draft position d of a row at local P reads hidden[source[d]] and the token at P + 1
    let mut rows: Vec<(usize, usize)> = Vec::new(); // (first draft index, drafts)
    for d in 0..n {
        if d == 0 || source[d] != source[d - 1] + 1 {
            rows.push((d, 0));
        }
        rows.last_mut().unwrap().1 += 1;
    }
    let hidden_all: Vec<f32> = {
        let b = std::fs::read(tdir.join("hidden.f32")).unwrap();
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let bf16 = |x: f32| -> u16 {
        let b = x.to_bits();
        if x.is_nan() {
            return ((b >> 16) | 0x40) as u16;
        }
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    };
    let st = Stream::new().unwrap();
    let window = rows.iter().map(|r| r.1 + 1).max().unwrap() + 8;
    let mut picks_by_step: Vec<Vec<u32>> = Vec::new();
    let teacher_picks: Vec<Vec<i64>> = (1..=3).map(|k| ints(&meta(k), "picks")).collect();
    let mut summary = serde_json::Map::new();
    for k in 1..=3usize {
        let mk = meta(k);
        let (t_picks, targets) = (&teacher_picks[k - 1], ints(&mk, "targets"));
        let mut logits_file = std::fs::File::open(tdir.join(format!("step{k}/logits.f32"))).ok();
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        let mut d = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, rows.len(), window).unwrap();
        let mut cursors = vec![MtpCursor::default(); rows.len()];
        let (mut kl_sum, mut kl_n, mut agree, mut ours_hit, mut teach_hit, mut scored) =
            (0f64, 0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut c_kl, mut c_n, mut c_agree) = (0f64, 0usize, 0usize);
        let mut picks = vec![0u32; n];
        let mut trow = vec![0u8; vocab * 4];
        for (slot, &(first, len)) in rows.iter().enumerate() {
            let g0 = source[first] as usize;
            // the row's tokens: position 0 is never read by the block; P + 1 is the token step one is fed at P
            let mut tokens = vec![0u32; len + 1];
            for p in 0..len {
                tokens[p + 1] = fed[first + p] as u32;
            }
            let h: Vec<u16> = hidden_all[g0 * cfg.geom.dim..(g0 + len) * cfg.geom.dim].iter().map(|&x| bf16(x)).collect();
            let hidden = DevBuf::from_slice(&h).unwrap();
            for p in 0..len {
                let di = first + p;
                let job = DeviceJob { slot, tokens: &tokens[..p + 2], hidden_rows: &[p], depth: k };
                d.round(&st, &mut cursors, &[job], &hidden).unwrap();
                st.sync().unwrap();
                let ours = d.head_logits(1).unwrap();
                digest = ours.iter().fold(digest, |h, v| {
                    v.to_bits().to_le_bytes().iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
                });
                let kl: f64 = match logits_file.as_mut() {
                    None => f64::NAN,
                    Some(file) => {
                        file.seek(SeekFrom::Start((di * vocab * 4) as u64)).unwrap();
                        file.read_exact(&mut trow).unwrap();
                        let teach: Vec<f32> =
                            trow.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                        let lse = |r: &[f32]| {
                            let m = r.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v as f64));
                            m + r.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
                        };
                        let (lt, lo) = (lse(&teach), lse(&ours));
                        teach
                            .iter()
                            .zip(&ours)
                            .map(|(&t, &o)| {
                                let lpt = t as f64 - lt;
                                lpt.exp() * (lpt - (o as f64 - lo))
                            })
                            .sum()
                    }
                };
                let pick = host_top(&ours, 1).ids[0];
                picks[di] = pick;
                kl_sum += kl;
                kl_n += 1;
                let same = pick as i64 == t_picks[di];
                agree += same as usize;
                if targets[di] >= 0 {
                    scored += 1;
                    ours_hit += (pick as i64 == targets[di]) as usize;
                    teach_hit += (t_picks[di] == targets[di]) as usize;
                }
                // the positions where every earlier pick agreed (the two chains read the same inputs)
                let prior_same = (1..k).all(|j| picks_by_step[j - 1][di] as i64 == teacher_picks[j - 1][di]);
                if prior_same {
                    c_kl += kl;
                    c_n += 1;
                    c_agree += same as usize;
                }
            }
        }
        picks_by_step.push(picks);
        let line = serde_json::json!({
            "positions": kl_n, "mean_kl": kl_sum / kl_n as f64, "top1_agree": agree as f64 / kl_n as f64,
            "drafter_top1_acc": ours_hit as f64 / scored as f64, "teacher_top1_acc": teach_hit as f64 / scored as f64,
            "scored": scored, "same_prefix_positions": c_n, "same_prefix_mean_kl": c_kl / c_n.max(1) as f64,
            "same_prefix_top1_agree": c_agree as f64 / c_n.max(1) as f64,
            "digest": format!("{digest:016x}"),
        });
        eprintln!("mtp step {k}: {line}");
        summary.insert(format!("step{k}"), line);
    }
    if let Some(out) = std::env::var_os("NEMOCHONK_MTP_TABLE") {
        std::fs::write(out, serde_json::to_vec_pretty(&serde_json::Value::Object(summary)).unwrap()).unwrap();
    }
}

use crate::families::nemochonk::forward::tests::also_on_flash;
also_on_flash! {
    the_harness_contracts_hold_on_the_synthetic_trunk,
    the_mtp_drafter_through_the_engine_is_exact_and_fed_in_step,
    a_restored_stream_drafts_with_the_block_as_a_cold_one,
    cached_replies_through_the_engine_equal_cold_replies,
    fused_steps_through_the_engine_serve_what_eager_steps_serve,
    prompt_slices_of_up_to_4096_rows_serve_what_128_row_slices_serve,
    a_prompt_call_feeds_the_drafter_on_the_device_with_the_host_paths_cache,
    a_reply_to_the_last_row_of_its_window_is_drafted_without_an_error,
}

use crate::families::nemochonk::forward::tests::also_on_bf16_rows;
also_on_bf16_rows! {
    the_mtp_drafter_through_the_engine_is_exact_and_fed_in_step,
    a_restored_stream_drafts_with_the_block_as_a_cold_one,
    a_prompt_call_feeds_the_drafter_on_the_device_with_the_host_paths_cache,
}

use crate::families::nemochonk::forward::tests::also_in_the_pool;
also_in_the_pool! {
    the_harness_contracts_hold_on_the_synthetic_trunk,
    the_mtp_drafter_follows_windows_that_keep_any_number_of_rows,
    a_prefix_cache_hit_continues_as_the_cold_prompt,
    a_restored_stream_drafts_with_the_block_as_a_cold_one,
    cached_replies_through_the_engine_equal_cold_replies,
    graphed_steps_serve_what_eager_steps_serve,
    fused_steps_serve_what_phase_one_and_eager_calls_serve,
    fused_steps_through_the_engine_serve_what_eager_steps_serve,
    prompt_slices_of_up_to_4096_rows_serve_what_128_row_slices_serve,
}

#[path = "pool.rs"]
mod pool;

#[path = "images.rs"]
mod images;
