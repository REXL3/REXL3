//! Tests of the page pool (`super::super::super::pool`, `--prefix-cache pool`) through the backend and the engine: every comparison is
//! with a backend whose slots own their pages and that keeps no cache. A child module of the backend's tests, for their helpers.

use super::super::super::forward::PREFILL_MAX_ROWS;
use super::super::super::weights::MtpWeights;
use super::*;
use crate::families::nemochonk::churn::{same_as_uncached, serve, Churn, Served};
use crate::families::nemochonk::memory;
use std::collections::BTreeSet;

type Cfg = super::super::super::config::NemoChonkConfig;
type Weights = super::super::super::weights::NemoChonkWeights;

/// No cache, every slot owning its pages.
fn whole<'w>(cfg: &Cfg, w: &'w Weights, mtp: Option<&'w MtpWeights>) -> NemoChonkBackend<'w> {
    backend_over(cfg, w, mtp, MAX_ROWS, false)
}

/// The pool-page cache with `snapshots` snapshot slots.
fn pooled_cache<'w>(cfg: &Cfg, w: &'w Weights, mtp: Option<&'w MtpWeights>, snapshots: usize) -> NemoChonkBackend<'w> {
    cached(backend_over(cfg, w, mtp, MAX_ROWS, true), 5, snapshots, 0)
}

fn free(b: &NemoChonkBackend) -> usize {
    b.prefix_pool_room().expect("a pool").free_pages
}

/// The pages the slots hold, each once.
fn held(b: &NemoChonkBackend) -> usize {
    (0..b.slots).flat_map(|s| page_ids(&b.f, s)).collect::<BTreeSet<_>>().len()
}

/// One round of a stream: its drafts with the bits of their margins, and the bits of every row it kept.
type Round = (Drafts, Vec<Bits>);

/// `rounds` rounds of the streams `(slot, text)` together: the block's drafts, one verify step over every stream, greedy acceptance and
/// the commits. What each stream saw by round; the texts grow by what was kept.
fn decode_together(b: &mut NemoChonkBackend, streams: &mut [(usize, Vec<u32>)], rounds: usize) -> Vec<Vec<Round>> {
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let mut seen = vec![Vec::new(); streams.len()];
    for _ in 0..rounds {
        let asks: Vec<ProposeRequest> =
            streams.iter().map(|(slot, t)| ProposeRequest { slot: *slot, tokens: t, sampling: &greedy, max: 3 }).collect();
        let p = b.draft_batch(&asks);
        assert!(b.take_error().is_none());
        drop(asks);
        let mut reqs = Vec::new();
        for (i, (slot, t)) in streams.iter().enumerate() {
            let d =
                p[i].as_ref().map_or((vec![], vec![]), |p| (p.tokens.clone(), p.margin.iter().map(|m| m.to_bits()).collect()));
            let tokens: Vec<u32> = t.last().copied().into_iter().chain(d.0.iter().copied()).collect();
            reqs.push(RowRequest { slot: *slot, tokens, first_position: t.len() as u64 - 1 });
            seen[i].push((d, Vec::new()));
        }
        let out = b.step(&reqs, COUNT);
        assert!(b.take_error().is_none());
        let mut keeps = Vec::new();
        for (((slot, t), (q, rows)), seen) in streams.iter_mut().zip(reqs.iter().zip(&out)).zip(&mut seen) {
            let mut keep = 0;
            loop {
                let next = rows[keep].ids[0];
                keep += 1;
                t.push(next);
                if q.tokens.get(keep) != Some(&next) {
                    break;
                }
            }
            seen.last_mut().expect("a round").1 = rows[..keep].iter().map(bits).collect();
            keeps.push((*slot, keep));
        }
        assert!(b.commit_many(&keeps).iter().all(Option::is_none));
        assert!(b.take_error().is_none());
    }
    seen
}

/// `text` from `done` in `slot`: the last row's bits, and the text with its greedy token.
fn finish_prompt(b: &mut NemoChonkBackend, slot: usize, text: &[u32], done: usize) -> (Bits, Vec<u32>) {
    let row = run_cut(b, slot, text, done, &[], 0).0.remove(0);
    let next = row.0[0];
    (row, text.iter().copied().chain([next]).collect())
}

/// Cached equals cold, bit for bit, at cuts on a page boundary, inside a page, at the first token and past the 2,048-key selection, with
/// the drafter and without it: the prompt's last row, the committed state, the tokens, and every draft and its margin. The pool shares
/// every page below the first position the restored stream writes and copies one page at most.
#[test]
fn a_hit_from_the_pool_is_the_cold_prompt_bit_for_bit() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7001);
    let mw = mtp_weights(&mut r, &cfg);
    let p = ids(&mut r, 2600);
    let cuts = [1usize, 256, 300, 512, 2100, 2304, 2599];
    for mtp in [None, Some(&mw)] {
        let mut cold_b = whole(&cfg, &w, mtp);
        let (cold_row, text) = finish_prompt(&mut cold_b, 0, &p, 0);
        let cold_state = committed_bytes(&cold_b, 0);
        let mut cold = [(0, text)];
        let cold_drafts = decode_together(&mut cold_b, &mut cold, 8);

        let mut b = pooled_cache(&cfg, &w, mtp, 8);
        let (rows, caps) = run_cut(&mut b, 0, &p, 0, &cuts, 0);
        assert_eq!(rows[0], cold_row, "cuts move no bit");
        assert_eq!(caps.iter().map(|c| c.len).collect::<Vec<_>>(), cuts);
        assert_eq!(free(&b), POOL_PAGES - 11, "seven captures take no page: they share the slot's");
        for c in &caps {
            let before = free(&b);
            b.prefix_restore(1, &c.handle, c.len).unwrap();
            // the block's row of the cut's last token is written by whoever goes on, so its page is not shared
            let shared = if mtp.is_some() { (c.len - 1) / 256 } else { c.len / 256 };
            let copied = c.len.div_ceil(256) - shared;
            assert!(copied <= 1);
            let now = page_ids(&b.f, 1);
            assert_eq!(now.len(), c.handle.pages.len());
            for (i, (&mine, &theirs)) in now.iter().zip(&c.handle.pages).enumerate() {
                assert_eq!(mine == theirs as usize, i < shared, "cut {}: page {i}", c.len);
            }
            assert_eq!(free(&b), before - copied, "cut {}", c.len);
            let (row, text) = finish_prompt(&mut b, 1, &p, c.len);
            assert_eq!(row, cold_row, "a hit at {} tokens", c.len);
            assert!(committed_bytes(&b, 1) == cold_state, "a hit at {} tokens: the committed state", c.len);
            let mut hit = [(1, text)];
            let drafts = decode_together(&mut b, &mut hit, 8);
            assert_eq!(hit[0].1, cold[0].1, "a hit at {} tokens: the tokens", c.len);
            assert_eq!(drafts, cold_drafts, "a hit at {} tokens: the drafts, their margins and every kept row", c.len);
            assert_eq!(drafts[0].iter().all(|r| !r.0 .0.is_empty()), mtp.is_some());
            b.release(1);
            assert_eq!(free(&b), before, "the released slot gives back what it took");
        }
        // the donor too ran on as if nobody had looked
        let mut donor = [(0, p.iter().copied().chain([cold_row.0[0]]).collect::<Vec<_>>())];
        assert_eq!(decode_together(&mut b, &mut donor, 8), cold_drafts);
        assert_eq!(donor[0].1, cold[0].1);
        for c in caps {
            b.prefix_release(c.handle);
        }
        b.release(0);
        assert_eq!((free(&b), b.prefix_free_snapshots()), (POOL_PAGES, 8));
        assert!(b.take_error().is_none());
    }
}

/// Two live slots restored from one entry, and its donor, each go on with other tokens, decoding together: each is its own cold run,
/// tokens and drafts, at a cut on a page boundary (where the trunk has filled the page and the block has not) and inside a page. After
/// the entry is evicted a third stream still finds nothing changed.
#[test]
fn streams_from_one_entry_diverge_without_touching_each_other() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7002);
    let mw = mtp_weights(&mut r, &cfg);
    let p = ids(&mut r, 700);
    for cut in [512usize, 700] {
        // tails that differ from their first token on: the token the block's row `cut - 1` reads
        let texts: Vec<Vec<u32>> = [1usize, 1, 30]
            .iter()
            .enumerate()
            .map(|(i, &n)| p[..cut].iter().copied().chain([7 + i as u32]).chain(ids(&mut r, n - 1)).collect())
            .collect();
        let cold: Vec<(Bits, Vec<u32>, Vec<Round>)> = texts
            .iter()
            .map(|t| {
                let mut b = whole(&cfg, &w, Some(&mw));
                let (row, text) = finish_prompt(&mut b, 0, t, 0);
                let mut s = [(0, text)];
                let d = decode_together(&mut b, &mut s, 8).remove(0);
                (row, s[0].1.clone(), d)
            })
            .collect();
        assert!(cold[0].2 != cold[1].2, "the two texts draft differently");
        for graphs in [false, true] {
            let mut b = pooled_cache(&cfg, &w, Some(&mw), 4);
            if graphs {
                b = b.with_graphs().unwrap();
            }
            // the donor's prompt runs past the cut before anyone restores it
            let (rows, mut caps) = run_cut(&mut b, 0, &texts[2], 0, &[cut], 0);
            assert_eq!(rows[0], cold[2].0);
            let c = caps.remove(0);
            b.prefix_restore(1, &c.handle, cut).unwrap();
            b.prefix_restore(2, &c.handle, cut).unwrap();
            let shared = (cut - 1) / 256;
            assert_eq!(page_ids(&b.f, 1)[..shared], page_ids(&b.f, 2)[..shared]);
            assert_ne!(page_ids(&b.f, 1)[shared], page_ids(&b.f, 2)[shared], "each has its own last page");
            let mut streams = Vec::new();
            for (slot, i) in [(1usize, 0usize), (2, 1)] {
                let (row, text) = finish_prompt(&mut b, slot, &texts[i], cut);
                assert_eq!(row, cold[i].0, "cut {cut}: stream {i}'s last prompt row");
                streams.push((slot, text));
            }
            streams.push((0, texts[2].iter().copied().chain([rows[0].0[0]]).collect()));
            // evicted while both streams run: their shared pages stay
            let before = free(&b);
            b.prefix_release(c.handle);
            assert_eq!(free(&b), before, "the donor still holds every page of the entry");
            let drafts = decode_together(&mut b, &mut streams, 8);
            for (k, i) in [0usize, 1, 2].into_iter().enumerate() {
                assert_eq!(streams[k].1, cold[i].1, "cut {cut}, graphs {graphs}: stream {i}'s tokens");
                assert_eq!(drafts[k], cold[i].2, "cut {cut}, graphs {graphs}: stream {i}'s drafts and rows");
            }
            assert_eq!(free(&b) + held(&b), POOL_PAGES);
            (0..3).for_each(|s| b.release(s));
            assert_eq!(free(&b), POOL_PAGES);
            assert!(b.take_error().is_none());
        }
    }
}

/// An entry evicted, and its donor released, while a stream restored from it runs: the pages the stream shares stay its own, the rest go
/// back, and other prompts that then fill the whole pool change nothing the stream reads.
#[test]
fn an_evicted_entrys_pages_outlive_it_for_the_stream_that_reads_them() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7003);
    let mw = mtp_weights(&mut r, &cfg);
    let p = ids(&mut r, 1000);
    let mut cold_b = whole(&cfg, &w, Some(&mw));
    let (cold_row, text) = finish_prompt(&mut cold_b, 0, &p, 0);
    let mut cold = [(0, text)];
    let cold_drafts = decode_together(&mut cold_b, &mut cold, 6);
    let cold_state = committed_bytes(&cold_b, 0);

    let mut b = pooled_cache(&cfg, &w, Some(&mw), 4);
    let mut caps = run_cut(&mut b, 0, &p, 0, &[700, 900], 0).1;
    b.release(0);
    assert_eq!(free(&b), POOL_PAGES - 4, "the entries alone hold the prefix");
    b.prefix_restore(1, &caps[0].handle, 700).unwrap();
    assert_eq!(free(&b), POOL_PAGES - 5);
    // the other entry goes while this one is in use, then this one
    b.prefix_release(caps.remove(1).handle);
    assert_eq!(free(&b), POOL_PAGES - 4);
    b.prefix_release(caps.remove(0).handle);
    assert_eq!(free(&b), POOL_PAGES - 3, "two shared pages and the copy");
    // prompts that take every page the pool has left to give, then leave
    for s in [0usize, 2, 3] {
        run_cut(&mut b, s, &ids(&mut r, 4090), 0, &[], 0);
    }
    assert_eq!(free(&b), POOL_PAGES - 3 - 3 * 16);
    b.release(3);
    let (row, text) = finish_prompt(&mut b, 1, &p, 700);
    assert_eq!(row, cold_row);
    let mut s = [(1, text)];
    assert_eq!(decode_together(&mut b, &mut s, 6), cold_drafts);
    assert_eq!(s[0].1, cold[0].1);
    assert!(committed_bytes(&b, 1) == cold_state, "the committed state");
    b.audit_pool();
    assert!(b.take_error().is_none());
}

/// Four live streams, each at its whole window, where four entries held most of the pool: two resumed from an entry and two new. The
/// entries go in the order the engine evicts them, the one in use last. Every prompt's last row, every round's drafts and rows, the
/// tokens and the committed state are those of each stream alone with no cache.
#[test]
fn four_streams_at_their_whole_windows_are_the_uncached_streams_bit_for_bit() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7007);
    let mw = mtp_weights(&mut r, &cfg);
    let docs: Vec<Vec<u32>> = (0..4).map(|_| ids(&mut r, 3000)).collect();
    // the rounds write 40 rows at most, the last of them the window's last
    let full = WINDOW - 40;
    let texts: Vec<Vec<u32>> = (0..4)
        .map(|i| {
            let head: &[u32] = if i < 2 { &docs[3] } else { &[] };
            head.iter().copied().chain(ids(&mut r, full - head.len())).collect()
        })
        .collect();
    let cold: Vec<_> = texts
        .iter()
        .map(|t| {
            let mut b = whole(&cfg, &w, Some(&mw));
            let (row, text) = finish_prompt(&mut b, 0, t, 0);
            let mut s = [(0, text)];
            let seen = decode_together(&mut b, &mut s, 10).remove(0);
            (row, seen, s[0].1.clone(), committed_bytes(&b, 0))
        })
        .collect();

    let mut b = pooled_cache(&cfg, &w, Some(&mw), 4).with_graphs().unwrap();
    let mut entries = Vec::new();
    for d in &docs {
        entries.extend(run_cut(&mut b, 0, d, 0, &[2990], 0).1);
        b.release(0);
    }
    assert_eq!((entries.len(), free(&b)), (4, POOL_PAGES - 4 * 12));
    let mut streams = Vec::new();
    for (slot, t) in texts.iter().enumerate() {
        // the pages this window still needs, as the engine's room step frees them: the least recently used entry first
        let (from, need) = if slot < 2 { (2990, 16 - 11) } else { (0, 16) };
        while free(&b) < need {
            let e = entries.remove(0);
            b.prefix_release(e.handle);
        }
        if from > 0 {
            let e = entries.last().expect("the entry in use is the last to go");
            b.prefix_restore(slot, &e.handle, from).unwrap();
        }
        let (row, text) = finish_prompt(&mut b, slot, t, from);
        assert_eq!(row, cold[slot].0, "stream {slot}: the prompt's last row");
        b.audit_pool();
        streams.push((slot, text));
    }
    assert!(entries.len() < 4, "the live streams took entries' pages");
    let seen = decode_together(&mut b, &mut streams, 10);
    // with graphs the last round's commit waits for a next round to fuse it
    b.quiesce().unwrap();
    for (i, (_, rounds, text, state)) in cold.iter().enumerate() {
        assert_eq!(&seen[i], rounds, "stream {i}: drafts, margins and rows");
        assert_eq!(&streams[i].1, text, "stream {i}: tokens");
        assert!(&committed_bytes(&b, i) == state, "stream {i}: the committed state");
    }
    b.audit_pool();
}

/// No open commit reaches an entry. With graphs and the block's drafts a round's last commit waits for the next round to fuse it, or the
/// next window is open already; before every slice of a prompt, the one that captures included, two streams are left like that. The
/// capture settles them first: the stream resumed from it, its donor and the two streams are each the uncached ones, every row, draft,
/// token and byte of state. In a free slot, and in the slot of a stream that has just ended with its commit open. What asks the forward
/// itself for a snapshot or a restore over an open commit is refused.
#[test]
fn a_capture_after_a_fused_round_holds_no_open_commit() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7011);
    let mw = mtp_weights(&mut r, &cfg);
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let p = ids(&mut r, 700);
    let beside = [ids(&mut r, 250), ids(&mut r, 400)];
    let rows_of = |seen: &[Round]| seen.iter().flat_map(|r| r.1.clone()).collect::<Vec<Bits>>();
    let mut cold = Vec::new();
    for t in [&p, &beside[0], &beside[1]] {
        let mut b = whole(&cfg, &w, Some(&mw));
        let (row, text) = finish_prompt(&mut b, 0, t, 0);
        let mut s = [(0, text)];
        let seen = decode_together(&mut b, &mut s, 8).remove(0);
        let (text, state) = (s[0].1.clone(), committed_bytes(&b, 0));
        // the streams beside the prompt run longer: only their rows and tokens are compared
        let more = decode_together(&mut b, &mut s, 32).remove(0);
        let rows = [rows_of(&seen), rows_of(&more)].concat();
        let [(_, longer)] = s;
        cold.push((row, seen, text, state, rows, longer));
    }
    for cut in [600usize, 512] {
        for (drafted, ended) in [(false, false), (true, false), (false, true), (true, true)] {
            let tag = format!("cut {cut}, the next window open: {drafted}, in an ended stream's slot: {ended}");
            let mut b = pooled_cache(&cfg, &w, Some(&mw), 4).with_graphs().unwrap();
            let mut live = Vec::new();
            for (slot, t) in beside.iter().enumerate() {
                let (row, text) = finish_prompt(&mut b, slot, t, 0);
                assert_eq!(row, cold[1 + slot].0);
                live.push((slot, text));
            }
            let mut rows = vec![Vec::new(); 2];
            // a round of every live stream, its commit left open, and perhaps the next one's fused step
            let round = |b: &mut NemoChonkBackend, live: &mut Vec<(usize, Vec<u32>)>, rows: &mut Vec<Vec<Bits>>| {
                for (seen, &(slot, _)) in decode_together(b, live, 1).iter().zip(live.iter()) {
                    rows[slot].extend(rows_of(seen));
                }
                assert!(b.window.is_some(), "{tag}: the commit waits");
                if drafted {
                    let asks: Vec<ProposeRequest> = live
                        .iter()
                        .map(|(slot, t)| ProposeRequest { slot: *slot, tokens: t, sampling: &greedy, max: 3 })
                        .collect();
                    b.draft_batch(&asks);
                    assert!(b.take_error().is_none() && b.fused.is_some(), "{tag}: a fused step ran");
                }
            };
            round(&mut b, &mut live, &mut rows);
            let refused = b.f.snapshot(&b.st, 0, &mut b.prefix.as_mut().unwrap().2).unwrap_err().to_string();
            assert!(refused.contains("awaits its commit"), "{tag}: {refused}");
            let slot = if ended {
                live.truncate(1);
                b.release(1);
                1
            } else {
                2
            };
            let (mut done, mut last, mut caps) = (0, None, Vec::new());
            while done < p.len() {
                round(&mut b, &mut live, &mut rows);
                let s = b.prefill_slice_cuts(slot, &p, &[], done, COUNT, &[cut]);
                assert!(b.take_error().is_none(), "{tag}: the slice at {done}");
                (done, last) = (s.step.done, s.step.row);
                caps.extend(s.captured);
            }
            let c = caps.remove(0);
            assert_eq!((c.len, bits(&last.unwrap())), (cut, cold[0].0.clone()), "{tag}: the donor's last prompt row");
            // the donor runs on and leaves; the entry is restored with the other streams' commit open again
            let (row, seen, text, state, ..) = &cold[0];
            let start: Vec<u32> = p.iter().copied().chain([row.0[0]]).collect();
            let mut donor = vec![(slot, start)];
            assert_eq!(&decode_together(&mut b, &mut donor, 8)[0], seen, "{tag}: the donor's rounds");
            b.quiesce().unwrap();
            assert_eq!(&donor[0].1, text, "{tag}: the donor's tokens");
            assert!(&committed_bytes(&b, slot) == state, "{tag}: the donor's committed state");
            b.release(slot);
            round(&mut b, &mut live, &mut rows);
            let store = &b.prefix.as_ref().unwrap().2;
            let s = Snapshot { snap: c.handle.snap, pages: c.handle.pages.clone() };
            let refused = b.f.restore(&b.st, 3, store, &s, cut).unwrap_err().to_string();
            assert!(refused.contains("awaits its commit"), "{tag}: {refused}");
            b.prefix_restore(3, &c.handle, cut).unwrap();
            let (got, start) = finish_prompt(&mut b, 3, &p, cut);
            assert_eq!(&got, row, "{tag}: the resumed prompt's last row");
            let mut hit = vec![(3, start)];
            assert_eq!(&decode_together(&mut b, &mut hit, 8)[0], seen, "{tag}: the resumed stream's drafts, margins and rows");
            b.quiesce().unwrap();
            assert_eq!(&hit[0].1, text, "{tag}: the resumed stream's tokens");
            assert!(&committed_bytes(&b, 3) == state, "{tag}: the resumed stream's committed state");
            for (slot, t) in &live {
                let (cold_rows, cold_text) = (&cold[1 + slot].4, &cold[1 + slot].5);
                assert_eq!(t[..], cold_text[..t.len()], "{tag}: stream {slot}'s tokens");
                assert_eq!(rows[*slot][..], cold_rows[..rows[*slot].len()], "{tag}: stream {slot}'s rows");
            }
            assert!(b.fused_stats().rounds > 0 || !drafted);
            b.prefix_release(c.handle);
            b.audit_pool();
        }
    }
}

/// An engine over `slots` slots with the MTP block: the pool-page cache with `snapshots` snapshot slots and graphs, or (0) no cache and
/// slots that own their pages.
fn engine_of<'w>(
    slots: usize,
    cfg: &Cfg,
    w: &'w Weights,
    mtp: &'w MtpWeights,
    snapshots: usize,
) -> gb_engine::Engine<NemoChonkBackend<'w>> {
    engine_in_calls_of(MAX_ROWS, slots, cfg, w, mtp, snapshots)
}

/// [`engine_of`] reading its prompts in calls of up to `rows` rows.
fn engine_in_calls_of<'w>(
    rows: usize,
    slots: usize,
    cfg: &Cfg,
    w: &'w Weights,
    mtp: &'w MtpWeights,
    snapshots: usize,
) -> gb_engine::Engine<NemoChonkBackend<'w>> {
    let mut b = backend_of(slots, cfg, w, Some(mtp), rows, snapshots > 0);
    if snapshots > 0 {
        b = cached(b, 9, snapshots, 0).with_graphs().unwrap();
    }
    engine_from(cfg, b, true, Known::default())
}

fn request(prompt: Vec<u32>, max_new: usize) -> gb_engine::Request {
    let sampling = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    gb_engine::Request { prompt, sampling, max_new, stop: vec![], draft: true, images: vec![], cache: true }
}

/// Four different prompts of nearly the whole window, one after another, then each again with more text: the pool has room for all four
/// (each resume takes one fresh page), so all four are served from the cache, nothing is evicted, and the replies are the uncached ones.
#[test]
fn four_near_window_prompts_all_resume_when_the_pool_has_room() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7008);
    let mw = mtp_weights(&mut r, &cfg);
    let texts: Vec<Vec<u32>> = (0..4).map(|_| ids(&mut r, 4020)).collect();
    // the count the plan grants four slots
    let mut e = engine_of(SLOTS, &cfg, &w, &mw, 16);
    let mut cold = engine_of(SLOTS, &cfg, &w, &mw, 0);
    for n in [4000, 4020] {
        for (i, t) in texts.iter().enumerate() {
            let q = [request(t[..n].to_vec(), 8)];
            let got = serve(&mut e, &q, |e| e.backend.audit_pool()).remove(0);
            assert_eq!(got.tokens, serve(&mut cold, &q, |_| ()).remove(0).tokens, "prompt {i} of {n} tokens");
            assert_eq!(got.cached_tokens > 3800, n == 4020, "prompt {i} of {n} tokens: {} cached", got.cached_tokens);
        }
    }
    let st = e.prefix_stats();
    assert_eq!((st.evictions, st.no_room, st.restore_failures), (0, 0, 0), "{st:?}");
}

/// A request cancelled in the middle of its prefill gives its pages back, a new prompt's and one's that resumed from an entry: the free
/// pages and the entries' are the pool again, and the entry still serves the uncached reply.
#[test]
fn a_request_cancelled_in_its_prefill_returns_its_pages() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7009);
    let mw = mtp_weights(&mut r, &cfg);
    let doc = ids(&mut r, 1500);
    let longer: Vec<u32> = doc.iter().copied().chain(ids(&mut r, 2000)).collect();
    let mut e = engine_of(SLOTS, &cfg, &w, &mw, 8);
    serve(&mut e, &[request(doc, 4)], |e| e.backend.audit_pool());
    for prompt in [ids(&mut r, 3500), longer.clone()] {
        let before = free(&e.backend);
        assert_eq!(held(&e.backend), 0);
        let id = e.submit_deferred(request(prompt, 8)).unwrap();
        for _ in 0..4 {
            e.step().unwrap();
            e.backend.audit_pool();
        }
        assert!(held(&e.backend) > 0 && free(&e.backend) < before, "the prefill took pages");
        assert!(e.cancel(id));
        let o = e.take_outputs().remove(0);
        assert_eq!((o.finish, o.tokens.len()), (Some(gb_engine::FinishReason::Cancelled), 0), "cancelled in its prefill");
        e.backend.audit_pool();
        assert_eq!((held(&e.backend), free(&e.backend)), (0, before), "its pages are free again");
    }
    let q = [request(longer, 8)];
    let got = serve(&mut e, &q, |e| e.backend.audit_pool()).remove(0);
    assert!(got.cached_tokens > 1300, "the entry is still there: {}", got.cached_tokens);
    assert_eq!(got.tokens, serve(&mut engine_of(SLOTS, &cfg, &w, &mw, 0), &q, |_| ()).remove(0).tokens);
}

/// Hundreds of random admissions, forks, repeats, evictions and cancels over 4 slots and over 8: after every one, every page has as many
/// references as holders and the free and the referenced pages are the pool; no request fails; and every reply is the uncached one. The two
/// runs read their prompts in calls of 128 and of 1024 rows, the uncached engine in the longest ones: the reply is the same in all.
#[test]
fn a_long_random_run_keeps_every_page_accounted_for() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_700a);
    let mw = mtp_weights(&mut r, &cfg);
    for (slots, requests, rows) in [(SLOTS, 300, MAX_ROWS), (8, 150, 1024)] {
        let churn = Churn { seed: 0x6e6d_700b + slots as u64, requests, vocab: VOCAB, window: WINDOW };
        let mut e = engine_in_calls_of(rows, slots, &cfg, &w, &mw, 4 * slots);
        e.backend.fill_guard(0x5a);
        e.backend.watch_frozen_rows();
        let served = churn.run(&mut e, |e| {
            e.backend.audit_pool();
            windows_covered(&e.backend);
        });
        let (thawed, still) = e.backend.frozen_rows_held();
        eprintln!("{slots} slots: the entries' rows unchanged in {thawed} pages at their last release and in {still} at the end");
        assert!(thawed > 100 && still > 0);
        assert!(e.backend.guard_holds(0x5a), "a kernel wrote through an entry nobody mapped");
        let st = e.prefix_stats();
        assert!(st.evicted_for_pages > 0, "live requests took entries' pages: {st:?}");
        assert_eq!((st.no_room, st.restore_failures), (0, 0));
        assert_eq!(free(&e.backend) + st.pages_held as usize, pool_pages(slots), "every page is an entry's or free");
        drop(e);
        let (hits, cancelled) = same_as_uncached(&served, &mut engine_in_calls_of(PREFILL_MAX_ROWS, slots, &cfg, &w, &mw, 0));
        eprintln!("{slots} slots, {requests} requests: {hits} hits, {cancelled} cancelled; {st:?}");
        // the run once more over a guard page of other bytes: nothing a request gets may depend on them
        let mut other = engine_in_calls_of(rows, slots, &cfg, &w, &mw, 4 * slots);
        other.backend.fill_guard(0xff);
        let again = churn.run(&mut other, |_| ());
        assert!(other.backend.guard_holds(0xff));
        let got = |s: &[Served]| s.iter().map(|s| (s.tokens.clone(), s.cached, s.cancelled)).collect::<Vec<_>>();
        assert!(got(&again) == got(&served), "the replies depend on what the guard page holds");
        assert!(hits > requests / 5 && cancelled > 0);
    }
}

/// More prompts read at once than there are free snapshot slots: four windows' slots, and an entry in each of the sixteen snapshots the plan
/// grants them. The prompts go a slice in turn, so all four are captured before one is complete, each into a snapshot the oldest entry gave
/// up when the capture came. None is skipped: every conversation's next turn, the four read together again, resumes from its own end cut.
#[test]
fn prompts_read_together_over_a_full_cache_each_resume_from_their_own_cut() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    const SNAPSHOTS: usize = 16;
    let tail = gb_sched::prefix::CutPolicy::default().tail;
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7012);
    let mw = mtp_weights(&mut r, &cfg);
    let mut e = engine_of(SLOTS, &cfg, &w, &mw, SNAPSHOTS);
    let mut cold = engine_of(SLOTS, &cfg, &w, &mw, 0);
    // four older conversations of four turns, whose entries share pages: the snapshots run out, the pool's pages do not
    for t in (0..4).map(|_| ids(&mut r, 1340)).collect::<Vec<_>>() {
        for n in [530, 800, 1070, 1340] {
            serve(&mut e, &[request(t[..n].to_vec(), 4)], |_| ());
        }
    }
    let full = e.prefix_stats();
    assert_eq!((full.entries, full.inserts, full.evictions, full.no_room), (16, 16, 0, 0), "{full:?}");
    assert_eq!(e.backend.prefix_free_snapshots(), 0);

    let mut turn: Vec<_> = [1100, 1120, 1140, 1160].iter().map(|&n| request(ids(&mut r, n), 8)).collect();
    let mut resumes = [0; SLOTS];
    for round in 1..=2u64 {
        // rows every prompt of the round has read some of, and none has been captured at
        let from = resumes.iter().max().unwrap() + 1;
        let to = turn.iter().map(|q| q.prompt.len() - tail).min().unwrap();
        let (mut together, mut free_then) = (0, 0);
        let got = serve(&mut e, &turn, |e| {
            e.backend.audit_pool();
            windows_covered(&e.backend);
            let reading = (0..SLOTS).filter(|&s| (from..to).contains(&e.backend.f.position(s))).count();
            if reading == SLOTS {
                free_then = free_then.max(e.backend.prefix_free_snapshots());
            }
            together = together.max(reading);
        });
        let st = e.prefix_stats();
        eprintln!("round {round}: {together} prompts read at once, {free_then} snapshots free; {st:?}");
        assert!(together == SLOTS && free_then < SLOTS, "round {round}: {together} read at once, {free_then} snapshots free");
        for (i, (g, c)) in got.iter().zip(&serve(&mut cold, &turn, |_| ())).enumerate() {
            assert_eq!((&g.tokens, g.finish), (&c.tokens, c.finish), "round {round}, prompt {i}: cached == uncached");
            assert_eq!(g.cached_tokens, resumes[i], "round {round}, prompt {i}");
        }
        // each prompt has one planned cut, its end cut
        assert_eq!((st.inserts, st.no_room), (16 + 4 * round, 0), "round {round}: {st:?}");
        assert_eq!((st.entries, st.captures_discarded, st.restore_failures), (16, 0, 0), "round {round}: {st:?}");
        if round == 1 {
            assert_eq!((st.evictions, st.evicted_for_pages), (4, 0), "the snapshots ran out, not the pages: {st:?}");
        }
        for (i, g) in got.iter().enumerate() {
            resumes[i] = turn[i].prompt.len() - tail;
            turn[i].prompt.extend(&g.tokens);
            turn[i].prompt.extend(ids(&mut r, 300));
        }
    }
    assert_eq!(e.backend.recorded, Vec::<String>::new());
}

/// Whatever the entries hold, every slot can still take its whole window at once: the pages no slot holds, free or an idle entry's, cover
/// what the windows lack.
fn windows_covered(b: &NemoChonkBackend) {
    let room = b.prefix_pool_room().expect("a pool");
    let lacking: usize = room.slot_pages.iter().map(|&p| WINDOW / 256 - p).sum();
    assert!(held(b) + lacking <= room.pool_pages, "the slots lack {lacking} pages of their windows: {room:?}");
}

/// Through the engine at full claim: every slot's request reserves its whole window, drafting, with graphs, while idle entries hold
/// pages. The room step evicts them (a hit that is about to be restored is pinned), no request fails or stalls, every reply is the
/// uncached engine's, and after every step every page is a slot's, an entry's or free. The replies are long enough that the streams
/// which resumed are still running when the new texts have filled their windows: all of them hold every page of theirs at once.
#[test]
fn every_slot_at_its_whole_window_evicts_the_idle_entries_and_nothing_else() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7004);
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
    let docs: Vec<Vec<u32>> = (0..4).map(|_| ids(&mut r, 3000)).collect();
    let first: Vec<_> = docs.iter().map(|d| req(d.clone(), greedy, 8)).collect();
    let reply = 240;
    let full = |head: &[u32], tail: Vec<u32>, s| req(head.iter().copied().chain(tail).collect(), s, reply);
    let most = WINDOW - reply;
    // the last document twice (hits, at once), and two texts nobody has seen
    let second = vec![
        full(&docs[3], ids(&mut r, most - 3000), greedy),
        full(&docs[3], ids(&mut r, most - 3000), sampled),
        full(&[], ids(&mut r, most), greedy),
        full(&[], ids(&mut r, most), sampled),
    ];
    let third = vec![full(&docs[0], ids(&mut r, most - 3000), greedy), req(second[2].prompt.clone(), greedy, reply)];
    let waves = [&first, &second, &third, &second];
    let (mut e, mut cold) = (engine_of(SLOTS, &cfg, &w, &mw, 8), engine_of(SLOTS, &cfg, &w, &mw, 0));
    let (mut hits, mut most_live) = (Vec::new(), 0);
    for (i, wave) in waves.into_iter().enumerate() {
        let got = serve(&mut e, wave, |e| {
            e.backend.audit_pool();
            windows_covered(&e.backend);
            most_live = most_live.max((0..SLOTS).filter(|&s| page_ids(&e.backend.f, s).len() >= WINDOW / 256).count());
        });
        let want = serve(&mut cold, wave, |_| ());
        for (k, (g, c)) in got.iter().zip(&want).enumerate() {
            assert_eq!((&g.tokens, g.finish), (&c.tokens, c.finish), "wave {i}, request {k}: cached == uncached");
            hits.push(g.cached_tokens);
        }
    }
    assert_eq!(most_live, SLOTS, "all slots held their whole windows at once");
    assert_eq!(e.backend.recorded, Vec::<String>::new());
    let st = e.prefix_stats();
    eprintln!("full claim: cached {hits:?}; {st:?}");
    assert!(hits[4].max(hits[5]) >= 2900, "a second-wave prompt hit its document: {hits:?}");
    assert!(st.evicted_for_pages > 0, "the live requests took idle entries' pages");
    assert_eq!((st.no_room, st.restore_failures), (0, 0));
    assert_eq!(e.backend.drafter_stats().unwrap().unmatched, 0);
    assert_eq!(held(&e.backend), 0, "no slot is live");
    assert_eq!(free(&e.backend) + st.pages_held as usize, POOL_PAGES, "every page is an entry's or free");
}

/// What the store and the pool refuse changes nothing: an entry released twice, a handle with other pages, a wrong length, a store and a
/// forward of different kinds, a budget with pages of its own. A prompt the pool has no pages for fails alone, and is served once there
/// are.
#[test]
fn refusals_change_nothing_and_an_empty_pool_fails_one_request() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7005);
    let p = ids(&mut r, 600);
    let mut b = pooled_cache(&cfg, &w, None, 2);
    let c = run_cut(&mut b, 0, &p, 0, &[600], 0).1.remove(0);
    let before = free(&b);
    let mut other = c.handle.clone();
    other.pages.swap(0, 1);
    assert!(b.prefix_restore(1, &other, 600).is_err(), "pages the snapshot does not hold");
    assert!(b.prefix_restore(1, &c.handle, 599).is_err(), "another length");
    assert!(page_ids(&b.f, 1).is_empty() && b.f.position(1) == 0);
    b.prefix_release(other);
    assert!(b.take_error().is_some_and(|e| !e.fatal));
    assert_eq!((free(&b), b.prefix_free_snapshots()), (before, 1));
    b.prefix_release(c.handle.clone());
    assert!(b.take_error().is_none());
    b.prefix_release(c.handle);
    assert!(b.take_error().is_some_and(|e| !e.fatal), "released twice");
    assert_eq!((free(&b), b.prefix_free_snapshots()), (before, 2));

    let budget = CacheBudget { snapshot_slots: 2, page_blocks: 0, snapshot_bytes: 1, page_bytes: 1 };
    assert!(backend_over(&cfg, &w, None, MAX_ROWS, false).with_pool_prefix_cache(1, budget).is_err());
    assert!(backend_over(&cfg, &w, None, MAX_ROWS, true).with_prefix_cache(1, 2, 8).is_err());
    let own = CacheBudget { page_blocks: 8, ..budget };
    assert!(backend_over(&cfg, &w, None, MAX_ROWS, true).with_pool_prefix_cache(1, own).is_err());

    // a pool of one window and a page
    let one = std::sync::Arc::new(super::super::super::split::OneRank::new(&cfg));
    let f = Forward::with_pages(&cfg, &w, SLOTS, WINDOW, MAX_ROWS, one, Some(17)).unwrap();
    let mut b = NemoChonkBackend::new(f, None, 64).unwrap().with_pool_prefix_cache(1, budget).unwrap();
    let (long, short) = (ids(&mut r, 4000), ids(&mut r, 300));
    run_cut(&mut b, 0, &long, 0, &[], 0);
    // its first call fits the page left, its third does not
    let mut done = 0;
    let failed = loop {
        done = b.prefill_slice(1, &short, &[], done, COUNT).done;
        match b.take_error() {
            Some(e) => break e,
            None => assert!(done < short.len(), "300 tokens in one page"),
        }
    };
    assert!(!failed.fatal && failed.message.contains("the pool has 0 free"), "{failed:?}");
    b.release(1);
    assert_eq!(free(&b), 1);
    b.release(0);
    let got = run_cut(&mut b, 1, &short, 0, &[], 4).0;
    assert_eq!(got, run_cut(&mut whole(&cfg, &w, None), 1, &short, 0, &[], 4).0);
}

/// A restore copies one page at most, what the engine's room step makes room for: a snapshot keeps the block's state while the block is
/// behind by less than that, and none of it from there on. The stream restored without it shares every full page, does not draft with the
/// block, and gets the cold prompt's bits.
#[test]
fn a_block_too_far_behind_is_left_out_of_a_snapshot() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7007);
    let mw = mtp_weights(&mut r, &cfg);
    let p = ids(&mut r, 700);
    let mut cold_b = whole(&cfg, &w, Some(&mw));
    let (cold_row, text) = finish_prompt(&mut cold_b, 0, &p, 0);
    let mut cold = [(0, text)];
    decode_together(&mut cold_b, &mut cold, 6);
    // (the cut, where the block stands, whether its state is kept, the pages shared of the cut's)
    for (cut, done, kept, shared) in
        [(600, 599, true, 2), (600, 512, true, 2), (600, 511, false, 2), (512, 511, true, 1), (512, 255, false, 2)]
    {
        let mut b = pooled_cache(&cfg, &w, Some(&mw), 2);
        let c = run_cut(&mut b, 0, &p, 0, &[cut], 0).1.remove(0);
        let s = Snapshot { snap: c.handle.snap, pages: c.handle.pages.clone() };
        // no prompt call leaves the block more than a row behind, so its state is set here
        let mut saved = b.drafter.as_ref().unwrap().save(0).unwrap();
        saved.done = done;
        let store = &mut b.prefix.as_mut().unwrap().2;
        store.save_mtp(&b.st, &b.drafter.as_ref().unwrap().mtp, 0, &s, saved).unwrap();
        assert_eq!(store.host_bytes() > 0, kept, "a cut at {cut} with the block at {done}");
        let before = free(&b);
        b.prefix_restore(1, &c.handle, cut).unwrap();
        assert_eq!(before - free(&b), s.pages.len() - shared, "a cut at {cut} with the block at {done}: the pages copied");
        assert!(before - free(&b) <= 1);
        b.audit_pool();
        if !kept {
            let (row, text) = finish_prompt(&mut b, 1, &p, cut);
            assert_eq!(row, cold_row, "a cut at {cut} with the block at {done}");
            let mut hit = [(1, text)];
            let rounds = decode_together(&mut b, &mut hit, 6);
            assert!(rounds[0].iter().all(|r| r.0 .0.is_empty()), "drafts from a block that was left out");
            assert_eq!(hit[0].1, cold[0].1[..hit[0].1.len()], "a cut at {cut} with the block at {done}: the tokens");
        }
    }
}

/// The bytes the boot plans for the slots and the cache are the bytes allocated: the attention pages of the trunk and the block, the
/// slots' recurrent state, the one block table, and the snapshot slots (whose host part is counted as what a snapshot holds).
#[test]
fn the_planned_pool_is_the_allocated_pool() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7006);
    let mw = mtp_weights(&mut r, &cfg);
    let mut priced = cfg.clone();
    priced.mtp = super::super::super::forward::tests::model().mtp;
    let opts = crate::memory::MemoryOptions {
        mtp: true,
        vision: None,
        max_context: WINDOW,
        ..crate::memory::MemoryOptions::serving_defaults()
    };
    let profile = memory::memory_profile(&priced, &opts).unwrap();
    let (snapshot, page) = memory::prefix_unit_bytes(&priced, true);
    let plan = super::super::super::engine::pool_plan(&profile, 0, 6 << 30, SLOTS, WINDOW, snapshot).unwrap();
    assert_eq!((plan.kv_blocks, plan.block_bytes, plan.cache.page_blocks), (POOL_PAGES, page, 0));
    let b = backend_over(&priced, &w, Some(&mw), MAX_ROWS, true).with_pool_prefix_cache(1, plan.cache).unwrap();
    let slots: usize =
        b.f.blocks
            .iter()
            .map(|k| {
                k.dsa.as_ref().map_or(0, |d| d.kv_pages.bytes() + d.ik_pages.bytes())
                    + k.gdp_pools.as_ref().map_or(0, |(s, c)| s.bytes() + c.bytes())
            })
            .sum();
    let (_, table, block) = b.drafter.as_ref().unwrap().mtp.allocated_bytes();
    let table_of_the_trunk = &b.f.dsa.as_ref().unwrap().table;
    assert_eq!(table_of_the_trunk.ids.ptr(), b.f.pool_table().unwrap().ids.ptr(), "one table");
    let host = plan.cache.snapshot_slots as u64 * memory::prefix_snapshot_host_bytes(&priced, true);
    assert_eq!((slots + table + block) as u64 + b.prefix_bytes() + host, plan.planned_bytes(SLOTS));
}

use crate::families::nemochonk::forward::tests::{also_on_bf16_rows, also_on_flash};
also_on_flash! {
    a_hit_from_the_pool_is_the_cold_prompt_bit_for_bit,
    a_capture_after_a_fused_round_holds_no_open_commit,
    streams_from_one_entry_diverge_without_touching_each_other,
    an_evicted_entrys_pages_outlive_it_for_the_stream_that_reads_them,
    four_streams_at_their_whole_windows_are_the_uncached_streams_bit_for_bit,
    four_near_window_prompts_all_resume_when_the_pool_has_room,
    prompts_read_together_over_a_full_cache_each_resume_from_their_own_cut,
    a_request_cancelled_in_its_prefill_returns_its_pages,
    a_long_random_run_keeps_every_page_accounted_for,
    every_slot_at_its_whole_window_evicts_the_idle_entries_and_nothing_else,
    a_block_too_far_behind_is_left_out_of_a_snapshot,
    the_planned_pool_is_the_allocated_pool,
}
also_on_bf16_rows! {
    a_hit_from_the_pool_is_the_cold_prompt_bit_for_bit,
    a_capture_after_a_fused_round_holds_no_open_commit,
    streams_from_one_entry_diverge_without_touching_each_other,
    four_streams_at_their_whole_windows_are_the_uncached_streams_bit_for_bit,
    the_planned_pool_is_the_allocated_pool,
}
