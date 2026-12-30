//! The pool-page prefix cache of LFM3 (`--prefix-cache pool`, `families::lfm3::pool`) on the device: a restored prompt gives the bits of
//! the same prompt read from its start, whatever happened to the pages in between, and the pool's books are right after every step.
//!
//! Each prompt is cut on a page boundary and inside a page. The stream that made an entry runs on behind the cut, in the entry's own last
//! page, before the entry is restored; other streams take and give back pages in between; an entry outlives the slot that made it. The same
//! walk over a region cache (`with_prefix_cache`, slots that own their pages) gives the same rows. With a draft (`REXL3_LFM3_DRAFT_DIR`) its
//! proposals are compared too: its context ring is part of an entry.
//!
//!     REXL3_LFM3_DIR=/path/to/LFM3-1.7B-SAGE-REXL3-8.00bpw REXL3_LFM3_DRAFT_DIR=/path/to/its/DFlash2/draft \
//!       cargo test --release -p gb-model --test lfm3_cache_pool -- --ignored --nocapture

use gb_engine::prefix::PrefixHandle;
use gb_engine::{Backend, ProposeRequest, RowOutput, RowRequest};
use gb_model::families::lfm3::alloc::{Scratch, State};
use gb_model::families::lfm3::backend::Lfm3Backend;
use gb_model::families::lfm3::config::Lfm3Config;
use gb_model::families::lfm3::device::DeviceWeights;
use gb_model::families::lfm3::model::Lfm3Model;
use gb_model::families::lfm3::weights::Lfm3Weights;
use gb_model::families::lfm3::{dflash2, inventory};
use gb_sampling::Sampling;
use std::path::PathBuf;

const SLOTS: usize = 2;
const WINDOW: usize = 8192;
const PAGE: usize = 256;
const CAND: usize = 32;
/// Tokens decoded after a prompt: past the end of the page the prompt ends in.
const DECODED: usize = 40;

fn backend(pooled: bool, snapshots: usize) -> Option<Lfm3Backend> {
    let dir = PathBuf::from(std::env::var("REXL3_LFM3_DIR").ok()?);
    if !gb_cuda::device_available() {
        return None;
    }
    let cfg = Lfm3Config::from_dir(&dir).unwrap();
    let weights = Lfm3Weights::new(&cfg, &dir, inventory::read_main(&dir).unwrap()).unwrap();
    let on_device = DeviceWeights::load(&weights, &cfg).unwrap();
    let head_bits = on_device.lm_head.bits;
    let state = if pooled { State::alloc_pooled(&cfg, SLOTS, WINDOW) } else { State::alloc(&cfg, SLOTS, WINDOW) }.unwrap();
    let mut model = Lfm3Model::new(cfg.clone(), on_device, state, Scratch::alloc(&cfg, 1024, false).unwrap()).unwrap();
    if let Ok(d) = std::env::var("REXL3_LFM3_DRAFT_DIR") {
        let pack = dflash2::check(&PathBuf::from(d), &cfg).unwrap();
        model.enable_dflash(dflash2::load(&pack, &cfg, head_bits, SLOTS, dflash2::ABSORB_ROWS).unwrap().draft).unwrap();
    }
    let b = Lfm3Backend::new(model, 1024);
    Some(if pooled { b.with_pool_prefix_cache(&cfg, snapshots) } else { b.with_prefix_cache(&cfg, snapshots, WINDOW) }.unwrap())
}

fn prompt(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + (seed.wrapping_mul(2_654_435_761) ^ i.wrapping_mul(7919)) % 90_000).collect()
}

/// What a stream gave: the row after its prompt, every decoded row, and the draft's proposal at each of them.
struct Stream {
    rows: Vec<RowOutput>,
    drafts: Vec<Option<Vec<u32>>>,
}

fn same(label: &str, got: &Stream, want: &Stream) {
    assert_eq!(got.rows.len(), want.rows.len(), "{label}");
    for (i, (g, w)) in got.rows.iter().zip(&want.rows).enumerate() {
        assert!(w.values.iter().all(|v| v.is_finite()), "{label}: row {i} is not a number");
        assert!(g.bits_eq(w), "{label}: row {i} differs: {:?} and {:?}", &g.ids[..4], &w.ids[..4]);
    }
    assert_eq!(got.drafts, want.drafts, "{label}: the draft proposes something else");
}

fn no_error(b: &mut Lfm3Backend, label: &str) {
    if let Some(e) = b.take_error() {
        panic!("{label}: {e:?}");
    }
}

/// Reads `prompt` from `from` on in `slot`, with a snapshot at every cut of `cuts`, then decodes greedily.
fn run(b: &mut Lfm3Backend, slot: usize, prompt: &[u32], from: usize, cuts: &[usize]) -> (Stream, Vec<(usize, PrefixHandle)>) {
    let (mut done, mut row, mut taken) = (from, None, Vec::new());
    while done < prompt.len() {
        let s = b.prefill_slice_cuts(slot, prompt, &[], done, CAND, cuts);
        no_error(b, "prefill");
        taken.extend(s.captured.into_iter().map(|c| (c.len, c.handle)));
        (done, row) = (s.step.done, s.step.row);
    }
    let (mut all, mut out) = (prompt.to_vec(), Stream { rows: vec![row.expect("the prompt's row")], drafts: Vec::new() });
    let greedy = Sampling { temperature: 0.0, ..Sampling::default() };
    for _ in 0..DECODED {
        let next = out.rows.last().unwrap().ids[0];
        all.push(next);
        out.drafts.push(b.propose_batch(&[ProposeRequest { slot, tokens: &all, sampling: &greedy, max: 7 }]).remove(0));
        let got = b.step(&[RowRequest { slot, tokens: vec![next], first_position: (all.len() - 1) as u64 }], CAND).remove(0);
        b.commit(slot, 1);
        no_error(b, "decode");
        out.rows.extend(got);
    }
    (out, taken)
}

/// Every stream of the walk, in order.
fn walk(mut b: Lfm3Backend, pooled: bool) -> Vec<(String, Stream)> {
    let audit = |b: &Lfm3Backend| {
        if pooled {
            b.audit_pool().unwrap()
        }
    };
    let mut seen = Vec::new();
    for (k, &(len, cut)) in [(2400, 8 * PAGE), (2400, 2100), (1301, 1299), (700, 512)].iter().enumerate() {
        let (p, other) = (prompt(11 + k as u32, len), prompt(91 + k as u32, 1900));
        let name = |what: &str| format!("a prompt of {len} cut at {cut}, {what}");
        // every run ends in the same pieces: the draft takes its context piece by piece, and a short piece takes another kernel
        let ends = [cut, len - 1];
        // the donor goes on behind the cut before anybody restores the entry
        let (cold, mut taken) = run(&mut b, 0, &p, 0, &ends);
        audit(&b);
        assert_eq!(taken.iter().map(|t| t.0).collect::<Vec<_>>(), ends);
        b.prefix_release(taken.remove(1).1);
        let entry = taken.remove(0).1;
        assert_eq!(entry.pages.len(), if pooled { cut.div_ceil(PAGE) } else { 0 });
        // beside the donor: its pages are shared by two slots and the entry
        b.prefix_restore(1, &entry, cut).unwrap();
        audit(&b);
        let (beside, mut more) = run(&mut b, 1, &p, cut, &ends[1..]);
        audit(&b);
        b.prefix_release(more.remove(0).1);
        same(&name("restored beside its donor"), &beside, &cold);
        // the donor and the copy leave, another stream takes pages, and the entry is restored where the donor was
        b.release(0);
        b.release(1);
        audit(&b);
        let (stranger, _) = run(&mut b, 1, &other, 0, &[]);
        b.prefix_restore(0, &entry, cut).unwrap();
        let (again, mut more) = run(&mut b, 0, &p, cut, &ends[1..]);
        audit(&b);
        same(&name("restored after the donor left"), &again, &cold);
        // an entry taken from a restored slot
        let (longer, second) = more.remove(0);
        b.prefix_release(entry);
        b.release(0);
        audit(&b);
        b.prefix_restore(0, &second, longer).unwrap();
        let (chained, _) = run(&mut b, 0, &p, longer, &[]);
        same(&name("restored from an entry of a restored slot"), &chained, &cold);
        // the stranger's rows were never touched: read again from its start they are the same
        b.release(1);
        let (stranger_again, _) = run(&mut b, 1, &other, 0, &[]);
        same(&name("beside another stream"), &stranger_again, &stranger);
        b.prefix_release(second);
        b.release(0);
        b.release(1);
        audit(&b);
        seen.push((name("cold"), cold));
        seen.push((name("stranger"), stranger));
    }
    if pooled {
        let room = b.prefix_pool_room().unwrap();
        assert_eq!((room.free_pages, room.slot_pages), (room.pool_pages, vec![0; SLOTS]), "nobody holds a page");
    }
    seen
}

#[test]
#[ignore = "needs a GPU and the LFM3-1.7B pack (REXL3_LFM3_DIR, and REXL3_LFM3_DRAFT_DIR for the draft)"]
fn a_restored_prompt_gives_the_bits_of_a_cold_one_over_shared_pages() {
    let Some(b) = backend(true, 4) else { panic!("REXL3_LFM3_DIR and a GPU are needed") };
    let pooled = walk(b, true);
    let own = walk(backend(false, 2).unwrap(), false);
    for ((name, got), (_, want)) in pooled.iter().zip(&own) {
        same(&format!("{name}: shared pages against a slot's own"), got, want);
    }
    eprintln!("{} streams over shared pages, all bit for bit the streams over slots that own their pages", pooled.len());
}

/// Entries fill the pool: a prompt that finds no page is refused by name and leaves the books whole; once an entry gives way it runs.
#[test]
#[ignore = "needs a GPU and the LFM3-1.7B pack (REXL3_LFM3_DIR, and REXL3_LFM3_DRAFT_DIR for the draft)"]
fn a_pool_that_entries_fill_serves_again_once_one_gives_way() {
    let Some(mut b) = backend(true, 4) else { panic!("REXL3_LFM3_DIR and a GPU are needed") };
    let last = prompt(5, 6000);
    let (cold, _) = run(&mut b, 1, &last, 0, &[]);
    b.release(1);
    let mut entries = Vec::new();
    for seed in 0..3u32 {
        let (_, taken) = run(&mut b, 0, &prompt(40 + seed, 5000), 0, &[4999]);
        entries.extend(taken);
        b.release(0);
        b.audit_pool().unwrap();
    }
    let room = b.prefix_pool_room().unwrap();
    assert!(room.free_pages < last.len() / PAGE, "{} pages are free", room.free_pages);
    let refused = b.prefill_slice_cuts(1, &last, &[], 0, CAND, &[]);
    let refused =
        if refused.step.done < last.len() { b.prefill_slice_cuts(1, &last, &[], refused.step.done, CAND, &[]) } else { refused };
    assert!(b.take_error().is_some() || refused.step.done < last.len(), "a pool without a free page served a prompt");
    b.release(1);
    b.audit_pool().unwrap();
    for (_, e) in entries {
        b.prefix_release(e);
    }
    let (after, _) = run(&mut b, 1, &last, 0, &[]);
    same("after the entries gave way", &after, &cold);
    b.audit_pool().unwrap();
}
