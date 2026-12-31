//! Inkling-2-Mini full-row readback on the real pack (`Backend::full_row`, the sampling penalties' exact fallback): every row the engine
//! may ask for is the row the device's top-k was cut from (`full_row_support::check`), softcapped as the top-k read it.
//!
//! GPU test (`#[ignore]`, needs `REXL3_INKLING2_DIR` and a CUDA device; run with `-- --ignored --nocapture`). A step of this family runs
//! several passes (a batched pass for the one-row requests, then one pass per other request, a long one in pieces), each overwriting the
//! head buffer, so a watched slot's rows are downloaded to the host before the next pass of the step overwrites them; the last pass's rows
//! are read from the buffer. Slots 1-3 are watched (`Backend::watch_full_rows`, as the engine does for a penalised request or one held to
//! a format); slot 0 is a neutral request in the same bursts and steps: its reads are refused and it makes no host copy (the copy count is
//! exactly one per watched prompt and per watched step row that a later pass overwrote).
//! Covered, at 64 candidates:
//! * prompt last rows: four prompts in ONE `prefill_slices` call, read after it;
//! * one-row decode steps at C=4 (the batched pass) and C=1 (the per-request pass);
//! * verify windows of five rows at C=4 (four per-request passes in one step) and C=1, with the DSpark drafter proposing first when the
//!   pack carries its sidecar, then rolled back to one row.

mod full_row_support;

use full_row_support::{check, refused, ties_in_top};
use gb_engine::{Backend, PrefillJob, RowAt, RowRequest};
use gb_model::families::inkling2_loop::alloc::{KvMode, Scratch, State};
use gb_model::families::inkling2_loop::backend::Inkling2Backend;
use gb_model::families::inkling2_loop::config::Inkling2Config;
use gb_model::families::inkling2_loop::device::DeviceWeights;
use gb_model::families::inkling2_loop::inventory;
use gb_model::families::inkling2_loop::model::Inkling2Model;
use gb_model::families::inkling2_loop::weights::Inkling2Weights;
use gb_model::families::inkling2_loop::SIDECAR;
use std::path::{Path, PathBuf};

const CAND: usize = 64;
const SLOTS: usize = 4;
const CTX: usize = 8_192;

fn backend(dir: &Path) -> Result<(Inkling2Backend, bool), String> {
    let cfg = Inkling2Config::from_dir(dir)?;
    let main = inventory::read_main(dir)?;
    let sidecar_path = dir.join(SIDECAR);
    let sidecar = if sidecar_path.is_file() { Some(inventory::read_shard(&sidecar_path)?) } else { None };
    let with_ds = sidecar.is_some();
    let meta = Inkling2Weights::new(&cfg, dir, main, sidecar)?;
    let dev = DeviceWeights::load(dir, &meta, with_ds, false)?;
    let has_ds = dev.dspark.is_some();
    let state = State::alloc(&cfg, SLOTS, CTX, KvMode::Bf16, has_ds).map_err(|e| e.to_string())?;
    let scratch = Scratch::alloc(&cfg, 512).map_err(|e| e.to_string())?;
    let model = Inkling2Model::new(cfg.clone(), dev, state, scratch).map_err(|e| e.to_string())?;
    let b = Inkling2Backend::new(model, 512).with_rounds(&cfg).map_err(|e| e.to_string())?;
    Ok((b, has_ds))
}

fn ids(seed: u64, n: usize, vocab: u32) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            1000 + (x % u64::from(vocab - 2000)) as u32
        })
        .collect()
}

/// A pass that wrote the head's output without looking first would destroy rows a request may still read, on a step nobody tests.
#[test]
fn every_pass_that_writes_the_head_first_keeps_the_rows_in_it() {
    let model = include_str!("../src/families/inkling2_loop/model.rs");
    let body = |start: &str| {
        let rest = &model[model.find(start).unwrap_or_else(|| panic!("{start} not found"))..];
        let end = ["\n    pub fn ", "\n    fn "].iter().filter_map(|p| rest[1..].find(p)).min().unwrap();
        &rest[..end + 1]
    };
    // `head_body` writes it; it runs in a decode pass (a captured graph, or eagerly) and in the eager pass of `forward_piece`
    assert_eq!(model.matches(".head_body(").count(), 3);
    assert_eq!(model.matches("decode_pass_graphed(").count(), 3, "defined, and run by the two passes below");
    for (pass, keep) in [
        ("    fn forward_piece(", "if emit {\n            self.before_head()?;"),
        ("    pub fn decode_rows(", "self.before_head()?;"),
    ] {
        let b = body(pass);
        let first = ["decode_pass_graphed(", ".head_body("].iter().filter_map(|w| b.find(w)).min().unwrap();
        assert!(
            b.find(keep).unwrap_or_else(|| panic!("{pass} keeps nothing")) < first,
            "{pass} writes the head before it keeps its rows"
        );
    }
}

#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack) and a CUDA device"]
fn full_row_matches_device_candidates() {
    let Some(dir) = std::env::var_os("REXL3_INKLING2_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_INKLING2_DIR is unset");
        return;
    };
    let (mut be, has_ds) = backend(&dir).expect("backend");
    assert!(matches!(be.full_rows(), gb_engine::FullRows::Readable));
    let vocab = be.vocab_size();
    let greedy = gb_sampling::Sampling { temperature: 0.0, ..gb_sampling::Sampling::default() };
    let lens = [300usize, 1500, 77, 2600];
    let prompts: Vec<Vec<u32>> = lens.iter().enumerate().map(|(i, &n)| ids(11 + i as u64, n, vocab as u32)).collect();
    let mut seqs: Vec<Vec<u32>> = prompts.clone();
    let (mut checked, mut ties) = (0usize, 0usize);
    const NEUTRAL: usize = 0;
    let (mut refusals, mut want_copies) = (0usize, 0u64);
    assert_eq!(be.full_row_copies(), 0, "host copies before any slot was watched");
    for s in 1..SLOTS {
        be.watch_full_rows(s, true);
    }

    let jobs: Vec<PrefillJob<'_>> = prompts
        .iter()
        .enumerate()
        .map(|(s, p)| PrefillJob { slot: s, prompt: p, images: &[], done: 0, candidates: CAND })
        .collect();
    // a prompt may need several slices: run the call until every prompt is done, reading each prompt's row after the call that ended it
    let mut done = vec![0usize; SLOTS];
    let mut next = vec![0u32; SLOTS];
    let mut jobs = jobs;
    while !jobs.is_empty() {
        let steps = be.prefill_slices(&jobs);
        assert!(be.take_error().is_none(), "prefill failed");
        let mut left = Vec::new();
        for (j, st) in jobs.iter().zip(steps) {
            done[j.slot] = st.done;
            match st.row {
                Some(row) if j.slot == NEUTRAL => {
                    refused(be.full_row(RowAt::Prefill { slot: j.slot }), "prompt row of the neutral slot");
                    refusals += 1;
                    next[j.slot] = row.ids[0];
                }
                Some(row) => {
                    want_copies += 1;
                    let full = check(
                        be.full_row(RowAt::Prefill { slot: j.slot }),
                        &row,
                        vocab,
                        &format!("prompt row of slot {}", j.slot),
                    );
                    ties += ties_in_top(&full, CAND);
                    checked += 1;
                    next[j.slot] = row.ids[0];
                }
                None => left.push(PrefillJob { slot: j.slot, prompt: j.prompt, images: &[], done: st.done, candidates: CAND }),
            }
        }
        jobs = left;
    }
    assert_eq!(be.full_row_copies(), want_copies, "host copies after the prefill: one per watched prompt");

    for (round, active) in [(0, vec![0usize, 1, 2, 3]), (1, vec![0, 1, 2, 3]), (2, vec![2]), (3, vec![1])] {
        let reqs: Vec<RowRequest> =
            active.iter().map(|&s| RowRequest { slot: s, tokens: vec![next[s]], first_position: seqs[s].len() as u64 }).collect();
        let out = be.step(&reqs, CAND);
        assert!(be.take_error().is_none(), "decode round {round} failed");
        for (i, &s) in active.iter().enumerate() {
            if s == NEUTRAL {
                refused(be.full_row(RowAt::Step { req: i, row: 0 }), &format!("decode round {round}, neutral slot"));
                refusals += 1;
                continue;
            }
            let full =
                check(be.full_row(RowAt::Step { req: i, row: 0 }), &out[i][0], vocab, &format!("decode round {round}, slot {s}"));
            ties += ties_in_top(&full, CAND);
            checked += 1;
        }
        for (i, &s) in active.iter().enumerate() {
            be.commit(s, 1);
            seqs[s].push(next[s]);
            next[s] = out[i][0].ids[0];
        }
    }

    for (round, active) in [(0, vec![0usize, 1, 2, 3]), (1, vec![3])] {
        let mut reqs = Vec::new();
        for &s in &active {
            let fed: Vec<u32> = seqs[s].iter().copied().chain([next[s]]).collect();
            let drafts = if has_ds { be.propose(s, &fed, &greedy, 4) } else { None };
            let mut toks = vec![next[s]];
            toks.extend(drafts.unwrap_or_default().into_iter().take(4));
            let fill = ids(900 + s as u64, 5, vocab as u32);
            while toks.len() < 5 {
                toks.push(fill[toks.len()]);
            }
            reqs.push(RowRequest { slot: s, tokens: toks, first_position: seqs[s].len() as u64 });
        }
        let out = be.step(&reqs, CAND);
        assert!(be.take_error().is_none(), "verify round {round} failed");
        for (i, &s) in active.iter().enumerate() {
            assert_eq!(out[i].len(), 5, "verify round {round}, slot {s}: one output a row");
            for (j, cand) in out[i].iter().enumerate() {
                if s == NEUTRAL {
                    refused(be.full_row(RowAt::Step { req: i, row: j }), &format!("verify round {round}, neutral slot, row {j}"));
                    refusals += 1;
                    continue;
                }
                let full = check(
                    be.full_row(RowAt::Step { req: i, row: j }),
                    cand,
                    vocab,
                    &format!("verify round {round}, slot {s}, row {j}"),
                );
                ties += ties_in_top(&full, CAND);
                checked += 1;
            }
        }
        // one pass a window, in the requests' order: all but the last one's rows were overwritten
        want_copies += 5 * active[..active.len() - 1].iter().filter(|&&s| s != NEUTRAL).count() as u64;
        assert_eq!(be.full_row_copies(), want_copies, "host copies after verify round {round}");
        for (i, &s) in active.iter().enumerate() {
            be.commit(s, 1);
            assert!(be.take_error().is_none(), "rollback of slot {s} failed");
            seqs[s].push(next[s]);
            next[s] = out[i][0].ids[0];
        }
    }
    assert_eq!(
        be.full_row_copies(),
        want_copies,
        "host copies: one per watched prompt and per watched step row a later pass overwrote, none for the neutral slot"
    );
    eprintln!(
        "inkling2 full rows: {checked} rows matched (vocab {vocab}, top-{CAND}; {ties} tied neighbours in those tops); dspark {has_ds}; \
         neutral slot {NEUTRAL}: {refusals} reads refused; {want_copies} host copies for the watched slots"
    );
}
