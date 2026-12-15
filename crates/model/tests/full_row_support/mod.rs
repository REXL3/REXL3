//! The check every family's `full_row_matches_device_candidates` test makes: a row read back with `Backend::full_row` is the row the
//! device's top-k was cut from. Its length is the vocabulary, every candidate's value is the row's value at the candidate's id (bit for
//! bit), and the host's own top-k of the row (largest value first, ties by the smaller id) is the device's candidates in ids, value bits
//! and order.
#![allow(dead_code)]

use gb_engine::{FullRow, RowOutput};

/// The `k` best `(id, value bits)` of `row`: value descending, ties by ascending id (NaN never ranks).
pub fn host_top(row: &[f32], k: usize) -> Vec<(u32, u32)> {
    let mut ix: Vec<u32> = (0..row.len() as u32).filter(|&i| !row[i as usize].is_nan()).collect();
    ix.sort_by(|&a, &b| row[b as usize].partial_cmp(&row[a as usize]).unwrap().then(a.cmp(&b)));
    ix.truncate(k);
    ix.into_iter().map(|i| (i, row[i as usize].to_bits())).collect()
}

/// Ties among the first `k` of `row` (values equal to a neighbour's), so a report can say whether tie order was exercised.
pub fn ties_in_top(row: &[f32], k: usize) -> usize {
    let t = host_top(row, k);
    t.windows(2).filter(|w| w[0].1 == w[1].1).count()
}

/// Whether the device's candidates say the row was all NaN (the top-k ranks NaN as -inf, so its first candidate is -inf): such a row
/// is the model's output, not the reader's, and a test names it rather than comparing it.
pub fn device_row_is_nan(cand: &RowOutput) -> bool {
    cand.values.first().is_some_and(|v| *v == f32::NEG_INFINITY)
}

/// Panics with `what` when `full` is not the row `cand` was cut from.
pub fn check(full: FullRow, cand: &RowOutput, vocab: usize, what: &str) -> Vec<f32> {
    let row = match full {
        FullRow::Row(r) => r,
        FullRow::Unsupported(why) => panic!("{what}: no full row ({why})"),
    };
    assert_eq!(row.len(), vocab, "{what}: the row has {} values, the vocabulary {vocab}", row.len());
    let nans = row.iter().filter(|v| v.is_nan()).count();
    for (j, (&id, &v)) in cand.ids.iter().zip(&cand.values).enumerate() {
        assert_eq!(
            row[id as usize].to_bits(),
            v.to_bits(),
            "{what}: candidate {j} (id {id}) is {v:e} on the device, {:e} in the row ({nans} NaN of {vocab} in the row)",
            row[id as usize]
        );
    }
    let k = cand.ids.len();
    let host = host_top(&row, k);
    let dev: Vec<(u32, u32)> = cand.ids.iter().zip(&cand.values).map(|(&i, &v)| (i, v.to_bits())).collect();
    if host != dev {
        let first = host.iter().zip(&dev).position(|(a, b)| a != b).unwrap_or(k);
        panic!(
            "{what}: host top-{k} differs from the device's at rank {first}: host {:?} device {:?}",
            &host[first..(first + 4).min(k)],
            &dev[first..(first + 4).min(k)]
        );
    }
    row
}

/// What [`drive`] checked.
#[derive(Debug, Default)]
pub struct Driven {
    /// Rows whose full row matched the device's candidates.
    pub checked: usize,
    /// Tied neighbours in the tops of those rows (whether tie order was exercised).
    pub ties: usize,
    /// Rows the device itself produced as all NaN (named, not compared).
    pub nan_rows: Vec<String>,
    /// Drafts the backend's own drafter proposed (0: the windows were filled with synthetic tokens).
    pub drafted: usize,
    /// Tree windows checked.
    pub tree_rows: usize,
    /// The slot whose request did not ask for full rows (never watched): every read of its rows was refused, as the contract says.
    pub neutral_slot: usize,
    /// Reads of the neutral slot's rows refused.
    pub neutral_refused: usize,
    /// The backend's host row copies before the first watch, after the prefill, and at the end.
    pub copies: [u64; 3],
    /// Watched prompts (one host copy each is what the prefill may make).
    pub watched_prompts: usize,
}

/// Panics with `what` unless `full` is a refusal.
pub fn refused(full: FullRow, what: &str) {
    if let FullRow::Row(_) = full {
        panic!("{what}: a row was read back for a slot that never asked for full rows");
    }
}

/// `n` pseudo-random token ids in `1..space`.
pub fn ids(seed: u64, n: usize, space: u32) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            1 + (x % (space as u64 - 1)) as u32
        })
        .collect()
}

/// The sequence the engine runs, on a real backend, with every row it may ask `full_row` for checked against the device's candidates
/// (`check`): the prompts of `lens` prefilled together (`prefill_slices`, called until each is in, every finished prompt read right
/// after the call that finished it), one-row decode rounds at C = all slots then C = 1, verify windows of five rows (the pending token
/// and the backend's own drafts from `draft_batch`, as the engine's round asks, topped up with synthetic tokens) at C = all then C = 1,
/// and, when `trees` and the backend runs trees, one tree window a slot. Rows the device produced as NaN are named in `nan_rows`.
///
/// Every slot but slot 0 is watched before its prefill (`Backend::watch_full_rows`, what the engine does for a penalised request);
/// slot 0 is the neutral request, run in the same bursts and windows: every read of its rows must be refused, and the host copies
/// (`copies`) must be zero before any watch and exactly one per watched prompt after the prefill (a neutral prompt makes none).
pub fn drive<B: gb_engine::Backend>(
    be: &mut B,
    lens: &[usize],
    cand: usize,
    space: u32,
    trees: bool,
    copies: impl Fn(&B) -> u64,
) -> Driven {
    use gb_engine::{PrefillJob, ProposeRequest, RowAt, RowRequest, TreeRequest};
    let vocab = be.vocab_size();
    let sampling = gb_sampling::Sampling::default();
    let mut d = Driven::default();
    d.copies[0] = copies(be);
    assert_eq!(d.copies[0], 0, "host row copies before any slot was watched");
    for s in 1..lens.len() {
        be.watch_full_rows(s, true);
    }
    d.watched_prompts = lens.len() - 1;
    let prompts: Vec<Vec<u32>> = lens.iter().enumerate().map(|(i, &n)| ids(11 + i as u64, n, space)).collect();
    let mut seqs = prompts.clone();
    let mut done = vec![0usize; lens.len()];
    let mut next: Vec<Option<u32>> = vec![None; lens.len()];
    for _ in 0..10_000 {
        let open: Vec<usize> = (0..lens.len()).filter(|&s| next[s].is_none()).collect();
        if open.is_empty() {
            break;
        }
        let jobs: Vec<PrefillJob<'_>> = open
            .iter()
            .map(|&s| PrefillJob { slot: s, prompt: &prompts[s], images: &[], done: done[s], candidates: cand })
            .collect();
        let steps = be.prefill_slices(&jobs);
        assert!(be.take_error().is_none(), "prefill failed");
        for (&s, st) in open.iter().zip(&steps) {
            done[s] = st.done;
            if let Some(row) = &st.row {
                if s == d.neutral_slot {
                    refused(be.full_row(RowAt::Prefill { slot: s }), &format!("prompt row of neutral slot {s}"));
                    d.neutral_refused += 1;
                } else {
                    let full = check(be.full_row(RowAt::Prefill { slot: s }), row, vocab, &format!("prompt row of slot {s}"));
                    d.ties += ties_in_top(&full, cand);
                    d.checked += 1;
                }
                next[s] = Some(row.ids[0]);
            }
        }
    }
    let mut next: Vec<u32> = next.into_iter().map(|n| n.expect("every prompt finished")).collect();
    d.copies[1] = copies(be);
    assert_eq!(
        d.copies[1], d.watched_prompts as u64,
        "host row copies after the prefill: one per watched prompt, none for the neutral one"
    );
    let all: Vec<usize> = (0..lens.len()).collect();
    let last = lens.len() - 1;
    let draft = |be: &mut B, seqs: &[Vec<u32>], next: &[u32], active: &[usize], max: usize, d: &mut Driven| -> Vec<Vec<u32>> {
        let fed: Vec<Vec<u32>> = active.iter().map(|&s| seqs[s].iter().copied().chain([next[s]]).collect()).collect();
        let reqs: Vec<ProposeRequest<'_>> =
            active.iter().zip(&fed).map(|(&s, f)| ProposeRequest { slot: s, tokens: f, sampling: &sampling, max }).collect();
        let got = be.draft_batch(&reqs);
        assert!(be.take_error().is_none(), "drafting failed");
        got.into_iter()
            .map(|p| {
                let t: Vec<u32> = p.map(|p| p.tokens).unwrap_or_default().into_iter().take(max).collect();
                d.drafted += t.len();
                t
            })
            .collect()
    };
    let row_check = |be: &mut B, s: usize, i: usize, j: usize, c: &gb_engine::RowOutput, what: String, d: &mut Driven| {
        if s == d.neutral_slot {
            refused(be.full_row(RowAt::Step { req: i, row: j }), &what);
            d.neutral_refused += 1;
            return;
        }
        if device_row_is_nan(c) {
            d.nan_rows.push(what);
            return;
        }
        let full = check(be.full_row(RowAt::Step { req: i, row: j }), c, vocab, &what);
        d.ties += ties_in_top(&full, cand);
        d.checked += 1;
    };
    // one-row decode rounds; the drafter is asked first, as the engine's round does, and its drafts are not fed
    for (round, active) in [(0, all.clone()), (1, all.clone()), (2, vec![last]), (3, vec![0])] {
        let _ = draft(be, &seqs, &next, &active, 4, &mut d);
        let reqs: Vec<RowRequest> =
            active.iter().map(|&s| RowRequest { slot: s, tokens: vec![next[s]], first_position: seqs[s].len() as u64 }).collect();
        let out = be.step(&reqs, cand);
        assert!(be.take_error().is_none(), "decode round {round} failed");
        for (i, &s) in active.iter().enumerate() {
            row_check(be, s, i, 0, &out[i][0], format!("decode round {round}, slot {s}"), &mut d);
        }
        for (i, &s) in active.iter().enumerate() {
            be.commit(s, 1);
            seqs[s].push(next[s]);
            next[s] = out[i][0].ids[0];
        }
    }
    // verify windows of five rows; one row kept
    for (round, active) in [(0, all.clone()), (1, vec![last])] {
        let drafts = draft(be, &seqs, &next, &active, 4, &mut d);
        let reqs: Vec<RowRequest> = active
            .iter()
            .zip(drafts)
            .map(|(&s, dr)| {
                let mut toks = vec![next[s]];
                toks.extend(dr);
                let fill = ids(900 + s as u64 + 7 * round as u64, 5, space);
                toks.extend(fill.into_iter().take(5 - toks.len()));
                RowRequest { slot: s, tokens: toks, first_position: seqs[s].len() as u64 }
            })
            .collect();
        let out = be.step(&reqs, cand);
        assert!(be.take_error().is_none(), "verify round {round} failed");
        for (i, &s) in active.iter().enumerate() {
            assert_eq!(out[i].len(), 5, "verify round {round}, slot {s}: rows");
            for (j, c) in out[i].iter().enumerate() {
                row_check(be, s, i, j, c, format!("verify round {round}, slot {s}, row {j}"), &mut d);
            }
        }
        for (i, &s) in active.iter().enumerate() {
            be.commit(s, 1);
            seqs[s].push(next[s]);
            next[s] = out[i][0].ids[0];
        }
    }
    // a tree window a slot: root, two children of the root, a grandchild under each
    if trees && be.supports_trees() {
        let reqs: Vec<TreeRequest> = all
            .iter()
            .map(|&s| {
                let mut toks = vec![next[s]];
                toks.extend(ids(1300 + s as u64, 4, space));
                TreeRequest { slot: s, tokens: toks, parents: vec![-1, 0, 0, 1, 2], first_position: seqs[s].len() as u64 }
            })
            .collect();
        let out = be.step_tree(&reqs, cand);
        assert!(be.take_error().is_none(), "tree window failed");
        for (i, &s) in all.iter().enumerate() {
            for (j, c) in out[i].iter().enumerate() {
                let before = d.checked;
                row_check(be, s, i, j, c, format!("tree window, slot {s}, row {j}"), &mut d);
                d.tree_rows += d.checked - before;
            }
        }
        for &s in &all {
            be.commit_path(s, &[0]);
        }
    }
    d.copies[2] = copies(be);
    d
}

/// The report line every family's test prints.
pub fn report(family: &str, d: &Driven, vocab: usize, cand: usize, extra: &str) {
    eprintln!(
        "{family} full rows: {} rows matched (vocab {vocab}, top-{cand}; {} tied neighbours in those tops; {} tree rows); {} drafts \
         from the backend's drafter; {extra}",
        d.checked, d.ties, d.tree_rows, d.drafted
    );
    eprintln!(
        "{family} neutral slot {}: {} reads refused; host row copies {:?} (before any watch, after the prefill, at the end) for {} \
         watched prompts",
        d.neutral_slot, d.neutral_refused, d.copies, d.watched_prompts
    );
    assert!(d.nan_rows.is_empty(), "{family}: the device's own rows were NaN (not a reader fault): {:?}", d.nan_rows);
}
