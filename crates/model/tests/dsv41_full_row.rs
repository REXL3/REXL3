//! DeepSeek-V4.1 full-row readback (`Backend::full_row`, the sampling penalties' exact fallback) on one node. A two-node group, where each
//! rank computes half of the head, is in `dsv41_tp.rs`; what the model does for it is pinned here on its source.
//!
//! CPU tests (run everywhere): the backend over a runtime that keeps a host head output (`head_out`) the way the model keeps its
//! device one: a prompt's `LastRow` head writes row 0, a window's `AllRows` head writes row `r` at row `r`, and every head run writes
//! it again. Covered: a burst's prompt rows are the rows their heads wrote (kept on the host before the next prompt's head ran);
//! step rows map request and row to the window's row; a tree step, which runs one window per root-to-leaf path and then the chain
//! requests' window, reads every row from the window that verified it (the tree round on slot 0 and the per-path windows of other
//! trees), kept on the host as each window ran; a slot nobody watches makes no copy and every read of it is refused; a failed step and
//! a released slot read nothing stale; the model's own ordering is pinned on its source.
//!
//! GPU test (`#[ignore]`, `REXL3_DSV41_DIR`): `full_row_support::drive` on the served engine, every row checked against the device's
//! candidates, slot 0 neutral. `cargo test --release -p gb-model --test dsv41_full_row -- --ignored --nocapture --test-threads=1`

mod full_row_support;

use gb_engine::{Backend, FullRow, PrefillJob, RowAt, RowOutput, RowRequest, TreeRequest};
use gb_model::error::ModelError;
use gb_model::families::deepseek_v41::backend::Dsv41Backend;
use gb_model::families::deepseek_v41::model::DraftRound;
use gb_model::families::deepseek_v41::tp_runtime::Dsv41Runtime;
use gb_model::families::deepseek_v41::tree::{TreeRoundHost, TreeWindows};
use gb_model::forward::Candidates;
use gb_model::full_row::{HostRows, RowDtype, RowLayout};
use gb_model::rows::RowBatch;

const V: usize = 40;
const SLOTS: usize = 4;
const ROWS: usize = 64;
const CAND: usize = 8;

/// The logit of token `v` after `tok` at `pos` in `slot`: what the fake's head writes (deterministic, with ties).
fn logit(slot: usize, pos: usize, tok: u32, v: usize) -> f32 {
    (((slot * 131 + pos * 17 + tok as usize * 7 + v * 29) % 53) as f32 - 26.0) * 0.25
}

fn head_row(slot: usize, pos: usize, tok: u32) -> Vec<f32> {
    (0..V).map(|v| logit(slot, pos, tok, v)).collect()
}

/// A runtime with the model's head-output discipline on the host.
struct Fake {
    head: Vec<Vec<f32>>,
    rows: Option<HostRows>,
    fail: bool,
    /// Path windows the tree round ran (`tree_path_window`).
    path_windows: usize,
}

impl Fake {
    fn new() -> Self {
        Self {
            head: vec![vec![0.0; V]; ROWS],
            rows: Some(HostRows::new(SLOTS, RowLayout { dtype: RowDtype::F16, stride: V, valid: V })),
            fail: false,
            path_windows: 0,
        }
    }
    fn candidates_of(&self, rows: usize, count: usize) -> Candidates {
        let (mut ids, mut vals) = (Vec::new(), Vec::new());
        for r in 0..rows {
            for (i, b) in full_row_support::host_top(&self.head[r], count) {
                ids.push(i as i32);
                vals.push(f32::from_bits(b));
            }
        }
        Candidates { rows, count, ids, vals }
    }
    /// One window: head rows `0..n` for `slot`'s rows at `p0..`.
    fn window(&mut self, slot: usize, p0: usize, tokens: &[u32], count: usize) -> Result<Candidates, ModelError> {
        if self.fail {
            return Err(ModelError::Request("a failed window".into()));
        }
        for (j, &t) in tokens.iter().enumerate() {
            self.head[j] = head_row(slot, p0 + j, t);
        }
        Ok(self.candidates_of(tokens.len(), count))
    }
}

impl TreeRoundHost for Fake {
    /// As `Dsv41Model::tree_path_window`: one chain window on slot 0, its head output the round's last.
    fn tree_path_window(&mut self, tokens: &[u32], first_position: u64, candidates: usize) -> Result<Vec<RowOutput>, String> {
        self.path_windows += 1;
        let c = self.window(0, first_position as usize, tokens, candidates).map_err(|e| e.to_string())?;
        Ok((0..c.rows).map(|r| out_row(&c, r)).collect())
    }
    fn tree_commit_window(&mut self, _: usize, _: usize, _: &[u32]) -> Result<(), String> {
        Ok(())
    }
    fn tree_drop_round(&mut self) -> Result<(), String> {
        Ok(())
    }
}

fn out_row(c: &Candidates, r: usize) -> RowOutput {
    let s = r * c.count..(r + 1) * c.count;
    RowOutput { ids: c.ids[s.clone()].iter().map(|&i| i as u32).collect(), values: c.vals[s].to_vec() }
}

impl Dsv41Runtime for Fake {
    fn vocab_size(&self) -> usize {
        V
    }
    fn has_mtp(&self) -> bool {
        false
    }
    fn chunk_rows(&self) -> usize {
        4
    }
    fn trees_capable(&self) -> bool {
        true
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        if let Some(h) = self.rows.as_mut() {
            h.forget(slot);
        }
        Ok(())
    }
    fn end_slot(&mut self, slot: usize) {
        if let Some(h) = self.rows.as_mut() {
            h.forget(slot);
        }
    }
    /// As `Dsv41Model::prefill_chunk_ex`'s leaf: a `LastRow` head writes row 0, its candidates are cut, and a watched slot's row is
    /// kept before the call returns.
    fn prefill_chunk(
        &mut self,
        slot: usize,
        start: usize,
        tokens: &[u32],
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        let Some(count) = want else { return Ok(None) };
        let last = tokens.len() - 1;
        self.head[0] = head_row(slot, start + last, tokens[last]);
        let c = self.candidates_of(1, count);
        let row = self.head[0].clone();
        if let Some(h) = self.rows.as_mut() {
            h.keep_with(slot, 0, || Ok::<_, ModelError>(row))?;
        }
        Ok(Some(c))
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        if self.fail {
            return Err(ModelError::Request("a failed window".into()));
        }
        for r in 0..b.rows {
            self.head[r] = head_row(b.row_slot[r] as usize, b.positions[r] as usize, b.ids[r] as u32);
        }
        Ok(self.candidates_of(b.rows, count))
    }
    fn commit(&mut self, _: usize, _: usize) {}
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn prefill_logits_last_row(&mut self, _: usize, _: usize, _: &[u32]) -> Result<Vec<f32>, ModelError> {
        Err(ModelError::Request("no readout on this fake".into()))
    }
    fn prefill_logits_rows(&mut self, _: usize, _: usize, _: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        Err(ModelError::Request("no readout on this fake".into()))
    }
    fn propose_mtp(&mut self, _: usize, _: &[u32], _: usize) -> Result<Option<DraftRound>, ModelError> {
        Ok(None)
    }
    fn head_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        self.head.get(row).cloned().ok_or_else(|| ModelError::Request(format!("head row {row}")))
    }
    fn host_rows(&self) -> Option<&HostRows> {
        self.rows.as_ref()
    }
    fn host_rows_mut(&mut self) -> Option<&mut HostRows> {
        self.rows.as_mut()
    }
}

fn row(full: FullRow, what: &str) -> Vec<f32> {
    match full {
        FullRow::Row(r) => r,
        FullRow::Unsupported(why) => panic!("{what}: no row ({why})"),
    }
}

fn refused(full: FullRow) -> bool {
    matches!(full, FullRow::Unsupported(_))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Prefill `prompt` in `slot` slice by slice (chunk 4): the last slice's candidates.
fn prefill(b: &mut Dsv41Backend<Fake>, slot: usize, prompt: &[u32]) -> RowOutput {
    let mut done = 0;
    loop {
        let s = b.prefill_slice(slot, prompt, &[], done, CAND);
        assert!(b.take_error().is_none());
        done = s.done;
        if let Some(r) = s.row {
            return r;
        }
    }
}

#[test]
fn a_prompt_row_is_the_row_its_head_wrote_before_the_next_prompt_wrote_the_head_again() {
    let mut b = Dsv41Backend::new(Fake::new());
    for s in [1, 2] {
        b.watch_full_rows(s, true);
    }
    let (p1, p2): (Vec<u32>, Vec<u32>) = ((1..11).collect(), (5..12).collect());
    let prompts = [&p1, &p2];
    let mut done = [0usize; 2];
    let mut rows: [Option<RowOutput>; 2] = [None, None];
    while rows.iter().any(Option::is_none) {
        let open: Vec<usize> = (0..2).filter(|&k| rows[k].is_none()).collect();
        let jobs: Vec<PrefillJob<'_>> = open
            .iter()
            .map(|&k| PrefillJob { slot: k + 1, prompt: prompts[k], images: &[], done: done[k], candidates: CAND })
            .collect();
        let steps = b.prefill_slices(&jobs);
        assert!(b.take_error().is_none());
        for (&k, st) in open.iter().zip(steps) {
            done[k] = st.done;
            rows[k] = st.row;
        }
    }
    assert_eq!(bits(&b.m.head[0]), bits(&head_row(1, 9, 10)), "slot 1's head ran last");
    for (k, p) in prompts.iter().enumerate() {
        let slot = k + 1;
        let full = row(b.full_row(RowAt::Prefill { slot }), &format!("prompt row of slot {slot}"));
        assert_eq!(bits(&full), bits(&head_row(slot, p.len() - 1, p[p.len() - 1])), "slot {slot}");
        let cand = rows[k].as_ref().unwrap();
        for (&id, &v) in cand.ids.iter().zip(&cand.values) {
            assert_eq!(full[id as usize].to_bits(), v.to_bits(), "slot {slot}: candidate {id}");
        }
    }
    assert_eq!(b.full_row_copies(), 2, "one host copy per watched prompt, at its last slice only");
}

#[test]
fn step_rows_map_each_request_to_its_window_rows() {
    let mut b = Dsv41Backend::new(Fake::new());
    for s in [1, 2] {
        b.watch_full_rows(s, true);
        prefill(&mut b, s, &[7, 8, 9]);
    }
    let reqs = [
        RowRequest { slot: 1, first_position: 3, tokens: vec![4] },
        RowRequest { slot: 2, first_position: 3, tokens: vec![6, 3, 2] },
    ];
    let out = b.step(&reqs, CAND);
    for (i, q) in reqs.iter().enumerate() {
        for (j, &t) in q.tokens.iter().enumerate() {
            let full = row(b.full_row(RowAt::Step { req: i, row: j }), &format!("request {i} row {j}"));
            assert_eq!(bits(&full), bits(&head_row(q.slot, 3 + j, t)), "request {i} row {j}");
            assert_eq!(full[out[i][j].ids[0] as usize].to_bits(), out[i][j].values[0].to_bits());
        }
    }
    assert!(refused(b.full_row(RowAt::Step { req: 0, row: 1 })), "past the request's rows");
    assert!(refused(b.full_row(RowAt::Step { req: 2, row: 0 })), "past the step's requests");
    assert_eq!(b.full_row_copies(), 2, "a step's rows are read from the head output, never copied");
}

/// A tree step: the tree round on slot 0 runs one window per root-to-leaf path, the chain requests ride one window last, and every
/// window writes the head output again. Each row reads what the window that verified it wrote (`TreeWindows::designated`).
#[test]
fn a_tree_step_reads_every_row_from_the_window_that_verified_it() {
    let mut b = Dsv41Backend::new(Fake::new());
    for s in [0, 1, 3] {
        b.watch_full_rows(s, true);
    }
    for s in 0..SLOTS {
        prefill(&mut b, s, &[7, 8, 9]);
    }
    let tree = |slot: usize, base: u32| TreeRequest {
        slot,
        tokens: vec![base, base + 1, base + 2, base + 3, base + 4],
        parents: vec![-1, 0, 0, 1, 2],
        first_position: 3,
    };
    let chain = |slot: usize, toks: Vec<u32>| TreeRequest {
        slot,
        parents: (0..toks.len() as i32).map(|i| i - 1).collect(),
        tokens: toks,
        first_position: 3,
    };
    let check = |b: &mut Dsv41Backend<Fake>, reqs: &[TreeRequest], out: &[Vec<RowOutput>], watched: &[usize]| {
        for (i, q) in reqs.iter().enumerate() {
            // a chain is its own window (row r at r); a tree's row is read from its designated path's window
            let plan = (!q.is_chain()).then(|| TreeWindows::plan(&q.tokens, &q.parents, q.first_position, 64).unwrap());
            for (r, &t) in q.tokens.iter().enumerate() {
                let got = b.full_row(RowAt::Step { req: i, row: r });
                if !watched.contains(&q.slot) {
                    assert!(refused(got), "slot {} is not watched", q.slot);
                    continue;
                }
                let full = row(got, &format!("request {i} row {r}"));
                let at = plan.as_ref().map_or(r, |p| p.designated(r).1);
                assert_eq!(bits(&full), bits(&head_row(q.slot, 3 + at, t)), "request {i} (slot {}) row {r}", q.slot);
                assert_eq!(full[out[i][r].ids[0] as usize].to_bits(), out[i][r].values[0].to_bits());
            }
        }
    };
    // the tree round (one tree, on slot 0) beside a watched and an unwatched chain
    let reqs = [chain(1, vec![4, 5]), tree(0, 10), chain(2, vec![6, 7, 8])];
    let out = b.step_tree(&reqs, CAND);
    assert!(b.take_error().is_none());
    assert_eq!(b.m.path_windows, 2, "the tree round ran one window per root-to-leaf path");
    check(&mut b, &reqs, &out, &[0, 1, 3]);
    let after_round = b.full_row_copies();
    for s in [0, 1, 2, 3] {
        b.commit_path(s, &[0]);
    }
    // two trees: each is verified per root-to-leaf path through the plain window (`verify_degraded`)
    let reqs = [tree(0, 20), tree(3, 30), chain(1, vec![9])];
    let out = b.step_tree(&reqs, CAND);
    assert!(b.take_error().is_none());
    check(&mut b, &reqs, &out, &[0, 1, 3]);
    assert_eq!(b.full_row_copies() - after_round, 5 + 5 + 1, "one host copy per watched row of the step");
    // a plain step afterwards reads the live head output again, never the tree step's entries
    for s in [0, 1, 3] {
        b.commit_path(s, &[0]);
    }
    let q = [RowRequest { slot: 3, first_position: 4, tokens: vec![5, 6] }];
    b.step(&q, CAND);
    assert_eq!(bits(&row(b.full_row(RowAt::Step { req: 0, row: 1 }), "plain step")), bits(&head_row(3, 5, 6)));
}

#[test]
fn a_slot_nobody_watches_copies_nothing_and_every_read_of_it_is_refused() {
    let mut b = Dsv41Backend::new(Fake::new());
    assert!(matches!(b.full_rows(), gb_engine::FullRows::Readable));
    prefill(&mut b, 0, &[1, 2, 3, 4, 5]);
    b.step(&[RowRequest { slot: 0, first_position: 5, tokens: vec![9] }], CAND);
    assert_eq!(b.full_row_copies(), 0, "no copy while no slot is watched");
    assert!(refused(b.full_row(RowAt::Prefill { slot: 0 })));
    assert!(refused(b.full_row(RowAt::Step { req: 0, row: 0 })));
    b.watch_full_rows(1, true);
    prefill(&mut b, 1, &[1, 2, 3]);
    prefill(&mut b, 0, &[4, 5, 6]);
    assert_eq!(b.full_row_copies(), 1, "only the watched prompt is copied");
    assert!(refused(b.full_row(RowAt::Prefill { slot: 0 })));
    let mut none = Fake::new();
    none.rows = None;
    let mut b = Dsv41Backend::new(none);
    assert!(matches!(b.full_rows(), gb_engine::FullRows::Unsupported(_)));
    b.watch_full_rows(1, true);
    prefill(&mut b, 1, &[1, 2]);
    assert!(refused(b.full_row(RowAt::Prefill { slot: 1 })));
}

#[test]
fn a_failed_step_and_a_released_slot_read_nothing_stale() {
    let mut b = Dsv41Backend::new(Fake::new());
    b.watch_full_rows(1, true);
    prefill(&mut b, 1, &[1, 2, 3]);
    let req = [RowRequest { slot: 1, first_position: 3, tokens: vec![2] }];
    b.step(&req, CAND);
    assert!(!refused(b.full_row(RowAt::Step { req: 0, row: 0 })));
    b.m.fail = true;
    assert!(b.step(&req, CAND)[0][0].values[0].is_nan());
    assert!(b.take_error().is_some());
    assert!(refused(b.full_row(RowAt::Step { req: 0, row: 0 })), "the failed step's rows");
    b.m.fail = false;
    b.release(1);
    assert!(!b.m.host_rows().unwrap().watched(1), "a release unwatches the slot");
    b.watch_full_rows(1, true);
    assert!(refused(b.full_row(RowAt::Prefill { slot: 1 })), "a new request never reads the last one's prompt row");
    prefill(&mut b, 1, &[9, 9]);
    assert_eq!(bits(&row(b.full_row(RowAt::Prefill { slot: 1 }), "new prompt")), bits(&head_row(1, 1, 9)));
}

/// The source of `fn name` in `src` (to its next function).
fn body(src: &'static str, start: &str) -> &'static str {
    let at = src.find(start).unwrap_or_else(|| panic!("{start} not found"));
    let rest = &src[at + start.len()..];
    let end =
        ["\n    pub fn ", "\n    fn ", "\npub fn ", "\nfn "].iter().filter_map(|p| rest.find(p)).min().unwrap_or(rest.len());
    &rest[..end]
}

/// The real model keeps the prompt row where the fake does: at the leaf of `prefill_chunk_ex` that ran the `LastRow` head, after its
/// top-k and before it returns (the recursive splitter above it keeps nothing). The `LastRow` head writes row 0 of `head_out`, the DSpark
/// draft round never writes it, and `head_row` reads the buffer.
#[test]
fn the_model_keeps_the_prompt_row_at_the_head_that_wrote_it() {
    let model = include_str!("../src/families/deepseek_v41/model.rs");
    let ex = body(model, "    pub fn prefill_chunk_ex(");
    let leaf = &ex[ex.find("self.forward(&b, Mode::Prefill, head)?;").expect("the leaf's forward")..];
    let (cand, keep) = (leaf.find("self.candidates_of(1, n)").unwrap(), leaf.find("self.prompt_rows.keep(").unwrap());
    assert!(cand < keep, "kept after the head and its top-k");
    assert_eq!(ex.matches("prompt_rows.keep(").count(), 1, "kept once, at the leaf");
    // a rank that computed half of the head holds half a row beside stale values: it keeps none, the leader reads the row whole
    let whole = leaf.find("if !self.head_is_split() {").expect("the leaf asks whether its row is whole");
    assert!(whole < keep && !leaf[whole..keep].contains('}'), "only a whole row is kept");
    let lm = &model[model.find("Op::LmHead => {").unwrap()..];
    let lm = &lm[..lm.find("if let Some(t0) = t_op").unwrap()];
    // both head formats write through this one view, which starts at row 0
    assert!(lm.contains("Head::LastRow => 1") && lm.contains("let mut yv = s.head_out.subview(0,"));
    assert!(lm.contains("dev.head.logits(&xv, &mut yv,") && !lm.contains("head_out.ptr"));
    for f in ["    pub fn propose_mtp_sampled(", "    pub fn propose_mtp("] {
        assert!(!body(model, f).contains("head_out"), "{f} writes no head output");
    }
    let hr = body(model, "    pub fn head_row(");
    assert!(hr.contains("read_row(&self.s.head_out") && !hr.contains("forward("));
    // both readers of whole rows fetch the peer's half first, and nothing else exchanges it
    for reader in [hr, body(model, "    fn head_rows(")] {
        let fetch = reader.find("self.gather_head()?;").expect("a reader of whole rows fetches the peer's half");
        assert!(fetch < reader.find("self.s.head_out").unwrap());
    }
    assert_eq!(model.matches("lm_head_gather_full(").count(), 1);
}

#[test]
#[ignore = "needs REXL3_DSV41_DIR and a CUDA device"]
fn full_row_matches_device_candidates() {
    let Some(dir) = std::env::var_os("REXL3_DSV41_DIR").map(std::path::PathBuf::from) else {
        return eprintln!("not run: REXL3_DSV41_DIR is not set");
    };
    assert!(gb_cuda::device_available(), "a stub run is not a qualification");
    let mut o = gb_model::serve::ServeOptions::new(dir);
    o.slots = 4;
    o.max_model_len = 16_384;
    o.vision = None;
    let mut e = gb_model::families::deepseek_v41::engine::build_engine(&o).unwrap_or_else(|e| panic!("build: {e}"));
    let be = &mut e.backend;
    assert!(matches!(be.full_rows(), gb_engine::FullRows::Readable));
    let vocab = be.vocab_size();
    let d = full_row_support::drive(be, &[300, 1500, 77, 2600], 64, 120_000, true, |b| b.full_row_copies());
    full_row_support::report("deepseek-v4.1", &d, vocab, 64, "served engine's drafter and prefix cache");
}
