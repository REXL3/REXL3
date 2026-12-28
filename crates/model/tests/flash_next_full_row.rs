//! Flash-Next / Qwen4-MoE full-row readback (`Backend::full_row`, the sampling penalties' exact fallback).
//!
//! CPU tests (run everywhere): the backend over a runtime that keeps a host "logits buffer" the way the model keeps its device one. The
//! hazard of this family is that the MTP head writes the same buffer: `mtp_after_prefill` runs it right after a prompt's head, inside
//! the same `prefill_slice` call, and `mtp_propose` runs it in the engine's draft round, before the window. The fake poisons the buffer
//! with NaN in both, so a reader that read the live buffer at the wrong time returns NaN instead of the row the candidates were cut
//! from. Covered: the prompt row is the one its head wrote (kept on the host before the MTP head ran), in a burst too; step rows map
//! request and row to the window's row, through `step` and the greedy gather of `step_verified`; a slot nobody watches makes no copy
//! and every read of it is refused; a failed step and a released slot read nothing stale; the model's own ordering (`prefill_chunk`
//! keeps the row before its callers run the MTP head) is pinned on its source.
//!
//! GPU tests (`#[ignore]`, real packs: `REXL3_FLASH_NEXT_DIR`, `REXL3_QWEN4_DIR`): `full_row_support::drive` on the served engine,
//! every row checked against the device's candidates, slot 0 neutral.
//! `cargo test --release -p gb-model --test flash_next_full_row -- --ignored --nocapture --test-threads=1`

mod full_row_support;

use gb_engine::{Backend, FullRow, PrefillJob, ProposeRequest, RowAt, RowRequest};
use gb_model::error::ModelError;
use gb_model::families::qwen_flash_next::backend::{FlashNextBackend, FlashNextRuntime};
use gb_model::forward::{Candidates, PrefillPath};
use gb_model::full_row::{HostRows, RowDtype, RowLayout};
use gb_model::rows::RowBatch;

const V: usize = 40;
const SLOTS: usize = 4;
const ROWS: usize = 16;
const CAND: usize = 8;

/// The logit of token `v` after `tok` at `pos` in `slot`: what the fake's head writes (deterministic, with ties).
fn logit(slot: usize, pos: usize, tok: u32, v: usize) -> f32 {
    (((slot * 131 + pos * 17 + tok as usize * 7 + v * 29) % 53) as f32 - 26.0) * 0.5
}

fn head_row(slot: usize, pos: usize, tok: u32) -> Vec<f32> {
    (0..V).map(|v| logit(slot, pos, tok, v)).collect()
}

/// The top `count` of `row` as the device's top-k orders them: value descending, ties by the smaller id.
fn top(row: &[f32], count: usize) -> (Vec<i32>, Vec<f32>) {
    let t = full_row_support::host_top(row, count);
    (t.iter().map(|&(i, _)| i as i32).collect(), t.iter().map(|&(_, b)| f32::from_bits(b)).collect())
}

/// A runtime with the model's buffer discipline on the host: `buf` is the head output, written by every head the model runs.
struct Fake {
    buf: Vec<Vec<f32>>,
    rows: Option<HostRows>,
    fail: bool,
    dv: bool,
}

impl Fake {
    fn new() -> Self {
        Self {
            buf: vec![vec![0.0; V]; ROWS],
            rows: Some(HostRows::new(SLOTS, RowLayout { dtype: RowDtype::F32, stride: V, valid: V })),
            fail: false,
            dv: false,
        }
    }
    fn poison(&mut self) {
        for r in &mut self.buf {
            r.fill(f32::NAN);
        }
    }
    fn candidates_of(&self, rows: usize, count: usize) -> Candidates {
        let (mut ids, mut vals) = (Vec::new(), Vec::new());
        for r in 0..rows {
            let (i, v) = top(&self.buf[r], count);
            ids.extend(i);
            vals.extend(v);
        }
        Candidates { rows, count, ids, vals }
    }
}

impl FlashNextRuntime for Fake {
    fn vocab_size(&self) -> usize {
        V
    }
    fn has_mtp(&self) -> bool {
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
    /// As `FlashNextModel::prefill_chunk`: the last row's head writes buffer row 0, its candidates are cut, and a watched slot's row
    /// is kept before the call returns.
    fn prefill_chunk(&mut self, b: &RowBatch, _path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        let Some(count) = want else { return Ok(None) };
        let (slot, last) = (b.seq_slot[0] as usize, b.rows - 1);
        self.buf[0] = head_row(slot, b.positions[last] as usize, b.ids[last] as u32);
        let c = self.candidates_of(1, count);
        let row = self.buf[0].clone();
        if let Some(h) = self.rows.as_mut() {
            h.keep_with(slot, 0, || Ok::<_, ModelError>(row))?;
        }
        Ok(Some(c))
    }
    /// The MTP head over the chunk: it writes the head buffer again (`mtp_body` falls back to the full head).
    fn mtp_after_prefill(&mut self, _: usize, _: usize, _: &[u32], _: Option<u32>, _: PrefillPath) -> Result<(), ModelError> {
        self.poison();
        Ok(())
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        if self.fail {
            return Err(ModelError::Request("a failed window".into()));
        }
        for r in 0..b.rows {
            self.buf[r] = head_row(b.row_slot[r] as usize, b.positions[r] as usize, b.ids[r] as u32);
        }
        Ok(self.candidates_of(b.rows, count))
    }
    fn window_candidates_dv(&mut self, b: &RowBatch, count: usize) -> Result<Option<Candidates>, ModelError> {
        if !self.dv {
            return Ok(None);
        }
        let c = self.window_candidates(b, count)?;
        let (ids, vals) = (0..c.rows).map(|r| (c.ids[r * c.count], c.vals[r * c.count])).unzip();
        Ok(Some(Candidates { rows: c.rows, count: 1, ids, vals }))
    }
    fn commit(&mut self, _: usize, _: usize) {}
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    /// The draft round's MTP head: it writes the head buffer, before the window the engine verifies next.
    fn mtp_propose(&mut self, _: usize, _: &[u32], k: usize) -> Result<Vec<u32>, ModelError> {
        self.poison();
        Ok(vec![3; k])
    }
    fn window_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        self.buf.get(row).cloned().ok_or_else(|| ModelError::Request(format!("row {row}")))
    }
    fn host_rows(&self) -> Option<&HostRows> {
        self.rows.as_ref()
    }
    fn host_rows_mut(&mut self) -> Option<&mut HostRows> {
        self.rows.as_mut()
    }
}

fn backend() -> FlashNextBackend<Fake> {
    FlashNextBackend::with_runtime(Fake::new(), 4, 2, false)
}

fn row(full: FullRow, what: &str) -> Vec<f32> {
    match full {
        FullRow::Row(r) => r,
        FullRow::Unsupported(why) => panic!("{what}: no row ({why})"),
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Prefill `prompt` in `slot` slice by slice (chunk 4, MTP on): the last slice's candidates.
fn prefill(b: &mut FlashNextBackend<Fake>, slot: usize, prompt: &[u32]) -> gb_engine::RowOutput {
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
fn a_prompt_row_is_the_row_its_head_wrote_before_the_mtp_head_wrote_the_buffer_again() {
    let mut b = backend();
    for s in [1, 2] {
        b.watch_full_rows(s, true);
    }
    let (p1, p2): (Vec<u32>, Vec<u32>) = ((1..11).collect(), (5..12).collect());
    // both prompts in the same `prefill_slices` calls (chunk 4): slot 2's finishes a call before slot 1's, whose later slices and MTP
    // head write the buffer again before either row is read
    let prompts = [&p1, &p2];
    let mut done = [0usize; 2];
    let mut rows: [Option<gb_engine::RowOutput>; 2] = [None, None];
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
    assert!(b.m.buf[0][0].is_nan(), "the MTP head wrote the buffer after the last prompt's head");
    for (slot, p, cand) in [(1, &p1, rows[0].as_ref().unwrap()), (2, &p2, rows[1].as_ref().unwrap())] {
        let full = row(b.full_row(RowAt::Prefill { slot }), &format!("prompt row of slot {slot}"));
        let want = head_row(slot, p.len() - 1, p[p.len() - 1]);
        assert_eq!(bits(&full), bits(&want), "slot {slot}: the kept row is the prompt's head row");
        for (&id, &v) in cand.ids.iter().zip(&cand.values) {
            assert_eq!(full[id as usize].to_bits(), v.to_bits(), "slot {slot}: candidate {id}");
        }
    }
    assert_eq!(b.full_row_copies(), 2, "one host copy per watched prompt, at its last slice only");
}

#[test]
fn step_rows_map_each_request_to_its_window_rows_after_the_draft_round_wrote_the_buffer() {
    let mut b = backend();
    for s in [1, 2] {
        b.watch_full_rows(s, true);
        prefill(&mut b, s, &[7, 8, 9]);
    }
    let sampling = gb_sampling::Sampling::default();
    let (h1, h2) = ([7u32, 8, 9, 4], [7u32, 8, 9, 6]);
    let asks = [
        ProposeRequest { slot: 1, tokens: &h1, sampling: &sampling, max: 2 },
        ProposeRequest { slot: 2, tokens: &h2, sampling: &sampling, max: 2 },
    ];
    let drafts = b.draft_batch(&asks);
    assert!(drafts.iter().all(Option::is_some) && b.m.buf[0][0].is_nan(), "the draft round ran the MTP head");
    let reqs = [
        RowRequest { slot: 1, first_position: 3, tokens: vec![4] },
        RowRequest { slot: 2, first_position: 3, tokens: vec![6, 3, 3] },
    ];
    for verified in [false, true] {
        b.m.dv = verified;
        let out = if verified { b.step_verified(&reqs, CAND, &[true, true]) } else { b.step(&reqs, CAND) };
        for (i, q) in reqs.iter().enumerate() {
            for (j, &t) in q.tokens.iter().enumerate() {
                let full = row(b.full_row(RowAt::Step { req: i, row: j }), &format!("request {i} row {j}"));
                let want = head_row(q.slot, q.first_position as usize + j, t);
                assert_eq!(bits(&full), bits(&want), "verified={verified}: request {i} row {j}");
                assert_eq!(full[out[i][j].ids[0] as usize].to_bits(), out[i][j].values[0].to_bits());
            }
        }
        assert!(matches!(b.full_row(RowAt::Step { req: 1, row: 3 }), FullRow::Unsupported(_)), "past the request's rows");
        assert!(matches!(b.full_row(RowAt::Step { req: 2, row: 0 }), FullRow::Unsupported(_)), "past the step's requests");
    }
    assert_eq!(b.full_row_copies(), 2, "step rows are read from the window's buffer, never copied");
}

#[test]
fn a_slot_nobody_watches_copies_nothing_and_every_read_of_it_is_refused() {
    let mut b = backend();
    assert!(matches!(b.full_rows(), gb_engine::FullRows::Readable));
    prefill(&mut b, 0, &[1, 2, 3, 4, 5]);
    assert_eq!(b.full_row_copies(), 0, "no copy before any slot is watched");
    assert!(matches!(b.full_row(RowAt::Prefill { slot: 0 }), FullRow::Unsupported(_)));
    b.step(&[RowRequest { slot: 0, first_position: 5, tokens: vec![9] }], CAND);
    assert!(matches!(b.full_row(RowAt::Step { req: 0, row: 0 }), FullRow::Unsupported(_)));
    // a neutral slot beside a watched one in the same burst and window: only the watched one is read or copied
    b.watch_full_rows(1, true);
    prefill(&mut b, 1, &[1, 2, 3]);
    prefill(&mut b, 0, &[4, 5, 6]);
    assert_eq!(b.full_row_copies(), 1);
    assert!(matches!(b.full_row(RowAt::Prefill { slot: 0 }), FullRow::Unsupported(_)));
    let reqs =
        [RowRequest { slot: 0, first_position: 3, tokens: vec![1] }, RowRequest { slot: 1, first_position: 3, tokens: vec![2] }];
    b.step(&reqs, CAND);
    assert!(matches!(b.full_row(RowAt::Step { req: 0, row: 0 }), FullRow::Unsupported(_)));
    assert!(matches!(b.full_row(RowAt::Step { req: 1, row: 0 }), FullRow::Row(_)));
    assert_eq!(b.full_row_copies(), 1);
    // a runtime that keeps no rows declares it
    let mut none = Fake::new();
    none.rows = None;
    let mut b = FlashNextBackend::with_runtime(none, 4, 2, false);
    assert!(matches!(b.full_rows(), gb_engine::FullRows::Unsupported(_)));
    b.watch_full_rows(1, true);
    prefill(&mut b, 1, &[1, 2]);
    assert!(matches!(b.full_row(RowAt::Prefill { slot: 1 }), FullRow::Unsupported(_)));
}

#[test]
fn a_failed_step_and_a_released_slot_read_nothing_stale() {
    let mut b = backend();
    b.watch_full_rows(1, true);
    prefill(&mut b, 1, &[1, 2, 3]);
    let req = [RowRequest { slot: 1, first_position: 3, tokens: vec![2] }];
    b.step(&req, CAND);
    assert!(matches!(b.full_row(RowAt::Step { req: 0, row: 0 }), FullRow::Row(_)));
    b.m.fail = true;
    assert!(b.step(&req, CAND)[0][0].values[0].is_nan());
    assert!(b.take_error().is_some());
    assert!(matches!(b.full_row(RowAt::Step { req: 0, row: 0 }), FullRow::Unsupported(_)), "the failed step's rows");
    b.m.fail = false;
    b.release(1);
    assert!(!b.m.host_rows().unwrap().watched(1), "a release unwatches the slot");
    assert!(matches!(b.full_row(RowAt::Prefill { slot: 1 }), FullRow::Unsupported(_)));
    // the slot's next request is watched afresh and reads its own prompt, never the last one's
    b.watch_full_rows(1, true);
    assert!(matches!(b.full_row(RowAt::Prefill { slot: 1 }), FullRow::Unsupported(_)));
    prefill(&mut b, 1, &[9, 9]);
    assert_eq!(bits(&row(b.full_row(RowAt::Prefill { slot: 1 }), "new prompt")), bits(&head_row(1, 1, 9)));
}

/// The real model keeps the prompt row where the fake does: in `prefill_chunk`, after the one-row head and its top-k and before it
/// returns, so before any caller (`run_chunk`, `prefix::slice_with_cuts`) runs `mtp_after_prefill`, whose head writes the same buffer.
#[test]
fn the_model_keeps_the_prompt_row_before_its_callers_run_the_mtp_head() {
    let model = include_str!("../src/families/qwen_flash_next/model.rs");
    let body = |src: &'static str, start: &str| -> &'static str {
        let at = src.find(start).unwrap_or_else(|| panic!("{start} not found"));
        let rest = &src[at + start.len()..];
        let end =
            ["\n    pub fn ", "\n    fn ", "\npub fn ", "\nfn "].iter().filter_map(|p| rest.find(p)).min().unwrap_or(rest.len());
        &rest[..end]
    };
    // `prefill_chunk` is `prefill_chunk_cuts` without snapshots
    assert!(body(model, "    pub fn prefill_chunk(").contains("self.prefill_chunk_cuts("));
    let chunk = body(model, "    pub(crate) fn prefill_chunk_cuts(");
    let (head, keep) = (chunk.find("candidates_of_last_row(").unwrap(), chunk.find("self.prompt_rows.keep(").unwrap());
    assert!(head < keep, "the row is kept after the head wrote it");
    assert!(
        !["mtp_after_prefill(", "mtp_prefill_body(", "mtp_body(", "mtp_chain("].iter().any(|c| chunk.contains(c)),
        "no MTP head in it"
    );
    // the hazard the keep exists for: the MTP head writes the trunk's logits buffer
    assert!(body(model, "    fn mtp_body(").contains("&mut self.logits"));
    let prefix = include_str!("../src/families/qwen_flash_next/prefix.rs");
    let slice = body(prefix, "pub(crate) fn slice_with_cuts_as(");
    assert!(slice.find("m.prefill_chunk(").unwrap() < slice.find("m.mtp_after_prefill(").unwrap());
    assert!(slice.find("m.prefill_chunk_cuts(").unwrap() < slice.find("m.mtp_after_prefill_cuts(").unwrap());
    // the step rows: the window's head writes `logits` and its top-k reads it; `window_row` reads that buffer, never a head
    assert!(body(model, "    fn window_body(").contains("&mut self.logits"));
    assert!(!body(model, "    pub fn window_row(").contains("forward("));
}

fn served(env: &str) -> Option<gb_engine::Engine<FlashNextBackend>> {
    let Some(dir) = std::env::var_os(env).map(std::path::PathBuf::from) else {
        eprintln!("not run: {env} is not set");
        return None;
    };
    assert!(gb_cuda::device_available(), "a stub run is not a qualification");
    let mut o = gb_model::serve::ServeOptions::new(dir);
    o.slots = 4;
    o.max_model_len = 16_384;
    o.vision = None;
    Some(gb_model::families::qwen_flash_next::engine::build_engine(&o).unwrap_or_else(|e| panic!("build: {e}")))
}

fn real(env: &str, family: &str) {
    let Some(mut e) = served(env) else { return };
    let be = &mut e.backend;
    assert!(matches!(be.full_rows(), gb_engine::FullRows::Readable));
    let vocab = be.vocab_size();
    let d = full_row_support::drive(be, &[300, 1500, 77, 2600], 64, 120_000, false, |b| b.full_row_copies());
    full_row_support::report(family, &d, vocab, 64, "served engine's drafter and prefix cache");
}

#[test]
#[ignore = "needs REXL3_FLASH_NEXT_DIR and a CUDA device"]
fn flash_next_full_row_matches_device_candidates() {
    real("REXL3_FLASH_NEXT_DIR", "qwen3.8-flash-next");
}

#[test]
#[ignore = "needs REXL3_QWEN4_DIR and a CUDA device"]
fn qwen4_full_row_matches_device_candidates() {
    real("REXL3_QWEN4_DIR", "qwen4-moe");
}
