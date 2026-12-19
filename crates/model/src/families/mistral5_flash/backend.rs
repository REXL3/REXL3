//! `gb_engine::Backend` and `crate::lockstep::LockstepRuntime` for Mistral 5 Flash.

use super::model::Mistral5Model;
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::lockstep::{CallReply, Dec, Enc, FamilyCall, LockstepRuntime, TpLeader, WireError};
use crate::rows::RowBatch;
use gb_engine::{
    Backend, BackendError, FreePages, FullRow, FullRows, GraphTelemetry, ImageSpan, PrefillStep, PrefixStore, ProposeRequest,
    RowAt, RowLimit, RowOutput, RowRequest, StepBudgetSource,
};

const K_M5_MTP_DRAFT: u8 = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum M5Call {
    MtpDraft { slot: u32, max_drafts: u32, tokens: Vec<u32> },
}

fn fnv1a_drafts(d: &Option<Vec<u32>>) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x100000001b3);
    };
    match d {
        None => mix(&mut h, 0),
        Some(v) => {
            mix(&mut h, 1);
            mix(&mut h, v.len() as u64);
            for &t in v {
                mix(&mut h, t as u64);
            }
        }
    }
    h
}

impl FamilyCall for M5Call {
    type Facts = ();
    fn kind(&self) -> u8 {
        match self {
            M5Call::MtpDraft { .. } => K_M5_MTP_DRAFT,
        }
    }
    fn name(&self) -> &'static str {
        match self {
            M5Call::MtpDraft { .. } => "m5_mtp_draft",
        }
    }
    fn encode(&self, e: &mut Enc) {
        match self {
            M5Call::MtpDraft { slot, max_drafts, tokens } => {
                e.u32(*slot);
                e.u32(*max_drafts);
                e.u32s(tokens);
            }
        }
    }
    fn decode(kind: u8, d: &mut Dec<'_>) -> Result<Option<Self>, WireError> {
        if kind != K_M5_MTP_DRAFT {
            return Ok(None);
        }
        let slot = d.u32("m5.slot")?;
        let max_drafts = d.u32("m5.max_drafts")?;
        let tokens = d.u32s("m5.tokens")?;
        Ok(Some(M5Call::MtpDraft { slot, max_drafts, tokens }))
    }
    fn encode_facts(_: &(), _: &mut Enc) {}
    fn decode_facts(_: &mut Dec<'_>) -> Result<(), WireError> {
        Ok(())
    }
    fn check_facts(_: &(), _: &(), _: u32) -> Vec<String> {
        Vec::new()
    }
}

fn rows_to_candidates(outs: &[RowOutput]) -> Candidates {
    let rows = outs.len();
    let count = outs.first().map_or(0, |r| r.ids.len());
    let mut ids = Vec::with_capacity(rows * count);
    let mut vals = Vec::with_capacity(rows * count);
    for r in outs {
        for &id in &r.ids {
            ids.push(id as i32);
        }
        vals.extend_from_slice(&r.values);
    }
    Candidates { rows, count, ids, vals }
}

fn candidates_to_rows(c: &Candidates) -> Vec<RowOutput> {
    let mut out = Vec::with_capacity(c.rows);
    for r in 0..c.rows {
        let base = r * c.count;
        let ids = c.ids[base..base + c.count].iter().map(|&id| id as u32).collect();
        let values = c.vals[base..base + c.count].to_vec();
        out.push(RowOutput { ids, values });
    }
    out
}

fn nan_row(k: usize) -> RowOutput {
    RowOutput { ids: vec![0; k.max(1)], values: vec![f32::NAN; k.max(1)] }
}

/// Runtime adapter implementing `LockstepRuntime` directly over `Mistral5Model`
/// (used identically on rank 0 inside `TpLeader` and on followers inside `run_follower`).
pub struct Mistral5Runtime {
    pub model: Mistral5Model,
}

impl LockstepRuntime for Mistral5Runtime {
    type Call = M5Call;

    fn vocab_size(&self) -> usize {
        self.model.cfg.vocab_size
    }

    fn has_mtp(&self) -> bool {
        self.model.has_mtp()
    }

    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.model.begin_slot(slot)
    }

    fn end_slot(&mut self, slot: usize) {
        self.model.end_slot(slot);
    }

    fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        if b.n_seq() == 0 {
            return Ok(None);
        }
        let slot = b.seq_slot[0] as usize;
        let range = b.seq_rows(0);
        let pos = b.positions[range.start] as usize;
        let toks: Vec<u32> = b.ids[range].iter().map(|&id| id as u32).collect();
        let outs = self.model.forward_rows(slot, &toks, pos, want, true)?;
        if want.is_some() {
            Ok(Some(rows_to_candidates(&outs)))
        } else {
            Ok(None)
        }
    }

    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        let mut all_outs = Vec::with_capacity(b.rows);
        for si in 0..b.n_seq() {
            let slot = b.seq_slot[si] as usize;
            let range = b.seq_rows(si);
            let pos = b.positions[range.start] as usize;
            let toks: Vec<u32> = b.ids[range].iter().map(|&id| id as u32).collect();
            let outs = self.model.forward_rows(slot, &toks, pos, Some(count), false)?;
            all_outs.extend(outs);
        }
        Ok(rows_to_candidates(&all_outs))
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        self.model.commit_slot(slot, keep);
    }

    fn flush(&mut self) -> Result<(), ModelError> {
        self.model.st.sync().map_err(|e| ModelError::Config(format!("stream sync: {e}")))
    }

    fn local_window_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        self.model.read_last_logits_row(row)
    }

    fn apply_call(&mut self, _seq: u64, call: Self::Call) -> Result<CallReply, ModelError> {
        match call {
            M5Call::MtpDraft { slot, max_drafts, tokens } => {
                let d = self.model.mtp_draft(slot as usize, &tokens, max_drafts as usize)?;
                Ok(CallReply::digest(fnv1a_drafts(&d)))
            }
        }
    }
}

/// Engine backend wrapping either a standalone `Mistral5Runtime` (TP=1) or a `TpLeader<Mistral5Runtime>` (TP=N).
pub enum Mistral5Driver {
    Single(Mistral5Runtime),
    Tp(TpLeader<Mistral5Runtime>),
}

pub struct Mistral5Backend {
    pub driver: Mistral5Driver,
    pub vocab: usize,
    pub prefill_chunk: usize,
    pub max_rows: usize,
    pub error: Option<BackendError>,
    pub fatal: Option<BackendError>,
    pub last_step_offsets: Vec<usize>,
    pub last_prefill_slot: Option<usize>,
}

impl Mistral5Backend {
    pub fn single(model: Mistral5Model, prefill_chunk: usize) -> Self {
        let vocab = model.cfg.vocab_size;
        let max_rows = model.max_rows;
        Self {
            driver: Mistral5Driver::Single(Mistral5Runtime { model }),
            vocab,
            prefill_chunk: prefill_chunk.min(max_rows).max(1),
            max_rows,
            error: None,
            fatal: None,
            last_step_offsets: Vec::new(),
            last_prefill_slot: None,
        }
    }

    pub fn has_mtp(&self) -> bool {
        match &self.driver {
            Mistral5Driver::Single(r) => r.model.has_mtp(),
            Mistral5Driver::Tp(l) => l.inner().model.has_mtp(),
        }
    }

    pub fn tp(leader: TpLeader<Mistral5Runtime>, vocab: usize, max_rows: usize, prefill_chunk: usize) -> Self {
        Self {
            driver: Mistral5Driver::Tp(leader),
            vocab,
            prefill_chunk: prefill_chunk.min(max_rows).max(1),
            max_rows,
            error: None,
            fatal: None,
            last_step_offsets: Vec::new(),
            last_prefill_slot: None,
        }
    }

    fn record_err(&mut self, what: &str, e: ModelError) {
        let fatal = matches!(self.driver, Mistral5Driver::Tp(_));
        let be =
            if fatal { BackendError::fatal(format!("{what}: {e}")) } else { BackendError::retryable(format!("{what}: {e}")) };
        if fatal {
            self.fatal = Some(be.clone());
        }
        if self.error.is_none() {
            self.error = Some(be);
        }
    }

    fn run_begin(&mut self, slot: usize) -> Result<(), ModelError> {
        match &mut self.driver {
            Mistral5Driver::Single(rt) => rt.begin_slot(slot),
            Mistral5Driver::Tp(tp) => tp.begin_slot(slot),
        }
    }

    fn run_end(&mut self, slot: usize) {
        match &mut self.driver {
            Mistral5Driver::Single(rt) => rt.end_slot(slot),
            Mistral5Driver::Tp(tp) => {
                let _ = tp.end_slot(slot);
            }
        }
    }

    fn run_prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        match &mut self.driver {
            Mistral5Driver::Single(rt) => rt.prefill_chunk(b, want),
            Mistral5Driver::Tp(tp) => tp.prefill_chunk(b, want),
        }
    }

    fn run_window(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        match &mut self.driver {
            Mistral5Driver::Single(rt) => rt.window_candidates(b, count),
            Mistral5Driver::Tp(tp) => tp.window_candidates(b, count),
        }
    }

    fn run_commit(&mut self, slot: usize, keep: usize) {
        match &mut self.driver {
            Mistral5Driver::Single(rt) => rt.commit(slot, keep),
            Mistral5Driver::Tp(tp) => {
                let _ = tp.commit(slot, keep);
            }
        }
    }

    fn run_local_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        match &mut self.driver {
            Mistral5Driver::Single(rt) => rt.local_window_row(row),
            Mistral5Driver::Tp(tp) => tp.run_local(|rt| rt.local_window_row(row)),
        }
    }
}

impl Backend for Mistral5Backend {
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> RowLimit {
        if let Some(r) = rows {
            self.prefill_chunk = r.clamp(1, self.max_rows);
        }
        RowLimit::Applied
    }

    fn step_budget(&self) -> StepBudgetSource {
        StepBudgetSource::BORROWED_GB10_QWEN
    }

    fn graph_counters(&self) -> GraphTelemetry {
        GraphTelemetry::Uncounted("mistral5_flash: per-slot CUDA decode graphs")
    }

    fn prefix_store(&self) -> PrefixStore {
        PrefixStore::from_caps(None, "mistral5_flash: prefix cache not yet implemented")
    }

    fn prefix_free_pages(&self) -> FreePages {
        FreePages::NotReported("mistral5_flash: fixed per-slot KV buffers")
    }

    fn quiesce(&mut self) -> Result<(), String> {
        gb_cuda::rt::device_sync().map_err(|e| e.to_string())
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn full_rows(&self) -> FullRows {
        FullRows::Readable
    }

    fn watch_full_rows(&mut self, _slot: usize, _on: bool) {}

    fn full_row(&mut self, at: RowAt) -> FullRow {
        let row_idx = match at {
            RowAt::Step { req, row } => self.last_step_offsets.get(req).map(|&base| base + row),
            RowAt::Prefill { slot } => (self.last_prefill_slot == Some(slot)).then_some(0),
        };
        let Some(idx) = row_idx else {
            return FullRow::Unsupported("mistral5_flash: row not in last forward");
        };
        match self.run_local_row(idx) {
            Ok(v) => FullRow::Row(v),
            Err(_) => FullRow::Unsupported("mistral5_flash: logits readback failed"),
        }
    }

    fn take_error(&mut self) -> Option<BackendError> {
        self.fatal.clone().or_else(|| self.error.take())
    }

    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        if start == 0 {
            if let Err(e) = self.run_begin(slot) {
                self.record_err("mistral5 begin_slot", e);
                return nan_row(candidates);
            }
        }
        let mut done = 0usize;
        let mut last = nan_row(candidates);
        while done < tokens.len() {
            let take = (tokens.len() - done).min(self.prefill_chunk);
            let is_last = done + take == tokens.len();
            let req = RowRequest { slot, tokens: tokens[done..done + take].to_vec(), first_position: start + done as u64 };
            let batch = RowBatch::from_requests(&[req]);
            let want = is_last.then_some(candidates);
            match self.run_prefill_chunk(&batch, want) {
                Ok(Some(c)) => {
                    let mut rows = candidates_to_rows(&c);
                    if let Some(r) = rows.pop() {
                        last = r;
                    }
                    self.last_prefill_slot = Some(slot);
                }
                Ok(None) => {}
                Err(e) => {
                    self.record_err("mistral5 prefill", e);
                    return nan_row(candidates);
                }
            }
            done += take;
        }
        last
    }

    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        _images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        if done == 0 {
            if let Err(e) = self.run_begin(slot) {
                self.record_err("mistral5 begin_slot", e);
                return PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) };
            }
        }
        let take = (prompt.len() - done).min(self.prefill_chunk);
        let new_done = done + take;
        let is_last = new_done == prompt.len();
        let req = RowRequest { slot, tokens: prompt[done..new_done].to_vec(), first_position: done as u64 };
        let batch = RowBatch::from_requests(&[req]);
        let want = is_last.then_some(candidates);
        match self.run_prefill_chunk(&batch, want) {
            Ok(Some(c)) => {
                self.last_prefill_slot = Some(slot);
                let row = candidates_to_rows(&c).pop().unwrap_or_else(|| nan_row(candidates));
                PrefillStep { done: new_done, row: Some(row) }
            }
            Ok(None) => PrefillStep { done: new_done, row: None },
            Err(e) => {
                self.record_err("mistral5 prefill_slice", e);
                PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }
            }
        }
    }

    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let batch = RowBatch::from_requests(reqs);
        self.last_step_offsets.clear();
        let mut off = 0usize;
        for r in reqs {
            self.last_step_offsets.push(off);
            off += r.tokens.len();
        }
        match self.run_window(&batch, candidates) {
            Ok(c) => {
                let flat = candidates_to_rows(&c);
                let mut out = Vec::with_capacity(reqs.len());
                let mut idx = 0usize;
                for r in reqs {
                    let n = r.tokens.len();
                    out.push(flat[idx..idx + n].to_vec());
                    idx += n;
                }
                out
            }
            Err(e) => {
                self.record_err("mistral5 step", e);
                reqs.iter().map(|r| vec![nan_row(candidates); r.tokens.len()]).collect()
            }
        }
    }

    fn propose_batch(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Vec<u32>>> {
        let mut out = Vec::with_capacity(reqs.len());
        for r in reqs {
            let res = match &mut self.driver {
                Mistral5Driver::Single(rt) => {
                    if !rt.model.has_mtp() {
                        Ok(None)
                    } else {
                        rt.model.mtp_draft(r.slot, r.tokens, r.max)
                    }
                }
                Mistral5Driver::Tp(l) => {
                    if !l.inner().model.has_mtp() {
                        Ok(None)
                    } else {
                        let call = M5Call::MtpDraft { slot: r.slot as u32, max_drafts: r.max as u32, tokens: r.tokens.to_vec() };
                        l.forward_call(call, |rt, _| rt.model.mtp_draft(r.slot, r.tokens, r.max), |d| fnv1a_drafts(d))
                    }
                }
            };
            match res {
                Ok(d) => out.push(d),
                Err(e) => {
                    self.record_err("mistral5 mtp_draft", e);
                    out.push(None);
                }
            }
        }
        out
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        self.run_commit(slot, keep);
    }

    fn release(&mut self, slot: usize) {
        self.run_end(slot);
    }
}
