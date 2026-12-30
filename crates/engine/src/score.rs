//! Native prompt-only scoring. No sampled token, decode round, or drafter is involved.
use crate::{Backend, BackendError, Captured, Engine, Prefilling, Request, SubmitError};
use gb_sched::AdmitError;
#[derive(Clone, Debug)]
pub struct ScoreRequest {
    pub prompt: Vec<u32>,
    pub cache: bool,
    /// Teacher-forced readout: the backend keeps the full-vocabulary logits of EVERY prompt row, not just the last one
    /// (`Backend::take_score_rows`). Row `i` is the logits after prompt tokens `0..=i`, so it predicts token `i + 1`; the
    /// server's `prompt_logprobs` scores token `i` from row `i - 1` (vLLM's convention). Used by the DSV4.1 correctness oracle.
    pub all_rows: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Scored {
    pub logits_row: Vec<f32>,
    /// `[prompt_len][vocab]` when the request asked for `all_rows` (row `i` after tokens `0..=i`; the last is `logits_row`);
    /// empty otherwise.
    pub logits_rows: Vec<Vec<f32>>,
    /// The compact form of the same readout, from a backend that reduces each row on the device
    /// (`Backend::take_score_records`); `logits_rows` is then empty.
    pub records: Option<RowRecords>,
    /// The full rows at a decision request's readout positions, in position order; empty for an ordinary score.
    pub decision_rows: Vec<Vec<f32>>,
    pub cached_tokens: usize,
}
/// Most top entries a [`RowRecords`] row carries: the ceiling of the server's `prompt_logprobs`.
pub const RECORD_TOP: usize = 20;
/// The compact form of an `all_rows` readout: per prompt row, what a log-probability of the raw distribution needs instead
/// of the row itself. Row `i` is the full-vocabulary logits after prompt tokens `0..=i`, which predict token `i + 1`.
/// A log-probability is `logit - lse[i]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RowRecords {
    /// Top entries kept per row: `min(RECORD_TOP, vocab)`.
    pub k: usize,
    /// The row's log-sum-exp over the whole vocabulary.
    pub lse: Vec<f32>,
    /// The logit of the prompt's next token, `prompt[i + 1]`; `-inf` on the last row, which has none.
    pub chosen: Vec<f32>,
    /// `[rows][k]`: the row's largest logits, descending, ties by the lower token id.
    pub top_ids: Vec<u32>,
    pub top_logits: Vec<f32>,
}
impl RowRecords {
    pub fn new(k: usize) -> Self {
        Self { k, ..Self::default() }
    }
    pub fn rows(&self) -> usize {
        self.lse.len()
    }
    /// The records of full rows (row `i` after `prompt[..=i]`), reduced on the host in f64: what a device readout is
    /// compared with, and the mock backend's compact form.
    pub fn from_rows(rows: &[Vec<f32>], prompt: &[u32]) -> Self {
        let mut out = Self::new(rows.first().map_or(0, |r| r.len().min(RECORD_TOP)));
        for (i, row) in rows.iter().enumerate() {
            out.push_row(row, prompt.get(i + 1).copied());
        }
        out
    }
    /// Append the record of one full row, reduced on the host in f64; `next` is the prompt token the row predicts, `None` after the last. For a
    /// backend whose rows come back in full: reduced one at a time they need no more memory than the block they came in, while a prompt's rows kept
    /// together take 4 bytes a token of the vocabulary each.
    pub fn push_row(&mut self, row: &[f32], next: Option<u32>) {
        let peak = row.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v as f64));
        let lse = if peak.is_finite() { peak + row.iter().map(|&v| (v as f64 - peak).exp()).sum::<f64>().ln() } else { peak };
        self.lse.push(lse as f32);
        self.chosen.push(next.and_then(|t| row.get(t as usize)).copied().unwrap_or(f32::NEG_INFINITY));
        let by_rank = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]).then(a.cmp(b));
        let mut order: Vec<u32> = (0..row.len() as u32).collect();
        if self.k < order.len() {
            order.select_nth_unstable_by(self.k, by_rank);
            order.truncate(self.k);
        }
        order.sort_unstable_by(by_rank);
        self.top_logits.extend(order.iter().map(|&t| row[t as usize]));
        self.top_ids.extend(order);
    }
}
pub struct ScoreStep {
    pub done: usize,
    pub row: Option<Vec<f32>>,
    pub captured: Vec<Captured>,
}

/// The attention geometry of a bidirectional decision prefill.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecisionAttention {
    /// Every token of one complete question prompt attends to every token of that prompt
    /// (`state_sees_own_question`, the accurate layout).
    FullBidirectional,
    /// One packed sequence `[shared, *question tails]` (`state_sees_no_questions`): the shared
    /// state's rows attend only to the shared state; every question tail attends to the shared
    /// state and its own tail, never to another question. The layout is token counts and sums to
    /// the prompt length.
    Packed { layout: Vec<usize> },
}

/// What a decision readout needs beyond the ordinary last-row score: the non-causal attention
/// geometry and the prompt rows at which full-vocabulary logits are kept. Positions are absolute
/// prompt rows (`position p` is the logits row after `prompt[..=p]`), strictly ascending.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionScore {
    pub attention: DecisionAttention,
    pub readout_positions: Vec<usize>,
}

impl DecisionScore {
    /// The one readout of a complete accurate prompt.
    pub fn full(prompt_len: usize) -> Self {
        Self { attention: DecisionAttention::FullBidirectional, readout_positions: vec![prompt_len.saturating_sub(1)] }
    }

    pub fn validate(&self, prompt_len: usize) -> Result<(), String> {
        if self.readout_positions.is_empty() {
            return Err("a decision score needs at least one readout position".into());
        }
        if self.readout_positions.iter().any(|&p| p >= prompt_len) {
            return Err("a decision readout position is outside the prompt".into());
        }
        if self.readout_positions.windows(2).any(|w| w[0] >= w[1]) {
            return Err("decision readout positions must be distinct and ascending".into());
        }
        if let DecisionAttention::Packed { layout } = &self.attention {
            let covered = layout.iter().try_fold(0usize, |acc, &n| acc.checked_add(n));
            if layout.len() < 2 || layout.contains(&0) || covered != Some(prompt_len) {
                return Err("a packed decision layout needs positive lengths covering the prompt".into());
            }
            let mut at = layout[0];
            let mut ends = Vec::new();
            for len in &layout[1..] {
                at += len;
                ends.push(at - 1);
            }
            if ends != self.readout_positions {
                return Err("packed decision readouts must be the end row of every question tail".into());
            }
        }
        Ok(())
    }
}

pub fn unsupported() -> SubmitError {
    SubmitError::Invalid("this model family does not support decisions scoring".into())
}
/// The refusal of a `prompt_logprobs` readout (`ScoreRequest { all_rows: true }`) by a backend that reads out only the
/// prompt's last row, or that does not score at all.
pub fn rows_unsupported() -> SubmitError {
    SubmitError::Invalid(
        "prompt_logprobs (and logprobs/top_logprobs, which request it) is not supported by this model family".into(),
    )
}
/// The refusal of a `prompt_logprobs` readout with the backend's own reason, named when the build refuses it by configuration; the
/// generic [`rows_unsupported`] when it gave none.
pub fn rows_refused(reason: Option<String>) -> SubmitError {
    match reason {
        Some(why) => {
            SubmitError::Invalid(format!("prompt_logprobs (and logprobs/top_logprobs, which request it) is refused: {why}"))
        }
        None => rows_unsupported(),
    }
}
pub fn unsupported_backend() -> BackendError {
    BackendError::retryable("this backend does not support full-row scoring")
}
impl<B: Backend> Engine<B> {
    pub fn score_supported(&self) -> bool {
        self.backend.score_supported()
    }
    pub fn score_rows_supported(&self) -> bool {
        self.backend.score_rows_supported()
    }
    pub fn score_rows_refusal(&self) -> Option<String> {
        self.backend.score_rows_refusal()
    }
    pub fn score_validate(&self, req: &ScoreRequest) -> Result<(), SubmitError> {
        // Capability comes first: unsupported families must never reserve or touch backend state. The two readouts are
        // separate capabilities: a backend may serve the teacher-forced readout without serving last-row scoring.
        if req.all_rows {
            if !self.backend.score_rows_supported() {
                return Err(rows_refused(self.backend.score_rows_refusal()));
            }
        } else if !self.score_supported() {
            return Err(unsupported());
        }
        self.score_shape_validate(req)
    }

    /// The size/token/admission checks common to causal scoring and a decision prefill.
    fn score_shape_validate(&self, req: &ScoreRequest) -> Result<(), SubmitError> {
        if req.prompt.is_empty() {
            return Err(SubmitError::Invalid("empty score prompt".into()));
        }
        let v = self.backend.vocab_size();
        if let Some(t) = req.prompt.iter().find(|&&t| t as usize >= v) {
            return Err(SubmitError::Invalid(format!("token id {t} is outside the vocabulary of {v}")));
        }
        self.admission.check(req.prompt.len() as u64)?;
        Ok(())
    }

    /// Validate a bidirectional decision prefill without requiring the causal last-row scoring capability.
    pub fn decision_score_validate(&self, req: &ScoreRequest, decision: &DecisionScore) -> Result<(), SubmitError> {
        // Capability comes first, matching `score_validate`: an unsupported family answers with the capability refusal.
        if !self.backend.decision_score_supported() {
            return Err(unsupported());
        }
        if req.all_rows {
            return Err(SubmitError::Invalid("a decision score uses its own compact readout, not all_rows".into()));
        }
        if req.cache {
            return Err(SubmitError::Invalid(
                "a decision score cannot use the prefix cache: its bidirectional state is not a causal prefix".into(),
            ));
        }
        decision.validate(req.prompt.len()).map_err(|m| SubmitError::Invalid(format!("invalid decision score request: {m}")))?;
        if let Some(max_rows) = self.backend.decision_max_rows() {
            if req.prompt.len() > max_rows {
                return Err(SubmitError::Invalid(format!(
                    "a decision read of {} tokens exceeds this backend's single-call prefill of {max_rows} rows \
                     (decision_max_rows); it must be prefilled in one score_slice call",
                    req.prompt.len()
                )));
            }
        }
        self.score_shape_validate(req)
    }
    pub fn score_would_admit(&self, req: &ScoreRequest) -> Result<(), AdmitError> {
        if self.active.len() + self.prefilling.len() >= self.cfg.max_rows {
            return Err(AdmitError::NoSlot);
        }
        self.admission.can_admit(req.prompt.len() as u64).map(|_| ())
    }
    pub fn score_submit(&mut self, req: ScoreRequest) -> Result<u64, SubmitError> {
        self.score_validate(&req)?;
        self.score_submit_inner_validated(req, None)
    }

    /// A prefill-only bidirectional decision read. No token is generated and no decode KV cache is used;
    /// the backend returns the rows at `decision.readout_positions` instead of only the prompt's last row.
    pub fn decision_score_submit(&mut self, req: ScoreRequest, decision: DecisionScore) -> Result<u64, SubmitError> {
        self.decision_score_validate(&req, &decision)?;
        self.score_submit_inner_validated(req, Some(decision))
    }

    fn score_submit_inner_validated(&mut self, req: ScoreRequest, decision: Option<DecisionScore>) -> Result<u64, SubmitError> {
        self.score_would_admit(&req)?;
        let slot = self.admission.admit(req.prompt.len() as u64)?;
        let id = self.next_id;
        self.next_id += 1;
        self.backend.score_all_rows(req.all_rows);
        self.backend.score_begin(slot, req.all_rows);
        if let Some(d) = &decision {
            self.backend.decision_begin(slot, d);
        }
        // Request is only the existing prefix-cache bookkeeping container here. max_new=0 is
        // internal, never submitted to or sampled by the generate path.
        let req = Request {
            prompt: req.prompt,
            cache: req.cache,
            max_new: 0,
            sampling: Default::default(),
            stop: vec![],
            draft: false,
            images: vec![],
        };
        self.prefilling.push_back(Prefilling {
            id,
            slot,
            req,
            done: 0,
            cache: None,
            planned: false,
            hit: 0,
            passed: 0,
            full_row: true,
            budget: None,
            constraint: None,
            penalties: None,
            uncapped: false,
            decision,
        });
        Ok(id)
    }
    pub fn take_scores(&mut self) -> Vec<(u64, Scored)> {
        std::mem::take(&mut self.scores)
    }
}
