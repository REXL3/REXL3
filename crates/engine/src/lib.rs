//! The step loop, written against a `Backend` trait so the same loop and the same exactness harness
//! run on the CPU mock here and on the CUDA backend on the GB10.
//!
//! Positions: a sequence's `tokens` end with one token not yet fed to the backend. A step feeds
//! `[last, d1..dw]` at positions `len-1 ..`; row j predicts position `len + j`, sampled with the keyed
//! sampler at that position. Drafts are accepted while `d(j+1) == sample(j)`. With `a` accepted, the
//! engine commits `a + 1` tokens and tells the backend to keep `a + 1` rows of KV and recurrent state.
#![forbid(unsafe_code)]

pub mod boot;
pub mod builder;
pub mod caps;
pub mod constraint;
pub mod harness;
pub mod mock;
pub mod penalty;
pub mod prefix;
pub mod score;

pub use builder::EngineBuilder;
pub use caps::{DeclaredCaps, FreePages, GraphTelemetry, PrefixStore, RowLimit, StepBudgetSource};
pub use constraint::{TokenConstraint, Verdict};
pub use gb_sampling::penalty::Penalties;
pub use penalty::{PenaltyRule, PenaltyStats};
pub use prefix::{CacheBudget, Captured, CutPolicy, Eviction, PoolRoom, PrefixCaps, PrefixConfig, PrefixHandle, PrefixStats};
use prefix::{PrefillCache, PrefixState};

use gb_sampling::{try_choose, Sampling, SamplingError};
use gb_sched::{
    choose_budget, plan_round, plan_round_charged, plan_trees, Admission, AdmitError, CostModel, Demand, DraftCharge, RoundCost,
    StepCost, TreeDemand,
};
use gb_spec::stats::{conditional_prior, AcceptCurve, Calibration, MarginTable, Mode, SpecStats, MAX_POSITIONS};
use gb_spec::tree::{
    accept_tree, best_first, limit_depth_with, with_copies_scaled, AnchorCopy, CopyBranch, DraftTree, Lattice, Policy,
};
use gb_spec::{accept, AcceptStats, CopyDrafter};
use std::fmt;
use std::time::Instant;

/// Why a request was refused. Nothing is reserved when `submit` returns one of these.
#[derive(Clone, Debug, PartialEq)]
pub enum SubmitError {
    /// Memory, slots, context length or size limits (see `AdmitError`).
    Admit(AdmitError),
    /// The request itself is malformed: empty prompt, `max_new` of 0, a token outside the vocabulary,
    /// or a sampling setting the engine does not support.
    Invalid(String),
    /// The first row could not be sampled (for example a NaN logit from the backend).
    Sampling(SamplingError),
    /// The backend reported an error while prefilling the prompt (`Engine::submit`, which prefills inside the call).
    Backend(String),
}

impl From<AdmitError> for SubmitError {
    fn from(e: AdmitError) -> Self {
        SubmitError::Admit(e)
    }
}

impl From<SamplingError> for SubmitError {
    fn from(e: SamplingError) -> Self {
        SubmitError::Sampling(e)
    }
}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SubmitError::Admit(e) => write!(f, "refused: {e:?}"),
            SubmitError::Invalid(m) => write!(f, "invalid request: {m}"),
            SubmitError::Sampling(e) => write!(f, "sampling failed: {e}"),
            SubmitError::Backend(m) => write!(f, "backend failed: {m}"),
        }
    }
}

impl std::error::Error for SubmitError {}

/// Why a step failed. A step that returns one of these did not run to the end: the engine's own bookkeeping is untouched, but the
/// backend may hold half-run rows, so the caller gives the running sequences back (`Engine::fail_active`, `abort_all`) or, for a
/// fatal error, stops serving.
///
/// A row that cannot be sampled (a NaN logit) is not a step error: it fails only its own sequence (`Engine::take_failed`).
#[derive(Clone, Debug, PartialEq)]
pub enum StepError {
    /// The backend broke the `Backend::step` contract: wrong number of outputs.
    BackendShape(String),
    /// The backend reported a recoverable error for this step (see `Backend::take_error`): the step's rows are unusable but the
    /// device is sound, so the next step may succeed.
    Backend(String),
    /// The backend reported an error it cannot recover from (a sticky device fault, or state it could not keep consistent): every
    /// later step would be wrong, so the process must stop serving.
    Fatal(String),
}

impl StepError {
    /// The error cannot be recovered from: stop serving.
    pub fn is_fatal(&self) -> bool {
        matches!(self, StepError::Fatal(_))
    }
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StepError::BackendShape(m) => write!(f, "backend contract violated: {m}"),
            StepError::Backend(m) => write!(f, "backend step failed: {m}"),
            StepError::Fatal(m) => write!(f, "fatal backend error: {m}"),
        }
    }
}

impl std::error::Error for StepError {}

/// An error a backend recorded while running (see `Backend::take_error`). `fatal` means the device or the backend's own state is no
/// longer sound (a sticky CUDA error, a state commit that did not complete); anything else only spoils the call it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendError {
    pub fatal: bool,
    pub message: String,
    /// A recoverable refusal by configuration (see [`BackendError::refused`]): the request is refused, not retried.
    pub refused: bool,
}

impl BackendError {
    pub fn fatal(message: impl Into<String>) -> Self {
        Self { fatal: true, message: message.into(), refused: false }
    }
    pub fn retryable(message: impl Into<String>) -> Self {
        Self { fatal: false, message: message.into(), refused: false }
    }
    /// A recoverable refusal by configuration, reported by a call after admission. The same request is refused again on this
    /// build, so it is not retryable: the engine reports it as a rejected request (`SubmitError::Invalid`), not a backend failure.
    pub fn refused(message: impl Into<String>) -> Self {
        Self { fatal: false, message: message.into(), refused: true }
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for BackendError {}

/// Why one sequence failed while the others went on.
#[derive(Clone, Debug, PartialEq)]
enum Failure {
    /// A row of its own could not be sampled.
    Sampling(SamplingError),
    /// The backend reported a recoverable error in a call that served it.
    Backend(String),
    /// The backend refused the request by configuration in a call that served it: not retryable ([`BackendError::refused`]).
    Refused(String),
    /// Its token constraint ([`TokenConstraint`]) failed it: no token it allows can be said, or the rule's own error.
    Constraint(String),
    /// Its penalties' exact fallback had no usable full logits row ([`penalty`]).
    Penalty(String),
}

impl From<penalty::PenaltyFailure> for Failure {
    fn from(e: penalty::PenaltyFailure) -> Self {
        match e {
            penalty::PenaltyFailure::Sampling(e) => Failure::Sampling(e),
            penalty::PenaltyFailure::Fallback(m) => Failure::Penalty(m),
            penalty::PenaltyFailure::Constraint(c) => c.into(),
        }
    }
}

impl From<constraint::ConstraintError> for Failure {
    fn from(e: constraint::ConstraintError) -> Self {
        match e {
            constraint::ConstraintError::Sampling(e) => Failure::Sampling(e),
            constraint::ConstraintError::Rule(m) => Failure::Constraint(m),
            // the request is fine, the runtime failed it: a backend error, not a refusal of the request
            constraint::ConstraintError::Row(m) => Failure::Backend(format!("constraint: {m}")),
        }
    }
}

impl From<BackendError> for Failure {
    fn from(e: BackendError) -> Self {
        if e.refused {
            Failure::Refused(e.message)
        } else {
            Failure::Backend(e.message)
        }
    }
}

impl Failure {
    fn message(&self) -> String {
        match self {
            Failure::Sampling(e) => e.to_string(),
            Failure::Backend(m) | Failure::Refused(m) => m.clone(),
            Failure::Constraint(m) => format!("constraint: {m}"),
            Failure::Penalty(m) => format!("sampling penalties: {m}"),
        }
    }
    fn into_submit_error(self) -> SubmitError {
        match self {
            Failure::Sampling(e) => SubmitError::Sampling(e),
            Failure::Backend(m) => SubmitError::Backend(m),
            Failure::Refused(m) => SubmitError::Invalid(m),
            Failure::Constraint(m) => SubmitError::Invalid(format!("constraint: {m}")),
            Failure::Penalty(m) => SubmitError::Backend(format!("sampling penalties: {m}")),
        }
    }
}

/// Top candidates of one row, ordered by (value desc, id asc).
#[derive(Clone, Debug, PartialEq)]
pub struct RowOutput {
    pub ids: Vec<u32>,
    pub values: Vec<f32>,
}

impl RowOutput {
    /// Bit-level equality (f32 compared by bits, so -0.0 != 0.0 and NaN patterns count).
    pub fn bits_eq(&self, o: &RowOutput) -> bool {
        self.ids == o.ids && self.values.iter().map(|v| v.to_bits()).eq(o.values.iter().map(|v| v.to_bits()))
    }
}

/// One sequence's rows in a step.
#[derive(Clone, Debug)]
pub struct RowRequest {
    pub slot: usize,
    /// `[last committed token, draft 1, ..]`
    pub tokens: Vec<u32>,
    /// Absolute position of `tokens[0]`.
    pub first_position: u64,
}

/// One sequence's TREE window in a step (`Backend::step_tree`): row 0 is the pending token (the root) and every other row a drafted token
/// whose parent is an earlier row. A row's context is the committed prefix plus its ancestors, so it sits at position `first_position +
/// depth` and its outputs must be bit-identical to serial decoding of that root path (docs/TREE_DRAFTING.md).
#[derive(Clone, Debug)]
pub struct TreeRequest {
    pub slot: usize,
    /// `[pending token, drafted tokens ..]`, parents before children.
    pub tokens: Vec<u32>,
    /// `parents[i]` is the row index of row i's parent; `parents[0] == -1` and `0 <= parents[i] < i` otherwise. A chain is `i - 1`.
    pub parents: Vec<i32>,
    /// Absolute position of the root.
    pub first_position: u64,
}

impl TreeRequest {
    /// Whether every row's parent is the row before it (an ordinary window).
    pub fn is_chain(&self) -> bool {
        self.parents.iter().enumerate().all(|(i, &p)| p == i as i32 - 1)
    }
    /// The depth of every row (the root is 0).
    pub fn depths(&self) -> Vec<usize> {
        let mut d = vec![0usize; self.parents.len()];
        for i in 1..d.len() {
            d[i] = d[self.parents[i].max(0) as usize] + 1;
        }
        d
    }
}

/// A row whose full logits [`Backend::full_row`] reads back.
///
/// **When the engine may ask.** Only between the call that produced the row and the NEXT call into the backend of any kind: a further
/// `step`/`step_verified`/`step_tree`, a prefill, `commit`, `release`, and the drafting calls (`propose*`, `draft_batch`) too. Several
/// families' drafting heads (MTP, NextN) write their logits into the trunk's own logits buffer, so after `draft_batch` the row is gone. A
/// backend may therefore keep exactly one call's rows and nothing more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowAt {
    /// Row `row` of request `req` (indices into the `reqs` of the LAST `step`, `step_verified` or `step_tree` call).
    Step { req: usize, row: usize },
    /// The last prompt row of `slot`, from the prefill call that completed its prompt.
    Prefill { slot: usize },
}

/// Whether a backend can read a full logits row back ([`Backend::full_rows`]): what admission asks before it accepts a request that needs
/// one (sampling penalties, no `top_k` cutoff, a token constraint: the cut of candidates cannot always answer them exactly).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FullRows {
    /// [`Backend::full_row`] answers [`FullRow::Row`] for every [`RowAt`] the engine is allowed to ask for.
    Readable,
    /// It cannot, and why (named in the refusal a client gets, and in the boot line).
    Unsupported(&'static str),
}

/// One full logits row ([`Backend::full_row`]).
#[derive(Clone, Debug, PartialEq)]
pub enum FullRow {
    /// `vocab_size` values, bit-identical to the values the row's candidates were cut from (each candidate's value is the row's value at
    /// its id). The engine checks every candidate against it and fails the sequence on a disagreement.
    Row(Vec<f32>),
    /// No row: the backend cannot read rows back ([`FullRows::Unsupported`]), or this row is no longer held. The engine fails the
    /// sequence that needed it, never approximates.
    Unsupported(&'static str),
}

impl FullRow {
    /// The logits, checked to be the row the candidates `ids` and `values` were cut from: another row would silently change the reply. `Err`
    /// says what is wrong with it.
    pub(crate) fn logits_of(self, ids: &[u32], values: &[f32], vocab: usize) -> Result<Vec<f32>, String> {
        let logits = match self {
            FullRow::Row(v) => v,
            FullRow::Unsupported(why) => return Err(format!("the backend did not return the row's full logits: {why}")),
        };
        if logits.len() != vocab {
            return Err(format!("the full logits row has {} values for a vocabulary of {vocab}", logits.len()));
        }
        // equal values: a device's top-k may name a -0.0 of the row 0.0
        let same = |(&id, v): (&u32, &f32)| logits.get(id as usize) == Some(v);
        match ids.iter().zip(values).find(|&c| !same(c)) {
            Some((id, _)) => Err(format!("the full logits row disagrees with the candidates at token {id}")),
            None => Ok(logits),
        }
    }
}

/// What the engine needs from a model runtime.
///
/// The contract: every row's output is bit-identical to what the same backend returns for that row in a
/// one-row step. Batch composition, window width and chunking must not change a single bit.
/// `harness` checks this.
pub trait Backend {
    /// Safe, row-invariant prefill slicing only. A backend that cannot cap its slices answers [`RowLimit::Unsupported`] with the reason;
    /// never emulate by changing prompt length. Required: a backend that leaves it out does not compile, so an inert cap is a written
    /// decision (the engine prints it at boot) and not a forgotten default.
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> RowLimit;
    /// This family's step-time table ([`StepBudget`]), which sizes the prefill a step adds beside decoding streams, and where it comes from:
    /// measured on this family, or borrowed from another until it is ([`StepBudgetSource::BORROWED_GB10_QWEN`]). Required.
    fn step_budget(&self) -> StepBudgetSource;
    /// Before the prefill slices of a step: whether a sequence is decoding (each slice the step runs delays its next token). A backend
    /// with an adaptive slice (GLM's tensor-parallel rank 0) runs its big slices only when none is; the slices are row-invariant, so
    /// no bit depends on it. The default ignores it.
    fn set_decode_waiting(&mut self, _waiting: bool) {}
    /// A proven cold-call bound, when available (CPU mock); native families require observed work, not a guessed rate.
    fn cold_step_budget(&self) -> Option<std::time::Duration> {
        None
    }
    /// Synchronize device work before owner-thread teardown. CPU backends need nothing.
    fn quiesce(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn score_supported(&self) -> bool {
        false
    }
    /// One score prefill slice, including prefix captures. The default refuses BEFORE touching state.
    fn score_slice(
        &mut self,
        _slot: usize,
        _prompt: &[u32],
        _done: usize,
        _cuts: &[usize],
    ) -> Result<score::ScoreStep, BackendError> {
        Err(score::unsupported_backend())
    }
    /// The full-vocabulary logits of every row of the prompt a `ScoreRequest { all_rows: true }` just finished, `[len][vocab]`:
    /// row `i` is the logits after prompt tokens `0..=i` (the prediction of token `i + 1`), the last one the request's own row.
    /// Read once at completion, after [`Backend::score_slice`] returned the prompt's last row; the default has none.
    fn take_score_rows(&mut self) -> Vec<Vec<f32>> {
        Vec::new()
    }
    /// Tell the backend whether the next score request wants [`Backend::take_score_rows`]. A backend that cannot produce
    /// them keeps the default and answers the request with the last row only.
    fn score_all_rows(&mut self, _on: bool) {}
    /// Whether [`Backend::take_score_rows`] returns every prompt row of a `ScoreRequest { all_rows: true }` (the
    /// `prompt_logprobs` readout). The default `false` makes [`Engine::score_validate`] refuse such a request by name, rather
    /// than score the whole prompt and answer it with no rows.
    fn score_rows_supported(&self) -> bool {
        false
    }
    /// Why the `prompt_logprobs` readout is refused by this build's own configuration (for example a prefill chunk too small for
    /// the readout's tiles), named for the operator. `None`: no such reason; [`Backend::score_rows_supported`] decides alone.
    fn score_rows_refusal(&self) -> Option<String> {
        None
    }
    /// A score request was admitted into `slot`; `all_rows` says whether it is the `prompt_logprobs` readout. A backend whose
    /// readout is per slot ([`Backend::take_score_records`]) starts or drops the slot's records here; the default ignores it.
    fn score_begin(&mut self, _slot: usize, _all_rows: bool) {}
    /// Whether [`Engine::decision_score_submit`] is served: a bidirectional decision prefill with readouts at
    /// explicit positions. The default refuses before any state is touched.
    fn decision_score_supported(&self) -> bool {
        false
    }
    /// The most prompt rows one decision read may prefill in a single [`Backend::score_slice`] call (`done == 0`).
    /// A decision read is not resumed: any backend that caps single-call prefill rows (such as a chunked backend)
    /// reports that cap here, and the engine rejects a longer decision read before reservation. `None` means no
    /// separate per-call row cap beyond normal admission.
    fn decision_max_rows(&self) -> Option<usize> {
        None
    }
    /// A decision score was admitted into `slot`. A decision read is one complete slice: the backend keeps the
    /// attention geometry and readout positions for that single prefill of the whole prompt, and must refuse a
    /// sliced read (`done != 0` or a prefill row limit). The engine refuses a prompt longer than
    /// [`Backend::decision_max_rows`] before reservation. Decision geometry ends at [`Backend::release`] of `slot`.
    /// The default ignores it (and `decision_score_supported` stays false).
    fn decision_begin(&mut self, _slot: usize, _decision: &score::DecisionScore) {}
    /// The full-vocabulary rows of the decision readout `slot` just finished, in its position order. Read once at
    /// completion, before the slot is released; the default has none. The engine checks that the count equals the
    /// request's readout positions and that each row has [`Backend::vocab_size`] finite values.
    fn take_decision_rows(&mut self, _slot: usize) -> Vec<Vec<f32>> {
        Vec::new()
    }
    /// The compact form of the readout `slot` just finished ([`score::RowRecords`], one row per prompt token), from a backend
    /// that reduces each row on the device instead of returning it ([`Backend::take_score_rows`] is then empty). Read once at
    /// completion, before the slot is released; the default has none.
    fn take_score_records(&mut self, _slot: usize) -> Option<score::RowRecords> {
        None
    }
    fn vocab_size(&self) -> usize;
    /// Whether [`Backend::full_row`] answers ([`FullRows`]). Required: a family states it, with its reason when it cannot.
    fn full_rows(&self) -> FullRows;
    /// The full-vocabulary logits of one row this backend just handed candidates for ([`RowAt`], with its window: only until the next
    /// call into the backend). Required; a backend that cannot answers [`FullRow::Unsupported`] with the same reason as [`Backend::full_rows`].
    fn full_row(&mut self, at: RowAt) -> FullRow;
    /// Whether `slot`'s request will read full rows ([`Backend::full_row`]): the engine says `true` when it admits a request with
    /// sampling penalties, no `top_k` cutoff or a token constraint, before the slot's first prefill (cold, restored from the prefix cache,
    /// or a full hit), and `false` when it releases the slot. A backend keeps rows past their buffer's next write only for such slots, so any
    /// other request costs nothing and takes exactly the path it took before; a backend answers [`FullRow::Unsupported`] for a slot not
    /// watched.
    /// Required: a backend that reads no full rows (or wraps one that does) must still answer, so that no wrapper drops the call.
    fn watch_full_rows(&mut self, slot: usize, on: bool);
    /// Whether [`Backend::step_tree`] verifies real trees (a backend that does not keeps the default `false` and only ever gets chains).
    fn supports_trees(&self) -> bool {
        false
    }
    /// [`Backend::step`] for tree windows: one output per row of every request, row i the candidates after the root path of row i.
    /// Only called when [`Backend::supports_trees`]. The default runs chains through `step` and refuses a real tree.
    fn step_tree(&mut self, reqs: &[TreeRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        assert!(reqs.iter().all(TreeRequest::is_chain), "this backend does not verify trees (supports_trees is false)");
        let chains: Vec<RowRequest> = reqs
            .iter()
            .map(|r| RowRequest { slot: r.slot, tokens: r.tokens.clone(), first_position: r.first_position })
            .collect();
        self.step(&chains, candidates)
    }
    /// [`Backend::step_tree`] with the greedy flag of every request (`greedy[i]` is true exactly when request
    /// `i` samples at temperature 0 and carries no token constraint or penalty: see [`Backend::step_verified`]).
    /// A backend that serves all-greedy tree rounds with a 1-candidate argmax kernel overrides this; the default
    /// is [`Backend::step_tree`].
    fn step_tree_verified(&mut self, reqs: &[TreeRequest], candidates: usize, greedy: &[bool]) -> Vec<Vec<RowOutput>> {
        assert_eq!(reqs.len(), greedy.len(), "step_tree_verified: flags and requests differ in length");
        self.step_tree(reqs, candidates)
    }
    /// [`Backend::commit`] for a tree window: the accepted rows of `slot`'s last window are `path` (row indices within the window, root
    /// first, each the parent of the next). The default accepts only a prefix `0..n`, which is `commit(slot, n)`.
    fn commit_path(&mut self, slot: usize, path: &[usize]) {
        assert!(path.iter().enumerate().all(|(i, &r)| i == r), "this backend does not commit a tree path: {path:?}");
        self.commit(slot, path.len());
    }
    /// The first error recorded since the last call (cleared by the call). A backend whose methods cannot fail (they answer with
    /// NaN rows, an empty draft or nothing) says why here: the engine asks after every `prefill_slice`, `step`, `commit` and
    /// `propose_batch`, fails the sequences that call served when the error is recoverable, and stops when it is `fatal`.
    /// Required: a backend whose methods truly cannot fail answers `None`.
    fn take_error(&mut self) -> Option<BackendError>;
    /// Append `tokens` to `slot`'s context starting at absolute position `start` and return the
    /// candidates predicting the position after the last one.
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput;
    /// [`Backend::prefill`] for tokens `start..start + tokens.len()` that are one piece of a prompt of `total` tokens in all. A
    /// backend whose arithmetic depends on the length of the prompt (the Qwen backend picks its prefill path by it, so that
    /// every row of a prompt takes the same one) needs the total. The default ignores it. The bits of the last row must not
    /// depend on how the prompt is cut into pieces: `harness::chunked_prefill_equals_whole` checks that.
    fn prefill_piece(&mut self, slot: usize, start: u64, tokens: &[u32], total: usize, candidates: usize) -> RowOutput {
        let _ = total;
        self.prefill(slot, start, tokens, candidates)
    }
    /// One forward over several sequences; returns, per request, one output per input token.
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>>;
    /// [`Backend::step`] with the greedy flag of every request (`greedy[i]` is true exactly when request
    /// `i` samples at temperature 0 and carries no token constraint: a constrained row's rule may refuse the
    /// argmax, so its sample needs the full candidate table). A backend that can verify greedy windows on the
    /// device (fewer readback bytes per round) overrides this; the default is exactly `step`. A backend must
    /// return the same rows a `step` call would, whatever the flags say — they are only a hint to the backend.
    fn step_verified(&mut self, reqs: &[RowRequest], candidates: usize, greedy: &[bool]) -> Vec<Vec<RowOutput>> {
        assert_eq!(reqs.len(), greedy.len(), "step_verified: flags and requests differ in length");
        self.step(reqs, candidates)
    }
    /// Keep the first `keep` rows of `slot`'s last step (drop the rejected drafts' KV and state).
    fn commit(&mut self, slot: usize, keep: usize);
    /// [`Backend::commit`] for several streams of one round, in one call: `commits[i]` is `(slot, keep)`. Returns one entry per commit, in
    /// order: the recoverable error the backend recorded for that stream's commit, or `None`. A fatal error stops the call (the commits after
    /// it are not made, and their entries are `None`), and the engine stops serving on it. The default commits one stream after another and
    /// asks [`Backend::take_error`] after each, which is exactly the per-stream loop the engine ran before; a backend whose rollback serves
    /// several streams in one pass overrides this.
    fn commit_many(&mut self, commits: &[(usize, usize)]) -> Vec<Option<BackendError>> {
        let mut errors: Vec<Option<BackendError>> = Vec::with_capacity(commits.len());
        for &(slot, keep) in commits {
            self.commit(slot, keep);
            let error = self.take_error();
            let fatal = error.as_ref().is_some_and(|e| e.fatal);
            errors.push(error);
            if fatal {
                break;
            }
        }
        errors.resize_with(commits.len(), || None);
        errors
    }
    fn release(&mut self, slot: usize);
    /// Drafts made by the backend itself, for drafters that need device state (DFlash2 reads the target's hidden
    /// states, which stay on the GPU). `tokens` is the sequence so far, ending with the one not yet fed. Return None
    /// when the backend has no native drafter; the engine then asks the sequence's `Drafter`.
    fn propose(&mut self, _slot: usize, _tokens: &[u32], _sampling: &Sampling, _max: usize) -> Option<Vec<u32>> {
        None
    }
    /// `prefill` for a prompt that contains images: the rows of each span take the span's encoder output instead of a token
    /// embedding, and positions follow the model's multimodal rule. A backend without vision keeps this default, which treats
    /// the prompt as text.
    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], _images: &[ImageSpan], candidates: usize) -> RowOutput {
        self.prefill(slot, start, tokens, candidates)
    }
    /// The positions one image takes in the prompt, for the merged grid its encoder produced (`ImageSpan::merged`). The default is one
    /// position per grid cell, which is every family whose span is its encoder rows. A family whose span also holds delimiter positions
    /// overrides it with its own layout (DeepSeek-V4.1: `n_llm_h * (n_llm_w + 1) + 2`). The engine accepts an `ImageSpan` only when its
    /// `tokens` is this count, so the chat format that expands the placeholders must write exactly this many.
    fn image_span_tokens(&self, merged: (usize, usize)) -> usize {
        merged.0 * merged.1
    }
    /// Advance the prefill of `prompt` in `slot` by one slice: `done` tokens are already in the slot (0 starts it). The backend
    /// chooses the slice (a backend that prefills in chunks returns after one chunk, so the engine can run a decode round for the
    /// other streams in between) and reports the new `done`; `row` is the candidates after the prompt once `done == prompt.len()`.
    /// The default prefills everything in one go. A backend must give the same bits whatever the slicing it is driven with.
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        debug_assert_eq!(done, 0, "the default prefill_slice cannot resume");
        let row = if images.is_empty() {
            self.prefill(slot, 0, prompt, candidates)
        } else {
            self.prefill_mm(slot, 0, prompt, images, candidates)
        };
        PrefillStep { done: prompt.len(), row: Some(row) }
    }
    /// One [`Backend::prefill_slice`] for each of several prompts (distinct slots), in one call, one step per job in job order. The
    /// default runs them one after another. A backend that can put the rows of several short prompts through one forward (the Qwen
    /// backend: prompts of at most 128 tokens share one pass of the row-invariant decode kernel) overrides this; each prompt must come out
    /// with the bits its own `prefill_slice` gives it, whatever else is in the call, and a prompt that fails must not fail the others
    /// (a recoverable error is reported through `take_error`, and the failed prompt's row is NaN). The engine only puts a prompt in this call
    /// when the prefix cache plays no part in its slice (it was not restored from a hit and has no snapshot to take: those need
    /// [`Backend::prefill_slice_cuts`], one prompt at a time), so a backend needs no cut handling here.
    fn prefill_slices(&mut self, jobs: &[PrefillJob<'_>]) -> Vec<PrefillStep> {
        jobs.iter().map(|j| self.prefill_slice(j.slot, j.prompt, j.images, j.done, j.candidates)).collect()
    }
    /// `propose` for several sequences at once, one entry per request. A backend whose drafter shares work across
    /// sequences (one read of the draft's weights for all of them) overrides this.
    fn propose_batch(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Vec<u32>>> {
        reqs.iter().map(|r| self.propose(r.slot, r.tokens, r.sampling, r.max)).collect()
    }
    /// `propose_batch` with the drafter's own confidence in each token, where it has one. The engine calls this; a backend whose
    /// drafter scores its picks overrides it, and every other backend keeps the default (no scores).
    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        self.propose_batch(reqs).into_iter().map(|o| o.map(|tokens| Proposal { tokens, ..Default::default() })).collect()
    }
    /// The drafts of one speculative round, for every stream that asks for some, in one call: the engine's round loop makes exactly this call
    /// whatever the family. `reqs` and the answer are in the same order, and `None` leaves a stream to its own drafter. The default is
    /// [`Backend::propose_batch_scored`], so a backend that batches its drafter in any of the three hooks keeps its behaviour. A backend whose
    /// head drafts for several streams in one pass (MTP, NextN, and the other batched heads) overrides this, and the engine needs no change.
    fn draft_batch(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        self.propose_batch_scored(reqs)
    }

    /// The backend's CUDA-graph cache counters ([`GraphTelemetry::Counted`]), or why there are none: it runs graphs and does not count
    /// them, or it runs none. Required.
    fn graph_counters(&self) -> GraphTelemetry;
    /// A LOWER bound on the time to prefill positions `from..to` of a prompt (`from` tokens restored from the prefix cache), when the backend
    /// can state one (its family measured its rates; the bound must be optimistic, so a request it refuses could never have finished in
    /// time). `None` (the default): no bound, nothing is refused on time.
    fn prefill_floor(&self, _from: usize, _to: usize) -> Option<std::time::Duration> {
        None
    }

    // ---- prefix cache (docs/PREFIX_CACHE.md). A backend that keeps the defaults is never cached.

    /// What the backend reserved for a prefix cache (snapshot slots, KV pages) and the namespace its snapshots live in
    /// ([`PrefixStore::On`]), or [`PrefixStore::Off`] with the reason: this backend cannot snapshot and restore a prompt's state (a family
    /// that has not proven it, or a boot without a cache), so the engine never looks anything up. Required.
    fn prefix_store(&self) -> PrefixStore;
    /// The family's cut grid: every planned cut is rounded down to a multiple of this (0 or 1: off, the engine's
    /// `PrefixConfig::cut_align` default otherwise). A backend overrides it when its snapshots carry derived state whose
    /// restore is only exact on a structure boundary (the Bailing family's KDA recurrence resumes in 16-row chunks).
    fn prefix_cut_align(&self) -> usize {
        0
    }
    /// The prefill path id of a prompt of `total` tokens when its state may be cached, `None` when it may not. State depends on the
    /// arithmetic that produced it, and the arithmetic is picked by the prompt's TOTAL length (the Qwen backend: the decode GEMV up to
    /// 128 tokens, the pinned GEMM above), so a snapshot is only ever interchangeable between prompts of one path, and the GEMV path is
    /// not cached at all. A backend with ONE arithmetic for every length (GLM: every prefill chunk equals the decode kernels' bits) answers
    /// one id for every total.
    fn prefix_path(&self, _total: usize) -> Option<u32> {
        None
    }
    /// Snapshot slots no capture holds right now.
    fn prefix_free_snapshots(&self) -> usize {
        0
    }
    /// `Some` when this backend's prefix cache keeps its entries in the KV pool's idle pages (a pool-page cache: its budget has no pages of
    /// its own, `page_blocks == 0`) instead of a region of its own: the pool's physical state now. The engine then keeps the pages every
    /// live sequence is about to write free, by evicting entries before a prompt begins and before a decode round (`Engine::pool_room`).
    /// `None` (every backend's default, and every cache with a region of its own): the region's limit alone keeps entries out of the
    /// sequences' way.
    fn prefix_pool_room(&self) -> Option<PoolRoom> {
        None
    }
    /// Pages of the cache's block pool no entry holds right now (the backend's own count: live slots and pending captures are outside the
    /// index), or [`FreePages::NotReported`] with the reason; planning then skips the page-aware eviction (every family that can run out of
    /// pages should report it). Required.
    fn prefix_free_pages(&self) -> FreePages;
    /// Put `slot` in the state a prefill of the first `len` tokens of the entry's prompt would have left it in: the sequence starts over from
    /// `handle` (the slot's previous state and pages are dropped, the entry's pages are shared by reference with the partial last page
    /// copied, the recurrent state, conv history and the draft's context are copied in, nothing is owed). The next `prefill_slice` is called
    /// with `done == len`. An `Err` leaves the slot unusable until a prefill from 0 begins it again.
    fn prefix_restore(&mut self, _slot: usize, _handle: &PrefixHandle, _len: usize) -> Result<(), String> {
        Err("this backend has no prefix cache".into())
    }
    /// Let go of a snapshot slot and its page references (an entry was evicted, a capture was discarded). Called exactly once per handle.
    fn prefix_release(&mut self, _handle: PrefixHandle) {}
    /// [`Backend::prefill_slice`] that also takes a snapshot of the slot's state at each of `cuts` (ascending token counts, the engine's
    /// plan for the whole prompt) that lies in `done < cut <= the slice's end`, returned in `CutStep::captured`. A cut is taken
    /// exactly: the slice need not end there, and the prompt's bits are the same with or without cuts. A snapshot that cannot be taken
    /// (no free slot) is skipped, not an error. On an error nothing is returned and nothing stays allocated. The default takes none.
    fn prefill_slice_cuts(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> CutStep {
        let _ = cuts;
        CutStep { step: self.prefill_slice(slot, prompt, images, done, candidates), captured: Vec::new() }
    }
}

/// Drafts for one sequence, with the drafter's confidence in each when it has one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Proposal {
    pub tokens: Vec<u32>,
    /// The drafter's score for each pick (higher is more confident; DFlash2: the winning selector score, on the target head's logit
    /// scale); empty when the drafter does not score.
    pub conf: Vec<f32>,
    /// How far each pick is ahead of the runner-up in what the pick maximised (DFlash2: the noised score in temperature units when
    /// sampled, the raw gap when greedy): a large margin means the target, whose own scores differ a little, will likely choose the
    /// same token. Empty when the drafter has none.
    pub margin: Vec<f32>,
    /// The drafter's own calibrated probability that each pick is accepted GIVEN that every pick before it was (a trained confidence head
    /// whose output has been checked against what the target accepted: MiniCPM-V-4.7's DSpark head, within 0.06 of the observed rate per
    /// decile). The `Margin` budget policy spends verify rows by it directly, scaled by the stream's own calibration factor; it does not go
    /// through the margin table, which is a DFlash2 measurement. Empty when the drafter has none. Only how many picks are verified depends
    /// on it, never which token is committed.
    pub accept: Vec<f32>,
    /// The selector's candidate lattice behind these picks, when the drafter keeps one (DFlash2 with lattice capture on): what the tree
    /// search of a tree round (`Engine::with_trees`) builds its tree from. `None`: the picks are a chain.
    pub lattice: Option<Lattice>,
}

/// The prefix index's key stream for a prompt: the token ids, with every image's placeholder run replaced by tokens derived from the image's
/// content key (so the same text around another image is another prefix, and the same image under the same text is the same one).
fn cache_tokens(prompt: &[u32], images: &[ImageSpan]) -> Vec<u32> {
    let mut t = prompt.to_vec();
    for im in images {
        for k in 0..im.tokens {
            t[im.start + k] = gb_sched::image_key_token(im.key, k as u32);
        }
    }
    t
}

/// Where a cut at `c` may be taken: a cut that falls strictly inside an image span moves to the span's first placeholder when that is still a useful cut
/// (at least `min_cut`, above `hit`) and is dropped (`None`) otherwise; a cut outside every image stays.
fn outside_images(c: usize, images: &[ImageSpan], min_cut: usize, hit: usize) -> Option<usize> {
    match images.iter().find(|im| im.start < c && c < im.start + im.tokens) {
        Some(im) => (im.start >= min_cut && im.start > hit).then_some(im.start),
        None => Some(c),
    }
}

/// One prompt's turn in [`Backend::prefill_slices`]: the arguments of a [`Backend::prefill_slice`] call.
pub struct PrefillJob<'a> {
    pub slot: usize,
    pub prompt: &'a [u32],
    pub images: &'a [ImageSpan],
    pub done: usize,
    pub candidates: usize,
}

/// Progress of one `Backend::prefill_slice`.
pub struct PrefillStep {
    /// Prompt tokens now in the slot.
    pub done: usize,
    /// The candidates after the last prompt token; `Some` exactly when `done` reached the prompt's length.
    pub row: Option<RowOutput>,
}

/// One `Backend::prefill_slice_cuts`: the slice's progress, and the snapshots it took (the engine owns them from here on).
pub struct CutStep {
    pub step: PrefillStep,
    pub captured: Vec<Captured>,
}

/// One sequence's ask in `Backend::propose_batch`.
pub struct ProposeRequest<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub sampling: &'a Sampling,
    pub max: usize,
}

/// A source of drafts for one sequence.
pub trait Drafter {
    fn propose(&mut self, tokens: &[u32], sampling: &Sampling, max: usize) -> Vec<u32>;
}

pub struct NoDrafts;
impl Drafter for NoDrafts {
    fn propose(&mut self, _: &[u32], _: &Sampling, _: usize) -> Vec<u32> {
        Vec::new()
    }
}

impl Drafter for CopyDrafter {
    fn propose(&mut self, tokens: &[u32], _: &Sampling, max: usize) -> Vec<u32> {
        CopyDrafter::propose(self, tokens, max)
    }
}

/// One image's run of placeholder tokens in a prompt and its encoder output. The engine only checks the geometry and hands the
/// span to the backend, which downcasts `features` to whatever its own encoder produced.
#[derive(Clone)]
pub struct ImageSpan {
    /// Index of the first placeholder token in the prompt.
    pub start: usize,
    /// Placeholder tokens: the span's length in the prompt, which is the backend's [`Backend::image_span_tokens`] for `merged` (one per
    /// encoder row for a family whose span is its rows).
    pub tokens: usize,
    /// The merged patch grid (rows, columns) the encoder produced: one encoder row per cell.
    pub merged: (usize, usize),
    pub features: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    /// The image's identity for the prefix cache: a name for everything that decides its encoder output (the image, its size, the
    /// preprocessing's id), of which no client can make two for one value. Two spans with the same key must carry the same features. **0 means unknown: a request
    /// with such a span is never cached.**
    pub key: u64,
}

impl std::fmt::Debug for ImageSpan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ImageSpan {{ start: {}, tokens: {}, merged: {:?} }}", self.start, self.tokens, self.merged)
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub sampling: Sampling,
    pub max_new: usize,
    pub stop: Vec<u32>,
    /// Speculate for this request (when the engine can). Off gives the serial reference path.
    pub draft: bool,
    /// Images in the prompt, in order; empty for text. Their placeholder runs are already expanded in `prompt`.
    pub images: Vec<ImageSpan>,
    /// May use the prefix cache (look a prefix up, leave snapshots of this prompt). `false` is the uncached reference path: nothing is
    /// looked up and nothing is stored. Ignored when the engine has no cache.
    pub cache: bool,
}

/// A cap on a reply's open reasoning block (`docs/NEMOTRON_REASONING_API.md`, "Reasoning budget"). The reply starts inside a thought that
/// `close` ends. When the reply's generated token at index `after` (0-based: after `after` thinking tokens) would be committed while no
/// `close` has been committed yet, `close` is committed there instead of the sample. Nothing else changes.
///
/// Exactness (drafted == serial): the rule is a function of the committed tokens only. Every round clips the drafts so that no verify row
/// samples index `after` while the thought is still open (so a drafted round never needs a sample there that depends on unverified drafts),
/// and, independently of the clip, the commit loops apply the rule to the tokens they commit and cut the accepted run at a forced token
/// (rows past it were conditioned on a draft that is no longer the committed token): the serial path and every drafted path commit the
/// same token at every index. A sequence without a budget is untouched (no clip, no check).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReasoningBudget {
    /// Thinking tokens allowed before `close` is forced (the forced token is the reply's token at this index).
    pub after: usize,
    /// The token id that ends the thought (`</think>`).
    pub close: u32,
}

/// How often the reasoning budget acted ([`Engine::budget_stats`]): tokens forced, and of those how many cut a drafted run short (only
/// possible when the draft clip is off or a drafter returned more than it was asked for).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetStats {
    pub forced: u64,
    pub cut_runs: u64,
}

/// Apply `budget` (already known to be open at the start of the run) to the run of tokens a round is about to commit, generated index
/// `g` onwards: the committed tokens are `run(0..=last)`. Returns the forced index within the run, if the rule forces a token there (the
/// caller commits `close` at that index and nothing after it).
fn budget_force_in_run(budget: ReasoningBudget, g: usize, last: usize, run: impl Fn(usize) -> u32) -> Option<usize> {
    for idx in 0..=last {
        let t = run(idx);
        if g + idx == budget.after {
            return (t != budget.close).then_some(idx);
        }
        if t == budget.close {
            return None; // the model closed the thought itself: the budget is spent
        }
    }
    None
}

/// Why a sequence ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token (the model's end-of-turn, or one the request named).
    Stop,
    /// `max_new` tokens generated.
    Length,
    /// Removed by `Engine::cancel`.
    Cancelled,
}

/// Tokens newly committed to one sequence since the last `take_events`, in order, and how it ended if it did.
/// A server turns these into streamed chunks. Concatenating a sequence's events gives exactly its `Output`.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub finish: Option<FinishReason>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Output {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// Finished on a stop token (rather than reaching `max_new`).
    pub stopped: bool,
    /// The stop token was an accepted draft or the sample past one, not the round's first sample.
    pub stopped_in_draft: bool,
    pub finish: Option<FinishReason>,
    /// Prompt tokens a prefix-cache hit supplied (they were not prefilled for this request).
    pub cached_tokens: usize,
}

impl Output {
    /// Mean tokens committed per verify round (the acceptance length).
    pub fn tokens_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.tokens.len().saturating_sub(1) as f64 / self.rounds as f64
        }
    }
}

struct Seq {
    slot: usize,
    tokens: Vec<u32>,
    prompt_len: usize,
    req: Request,
    stats: AcceptStats,
    /// Conditional acceptance by draft position (what the `Curve` and `Plan` policies read).
    curve: AcceptCurve,
    /// How this stream has done against the margin model's predictions (the `Margin` policy scales its predictions by it).
    cal: Calibration,
    drafter: Box<dyn Drafter>,
    draft: bool,
    mode: Mode,
    out: Output,
    /// Generated tokens already reported through `take_events`.
    emitted: usize,
    /// How this stream has done against the tree model's node probabilities (a tree round scales them by it).
    tree_cal: Calibration,
    /// The stream's copy index for the copy branch of its draft trees (built on the first tree round that asks for one).
    copy: Option<CopyDrafter>,
    /// Drafts the stream's last tree round KEPT (the accepted path's length past the anchor): what the depth-adaptive block
    /// (`gb_sched::adaptive_block`) reads to choose the next round's draft depth.
    kept_depth: usize,
    /// Whether that round's DEEPEST verified level was itself kept (the block may be too short for how deep the stream wants).
    last_level_kept: bool,
    /// The reasoning budget while the thought is still open (`None` without a budget, and once `close` was committed).
    budget: Option<ReasoningBudget>,
    /// The request's token constraint ([`Engine::submit_deferred_constrained`]); told of every committed token.
    constraint: Option<Box<dyn TokenConstraint>>,
    /// The first error the constraint returned for a committed token: the sequence fails at the end of the commit.
    constraint_error: Option<String>,
    /// The request's sampling penalties ([`Engine::submit_deferred_with_penalties`]); told of every committed token.
    penalty: Option<PenaltyRule>,
}

impl Seq {
    fn generated(&self) -> usize {
        self.tokens.len() - self.prompt_len
    }
    /// The candidates this stream's rows are sampled from ([`constraint::candidates_for`]): the widest cut for a constrained or a
    /// penalised stream.
    fn candidates(&self, vocab: usize) -> usize {
        constraint::candidates_for(&self.req.sampling, self.constraint.is_some() || self.penalty.is_some(), vocab)
    }
    /// The greedy flag `Backend::step_verified` gets: "samples at temperature 0, with no token constraint and no penalty". A constrained
    /// row may refuse its argmax and a penalised row may move it, and both then need the row's candidates, which a greedy device verify
    /// does not return.
    fn device_greedy(&self) -> bool {
        self.req.sampling.temperature == 0.0 && self.constraint.is_none() && self.penalty.is_none()
    }
    /// The most drafts a round may verify so that no row samples the budget's index while the thought is open (`None`: no limit).
    fn budget_draft_cap(&self) -> Option<usize> {
        self.budget.map(|b| b.after.saturating_sub(self.generated() + 1))
    }
    /// Append a committed token; true when the sequence is finished.
    fn push(&mut self, t: u32) -> bool {
        // `REXL3_DEBUG_TOKENS=1`: the ids a stream commits, so a reply that decodes to nothing can be traced back to
        // either the sampler or the detokeniser. One line per token, on stderr like the op timing. The env lookup is a
        // process-wide constant: read it once instead of once per committed token.
        static DEBUG_TOKENS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DEBUG_TOKENS.get_or_init(|| std::env::var_os("REXL3_DEBUG_TOKENS").is_some()) {
            eprintln!("rexl3 event=token id={t} index={}", self.generated());
        }
        if self.budget.is_some_and(|b| b.close == t) {
            self.budget = None;
        }
        if let Some(c) = self.constraint.as_mut() {
            if let Err(e) = c.commit(t) {
                self.constraint_error.get_or_insert(e);
            }
        }
        // every committed token is generated history: a token the reasoning budget forced included
        if let Some(r) = self.penalty.as_mut() {
            r.commit(t);
        }
        self.tokens.push(t);
        if self.req.stop.contains(&t) {
            self.out.stopped = true;
            self.out.finish = Some(FinishReason::Stop);
            return true;
        }
        if self.generated() >= self.req.max_new {
            self.out.finish = Some(FinishReason::Length);
            return true;
        }
        false
    }
}

pub struct EngineConfig {
    /// Most rows in one forward (all streams, base rows + drafts).
    pub max_rows: usize,
    /// Most drafts one stream may offer per round (DFlash2 blocks of 8 give 7).
    pub max_drafts: usize,
    pub cost: CostModel,
    pub drafting: bool,
}

/// How the engine decides how many of a stream's drafts ride in the verify window. Every policy only changes how many drafts
/// are verified, never which token is committed at a position, so replies are byte-identical across them (a different proposal
/// changes acceptance, not text).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BudgetPolicy {
    /// The first release's: every stream drafts its whole block, each stream's acceptance is one geometric rate, and the
    /// draft is trimmed afterwards by the verify step's cost alone.
    #[default]
    Legacy,
    /// Each stream's measured conditional acceptance by draft position replaces the geometric rate (and the context length
    /// enters the cost); still decided after the draft has run.
    Curve,
    /// `Curve`, decided BEFORE the draft with the draft's own cost in the model, so a stream that is not worth drafting is not
    /// drafted and the draft is asked only for the positions that will be verified.
    Plan,
    /// `Plan`, then trimmed again after the draft has run by the draft's own confidence in each pick: how far a pick leads the
    /// runner-up (its margin) predicts whether the target will choose the same token (AUC 0.87 on the GB10), so a stream whose
    /// first pick is a coin flip is not given verify rows for the picks behind it, and rows go to the chains likely to land.
    /// Only matters when rows are scarce (several streams); with one stream the verify step is flat and nothing is trimmed.
    Margin,
    /// For a drafter whose own confidences are calibrated (`Proposal::accept`) and whose cost does not depend on how many picks are
    /// asked of it (a block that runs whole): the pre-draft plan decides only WHICH streams draft, the streams it picks are asked for
    /// every pick the drafter can give, and the confidences trim what rides in the window after the draft has run, as `Margin` does.
    /// A depth cut before the draft can only lose: it saves no draft work, and a stream's measured curve (a class prior and the
    /// positions the budget let it verify) can hold a pick back that the drafter is sure of, which then never gets tested.
    Scored,
}

impl BudgetPolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "legacy" => Some(Self::Legacy),
            "curve" => Some(Self::Curve),
            "plan" => Some(Self::Plan),
            "margin" => Some(Self::Margin),
            "scored" => Some(Self::Scored),
            _ => None,
        }
    }

    /// The pre-draft plan decides how many picks the drafter is asked for.
    fn plans_before_the_draft(self) -> bool {
        matches!(self, Self::Plan | Self::Margin | Self::Scored)
    }
}

/// How many prefill slices a [`Engine::step`] runs after its decode round, and which waiting prompt gets each. Prefill is per sequence and
/// every kernel it uses is row-invariant, so no policy changes a bit of any reply: only when a prompt's first token arrives, and how long
/// the streams already decoding wait for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillPolicy {
    /// One slice a step, the waiting prompts in turn (the first release's behaviour): the 32nd of 32 simultaneous short prompts waits for
    /// 31 decode rounds and 31 slices.
    Serial,
    /// While prompts queue up, `ceil(waiting / div)` slices a step, at most `cap` (and one while at most one prompt waits, so a lone
    /// request sees nothing different), and never more than [`PREFILL_STEP_ROWS`] prompt rows in a step (so a queue of long prompts still
    /// gets one chunk a step, the stall the serial policy always allowed). Each slice goes to the prompt with the fewest rows left, oldest
    /// among equals; a prompt passed over [`PREFILL_PASS_GUARD`] steps goes first, so a long prompt among short ones is slowed, never starved.
    Burst { div: usize, cap: usize },
}

impl Default for PrefillPolicy {
    /// An engine that does not ask for more serves prompts as the first release did: one slice a step. The policy is a choice of the
    /// family that builds the engine (it needs a backend whose prefill is cheap to share, [`Backend::prefill_slices`]); see
    /// [`PrefillPolicy::BATCHED_SHORT`].
    fn default() -> Self {
        Self::Serial
    }
}

impl PrefillPolicy {
    /// What the Qwen family serves with. Measured on a GB10 at 32 simultaneous short prompts (`docs/EVAL_RESULTS.md`, "c32 short-token
    /// sweep") together with its batched short-prompt prefill: the aggregate at 16 new tokens is 79% above the serial policy's, the
    /// first-token p99 5.4 s -> 2.3 s, at the price of a 0.6 s p99 wait for the streams already decoding while such a burst is prefilled.
    /// Another family opts in by passing this (or its own numbers) to [`Engine::with_prefill_policy`]; nothing else changes its prefill.
    pub const BATCHED_SHORT: Self = Self::Burst { div: 2, cap: 16 };
}

/// The most prompt rows a `Burst` step prefills (a slice counts the rows left in its prompt, at most this many): the rows of one full
/// chunk, so that many short prompts share a step but a queue of long ones gets one chunk, as before.
pub const PREFILL_STEP_ROWS: usize = 4096;

/// Milliseconds one step may take while streams decode: the decode round plus the prefill slice it carries. A decoding stream waits about
/// this long between two tokens, and the budget keeps the p95 decode gap under the 1.0 s target with a margin.
pub const PREFILL_STEP_MS: f64 = 900.0;

/// The least time a prefill slice is cut to while streams decode ([`decode_row_cap`]), however many decode: a prompt always makes progress.
pub const PREFILL_MIN_SLICE_MS: f64 = 250.0;

/// The KV tokens that weigh as much as one more decoding stream in a decode round's cost ([`StepBudget::decode_round_ms`]).
pub const PREFILL_KV_STREAM_TOKENS: u64 = 32_768;

/// What a step costs in milliseconds for one family: its decode round, and one prefill slice of `rows` rows, `prefill_fixed_ms +
/// prefill_row_ms * rows`. While streams decode, the prefill a step adds is the time the decode round leaves in
/// [`StepBudget::step_ms`], so the decoders' wait stays inside the budget whatever the family, and no slice is cut below
/// [`PREFILL_MIN_SLICE_MS`]. A family with its own measurements overrides [`Backend::step_budget`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepBudget {
    /// The step's time budget, decode round included.
    pub step_ms: f64,
    /// The least time a prefill slice is given while streams decode.
    pub min_slice_ms: f64,
    /// The fixed cost of one prefill slice, whatever its rows.
    pub prefill_fixed_ms: f64,
    /// The cost of one prefill row.
    pub prefill_row_ms: f64,
    /// The fixed cost of a decode round.
    pub decode_fixed_ms: f64,
    /// The cost of one decoding stream in a decode round.
    pub decode_stream_ms: f64,
}

impl StepBudget {
    /// The GB10 table for the Qwen serve path, fitted to the 16-slot measurements of X218 #529 (am423's review). Solo prefill of slices
    /// of 256, 819 and 4,096 rows ran at about 745, 983 and 1,125 tokens/s; a 16-stream decode round took about 96 ms; and a 256-row
    /// slice beside 15 decoders gave a decode gap of about 435 ms, which this table reproduces.
    pub const GB10_QWEN: StepBudget = StepBudget {
        step_ms: PREFILL_STEP_MS,
        min_slice_ms: PREFILL_MIN_SLICE_MS,
        prefill_fixed_ms: 124.0,
        prefill_row_ms: 0.858,
        decode_fixed_ms: 30.0,
        decode_stream_ms: 4.1,
    };

    /// Milliseconds one decode round takes for `decoding` streams that hold `kv_tokens` tokens in all.
    pub fn decode_round_ms(&self, decoding: usize, kv_tokens: u64) -> f64 {
        self.decode_fixed_ms + self.decode_stream_ms * (decoding as f64 + kv_tokens as f64 / PREFILL_KV_STREAM_TOKENS as f64)
    }

    /// Milliseconds one prefill slice of `rows` rows takes.
    pub fn prefill_ms(&self, rows: usize) -> f64 {
        self.prefill_fixed_ms + self.prefill_row_ms * rows as f64
    }

    /// The most rows a prefill slice may have in `ms` of time, at least one and at most [`PREFILL_STEP_ROWS`].
    pub fn rows_within(&self, ms: f64) -> usize {
        let rows = ((ms - self.prefill_fixed_ms) / self.prefill_row_ms).floor();
        if rows < 1.0 {
            1
        } else {
            (rows as usize).min(PREFILL_STEP_ROWS)
        }
    }
}

/// The most prompt rows one prefill slice may run in a step, given the streams decoding in it and the KV tokens they hold (the sum of their
/// lengths). `None` when no stream decodes: no limit, so a lone prompt gets the backend's full chunk and the full [`PREFILL_STEP_ROWS`] budget,
/// as before. Otherwise the rows whose slice fits in the time the decode round leaves in the step (`budget.step_ms` less
/// [`StepBudget::decode_round_ms`]), and never less than `budget.min_slice_ms`. The decode round grows with the streams (one GEMM row each) and
/// with their depth (attention reads every KV token), so the cap falls with both, and smoothly. Prefill is row-invariant, so the cut changes
/// when a prompt's rows run, never a bit of any reply.
pub fn decode_row_cap(budget: &StepBudget, decoding: usize, kv_tokens: u64) -> Option<usize> {
    if decoding == 0 {
        return None;
    }
    let left = (budget.step_ms - budget.decode_round_ms(decoding, kv_tokens)).max(budget.min_slice_ms);
    Some(budget.rows_within(left))
}

/// Steps after which a waiting prompt that keeps being passed over for shorter ones is served first (`PrefillPolicy::Burst`).
pub const PREFILL_PASS_GUARD: u32 = 8;

/// Pseudo-trials of the logistic prior behind each bin of the margin-to-acceptance table.
const MARGIN_PRIOR_WEIGHT: f64 = 20.0;
/// Expected hits of agreement behind a stream's calibration factor (a stream with less history than this stays near the pooled table).
const CALIBRATION_PRIOR: f64 = 3.0;

/// Pseudo-trials of class prior behind each position of a stream's measured curve.
const PRIOR_WEIGHT: f64 = 4.0;
/// Tests of a position before the class's own counters replace the cold-start guess as the prior.
const PRIOR_MIN_TRIALS: u64 = 30;

/// How the engine verifies DRAFT TREES (`Engine::with_trees`): the search policy and the most nodes one stream's tree may hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeConfig {
    pub policy: Policy,
    /// Most nodes (rows past the anchor) the search ranks for one stream.
    pub max_nodes: usize,
    /// Shortest match (tokens) of a copy branch: a chain copied from the stream's own prompt and output, hung off the end of the draft's
    /// own picks, whose rows are allocated like every other node's. 0: no copy branch.
    pub copy_min_match: usize,
    /// Most tokens one copy branch carries (at most `gb_spec::tree::MAX_COPY`).
    pub max_copy: usize,
    /// Fixed draft-block depth for a drafter whose block size is fixed (e.g. LFM3 DFlash2's 16-row block): when `Some(d)`,
    /// the round's draft ask is `d + 1` levels (clamped to the kernels' block range) for up to
    /// [`gb_sched::DEEP_BLOCK_STREAMS`] streams, instead of `gb_sched::adaptive_block`'s feedback rule. Asking for fewer
    /// levels saves no draft work when the block is fixed and only truncates an already-computed lattice. `None` keeps the
    /// adaptive rule (the default for every family that does not opt in).
    pub fixed_block_depth: Option<usize>,
    /// The verify-row bucket sizes the backend's CUDA graph cache serves (`rows = nodes + 1`). When a single stream's
    /// allocation already lands in a bucket, the remaining rows inside that bucket are free GPU time: fill them with
    /// the next real ranked candidates instead of leaving dummy zero rows. Empty (`&[]`, the default) leaves the
    /// allocation exactly as `plan_trees` chose it.
    pub bucket_sizes: &'static [usize],
    /// Shortest AnchorCopy match (in tokens) that skips GPU `draft_batch` on greedy rounds (`0` disables).
    pub copy_bypass_min_match: usize,
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self {
            policy: Policy::default(),
            max_nodes: 63,
            copy_min_match: 0,
            max_copy: gb_spec::tree::MAX_COPY,
            fixed_block_depth: None,
            bucket_sizes: &[],
            copy_bypass_min_match: 0,
        }
    }
}

/// Fill the unused tail of a single stream's CUDA-graph bucket with real ranked candidates: when `alloc` holds one
/// stream and its `rows = alloc[0] + 1` already fits inside a bucket `b`, the rows up to `b - 1` are already paid for,
/// so grow the allocation to the most real nodes available under the bucket, `max_nodes`, `max_rows` and the tree's
/// own length. Empty `bucket_sizes` (the default) leaves `alloc` untouched.
fn bucket_fill_alloc(alloc: &mut [usize], tcfg: &TreeConfig, first_tree_len: usize, max_rows: usize) {
    if alloc.len() == 1 && !tcfg.bucket_sizes.is_empty() && alloc[0] > 0 {
        let rows = alloc[0] + 1;
        if let Some(&b) = tcfg.bucket_sizes.iter().find(|&&b| b >= rows) {
            let cap = b.saturating_sub(1).min(first_tree_len).min(tcfg.max_nodes).min(max_rows.saturating_sub(1));
            if cap > alloc[0] {
                alloc[0] = cap;
            }
        }
    }
}

/// The draft block rows one stream asks for in a tree round: a fixed block depth ignores the stream's acceptance feedback.
fn tree_block(tcfg: &TreeConfig, kept_depth: usize, last_level_kept: bool, streams: usize) -> usize {
    match tcfg.fixed_block_depth {
        Some(d) if streams <= gb_sched::DEEP_BLOCK_STREAMS => (d + 1).clamp(gb_sched::MIN_DRAFT_BLOCK, gb_sched::MAX_DRAFT_BLOCK),
        _ => gb_sched::adaptive_block(kept_depth, last_level_kept, streams),
    }
}

/// The probability each node of a merged draft tree is on the accepted path, in the tree's order (parents first), as the allocator
/// spends rows by. Lattice nodes are scaled by the stream's calibration `factor`; copied nodes keep their full `copy_q` price — the
/// DFlash2 stream factor was fitted against the draft head's nodes and must not suppress copy chains whose confidence was measured on
/// a different distribution — and every node is capped at its parent's probability so the order stays non-increasing and parent-first.
fn tree_probs(tree: &DraftTree, model: &[f64], copied: &[bool], factor: f64) -> Vec<f64> {
    let mut probs = Vec::with_capacity(model.len());
    for i in 0..model.len() {
        let own = if copied[i] { model[i].min(1.0) } else { (model[i] * factor).min(1.0) };
        let p = match tree.parents[i] {
            par if par >= 0 => own.min(probs[par as usize]),
            _ => own,
        };
        probs.push(p);
    }
    probs
}

/// Cumulative successful backend prefill progress and restored tokens; no inference decisions changed.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrefillStats {
    pub processed: u64,
    pub cached: u64,
}

/// Steps the engine refused near a request or drain deadline (`Engine::step` returned `Ok(false)` before any work), by reason. Counters only
/// grow. A refused step runs nothing, decode rounds included, so a stream in flight waits until the deadline passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UrgentSkips {
    /// The step's estimated time did not fit before the deadline.
    pub no_time: u64,
    /// The backend cannot cap its prefill slices ([`RowLimit::Unsupported`]), so the step's length is unknown.
    pub row_limit_unsupported: u64,
    /// The backend's reason for the last `row_limit_unsupported` refusal.
    pub why: Option<&'static str>,
}

/// What a backend's CUDA-graph cache has done so far (counters only grow). Hits are replays of a captured graph; misses are windows that ran
/// eagerly (a first sighting, a shape marked eager, a failed capture) plus the captures themselves. Reported by a backend that keeps such a
/// cache (`Backend::graph_counters`); the server exports it on `/metrics` and emits nothing for a backend that keeps none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GraphCounters {
    /// Verify/decode windows that replayed a captured graph.
    pub replays: u64,
    /// Windows captured into a graph (each is then replayed in the same call).
    pub captures: u64,
    /// Windows that ran eagerly.
    pub eager_windows: u64,
    /// Captures that failed for a non-sticky reason (the shape then runs eagerly for the rest of the process).
    pub capture_failures: u64,
    /// Graphs destroyed to keep the cache under its limit (least recently used first).
    pub evictions: u64,
    /// Milliseconds spent capturing, in all.
    pub capture_ms: f64,
    /// The draft head's own graph cache: calls that replayed, captured, and ran eagerly.
    pub draft_replays: u64,
    pub draft_captures: u64,
    pub draft_eager: u64,
}

pub struct Engine<B: Backend> {
    prefill_stats: PrefillStats,
    pub backend: B,
    admission: Admission,
    cfg: EngineConfig,
    /// Verify trees instead of chains (needs a backend with `supports_trees`).
    tree: Option<TreeConfig>,
    policy: BudgetPolicy,
    /// Whether the budget's class priors and margin table are read from the traffic the engine has seen (`with_learning`) or are
    /// the frozen measurements in `gb_spec::measured`.
    learn: bool,
    /// The margin table of each sampling mode when not learning (built once: it never changes).
    frozen_margin: [MarginTable; 2],
    round_cost: RoundCost,
    make_drafter: Box<dyn Fn() -> Box<dyn Drafter>>,
    active: Vec<Seq>,
    /// Admitted sequences whose prompt is still being prefilled, in turn: each `step` runs one slice of the front one and sends it
    /// to the back, so a short prompt behind a long one waits a few slices, not the long prompt's whole prefill.
    prefilling: std::collections::VecDeque<Prefilling>,
    scores: Vec<(u64, score::Scored)>,
    prefill_policy: PrefillPolicy,
    /// Whether a burst's slices go to the backend as ONE `prefill_slices` call (default) or one `prefill_slice` call each.
    prefill_batching: bool,
    slice_deadline: Option<std::time::Instant>,
    max_step_time: std::time::Duration,
    urgent_skips: UrgentSkips,
    /// Sequences that failed while the others went on (prefill, a row that could not be sampled, a backend error that served
    /// only them), with the reason (`take_failed`). Each is already released.
    failed: Vec<(u64, Failure)>,
    done: Vec<Output>,
    events: Vec<Event>,
    next_id: u64,
    /// The slots whose request reads full rows (`Backend::watch_full_rows`): watched from admission until the slot is released.
    full_row_slots: std::collections::BTreeSet<usize>,
    spec: SpecStats,
    /// The prefix cache, when the backend supports one and it was asked for (`with_prefix_cache`).
    prefix: Option<PrefixState>,
    /// Clip drafts at a reasoning budget's index (on unless a test turns it off to prove the commit-time rule alone).
    budget_clip: bool,
    budget_stats: BudgetStats,
    penalty_stats: PenaltyStats,
}

/// Sample one row under a request's own rules: its penalties (or no `top_k` cutoff), its token constraint, both, or neither. `path` holds the
/// drafts the row stands behind. `full` reads the row's full logits back; a request without rules never asks for it.
#[allow(clippy::too_many_arguments)]
fn sample_row(
    penalty: Option<&PenaltyRule>,
    rule: Option<&mut (dyn TokenConstraint + 'static)>,
    path: &[u32],
    row: &RowOutput,
    own: usize,
    vocab: usize,
    position: u64,
    sampling: &Sampling,
    full: impl FnOnce() -> FullRow,
    stats: &mut PenaltyStats,
) -> Result<u32, Failure> {
    match (penalty, rule) {
        (None, None) => try_choose(&row.values, &row.ids, position, sampling).map_err(Failure::Sampling),
        (None, Some(c)) => constraint::choose(c, path, row, own, vocab, position, sampling, full).map_err(Failure::from),
        (Some(p), None) => p.choose(path, row, own, vocab, position, sampling, full, stats).map_err(Failure::from),
        (Some(p), Some(c)) => {
            p.choose_constrained(c, path, row, own, vocab, position, sampling, full, stats).map_err(Failure::from)
        }
    }
}

/// Sample the rows of request `i` of the last step, sequence `s`'s verify window: `tokens` with their `parents` (`None`: a chain), row `j` at
/// `position(j)`. Without rules every row is sampled. Under a rule the rows are sampled lazily along the accepted path, each at the state its
/// own root path reached, never a sibling's ([`constraint::walk_with`]).
#[allow(clippy::too_many_arguments)]
fn sample_window<B: Backend>(
    s: &mut Seq,
    i: usize,
    rows: &[RowOutput],
    tokens: &[u32],
    parents: Option<&[i32]>,
    position: impl Fn(usize) -> u64,
    vocab: usize,
    backend: &mut B,
    stats: &mut PenaltyStats,
) -> Result<Vec<u32>, Failure> {
    let own = s.candidates(vocab);
    let Seq { penalty, constraint: rule, req, .. } = s;
    let ruled = penalty.is_some() || rule.is_some();
    let mut sample = |path: &[u32], j: usize| {
        let full = || backend.full_row(RowAt::Step { req: i, row: j });
        let rule = rule.as_deref_mut();
        sample_row(penalty.as_ref(), rule, path, &rows[j], own, vocab, position(j), &req.sampling, full, stats)
    };
    if !ruled {
        return (0..rows.len()).map(|j| sample(&[], j)).collect();
    }
    let chain: Vec<i32>;
    let parents = match parents {
        Some(p) => p,
        None => {
            chain = (0..tokens.len() as i32).map(|j| j - 1).collect();
            &chain
        }
    };
    constraint::walk_with(tokens, parents, rows.len(), &req.stop, sample)
}

struct Prefilling {
    full_row: bool,
    /// The request's reasoning budget ([`Engine::submit_deferred_with_budget`]).
    budget: Option<ReasoningBudget>,
    /// The request's token constraint ([`Engine::submit_deferred_constrained`]).
    constraint: Option<Box<dyn TokenConstraint>>,
    /// The request's sampling penalties, never neutral ([`Engine::submit_deferred_with_penalties`]).
    penalties: Option<Penalties>,
    /// The request samples with no `top_k` cutoff, exactly ([`Engine::submit_deferred_with_rules`]); only where that can matter.
    uncapped: bool,
    id: u64,
    slot: usize,
    req: Request,
    done: usize,
    /// The prefix cache's part of this prefill, once planned (the first slice looks the cache up).
    cache: Option<PrefillCache>,
    /// Whether the cache has been consulted for this prompt (it is, once, when the first slice is about to run).
    planned: bool,
    /// Prompt tokens a cache hit supplied.
    hit: usize,
    /// Steps that served other prompts while this one waited (`PrefillPolicy::Burst`'s guard against starving a long prompt).
    passed: u32,
    /// Set for a prefill-only bidirectional decision read (`score::DecisionScore`); ordinary generation has none.
    decision: Option<score::DecisionScore>,
}

impl Prefilling {
    /// The candidates the prompt's last row is sampled from ([`constraint::candidates_for`]).
    fn candidates(&self, vocab: usize) -> usize {
        constraint::candidates_for(
            &self.req.sampling,
            self.constraint.is_some() || self.penalties.is_some() || self.uncapped,
            vocab,
        )
    }
    /// The prompt uses the prefix cache: it was restored from a hit, or it has snapshots to take or hold. Its slices run one prompt at a time
    /// (a restore resumes ONE slot; a snapshot is taken inside ONE prompt's chunk, `Backend::prefill_slice_cuts`); only a prompt that does not
    /// is handed to `Backend::prefill_slices` with others.
    fn uses_cache(&self) -> bool {
        self.full_row || self.hit > 0 || self.cache.is_some()
    }
}

/// How one slice of one prompt came out (the input of `Engine::settle_slice`, the one tail every slice ends in).
enum SliceResult {
    /// The backend ran the slice: its progress, and the snapshots it took at the cuts it passed.
    Done { step: PrefillStep, captured: Vec<Captured> },
    /// The backend reported a recoverable error that belongs to this prompt.
    Failed { why: Failure, captured: Vec<Captured> },
}

/// What one verify round decides for one sequence, before anything is applied or committed (`Engine::decode_round`). Not the
/// constraint module's `Verdict` (what a rule allows at one state), which the crate re-exports.
struct RoundVerdict {
    /// The row samples the sequence commits from, with a reasoning budget's forced close applied.
    samples: Vec<u32>,
    /// The drafts accepted (after a budget's cut): the sequence commits `a + 1` tokens.
    a: usize,
    /// Set when the reasoning budget forced a close in this run: whether that close cut a drafted run short.
    forced: Option<bool>,
    /// Index, within the committed run, of the token that finishes the sequence, if one does.
    finish_at: Option<usize>,
}

impl RoundVerdict {
    /// The verdict of a sequence whose rows sampled `samples` against its `drafts`: the arithmetic the round's bookkeeping applies.
    fn of(s: &Seq, drafts: &[u32], mut samples: Vec<u32>) -> RoundVerdict {
        let mut a = accept(drafts, &samples);
        let mut forced = None;
        // the reasoning budget, on the tokens this round commits: a forced close ends the run there (rows past it were conditioned on the
        // draft it replaces)
        if let Some(b) = s.budget {
            if let Some(j) = budget_force_in_run(b, s.generated(), a, |i| samples[i]) {
                samples[j] = b.close;
                forced = Some(j < a);
                a = j;
            }
        }
        // the run finishes the sequence at its first stop token, or at its length limit (`Seq::push`, token by token)
        let generated = s.generated();
        let finish_at = samples[..=a]
            .iter()
            .enumerate()
            .find(|&(idx, &t)| s.req.stop.contains(&t) || generated + idx + 1 >= s.req.max_new)
            .map(|(idx, _)| idx);
        RoundVerdict { samples, a, forced, finish_at }
    }
}

impl<B: Backend> Engine<B> {
    #[cfg(any(test, feature = "testing"))]
    pub fn new(backend: B, admission: Admission, cfg: EngineConfig, make_drafter: Box<dyn Fn() -> Box<dyn Drafter>>) -> Self {
        Self::assemble(backend, admission, cfg, make_drafter)
    }

    /// What [`Engine::new`] and [`EngineBuilder::build`] both do.
    pub(crate) fn assemble(
        backend: B,
        admission: Admission,
        cfg: EngineConfig,
        make_drafter: Box<dyn Fn() -> Box<dyn Drafter>>,
    ) -> Self {
        let round_cost = RoundCost {
            verify: StepCost::rows_only(cfg.cost.clone()),
            tree_verify: None,
            draft: None,
            kv_ms_per_token: 0.0,
            kv_pass_ms_per_token: 0.0,
            fixed_ms: 0.0,
        };
        Self {
            prefill_stats: PrefillStats::default(),
            backend,
            admission,
            cfg,
            tree: None,
            policy: BudgetPolicy::Legacy,
            learn: false,
            frozen_margin: Mode::ALL.map(|_| MarginTable::measured(MARGIN_PRIOR_WEIGHT)),
            round_cost,
            make_drafter,
            active: Vec::new(),
            prefilling: std::collections::VecDeque::new(),
            scores: Vec::new(),
            prefill_policy: PrefillPolicy::default(),
            prefill_batching: true,
            slice_deadline: None,
            max_step_time: std::time::Duration::ZERO,
            urgent_skips: UrgentSkips::default(),
            failed: Vec::new(),
            done: Vec::new(),
            events: Vec::new(),
            next_id: 0,
            full_row_slots: Default::default(),
            spec: SpecStats::default(),
            prefix: None,
            budget_clip: true,
            budget_stats: BudgetStats::default(),
            penalty_stats: PenaltyStats::default(),
        }
    }

    /// TEST ONLY: turn off the draft clip at a reasoning budget's index, so the commit-time rule is what keeps a drafted reply equal to
    /// the serial one (the tests prove each mechanism alone). Never call this in a server.
    #[doc(hidden)]
    pub fn without_budget_draft_clip(mut self) -> Self {
        self.budget_clip = false;
        self
    }

    /// How often reasoning budgets acted since the engine started.
    pub fn budget_stats(&self) -> BudgetStats {
        self.budget_stats
    }

    /// How often sampling penalties ran, and how often a row needed the full-row fallback, since the engine started.
    pub fn penalty_stats(&self) -> PenaltyStats {
        self.penalty_stats
    }

    /// Whether this engine applies `p` (neutral penalties are always accepted: they change nothing). Pure. Refuses by field name what
    /// `Penalties::validate` refuses, a `logit_bias` id outside the vocabulary, and any penalty on a backend that cannot read a full
    /// logits row back ([`Backend::full_rows`]), since the exact fallback needs one.
    pub fn validate_penalties(&self, p: &Penalties) -> Result<(), SubmitError> {
        let Some(field) = p.first_field() else { return Ok(()) };
        p.validate().map_err(|e| SubmitError::Invalid(e.message))?;
        let vocab = self.backend.vocab_size();
        if let Some(&(id, _)) = p.logit_bias.iter().find(|&&(id, _)| id as usize >= vocab) {
            return Err(SubmitError::Invalid(format!("logit_bias names token {id}, outside the vocabulary of {vocab}")));
        }
        if let FullRows::Unsupported(why) = self.backend.full_rows() {
            return Err(SubmitError::Invalid(format!(
                "{field} is not supported by this runtime yet: sampling penalties need the backend's full logits row for their exact \
                 fallback ({why})"
            )));
        }
        Ok(())
    }

    /// Choose how drafts are budgeted, with the cost of a round (verify step, draft, attention over the contexts) the `Curve` and
    /// `Plan` policies read. `cost.verify` replaces `EngineConfig::cost` for them.
    pub fn with_budget(mut self, policy: BudgetPolicy, cost: RoundCost) -> Self {
        self.policy = policy;
        self.round_cost = cost;
        self
    }

    /// Verify draft TREES: each round the drafter's lattice becomes a best-first tree per stream, the rows are shared among streams by
    /// expected tokens per millisecond (`gb_sched::plan_trees`), the window is a tree (`Backend::step_tree`) and the accepted path is
    /// committed (`Backend::commit_path`). Only takes effect on a backend that `supports_trees`; the others keep chains. Replies are byte
    /// for byte those of the serial path whatever the tree: a node's logits are those of serial decoding of its root path.
    pub fn with_trees(mut self, cfg: TreeConfig) -> Self {
        self.tree = Some(cfg);
        self
    }

    /// Whether this engine's rounds verify trees.
    pub fn verifies_trees(&self) -> bool {
        self.tree.is_some() && self.backend.supports_trees()
    }

    /// Let the budget learn its class priors and margin table from the traffic this engine sees, instead of using the measured
    /// tables frozen in `gb_spec::measured` (the default). Learning adapts to a workload the GB10 session did not cover, and it
    /// makes the number of drafts a request is offered depend on what the server ran before it (never what text it gets): with it
    /// off, the speculation counters of a request are a function of the request.
    pub fn with_learning(mut self, on: bool) -> Self {
        self.learn = on;
        self
    }

    /// Use the backend's prefix cache (`docs/PREFIX_CACHE.md`): look a prompt's prefix up before prefilling it, restore the state of the
    /// longest stored one, and leave snapshots of this prompt behind. A backend that cannot snapshot (`Backend::prefix_store` is `Off`) or
    /// whose budget cannot hold two entries leaves the engine uncached, whatever this is asked.
    pub fn with_prefix_cache(mut self, cfg: PrefixConfig) -> Self {
        if let Some(caps) = self.backend.prefix_store().caps() {
            if caps.budget.enabled() {
                // the family's own cut grid (its snapshots' derived-state boundary) when the config leaves it off
                let cfg =
                    if cfg.cut_align <= 1 { PrefixConfig { cut_align: self.backend.prefix_cut_align(), ..cfg } } else { cfg };
                let mut st = PrefixState::new(caps, cfg);
                // a pool-page cache: entries may hold any of the pool's pages; the room step keeps the live sequences' pages free
                if let Some(room) = self.backend.prefix_pool_room() {
                    st.index.set_page_limit(room.pool_pages);
                    st.stats.pool_pages = room.pool_pages as u64;
                }
                self.prefix = Some(st);
            }
        }
        self
    }

    /// The prefix cache's counters and gauges (all zero, `enabled == false`, when the engine has none).
    pub fn prefix_stats(&self) -> PrefixStats {
        self.prefix.as_ref().map(|p| p.snapshot()).unwrap_or_default()
    }

    /// Whether the budget learns from the traffic (`with_learning`); off for a new engine.
    pub fn learns(&self) -> bool {
        self.learn
    }

    /// Choose how prefill slices are shared out among waiting prompts (see [`PrefillPolicy`]); the default is `Serial`, the first release's one slice a step, which a family leaves unless it passes
    /// [`PrefillPolicy::BATCHED_SHORT`] or its own numbers here.
    pub fn with_prefill_policy(mut self, policy: PrefillPolicy) -> Self {
        self.prefill_policy = policy;
        self
    }

    pub fn prefill_policy(&self) -> PrefillPolicy {
        self.prefill_policy
    }

    /// Whether the slices a burst runs in a step are handed to the backend together (`Backend::prefill_slices`, on by default) or one by
    /// one. Off is the behaviour before batching; replies are the same either way.
    pub fn with_prefill_batching(mut self, on: bool) -> Self {
        self.prefill_batching = on;
        self
    }

    pub fn budget_policy(&self) -> BudgetPolicy {
        self.policy
    }

    /// The class priors of the conditional acceptance by position, per sampling mode, from what the engine has counted so far.
    fn priors(&self) -> [[f64; MAX_POSITIONS]; 2] {
        if self.learn {
            Mode::ALL.map(|m| conditional_prior(&self.spec.mode_total(m), PRIOR_MIN_TRIALS, 0.5, 0.9))
        } else {
            gb_spec::measured::CLASS_PRIOR
        }
    }

    /// What speculation has bought so far: per-position acceptance and the milliseconds of each phase of a round.
    pub fn spec_stats(&self) -> &SpecStats {
        &self.spec
    }

    /// Everything about `req` that no running sequence can change: malformed fields, and a size that can never be admitted (past
    /// the context limit, an overflowing cost, or more than the whole admission capacity). `Ok` does not say a slot is free now
    /// (see [`Engine::would_admit`]). Pure: reserves nothing.
    pub fn validate(&self, req: &Request) -> Result<(), SubmitError> {
        if req.prompt.is_empty() {
            return Err(SubmitError::Invalid("empty prompt".into()));
        }
        if req.max_new == 0 {
            return Err(SubmitError::Invalid("max_new must be at least 1".into()));
        }
        req.sampling.validate().map_err(|e| SubmitError::Invalid(e.to_string()))?;
        if req.sampling.top_k == 0 {
            return Err(SubmitError::Invalid("top_k 0 needs the full-vocabulary path, not built yet".into()));
        }
        let vocab = self.backend.vocab_size();
        if let Some(t) = req.prompt.iter().find(|&&t| t as usize >= vocab) {
            return Err(SubmitError::Invalid(format!("token id {t} is outside the vocabulary of {vocab}")));
        }
        let mut at = 0usize;
        for im in &req.images {
            let span = self.backend.image_span_tokens(im.merged);
            if im.tokens == 0 || im.tokens != span {
                return Err(SubmitError::Invalid(format!(
                    "image span at {} of {} tokens ({}x{}) is not the {span} positions this model lays out for that grid",
                    im.start, im.tokens, im.merged.0, im.merged.1
                )));
            }
            if im.start < at || im.start + im.tokens > req.prompt.len() {
                return Err(SubmitError::Invalid(format!(
                    "image span at {} of {} tokens ({}x{}) does not fit the prompt of {} tokens",
                    im.start,
                    im.tokens,
                    im.merged.0,
                    im.merged.1,
                    req.prompt.len()
                )));
            }
            at = im.start + im.tokens;
        }
        Self::tokens_of(req).and_then(|tokens| self.admission.check(tokens).map_err(SubmitError::from)).map(|_| ())
    }

    /// A lower bound on the time `req`'s prefill takes (`Backend::prefill_floor`), from the longest prefix the cache holds for it now (peeked:
    /// nothing is pinned or counted; one chain hash over the prompt). `None` when the backend states no bound, and then the cache is not read.
    pub fn prefill_floor(&self, req: &Request) -> Option<std::time::Duration> {
        let total = req.prompt.len();
        let cold = self.backend.prefill_floor(0, total)?;
        let from = match (&self.prefix, self.backend.prefix_path(total)) {
            (Some(st), Some(path)) if req.cache && !req.images.iter().any(|im| im.key == 0) => {
                st.index.peek(path, &cache_tokens(&req.prompt, &req.images)).unwrap_or(0)
            }
            _ => 0,
        };
        if from == 0 {
            Some(cold)
        } else {
            self.backend.prefill_floor(from, total)
        }
    }

    /// Prompt plus generation: what admission charges for. An overflow is a refusal, never a wrap.
    fn tokens_of(req: &Request) -> Result<u64, SubmitError> {
        (req.prompt.len() as u64).checked_add(req.max_new as u64).ok_or(AdmitError::TooLarge.into())
    }

    /// What admitting `req` would answer right now (`NoSlot`, `NoMemory`, ...), without reserving anything. A request that passed
    /// [`Engine::validate`] and gets `Ok` here is admitted by `submit_deferred`.
    pub fn would_admit(&self, req: &Request) -> Result<(), AdmitError> {
        if self.active.len() + self.prefilling.len() >= self.cfg.max_rows {
            return Err(AdmitError::NoSlot);
        }
        let tokens = (req.prompt.len() as u64).checked_add(req.max_new as u64).ok_or(AdmitError::TooLarge)?;
        self.admission.can_admit(tokens).map(|_| ())
    }

    /// Admit a request and queue its prefill without running it: the prompt is prefilled one slice a `step` (so the sequences
    /// already decoding keep their cadence), and the first token is sampled and reported when it completes. Fails closed when the
    /// request is malformed or memory, context or a slot is short; on any error nothing stays reserved.
    pub fn submit_deferred(&mut self, req: Request) -> Result<u64, SubmitError> {
        self.submit_deferred_with_budget(req, None)
    }

    /// [`Engine::submit_deferred`] with a reasoning budget ([`ReasoningBudget`]): the reply starts inside a thought, and `close` is
    /// committed at index `budget.after` unless the reply closed the thought before.
    pub fn submit_deferred_with_budget(&mut self, req: Request, budget: Option<ReasoningBudget>) -> Result<u64, SubmitError> {
        self.submit_deferred_constrained(req, budget, None)
    }

    /// [`Engine::submit_deferred_with_budget`] with a token constraint ([`TokenConstraint`]): every token the reply commits, the first
    /// included, is the one the sampler picks among all the tokens the rule allows. Drafting stays on; see the `constraint` module for why
    /// the reply is still byte-identical to serial decoding.
    pub fn submit_deferred_constrained(
        &mut self,
        req: Request,
        budget: Option<ReasoningBudget>,
        constraint: Option<Box<dyn TokenConstraint>>,
    ) -> Result<u64, SubmitError> {
        self.submit_deferred_with_penalties(req, budget, constraint, None)
    }

    /// [`Engine::submit_deferred_constrained`] with sampling penalties ([`penalty`]). Neutral penalties are dropped, so such a request
    /// takes exactly the path of one without them. With a token constraint too, the constraint judges the penalised row
    /// ([`penalty::PenaltyRule::choose_constrained`]).
    pub fn submit_deferred_with_penalties(
        &mut self,
        req: Request,
        budget: Option<ReasoningBudget>,
        constraint: Option<Box<dyn TokenConstraint>>,
        penalties: Option<Penalties>,
    ) -> Result<u64, SubmitError> {
        self.submit_deferred_with_rules(req, budget, constraint, penalties, false)
    }

    /// Whether this engine samples with no `top_k` cutoff exactly (`gb_sampling::uncapped`): only on a backend that reads a full logits
    /// row back ([`Backend::full_rows`]), since rows the candidates cannot answer are read in full. Pure.
    pub fn validate_uncapped(&self) -> Result<(), SubmitError> {
        match self.backend.full_rows() {
            FullRows::Readable => Ok(()),
            FullRows::Unsupported(why) => Err(SubmitError::Invalid(format!(
                "uncapped_top_k is not supported by this runtime yet: sampling with no top_k cutoff needs the backend's full logits \
                 row ({why})"
            ))),
        }
    }

    /// Whether this engine holds a reply to a token constraint ([`TokenConstraint`]): only on a backend that reads a full logits row back
    /// ([`Backend::full_rows`]), since a row whose candidates hold too few allowed tokens is read in full ([`constraint::choose`]). Pure.
    pub fn validate_constraint(&self) -> Result<(), SubmitError> {
        match self.backend.full_rows() {
            FullRows::Readable => Ok(()),
            FullRows::Unsupported(why) => Err(SubmitError::Invalid(format!(
                "a reply held to a format (response_format, a forced tool_choice) is not supported by this runtime yet: its token \
                 constraint needs the backend's full logits row ({why})"
            ))),
        }
    }

    /// [`Engine::submit_deferred_with_penalties`] that also samples with no `top_k` cutoff when `uncapped` (`gb_sampling::uncapped`):
    /// every row is answered as the keyed sampler answers the WHOLE logits row with `top_k` 0, from the 64 candidates when min_p's
    /// floor proves they hold every kept token, else from the full row read back ([`penalty::PenaltyRule`]). `req.sampling.top_k` stays
    /// the capped value the device and the drafters use.
    ///
    /// `uncapped` is dropped, so the request takes exactly the path of one without it, where it cannot change a token: at temperature
    /// 0 (the argmax is candidate 0), with `top_p` on and `min_p` off (the cumulative cut is not certifiable and nothing reads the row),
    /// and with a token constraint (not served uncapped yet: it samples from the best allowed tokens up to the capped `top_k`). Refused on a
    /// backend without full rows ([`Engine::validate_uncapped`]), as a token constraint is ([`Engine::validate_constraint`]).
    pub fn submit_deferred_with_rules(
        &mut self,
        req: Request,
        budget: Option<ReasoningBudget>,
        constraint: Option<Box<dyn TokenConstraint>>,
        penalties: Option<Penalties>,
        uncapped: bool,
    ) -> Result<u64, SubmitError> {
        let penalties = penalties.filter(|p| !p.is_neutral());
        if let Some(p) = &penalties {
            self.validate_penalties(p)?;
        }
        let uncapped = uncapped && constraint.is_none() && gb_sampling::uncapped::applies(&req.sampling);
        if uncapped {
            self.validate_uncapped()?;
        }
        if constraint.is_some() {
            self.validate_constraint()?;
        }
        self.validate(&req)?;
        self.would_admit(&req)?;
        let tokens = Self::tokens_of(&req)?;
        let slot = self.admission.admit(tokens)?;
        if penalties.is_some() || uncapped || constraint.is_some() {
            // before the slot's first prefill, prefix restore or full hit: the backend keeps this slot's rows from now on
            self.backend.watch_full_rows(slot, true);
            self.full_row_slots.insert(slot);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.prefilling.push_back(Prefilling {
            id,
            slot,
            req,
            done: 0,
            cache: None,
            planned: false,
            hit: 0,
            passed: 0,
            full_row: false,
            budget,
            constraint,
            penalties,
            uncapped,
            decision: None,
        });
        Ok(id)
    }

    /// [`Engine::submit`] with a reasoning budget (see [`Engine::submit_deferred_with_budget`]).
    pub fn submit_with_budget(&mut self, req: Request, budget: Option<ReasoningBudget>) -> Result<u64, SubmitError> {
        let id = self.submit_deferred_with_budget(req, budget)?;
        while self.prefilling.iter().any(|p| p.id == id) {
            self.advance_prefill().map_err(|e| SubmitError::Backend(e.to_string()))?;
        }
        match self.failed.iter().position(|(f, _)| *f == id) {
            Some(at) => Err(self.failed.remove(at).1.into_submit_error()),
            None => Ok(id),
        }
    }

    /// Admit, prefill (all of it, now) and sample the first token. `submit_deferred` plus driving the queue until this request has
    /// its first token; on any error nothing stays reserved.
    pub fn submit(&mut self, req: Request) -> Result<u64, SubmitError> {
        let id = self.submit_deferred(req)?;
        while self.prefilling.iter().any(|p| p.id == id) {
            self.advance_prefill().map_err(|e| SubmitError::Backend(e.to_string()))?;
        }
        match self.failed.iter().position(|(f, _)| *f == id) {
            Some(at) => Err(self.failed.remove(at).1.into_submit_error()),
            None => Ok(id),
        }
    }

    /// Ask the backend what went wrong in the call that just returned. A fatal error is returned as one; a recoverable one is
    /// handed back for the caller to apply to whatever the call served.
    fn backend_fault(&mut self) -> Result<Option<Failure>, StepError> {
        match self.backend.take_error() {
            None => Ok(None),
            Some(e) if e.fatal => Err(StepError::Fatal(e.message)),
            // a recoverable error keeps what it was: `refused` becomes a rejected request, `retryable` a backend failure
            Some(e) => Ok(Some(e.into())),
        }
    }

    /// Give a slot back to the backend and to admission, unwatching its full rows first if its request read them.
    fn free_slot(&mut self, slot: usize) {
        if self.full_row_slots.remove(&slot) {
            self.backend.watch_full_rows(slot, false);
        }
        self.backend.release(slot);
        self.admission.release(slot);
        if let Some(claim) = self.prefix.as_mut().and_then(|st| st.claims.get_mut(slot)) {
            *claim = 0;
        }
    }

    /// Give a sequence's slot and memory back and record why it failed (the others go on).
    fn fail_seq(&mut self, slot: usize, id: u64, why: Failure) {
        self.free_slot(slot);
        self.failed.push((id, why));
    }

    /// Consult the prefix cache for a prompt about to start its prefill: restore the longest stored prefix and plan the snapshots this
    /// prefill takes. Runs once per prompt, when its first slice is about to run (not at submission, so a request queued behind the one
    /// that will leave the snapshot still finds it). A request that opted out, carries images, or is on the GEMV path (a prompt of 128
    /// tokens or fewer) touches nothing: its state is not interchangeable with any other path's.
    fn plan_prefix(&mut self, p: &mut Prefilling) -> Result<(), StepError> {
        p.planned = true;
        let total = p.req.prompt.len();
        if self.prefix.is_none() || !p.req.cache || p.req.images.iter().any(|im| im.key == 0) {
            // an uncached prompt still needs its pages: a pool-page cache's idle entries make room for it
            self.pool_claim([(p.slot, total)]);
            return Ok(());
        }
        let Some(path) = self.backend.prefix_path(total) else {
            self.pool_claim([(p.slot, total)]);
            return Ok(());
        };
        // the key stream: the prompt's tokens, with each image's placeholders replaced by tokens that name the image's content
        let prompt = std::sync::Arc::new(cache_tokens(&p.req.prompt, &p.req.images));
        let hit = {
            let st = self.prefix.as_mut().unwrap();
            st.stats.lookups += 1;
            st.stats.lookup_tokens += total as u64;
            st.index.lookup(path, &prompt)
        };
        let mut hit_len = 0usize;
        if let Some(hit) = hit {
            // a pool-page cache: room for the restore's copy of the partial last page, the other live sequences' room kept, the hit itself
            // pinned (the lookup pins it), and nothing claimed for this slot yet: it claims below, AFTER the hit's pages are its own
            self.pool_room(1);
            let restored = self.backend.prefix_restore(p.slot, &hit.handle, hit.len);
            let fault = self.backend_fault()?; // a fatal error stops the engine; a recoverable one spoils only this restore
            let st = self.prefix.as_mut().unwrap();
            match (restored, fault) {
                (Ok(()), None) => {
                    st.index.unpin(hit.key);
                    st.stats.hits += 1;
                    st.stats.tokens_saved += hit.len as u64;
                    self.prefill_stats.cached = self.prefill_stats.cached.saturating_add(hit.len as u64);
                    p.done = hit.len;
                    p.hit = hit.len;
                    hit_len = hit.len;
                }
                (r, f) => {
                    // the slot is in no usable state and the entry is suspect: drop it and prefill cold (done stays 0, which
                    // begins the slot again)
                    eprintln!(
                        "rexl3 level=warn event=prefix_restore_failed len={} error=\"{}\"",
                        hit.len,
                        f.map(|x| x.message()).or(r.err()).unwrap_or_default()
                    );
                    st.stats.restore_failures += 1;
                    if let Some(h) = st.index.remove(hit.key) {
                        self.backend.prefix_release(h);
                    }
                }
            }
        }
        // a pool-page cache: the pages this prompt will write (the hit's shared pages credited), and what every other begun sequence has
        // claimed, are free before its first slice runs
        self.pool_claim([(p.slot, total)]);
        let st = self.prefix.as_mut().unwrap();
        let ghost = st.ghost.observe(path, &prompt);
        // a cut never falls inside an image: it moves to the image's first placeholder (a prefix that ends before it), or goes; that happens BEFORE the
        // gap rule, so a moved or dropped cut does not suppress the one after it
        let (min_cut, images) = (st.cfg.policy.min_cut, &p.req.images);
        // cut_align: a planned cut is moved down to the nearest multiple, still before the gap rule, so
        // a snapshot always ends on a derived-structure boundary (a whole KV page) and a restore never
        // copies a partial page that could carry another sequence's continuation. Off (0/1) for families
        // whose restore is exact at any cut (Flash-Next scrubs the copied partial page).
        let align = st.cfg.cut_align.max(1);
        let fit = |c: usize| outside_images(c, images, min_cut, hit_len).map(|c| gb_sched::prefix::align_down(c, align));
        // a line about this reply alone stays outside the end cut, like the generation prompt after it (`TokenConstraint::prompt_tail`)
        let own_tail = p.constraint.as_ref().map_or(0, |c| c.prompt_tail());
        let policy = CutPolicy { tail: st.cfg.policy.tail.saturating_add(own_tail), ..st.cfg.policy };
        let mut cuts =
            gb_sched::prefix::plan_cuts_with(&policy, total, hit_len, ghost, &|l| st.index.contains(path, &prompt, l), &fit);
        cuts.retain(|&c| !st.index.contains(path, &prompt, c));
        if !cuts.is_empty() {
            // a cut past the cache's reach (more pages than the whole region holds, which `PrefixIndex::insert` would refuse) is skipped
            // before it is captured, and counted as that refused insert. The cuts are nested prefixes of one prompt, so a longer cut not
            // fitting says nothing about a shorter one: each is judged on its own, and every cut that fits stays (the shared
            // system-prompt cut before an end cut past the reach, in particular). A pool-page cache has no page budget of its own
            // (`page_blocks == 0`): its room step, not this region cap, makes space for its captures in the shared KV pool.
            let reach = st.budget.page_blocks;
            if reach != 0 {
                let planned = cuts.len();
                cuts.retain(|&c| c.div_ceil(gb_sched::prefix::BLOCK_TOKENS) <= reach);
                st.index.stats.no_room += (planned - cuts.len()) as u64;
            }
            // at most one cut per snapshot slot of the whole cache, the latest ones (the end of the prompt serves the next turn)
            if cuts.len() > st.budget.snapshot_slots {
                cuts.drain(..cuts.len() - st.budget.snapshot_slots);
            }
        }
        if !cuts.is_empty() {
            self.capture_room(&cuts);
            let st = self.prefix.as_mut().unwrap();
            if let Some(free_pages) = self.backend.prefix_free_pages().reported() {
                // a cut the room could not be made for (only pinned entries were left) is skipped on its own, counted like one past the
                // reach; the shorter cuts that fit stay
                let planned = cuts.len();
                cuts.retain(|&c| c.div_ceil(gb_sched::prefix::BLOCK_TOKENS) <= free_pages);
                st.index.stats.no_room += (planned - cuts.len()) as u64;
            }
            // take fewer cuts (the latest ones) when the free slots are fewer than the plan
            let free = self.backend.prefix_free_snapshots();
            if free < cuts.len() {
                st.index.stats.no_room += (cuts.len() - free) as u64;
                cuts.drain(..cuts.len() - free);
            }
        }
        let planned = cuts.len();
        // progressive cuts (`PrefixConfig::checkpoint_every`): every multiple of the period between the resume point and the end cut, outside
        // images and not stored yet. Only into snapshot slots that are free now (a checkpoint is insurance, it never evicts an entry), and only
        // with two to spare beyond the planned cuts (the next checkpoint is taken before the one it replaces is released)
        let st = self.prefix.as_ref().unwrap();
        let every = st.cfg.checkpoint_every;
        let mut rolling = Vec::new();
        if every > 0 && total.saturating_sub(hit_len) > every {
            let end = total.saturating_sub(policy.tail);
            let mut c = (hit_len / every + 1) * every;
            while c < end {
                // no index probe per checkpoint (each would hash the prompt up to it: quadratic in the prompt); a checkpoint that is stored
                // already comes back from `insert` as a duplicate and is released
                let ac = gb_sched::prefix::align_down(c, align);
                if ac >= min_cut && !cuts.contains(&ac) && outside_images(ac, images, min_cut, hit_len) == Some(ac) {
                    rolling.push(ac);
                }
                c += every;
            }
            if self.backend.prefix_free_snapshots() < cuts.len() + 2 {
                rolling.clear();
            }
        }
        if !rolling.is_empty() {
            cuts.extend_from_slice(&rolling);
            cuts.sort_unstable();
            cuts.dedup();
        }
        if !cuts.is_empty() {
            p.cache = Some(PrefillCache { path, prompt, cuts, planned, pending: Vec::new(), rolling });
        }
        Ok(())
    }

    /// A pool-page cache (`Backend::prefix_pool_room`): the sequences `known` (slot, tokens known so far) are about to write, so each claims
    /// the pages of those tokens and of one round after them, and idle entries give way ([`Engine::pool_room`]). A no-op for every other
    /// cache and without one. Called when a prompt begins (its whole length: all of it will be written) and before every decode round.
    fn pool_claim(&mut self, known: impl IntoIterator<Item = (usize, usize)>) {
        let round = self.cfg.max_rows;
        let Some(st) = self.prefix.as_mut() else { return };
        for (slot, tokens) in known {
            if st.claims.len() <= slot {
                st.claims.resize(slot + 1, 0);
            }
            st.claims[slot] = tokens + round;
        }
        self.pool_room(0);
    }

    /// The room step of a pool-page cache. Every slot is owed the pages its claim (plus the backend's write-ahead) needs beyond the pages
    /// its table holds now, shared ones included: what it holds by reference from an entry is credited, never evicted to be allocated
    /// again. A claim is what the slot is CERTAIN to write next ([`Engine::pool_claim`]), never what its request may generate: a request
    /// with a huge length limit that stops early costs no other conversation its entry. An admitted prompt that has not begun claims
    /// nothing, so it cannot evict the entry it is about to resume from. `extra`: pages wanted on top (the restore's copy of the partial
    /// last page). While the free pages fall short, the least recently used UNPINNED entry is evicted and the backend asked again (an
    /// eviction frees only the pages no other holder references).
    ///
    /// Why a later claim always finds its pages: admission keeps the sum of the live requests' whole reservations within the pool
    /// (`Admission::with_kv_tokens`; the planner adds each slot's rounding page and write-ahead), a claim never exceeds its slot's
    /// reservation, and every page no slot holds is free or an entry's. An entry is pinned only from its lookup to its restore, inside one
    /// call. So with every entry evicted the free pages cover every claim, whatever the order of the claims.
    fn pool_room(&mut self, extra: usize) {
        let Some(st) = self.prefix.as_ref() else { return };
        let Some(mut room) = self.backend.prefix_pool_room() else { return };
        let per = room.page_tokens.max(1);
        let claims: Vec<(usize, usize)> = self
            .admission
            .reserved()
            .filter_map(|(slot, reserved)| {
                let claim = st.claims.get(slot).copied().filter(|&c| c > 0)?;
                Some((slot, claim.min(reserved as usize).saturating_add(room.write_ahead_tokens).div_ceil(per)))
            })
            .collect();
        loop {
            let owed = extra
                + claims
                    .iter()
                    .map(|&(slot, pages)| pages.saturating_sub(room.slot_pages.get(slot).copied().unwrap_or(0)))
                    .sum::<usize>();
            if room.free_pages >= owed {
                return;
            }
            let Some(h) = self.prefix.as_mut().and_then(|st| st.index.evict_for_pool()) else {
                eprintln!(
                    "rexl3 level=warn event=prefix_pool_short free_pages={} owed_pages={owed} (every entry left is pinned)",
                    room.free_pages
                );
                return;
            };
            self.backend.prefix_release(h);
            match self.backend.prefix_pool_room() {
                Some(r) => room = r,
                None => return,
            }
        }
    }

    /// Give back snapshots that will not enter the index: the prompt did not complete (the sequence failed or was cancelled), or a slice failed.
    fn prefix_discard(&mut self, cache: Option<PrefillCache>, extra: Vec<Captured>) {
        let mut n = 0u64;
        for cap in cache.into_iter().flat_map(|c| c.pending).chain(extra) {
            self.backend.prefix_release(cap.handle);
            n += 1;
        }
        if let Some(st) = self.prefix.as_mut() {
            st.stats.captures_discarded += n;
        }
    }

    /// Room for the snapshots of `cuts`, one prompt's: a free snapshot slot for each, and the pages of the largest (nested cuts share theirs).
    /// The least recently used entries that nothing pins give way until there is. A snapshot takes its room only when the slice it falls in
    /// runs, so this is called when a prompt is planned and again before each slice of a prompt that still has cuts: prompts read at the same
    /// time all find the same room free when they are planned, and the first to take it leaves the others none. Pages this prompt's earlier
    /// snapshots hold are not credited, because a family may copy a snapshot's pages instead of sharing them.
    fn capture_room(&mut self, cuts: &[usize]) {
        let Some(st) = self.prefix.as_mut().filter(|_| !cuts.is_empty()) else { return };
        for v in st.index.evict_for_snapshots(cuts.len(), self.backend.prefix_free_snapshots()) {
            self.backend.prefix_release(v);
        }
        if let Some(free) = self.backend.prefix_free_pages().reported() {
            let need = cuts.iter().copied().max().unwrap_or(0).div_ceil(gb_sched::prefix::BLOCK_TOKENS);
            for v in st.index.evict_for_pages(need, free) {
                self.backend.prefix_release(v);
            }
        }
    }

    /// The prompt is complete and its first token was sampled: the snapshots it took become entries.
    fn prefix_commit(&mut self, cache: PrefillCache) {
        let mut release = Vec::new();
        match self.prefix.as_mut() {
            Some(st) => {
                // a planned cut the backend took no snapshot of: the prompt does not mind, the next turn does, so it is counted
                let taken = cache.pending.iter().filter(|x| !cache.rolling.contains(&x.len)).count();
                st.index.stats.no_room += cache.planned.saturating_sub(taken) as u64;
                for cap in cache.pending {
                    release.extend(st.index.insert(cache.path, cache.prompt.clone(), cap).into_release());
                }
            }
            None => release.extend(cache.pending.into_iter().map(|c| c.handle)),
        }
        for h in release {
            self.backend.prefix_release(h);
        }
    }

    /// Consult the prefix cache for a prompt whose first slice is about to run (once: `plan_prefix` marks it). Every route a prompt's slice can
    /// take starts here, the one-at-a-time slice and the burst's batched call alike, so no prompt reaches the backend unplanned.
    fn plan_first_slice(&mut self, p: &mut Prefilling) -> Result<(), StepError> {
        if p.planned {
            Ok(())
        } else {
            self.plan_prefix(p)
        }
    }

    /// Run one prefill slice of the next prompt in turn; when its prompt is complete, sample its first token and move it to the
    /// running set (or finish it). Returns Ok(false) when nothing was queued.
    fn advance_prefill(&mut self) -> Result<bool, StepError> {
        let Some(mut p) = self.prefilling.pop_front() else { return Ok(false) };
        if let Err(e) = self.plan_first_slice(&mut p) {
            self.prefilling.push_front(p);
            return Err(e);
        }
        match self.slice_alone(&p) {
            Ok(r) => self.settle_slice(p, r),
            Err(e) => {
                self.prefilling.push_front(p);
                return Err(e);
            }
        }
        Ok(true)
    }

    /// One slice of `p` by itself: `Backend::prefill_slice`, or `prefill_slice_cuts` while the prompt has cuts left to take (a snapshot is
    /// taken inside the chunk of ONE prompt: the only call that can). A recoverable backend error fails this prompt only (`SliceResult::Failed`);
    /// a fatal one is the `Err`, with `p` untouched for the caller to put back.
    fn slice_alone(&mut self, p: &Prefilling) -> Result<SliceResult, StepError> {
        if let Some(c) = &p.cache {
            // a checkpoint only ever takes a slot that is free (`plan_prefix`); a planned cut gets one made
            let left: Vec<usize> = c.cuts.iter().copied().filter(|&x| x > p.done && !c.rolling.contains(&x)).collect();
            self.capture_room(&left);
        }
        if p.full_row {
            let cuts = p.cache.as_ref().map_or(&[][..], |c| c.cuts.as_slice());
            return match self.backend.score_slice(p.slot, &p.req.prompt, p.done, cuts) {
                Ok(s) => {
                    let valid = s.done > p.done
                        && s.done <= p.req.prompt.len()
                        && s.row.is_some() == (s.done == p.req.prompt.len())
                        && s.row.as_ref().is_none_or(|r| r.len() == self.backend.vocab_size() && r.iter().all(|v| v.is_finite()));
                    if !valid {
                        // a bare "invalid score slice" hides whether the shape or the arithmetic was wrong: name both
                        let (len, bad) = match s.row.as_ref() {
                            None => (0, None),
                            Some(r) => (r.len(), r.iter().position(|v| !v.is_finite())),
                        };
                        eprintln!(
                            "rexl3 level=warn event=score_slice_invalid done={} from={} prompt={} row_len={len} vocab={} first_non_finite={bad:?}",
                            s.done,
                            p.done,
                            p.req.prompt.len(),
                            self.backend.vocab_size()
                        );
                    }
                    if !valid {
                        Ok(SliceResult::Failed {
                            why: Failure::Backend("invalid full-vocabulary score slice".into()),
                            captured: s.captured,
                        })
                    } else {
                        Ok(SliceResult::Done {
                            step: PrefillStep { done: s.done, row: s.row.map(|values| RowOutput { ids: Vec::new(), values }) },
                            captured: s.captured,
                        })
                    }
                }
                Err(e) if e.fatal => Err(StepError::Fatal(e.message)),
                Err(e) => Ok(SliceResult::Failed { why: e.into(), captured: Vec::new() }),
            };
        }
        let cand = p.candidates(self.backend.vocab_size());
        let cuts: &[usize] = p.cache.as_ref().map_or(&[], |c| &c.cuts);
        let (step, captured) = if cuts.is_empty() {
            (self.backend.prefill_slice(p.slot, &p.req.prompt, &p.req.images, p.done, cand), Vec::new())
        } else {
            let c = self.backend.prefill_slice_cuts(p.slot, &p.req.prompt, &p.req.images, p.done, cand, cuts);
            (c.step, c.captured)
        };
        match self.backend_fault() {
            Ok(None) => Ok(SliceResult::Done { step, captured }),
            Ok(Some(why)) => Ok(SliceResult::Failed { why, captured }),
            Err(e) => {
                // a fatal error: the snapshots this slice handed over are the engine's, and nothing else will give them back
                self.prefix_discard(None, captured);
                Err(e)
            }
        }
    }

    /// The tail every slice of every prompt ends in, whichever call ran it (`slice_alone`, or one prompt's step of the burst's batched
    /// `prefill_slices`): a failed slice gives the prompt's snapshots (those of earlier slices and any this slice took) and its slot back; a
    /// slice that took snapshots keeps them on the prompt; an unfinished prompt goes to the back of the queue; a finished one is completed
    /// (`complete_prefill`: first token, snapshots committed, `cached_tokens` recorded).
    fn settle_slice(&mut self, mut p: Prefilling, r: SliceResult) {
        let (step, mut captured) = match r {
            SliceResult::Failed { why, captured } => {
                // a recoverable backend error spoils this prompt only
                self.prefix_discard(p.cache.take(), captured);
                self.fail_seq(p.slot, p.id, why);
                return;
            }
            SliceResult::Done { step, captured } => (step, captured),
        };
        self.prefill_stats.processed = self.prefill_stats.processed.saturating_add(step.done.saturating_sub(p.done) as u64);
        p.done = step.done;
        if !captured.is_empty() {
            match p.cache.as_mut() {
                Some(c) => {
                    c.cuts.retain(|&x| x > step.done);
                    let taken = captured.iter().filter(|x| c.rolling.contains(&x.len)).count() as u64;
                    c.pending.append(&mut captured);
                    // of the checkpoints only the latest is kept: it holds every page the earlier ones do
                    let latest = c.pending.iter().filter(|x| c.rolling.contains(&x.len)).map(|x| x.len).max();
                    let (keep, old): (Vec<Captured>, Vec<Captured>) = std::mem::take(&mut c.pending)
                        .into_iter()
                        .partition(|x| !c.rolling.contains(&x.len) || Some(x.len) == latest);
                    c.pending = keep;
                    let superseded = old.len() as u64;
                    for x in old {
                        self.backend.prefix_release(x.handle);
                    }
                    if let Some(st) = self.prefix.as_mut() {
                        st.stats.checkpoints += taken;
                        st.stats.checkpoints_superseded += superseded;
                    }
                }
                None => self.prefix_discard(None, std::mem::take(&mut captured)),
            }
        }
        match step.row {
            None => self.prefilling.push_back(p), // more to do: to the back, so every prefilling prompt gets a slice in turn
            Some(row) => self.complete_prefill(p, row),
        }
    }

    /// A prompt whose prefill is done, with the candidates after its last token: sample its first token and move it to the running
    /// set (or finish it). A row that cannot be sampled fails this sequence alone and gives its slot back.
    fn complete_prefill(&mut self, mut p: Prefilling, row: RowOutput) {
        if p.full_row {
            if let Some(c) = p.cache.take() {
                self.prefix_commit(c);
            }
            let records = self.backend.take_score_records(p.slot);
            let decision_rows = if let Some(decision) = p.decision.as_ref() {
                let rows = self.backend.take_decision_rows(p.slot);
                let vocab = self.backend.vocab_size();
                let valid = rows.len() == decision.readout_positions.len()
                    && rows.iter().all(|r| r.len() == vocab && r.iter().all(|v| v.is_finite()));
                if !valid {
                    let bad = rows
                        .iter()
                        .enumerate()
                        .find_map(|(i, r)| (r.len() != vocab || r.iter().any(|v| !v.is_finite())).then_some(i));
                    eprintln!(
                        "rexl3 level=warn event=decision_rows_invalid got={} want={} vocab={vocab} first_bad_row={bad:?}",
                        rows.len(),
                        decision.readout_positions.len()
                    );
                    self.fail_seq(p.slot, p.id, Failure::Backend("invalid decision readout rows".into()));
                    return;
                }
                rows
            } else {
                Vec::new()
            };
            self.free_slot(p.slot);
            let logits_rows = self.backend.take_score_rows();
            self.scores.push((
                p.id,
                score::Scored { logits_row: row.values, logits_rows, records, decision_rows, cached_tokens: p.hit },
            ));
            return;
        }
        let vocab = self.backend.vocab_size();
        let own = p.candidates(vocab);
        let position = p.req.prompt.len() as u64;
        // the penalties' history at the first token is the prompt alone
        let penalty = (p.penalties.is_some() || p.uncapped)
            .then(|| PenaltyRule::with_uncapped(p.penalties.take(), p.uncapped, &p.req.prompt));
        let (backend, slot) = (&mut self.backend, p.slot);
        let full = || backend.full_row(RowAt::Prefill { slot });
        let rule = p.constraint.as_deref_mut();
        let first =
            sample_row(penalty.as_ref(), rule, &[], &row, own, vocab, position, &p.req.sampling, full, &mut self.penalty_stats);
        let first = match first {
            // a budget of 0 thinking tokens forces the close as the first token (index 0 is always committed alone)
            Ok(t) => match p.budget {
                Some(b) if b.after == 0 && t != b.close => {
                    self.budget_stats.forced += 1;
                    b.close
                }
                _ => t,
            },
            Err(e) => {
                // the backend already holds this slot's prompt: give everything back (its snapshots included: a prompt whose last row
                // could not be sampled is not trusted to have left sound state)
                self.prefix_discard(p.cache.take(), Vec::new());
                self.fail_seq(p.slot, p.id, e);
                return;
            }
        };
        if let Some(c) = p.cache.take() {
            self.prefix_commit(c);
        }
        let req_draft = p.req.draft;
        let mode = Mode::of(&p.req.sampling);
        let drafter = if self.cfg.drafting { (self.make_drafter)() } else { Box::new(NoDrafts) as Box<dyn Drafter> };
        let mut seq = Seq {
            slot: p.slot,
            tokens: p.req.prompt.clone(),
            prompt_len: p.req.prompt.len(),
            req: p.req,
            stats: AcceptStats::new(0.5, 4.0, 0.9),
            curve: AcceptCurve::new(0.9),
            cal: Calibration::new(0.9),
            drafter,
            draft: req_draft,
            mode,
            out: Output { id: p.id, cached_tokens: p.hit, ..Default::default() },
            emitted: 0,
            tree_cal: Calibration::new(0.9),
            copy: None,
            kept_depth: 0,
            last_level_kept: false,
            budget: p.budget,
            constraint: p.constraint,
            constraint_error: None,
            penalty,
        };
        let done = seq.push(first);
        if let Some(m) = seq.constraint_error.take() {
            self.fail_seq(seq.slot, seq.out.id, Failure::Constraint(m));
        } else if done {
            self.finish(seq);
        } else {
            Self::report_progress(&mut self.events, &mut seq);
            self.active.push(seq);
        }
    }

    /// Sequences that failed since the last call (a prompt that could not be prefilled, a row that could not be sampled, a backend
    /// error that served only them), with the reason. Each is already released; the other sequences were not touched.
    pub fn take_failed(&mut self) -> Vec<(u64, String)> {
        std::mem::take(&mut self.failed).into_iter().map(|(id, f)| (id, f.message())).collect()
    }

    /// Fail every running (decoding) sequence with `why` and give back its slot and memory; queued prefills are left alone. For
    /// the caller to use after a recoverable `StepError`, which leaves the backend's half-run rows behind. Returns how many.
    pub fn fail_active(&mut self, why: &str) -> usize {
        let n = self.active.len();
        for s in std::mem::take(&mut self.active) {
            self.fail_seq(s.slot, s.out.id, Failure::Backend(why.to_string()));
        }
        n
    }

    /// Prompts still being prefilled.
    pub fn prefilling(&self) -> usize {
        self.prefilling.len()
    }

    /// Work remains: running sequences or queued prefills.
    pub fn busy(&self) -> bool {
        !self.active.is_empty() || !self.prefilling.is_empty()
    }

    fn finish(&mut self, mut seq: Seq) {
        self.free_slot(seq.slot);
        seq.out.tokens = seq.tokens[seq.prompt_len..].to_vec();
        self.events.push(Event {
            id: seq.out.id,
            tokens: seq.tokens[seq.prompt_len + seq.emitted..].to_vec(),
            finish: seq.out.finish,
        });
        self.done.push(seq.out);
    }

    /// Remember the tokens a still-running sequence gained, for `take_events`.
    fn report_progress(events: &mut Vec<Event>, s: &mut Seq) {
        let have = s.generated();
        if have > s.emitted {
            events.push(Event { id: s.out.id, tokens: s.tokens[s.prompt_len + s.emitted..].to_vec(), finish: None });
            s.emitted = have;
        }
    }

    /// Stop one sequence now (a client went away, or a text-level stop string matched). Its slot and memory are
    /// released; what it had generated is kept as a finished `Output` with `FinishReason::Cancelled`.
    /// Returns false when no running sequence has that id.
    pub fn cancel(&mut self, id: u64) -> bool {
        if let Some(pos) = self.prefilling.iter().position(|p| p.id == id) {
            let mut p = self.prefilling.remove(pos).unwrap();
            // with checkpoints on, the snapshots a cancelled prefill completed are offered to the index (each is the state after exactly its
            // cut, taken by a slice that succeeded: what a completed prompt would have committed at that cut); otherwise they are given back
            let keep = self.prefix.as_ref().is_some_and(|st| st.cfg.checkpoint_every > 0);
            match p.cache.take() {
                Some(c) if keep && !c.pending.is_empty() => {
                    if let Some(st) = self.prefix.as_mut() {
                        st.stats.kept_on_cancel += c.pending.len() as u64;
                    }
                    self.prefix_commit(c);
                }
                c => self.prefix_discard(c, Vec::new()),
            }
            self.free_slot(p.slot);
            if p.full_row {
                return true;
            }
            self.events.push(Event { id, tokens: Vec::new(), finish: Some(FinishReason::Cancelled) });
            self.done.push(Output { id, finish: Some(FinishReason::Cancelled), ..Default::default() });
            return true;
        }
        let Some(pos) = self.active.iter().position(|s| s.out.id == id) else { return false };
        let mut s = self.active.remove(pos);
        s.out.finish = Some(FinishReason::Cancelled);
        self.finish(s);
        true
    }

    /// Newly committed tokens per sequence since the last call, in commit order, with the finish reason on a
    /// sequence's last event. A sequence's events concatenate to exactly its `Output::tokens`.
    pub fn take_events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.events)
    }

    /// One verify round for every active sequence, then one prefill slice. Returns Ok(false) when nothing is left to run.
    ///
    /// The backend's rows are checked before any bookkeeping changes, so an Err leaves the engine's sequences exactly as they
    /// were (see `StepError`). A row that cannot be sampled fails only its own sequence (`take_failed`); the others go on.
    pub fn step(&mut self) -> Result<bool, StepError> {
        let urgent = self.slice_deadline.is_some_and(|d| {
            d.saturating_duration_since(std::time::Instant::now())
                <= std::time::Duration::from_secs(10)
                    .max(self.max_step_time.saturating_mul(2) + std::time::Duration::from_millis(20))
        });
        if urgent && !self.work_fits() {
            self.urgent_skips.no_time += 1;
            return Ok(false);
        }
        // A single score slice can still monopolize a decode turn if it contains
        // thousands of rows. Reuse the backend-supported, row-invariant slicing
        // limit when score prefill competes with generation. Unsupported backends
        // retain the one-slice fairness guard; urgent teardown stays fail-closed
        // for decision reads as well.
        let mixed_score = self.prefilling.iter().any(|p| p.full_row)
            && (!self.active.is_empty() || self.prefilling.iter().any(|p| !p.full_row));
        // A decision read is one complete slice: keep it out of the row-capped step even when another request is active.
        // An uncapped decision prefill beside decoding streams adds its length to one step. That stall is bounded by
        // [`Backend::decision_max_rows`] and the per-request token cap in part (b).
        let next_decision = self.choose_prefill().is_some_and(|at| self.prefilling.get(at).is_some_and(|p| p.decision.is_some()));
        // While streams decode, the prefill a step adds is capped by their load ([`decode_row_cap`], read before this step's decode round):
        // the backend cuts its slices to the cap when it can, and the step's row budget is the cap either way.
        let decode_cap = if self.prefilling.is_empty() { None } else { self.decode_row_cap_now() };
        let urgent_cap = (urgent || mixed_score).then_some(128);
        let slice_cap = if next_decision {
            None
        } else {
            match (urgent_cap, decode_cap) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            }
        };
        let answer = slice_cap.map(|rows| self.backend.set_prefill_row_limit(Some(rows)));
        let limited = answer.is_some_and(RowLimit::applied);
        if urgent && !limited {
            // Nothing is stepped, decode rounds included, until the deadline passes: the refusal is unchanged, and is now counted and
            // said once (it was silent). A decision read stays on this path too, so it is not run uncapped past the deadline.
            let why = match answer {
                Some(RowLimit::Unsupported(why)) => why,
                _ => "no cap was asked",
            };
            if self.urgent_skips.row_limit_unsupported == 0 {
                eprintln!(
                    "rexl3 level=warn event=urgent_steps_skipped reason=row_limit_unsupported why=\"{why}\" effect=\"no step runs \
                     until the deadline passes\""
                );
            }
            self.urgent_skips.row_limit_unsupported += 1;
            self.urgent_skips.why = Some(why);
            return Ok(false);
        }
        let t = std::time::Instant::now();
        let result = self.step_inner(urgent, decode_cap.unwrap_or(PREFILL_STEP_ROWS));
        self.max_step_time = self.max_step_time.max(t.elapsed());
        if limited {
            self.backend.set_prefill_row_limit(None);
        }
        result
    }

    /// The steps refused near a deadline so far, by reason ([`UrgentSkips`]).
    pub fn urgent_skips(&self) -> UrgentSkips {
        self.urgent_skips
    }

    fn work_fits(&self) -> bool {
        self.slice_deadline.is_none_or(|d| {
            let estimate = if self.max_step_time.is_zero() { self.backend.cold_step_budget() } else { Some(self.max_step_time) };
            estimate.is_some_and(|t| {
                d.saturating_duration_since(std::time::Instant::now())
                    > t.saturating_mul(2) + std::time::Duration::from_millis(20)
            })
        })
    }

    fn step_inner(&mut self, urgent: bool, step_rows: usize) -> Result<bool, StepError> {
        // one decode round for the running sequences, then one prefill slice for the next queued prompt in turn: a long prompt
        // delays the others by one slice a round instead of stalling them for its whole prefill, and a short prompt behind it
        // gets its slice at the next turn
        let more = if self.active.is_empty() { false } else { self.decode_round()? };
        // `Serial` runs one slice; `Burst` several while a burst of prompts waits, each to the prompt `pick_next_prefill` puts in front,
        // and the backend gets them in one call when it can put short prompts through one forward. `step_rows` is the step's row budget
        // (see [`decode_row_cap`]).
        if urgent && !self.work_fits() {
            return Ok(more);
        }
        let slices = if urgent { 1 } else { self.prefill_slices() };
        self.backend.set_decode_waiting(!self.active.is_empty());
        if matches!(self.prefill_policy, PrefillPolicy::Burst { .. }) {
            // every prompt waiting at the start of the step is passed over by it unless it is served (a pick resets its count): the guard
            // counts steps, not the slices of one step, which are served together
            for p in self.prefilling.iter_mut() {
                p.passed += 1;
            }
        }
        if slices >= 2 && self.prefill_batching {
            self.advance_prefills(slices, step_rows)?;
        } else {
            let mut rows = 0usize;
            for i in 0..slices {
                if let Some(at) = self.choose_prefill() {
                    let r = self.slice_rows(at, step_rows);
                    if i > 0 && rows + r > step_rows {
                        break;
                    }
                    rows += r;
                }
                self.pick_next_prefill();
                if !self.advance_prefill()? {
                    break;
                }
            }
        }
        Ok(more || self.busy())
    }

    /// Rows a slice of the waiting prompt at `at` counts against the step's row budget `budget`: what is left of it, at most one budget.
    fn slice_rows(&self, at: usize, budget: usize) -> usize {
        let p = &self.prefilling[at];
        (p.req.prompt.len() - p.done).min(budget)
    }

    /// [`decode_row_cap`] for the streams decoding now: how many they are, and the KV tokens they hold, under this family's [`StepBudget`].
    fn decode_row_cap_now(&self) -> Option<usize> {
        let kv: u64 = self.active.iter().map(|s| s.tokens.len() as u64).sum();
        decode_row_cap(&self.backend.step_budget().table(), self.active.len(), kv)
    }

    /// One slice for each of the next `k` waiting prompts (the order `pick_next_prefill` gives), in turn. Each prompt first consults the prefix
    /// cache exactly as `advance_prefill` does for its own, right before its slice (`plan_first_slice`: a hit is restored, the cuts are planned),
    /// so a prompt picked behind one that leaves a snapshot in this same step still finds it. One that uses the cache (a hit, or cuts to take:
    /// `Prefilling::uses_cache`) gets its slice at once, alone (`slice_alone`: the call that restores into one slot and takes snapshots inside
    /// one prompt's chunk). The others (prompts of 128 tokens or fewer are always these: they are on the GEMV path and never cached) wait, and
    /// go to the backend together in ONE `prefill_slices` call, which is what lets it share a forward among the short ones. Every prompt then
    /// ends in the same tail, `settle_slice`, whichever call served it: a recoverable backend error fails the prompts whose rows the backend
    /// could not produce (NaN) and no other, a finished prompt is sampled, leaves its snapshots and joins the running set, an unfinished one
    /// goes to the back of the queue. A fatal error puts back every prompt not yet settled, in order, and stops.
    fn advance_prefills(&mut self, k: usize, budget: usize) -> Result<(), StepError> {
        let mut picked: Vec<Option<Prefilling>> = Vec::new();
        let mut rows = 0usize;
        for i in 0..k {
            let Some(at) = self.choose_prefill() else { break };
            let r = self.slice_rows(at, budget);
            if i > 0 && rows + r > budget {
                break;
            }
            rows += r;
            self.pick_next_prefill();
            match self.prefilling.pop_front() {
                Some(p) => picked.push(Some(p)),
                None => break,
            }
        }
        let mut together: Vec<usize> = Vec::new();
        for i in 0..picked.len() {
            if let Err(e) = self.plan_first_slice(picked[i].as_mut().expect("waiting")) {
                self.requeue(picked);
                return Err(e);
            }
            if !picked[i].as_ref().expect("waiting").uses_cache() {
                together.push(i);
                continue;
            }
            let p = picked[i].take().expect("waiting");
            match self.slice_alone(&p) {
                Ok(r) => self.settle_slice(p, r),
                Err(e) => {
                    picked[i] = Some(p);
                    self.requeue(picked);
                    return Err(e);
                }
            }
        }
        if together.is_empty() {
            return Ok(());
        }
        match self.slices_together(&picked, &together) {
            Ok(results) => {
                for (&i, r) in together.iter().zip(results) {
                    let p = picked[i].take().expect("waiting");
                    self.settle_slice(p, r);
                }
                Ok(())
            }
            Err(e) => {
                self.requeue(picked);
                Err(e)
            }
        }
    }

    /// Prompts a fatal error interrupted go back to the front of the queue, in the order they were picked: nothing is lost, and nothing is
    /// failed by an error that is not theirs.
    fn requeue(&mut self, picked: Vec<Option<Prefilling>>) {
        for p in picked.into_iter().rev().flatten() {
            self.prefilling.push_front(p);
        }
    }

    /// The prompts of `picked` at `ix` (none of which uses the cache), one slice each in ONE `Backend::prefill_slices` call, with each
    /// prompt's outcome in the same order. A recoverable error pins on the prompts whose row came back NaN; one that left no NaN row cannot be
    /// pinned on a prompt and fails the whole call. A fatal error, or an answer of the wrong length, is the `Err`.
    fn slices_together(&mut self, picked: &[Option<Prefilling>], ix: &[usize]) -> Result<Vec<SliceResult>, StepError> {
        let vocab = self.backend.vocab_size();
        let ps: Vec<&Prefilling> = ix.iter().map(|&i| picked[i].as_ref().expect("waiting")).collect();
        let steps = {
            let jobs: Vec<PrefillJob<'_>> = ps
                .iter()
                .map(|p| PrefillJob {
                    slot: p.slot,
                    prompt: &p.req.prompt,
                    images: &p.req.images,
                    done: p.done,
                    candidates: p.candidates(vocab),
                })
                .collect();
            self.backend.prefill_slices(&jobs)
        };
        let fault = self.backend_fault()?;
        if steps.len() != ps.len() {
            return Err(StepError::BackendShape(format!("{} prefill steps for {} prompts", steps.len(), ps.len())));
        }
        let broken = |step: &PrefillStep| step.row.as_ref().is_some_and(|r| r.values.iter().any(|v| v.is_nan()));
        let blame_all = fault.is_some() && !steps.iter().any(broken);
        Ok(steps
            .into_iter()
            .map(|step| match &fault {
                Some(why) if blame_all || broken(&step) => SliceResult::Failed { why: why.clone(), captured: Vec::new() },
                _ => SliceResult::Done { step, captured: Vec::new() },
            })
            .collect())
    }

    /// Prefill slices this step runs, from the number of prompts waiting now (see [`PrefillPolicy`]).
    fn prefill_slices(&self) -> usize {
        // A full-vocabulary score head cannot share a batched forward. Multiple
        // score heads in one burst postpone the next decode turn even after a
        // short generation prompt wins the queue ordering. Yield after one slice
        // whenever scoring competes with queued or active generation; preserve
        // the original budget for pure generation and score-only workloads.
        if self.prefilling.iter().any(|p| p.full_row) && (!self.active.is_empty() || self.prefilling.iter().any(|p| !p.full_row))
        {
            return 1;
        }
        match self.prefill_policy {
            PrefillPolicy::Serial => 1,
            PrefillPolicy::Burst { div, cap } => {
                let waiting = self.prefilling.len();
                if waiting <= 1 {
                    1
                } else {
                    waiting.div_ceil(div.max(1)).min(cap.max(1)).min(waiting)
                }
            }
        }
    }

    /// Index of the prompt that gets the next slice: the front one under `Serial`; under `Burst` one passed over `PREFILL_PASS_GUARD` steps
    /// (the oldest of them), else the one with the fewest rows left (the oldest among equals). `None` with nothing waiting. No side effects.
    fn choose_prefill(&self) -> Option<usize> {
        if self.prefilling.is_empty() {
            return None;
        }
        if !matches!(self.prefill_policy, PrefillPolicy::Burst { .. }) {
            return Some(0);
        }
        self.prefilling
            .iter()
            .position(|p| p.passed >= PREFILL_PASS_GUARD)
            .or_else(|| self.prefilling.iter().enumerate().min_by_key(|(i, p)| (p.req.prompt.len() - p.done, *i)).map(|(i, _)| i))
    }

    /// Put the prompt that should get the next slice at the front of the queue (`Burst` only; `Serial` keeps its turn order): one passed
    /// over `PREFILL_PASS_GUARD` steps, the oldest of them, else the one with the fewest rows left, the oldest among equals. Its own
    /// passed-over count restarts (the others were counted at the start of the step).
    fn pick_next_prefill(&mut self) {
        if !matches!(self.prefill_policy, PrefillPolicy::Burst { .. }) || self.prefilling.len() < 2 {
            return;
        }
        let at = self.choose_prefill().expect("two or more waiting prompts");
        self.prefilling[at].passed = 0;
        if at > 0 {
            let p = self.prefilling.remove(at).expect("an index inside the queue");
            self.prefilling.push_front(p);
        }
    }

    fn decode_round(&mut self) -> Result<bool, StepError> {
        if self.active.is_empty() {
            return Ok(false);
        }
        // before the draft, which may write the round's rows ahead of the window that verifies them
        let known: Vec<(usize, usize)> = self.active.iter().map(|s| (s.slot, s.tokens.len())).collect();
        self.pool_claim(known);
        if self.verifies_trees() {
            return self.decode_round_trees();
        }
        let maxes: Vec<usize> = self
            .active
            .iter()
            .map(|s| {
                let left = s.req.max_new - s.generated();
                if !self.cfg.drafting || !s.draft {
                    0
                } else {
                    let m = self.cfg.max_drafts.min(left.saturating_sub(1));
                    match s.budget_draft_cap().filter(|_| self.budget_clip) {
                        Some(cap) => m.min(cap),
                        None => m,
                    }
                }
            })
            .collect();
        // How many drafts to ask of the drafter for each stream. `Plan` decides this now, from measured acceptance and the cost of
        // the draft itself, so a short plan saves draft work; the others ask for everything and trim after the draft has run.
        let priors = if self.policy == BudgetPolicy::Legacy { None } else { Some(self.priors()) };
        let curve_demands = |s: &Seq, drafts: usize| -> Demand {
            let prior = &priors.as_ref().expect("a measured policy has priors")[s.mode as usize];
            Demand::from_conditional(&s.curve.curve(prior, PRIOR_WEIGHT), drafts).with_kv_tokens(s.tokens.len() as u64)
        };
        let ask_max: Vec<usize> = if self.policy.plans_before_the_draft() {
            let demands: Vec<Demand> = self.active.iter().zip(&maxes).map(|(s, &m)| curve_demands(s, m)).collect();
            let alloc = plan_round(&self.round_cost, &demands, self.cfg.max_rows, false).alloc;
            if self.policy == BudgetPolicy::Scored {
                // the plan picked the streams worth a draft round; the drafter is asked for all it has and its scores do the trimming
                alloc.iter().zip(&maxes).map(|(&a, &m)| if a > 0 { m } else { 0 }).collect()
            } else {
                alloc
            }
        } else {
            maxes.clone()
        };
        // one backend call for every sequence that wants drafts, so a drafter that batches reads its weights once
        let asks: Vec<usize> = (0..self.active.len()).filter(|&i| ask_max[i] > 0).collect();
        let t_draft = Instant::now();
        let native = {
            let reqs: Vec<ProposeRequest> = asks
                .iter()
                .map(|&i| {
                    let s = &self.active[i];
                    ProposeRequest { slot: s.slot, tokens: &s.tokens, sampling: &s.req.sampling, max: ask_max[i] }
                })
                .collect();
            self.backend.draft_batch(&reqs)
        };
        // a recoverable drafting error only costs this round its native drafts (the sequences' own drafters fill in; drafts
        // never change what is emitted); a fatal one stops the engine
        self.backend_fault()?;
        let mut proposals: Vec<Proposal> = vec![Proposal::default(); self.active.len()];
        for (&i, d) in asks.iter().zip(native) {
            let s = &mut self.active[i];
            proposals[i] = match d {
                Some(d) => d,
                None => Proposal { tokens: s.drafter.propose(&s.tokens, &s.req.sampling, ask_max[i]), ..Default::default() },
            };
        }
        // a draft the stream's constraint refuses can never be accepted (it never equals a masked sample): do not spend verify rows on it
        // or on anything after it
        for (s, p) in self.active.iter_mut().zip(proposals.iter_mut()) {
            if let Some(c) = s.constraint.as_mut() {
                let k = c.valid_prefix(&p.tokens);
                p.tokens.truncate(k);
            }
        }
        let draft_ns = t_draft.elapsed().as_nanos() as u64;
        // what the draft that ran is modelled to have cost: a decision made after it holds the round to its whole-round rate
        let spent_draft_ms = self.round_cost.draft_ms(asks.len(), proposals.iter().map(|p| p.tokens.len()).sum());
        // the margin model's probability for each pick (the `Margin` policy), kept to score the model against what lands
        let mut margin_preds: Vec<Vec<f64>> = vec![Vec::new(); self.active.len()];
        let alloc: Vec<usize> = match self.policy {
            BudgetPolicy::Legacy => {
                let demands: Vec<Demand> = self
                    .active
                    .iter()
                    .zip(&proposals)
                    .map(|(s, p)| Demand::geometric(s.stats.accept_rate(), p.tokens.len()))
                    .collect();
                choose_budget(&self.cfg.cost, &demands, self.cfg.max_rows).1
            }
            BudgetPolicy::Curve => {
                let demands: Vec<Demand> =
                    self.active.iter().zip(&proposals).map(|(s, p)| curve_demands(s, p.tokens.len())).collect();
                plan_round_charged(&self.round_cost, &demands, self.cfg.max_rows, DraftCharge::Spent(spent_draft_ms)).alloc
            }
            // already planned: the drafter was asked for exactly the drafts that ride (fewer if it had fewer to give)
            BudgetPolicy::Plan => proposals.iter().map(|p| p.tokens.len()).collect(),
            BudgetPolicy::Margin | BudgetPolicy::Scored => {
                // each pick's own chance of landing, from how far it leads the runner-up; picks without a margin (a drafter that
                // does not report one) keep the stream's measured curve
                let tables = if self.learn {
                    Mode::ALL.map(|m| MarginTable::from_stats(&self.spec.margin[m as usize], MARGIN_PRIOR_WEIGHT))
                } else {
                    self.frozen_margin.clone()
                };
                let mut demands: Vec<Demand> = Vec::with_capacity(self.active.len());
                for (i, (s, p)) in self.active.iter().zip(&proposals).enumerate() {
                    let n = p.tokens.len();
                    if n > 0 && p.accept.len() >= n {
                        // the drafter's own calibrated chance for each pick; kept honest per stream by the same calibration factor
                        margin_preds[i] = p.accept[..n].iter().map(|&a| f64::from(a).clamp(0.0, 1.0)).collect();
                        let f = s.cal.factor(CALIBRATION_PRIOR);
                        let cond: Vec<f64> = margin_preds[i].iter().map(|&q| (q * f).min(1.0)).collect();
                        demands.push(Demand::from_conditional(&cond, n).with_kv_tokens(s.tokens.len() as u64));
                    } else if n > 0 && p.margin.len() >= n {
                        // the pooled table's probability, kept honest per stream: scaled by how this stream has done against it
                        let t = &tables[s.mode as usize];
                        margin_preds[i] = p.margin[..n].iter().map(|&m| t.p(m)).collect();
                        let f = s.cal.factor(CALIBRATION_PRIOR);
                        let cond: Vec<f64> = margin_preds[i].iter().map(|&q| (q * f).min(1.0)).collect();
                        demands.push(Demand::from_conditional(&cond, n).with_kv_tokens(s.tokens.len() as u64));
                    } else {
                        demands.push(curve_demands(s, n));
                    }
                }
                plan_round_charged(&self.round_cost, &demands, self.cfg.max_rows, DraftCharge::Spent(spent_draft_ms)).alloc
            }
        };
        let reqs: Vec<RowRequest> = self
            .active
            .iter()
            .zip(&proposals)
            .zip(&alloc)
            .map(|((s, p), &d)| {
                let mut tokens = vec![*s.tokens.last().unwrap()];
                tokens.extend_from_slice(&p.tokens[..d]);
                RowRequest { slot: s.slot, tokens, first_position: (s.tokens.len() - 1) as u64 }
            })
            .collect();
        let vocab = self.backend.vocab_size();
        let cand = self.active.iter().map(|s| s.candidates(vocab)).max().unwrap();
        // the backend may verify all-greedy windows on the device (fewer readback bytes); the flag of each request is
        // `Seq::device_greedy`, and a backend must ignore it if it cannot use it
        let greedy: Vec<bool> = self.active.iter().map(Seq::device_greedy).collect();
        let t_verify = Instant::now();
        let outs = self.backend.step_verified(&reqs, cand, &greedy);
        let verify_ns = t_verify.elapsed().as_nanos() as u64;
        // the backend's own account of the step comes first: a step that reported an error has no usable rows
        if let Some(m) = self.backend_fault()? {
            return Err(StepError::Backend(m.message()));
        }
        if outs.len() != reqs.len() {
            return Err(StepError::BackendShape(format!("{} outputs for {} requests", outs.len(), reqs.len())));
        }
        for (i, (rows, req)) in outs.iter().zip(&reqs).enumerate() {
            if rows.len() != req.tokens.len() {
                return Err(StepError::BackendShape(format!("request {i}: {} rows for {} tokens", rows.len(), req.tokens.len())));
            }
        }
        // each sequence's rows are sampled on their own: one that cannot be (a NaN logit) fails alone below
        // a constrained or penalised stream's rows are sampled lazily along the accepted run, each at the state its drafts reached
        // (`constraint::walk_with`)
        let (backend, penalty_stats) = (&mut self.backend, &mut self.penalty_stats);
        let all_samples: Vec<Result<Vec<u32>, Failure>> = self
            .active
            .iter_mut()
            .zip(&outs)
            .zip(&reqs)
            .enumerate()
            .map(|(i, ((s, rows), req))| {
                let base = s.tokens.len() as u64;
                sample_window(s, i, rows, &req.tokens, None, |j| base + j as u64, vocab, backend, penalty_stats)
            })
            .collect();
        let mut still = Vec::with_capacity(self.active.len());
        let mut fatal: Option<StepError> = None;
        let streams = reqs.len();
        let rows: usize = reqs.iter().map(|r| r.tokens.len()).sum();
        let mut commit_ns = 0u64;
        // Each sequence's verdict comes first, touching neither the sequence nor the backend: what it commits, whether it finishes, and what
        // the backend keeps for it. The round's commits then go out as ONE call (`Backend::commit_many`), and the bookkeeping that depends on
        // them runs in the order of the sequences, as the per-sequence loop ran it, so a fatal error stops at the sequence it came from.
        let verdicts: Vec<Result<RoundVerdict, Failure>> = self
            .active
            .iter()
            .zip(&reqs)
            .zip(all_samples)
            .map(|((s, req), samples)| samples.map(|samples| RoundVerdict::of(s, &req.tokens[1..], samples)))
            .collect();
        let mut commits: Vec<(usize, usize)> = Vec::new();
        let mut commit_at: Vec<Option<usize>> = Vec::with_capacity(verdicts.len());
        for (s, v) in self.active.iter().zip(&verdicts) {
            commit_at.push(match v {
                Ok(v) if v.finish_at.is_none() => {
                    commits.push((s.slot, v.a + 1));
                    Some(commits.len() - 1)
                }
                _ => None,
            });
        }
        let t = Instant::now();
        let mut answers = if commits.is_empty() { Vec::new() } else { self.backend.commit_many(&commits) };
        commit_ns += t.elapsed().as_nanos() as u64;
        if answers.len() != commits.len() {
            return Err(StepError::BackendShape(format!("{} commit answers for {} commits", answers.len(), commits.len())));
        }
        // an error the backend recorded for the batch and did not pin on one commit belongs to every commit that came back clean
        if let Some(m) = self.backend_fault()? {
            for a in answers.iter_mut().filter(|a| a.is_none()) {
                *a = Some(BackendError::retryable(m.message()));
            }
        }
        for (i, ((((mut s, req), verdict), prop), preds)) in
            std::mem::take(&mut self.active).into_iter().zip(&reqs).zip(verdicts).zip(&proposals).zip(&margin_preds).enumerate()
        {
            if fatal.is_some() {
                still.push(s); // the engine is stopping: leave the rest as they were
                continue;
            }
            let v = match verdict {
                Ok(v) => v,
                Err(e) => {
                    self.fail_seq(s.slot, s.out.id, e);
                    continue;
                }
            };
            let drafts = &req.tokens[1..];
            if let Some(cut) = v.forced {
                self.budget_stats.forced += 1;
                if cut {
                    self.budget_stats.cut_runs += 1;
                }
            }
            s.stats.update(drafts.len(), v.a);
            if drafts.is_empty() {
                // a stream budgeted no drafts learns nothing from this round: every estimate that could keep it at zero drifts back
                // to its prior (the legacy rate, the measured curve and the margin model's calibration)
                s.stats.relax();
                s.curve.relax();
                s.cal.relax();
            }
            s.cal.update(preds, drafts.len(), v.a);
            s.curve.update(drafts.len(), v.a);
            self.spec.record(
                s.mode,
                streams,
                prop.tokens.len(),
                &prop.conf[..prop.conf.len().min(drafts.len())],
                &prop.margin[..prop.margin.len().min(drafts.len())],
                drafts.len(),
                v.a,
            );
            s.out.rounds += 1;
            s.out.drafted += drafts.len() as u64;
            s.out.accepted += v.a as u64;
            let mut finished = false;
            for (idx, &t) in v.samples[..=v.a].iter().enumerate() {
                if s.push(t) {
                    finished = true;
                    s.out.stopped_in_draft = s.out.stopped && idx > 0;
                    break;
                }
            }
            debug_assert_eq!(finished, v.finish_at.is_some(), "the verdict and the bookkeeping disagree on the finish");
            // the answer to this sequence's commit (every sequence that does not finish was asked for one), taken before the constraint
            // check so that a fatal answer still stops the engine
            let answer = commit_at[i].and_then(|k| answers[k].take());
            if let Some(m) = s.constraint_error.take() {
                // the rule could not follow a committed token: the sequence ends here (its slot is released, nothing more is committed)
                self.fail_seq(s.slot, s.out.id, Failure::Constraint(m));
                if let Some(e) = answer.filter(|e| e.fatal) {
                    fatal = Some(StepError::Fatal(e.message));
                }
            } else if finished {
                // no commit: the slot's rows are dropped with the slot
                self.finish(s);
            } else {
                match answer {
                    None => {
                        Self::report_progress(&mut self.events, &mut s);
                        still.push(s);
                    }
                    // its state may be half-committed: this sequence ends here, the others are unaffected
                    Some(e) if !e.fatal => self.fail_seq(s.slot, s.out.id, Failure::Backend(e.message)),
                    Some(e) => {
                        fatal = Some(StepError::Fatal(e.message));
                        still.push(s);
                    }
                }
            }
        }
        self.spec.phases.record(streams, rows, asks.len(), draft_ns, verify_ns, commit_ns);
        self.active = still;
        match fatal {
            Some(e) => Err(e),
            None => Ok(!self.active.is_empty()),
        }
    }

    /// One verify round with TREES (`Engine::with_trees`, on a backend that verifies them). Same contract as [`Engine::decode_round`]: the
    /// committed tokens are the target's keyed samples, a stream that cannot be sampled fails alone, nothing here changes a byte of any
    /// reply. What differs: the drafter's lattice (or its chain) becomes a best-first tree per stream, the rows are shared by expected
    /// tokens per millisecond over the nodes' calibrated probabilities, row `r` of a window is sampled at its own depth's position, and
    /// the round commits the accepted PATH.
    fn decode_round_trees(&mut self) -> Result<bool, StepError> {
        let tcfg = self.tree.expect("a tree round needs a tree configuration");
        let n = self.active.len();
        // the depth-adaptive block (`gb_sched::adaptive_block`, the idea of TensorFold's `_deepest` re-expressed: no code of
        // theirs): each stream's last tree round kept `kept` levels, so next round's draft runs `kept + 2` rows of levels (or
        // `kept + 5` when the block's last level was itself kept), floored at `MIN_DRAFT_BLOCK` (4, the low-acceptance block),
        // capped at the kernels' 16, and back at 4 past 4 streams (a 16-row block halves the sequences a
        // draft round carries). A drafter with a fixed block (`TreeConfig::fixed_block_depth`, e.g. LFM3 DFlash2's 16-row
        // block) always computes its whole lattice, so it always asks for all of it instead of being truncated by the
        // feedback rule. The block only changes how deep the draft PROPOSES: nothing a draft does can move a committed
        // token, and a smaller ask is a truncation the existing exactness covers.
        let blocks: Vec<usize> = self.active.iter().map(|s| tree_block(&tcfg, s.kept_depth, s.last_level_kept, n)).collect();
        let maxes: Vec<usize> = self
            .active
            .iter()
            .zip(&blocks)
            .map(|(s, &b)| {
                let left = s.req.max_new - s.generated();
                if !self.cfg.drafting || !s.draft {
                    0
                } else {
                    let m = (b - 1).min(left.saturating_sub(1));
                    match s.budget_draft_cap().filter(|_| self.budget_clip) {
                        Some(cap) => m.min(cap),
                        None => m,
                    }
                }
            })
            .collect();
        // Pre-probe AnchorCopy on CPU (<15 us) before launching GPU draft_batch: when a greedy stream already
        // has a long, high-confidence verbatim suffix match in its prompt/history (match_len >= copy_bypass_min),
        // the AnchorCopy chain out-ranks DFlash-2's branches in the top-N tree cut anyway — so skip the GPU draft pass
        // for that stream (commit_path absorbs accepted target taps independently of draft_batch, keeping ring state exact).
        let copy_bypass_min = tcfg.copy_bypass_min_match;
        let mut pre_anchors: Vec<(usize, Vec<u32>)> = vec![(0, Vec::new()); n];
        let mut copy_bypass: Vec<bool> = vec![false; n];
        let bypass_min_cont = tcfg.max_nodes.min(16);
        if tcfg.copy_min_match > 0 {
            for (i, s) in self.active.iter_mut().enumerate() {
                if maxes[i] == 0 {
                    continue;
                }
                let cd = s.copy.get_or_insert_with(|| CopyDrafter::new(tcfg.copy_min_match, tcfg.max_copy));
                let anchor = cd.propose_after(&s.tokens, &[], tcfg.max_copy);
                if anchor.1.len() >= 3 {
                    let left = s.req.max_new - s.generated();
                    if copy_bypass_min > 0
                        && s.mode == Mode::Greedy
                        && anchor.0 >= copy_bypass_min
                        && anchor.1.len() >= bypass_min_cont.min(left.saturating_sub(1).max(1))
                    {
                        copy_bypass[i] = true;
                    }
                    pre_anchors[i] = anchor;
                }
            }
        }
        // the draft runs its whole block for every non-bypassed stream that may draft
        let asks: Vec<usize> = (0..n).filter(|&i| maxes[i] > 0 && !copy_bypass[i]).collect();
        let t_draft = Instant::now();
        let native = if asks.is_empty() {
            Vec::new()
        } else {
            let reqs: Vec<ProposeRequest> = asks
                .iter()
                .map(|&i| {
                    let s = &self.active[i];
                    // the depth-adaptive ask of this round (the block the stream's own record says it wants), not a flat 7
                    ProposeRequest { slot: s.slot, tokens: &s.tokens, sampling: &s.req.sampling, max: maxes[i] }
                })
                .collect();
            self.backend.draft_batch(&reqs)
        };
        if !asks.is_empty() {
            self.backend_fault()?;
        }
        let mut proposals: Vec<Proposal> = vec![Proposal::default(); n];
        for (&i, d) in asks.iter().zip(native) {
            let s = &mut self.active[i];
            proposals[i] = match d {
                Some(d) => d,
                None => {
                    Proposal { tokens: s.drafter.propose(&s.tokens, &s.req.sampling, self.cfg.max_drafts), ..Default::default() }
                }
            };
        }
        let draft_ns = t_draft.elapsed().as_nanos() as u64;
        let t_plan = Instant::now();
        let spent_draft_ms = if asks.is_empty() {
            0.0
        } else {
            self.round_cost.draft_ms(asks.len(), proposals.iter().map(|p| p.tokens.len()).sum())
        };
        // the trees and the probability of each node: the search's raw path number through the frozen calibration (a chain from a
        // drafter without a lattice takes the conditional-acceptance curve of the stream), scaled by how this stream has done
        let priors = self.priors();
        struct Cand {
            tree: DraftTree,
            /// P(node on the accepted path) by the model, in pop order.
            model: Vec<f64>,
            /// The same scaled by the stream's own record: what the allocation spends rows by (moved into `TreeDemand`).
            probs: Vec<f64>,
            /// Which nodes are tokens copied from the stream's own text (the copy branch).
            copied: Vec<bool>,
            /// Nodes the tree ranked before the planner cut it to its allocation (`spec.record`'s offered count).
            tree_nodes: usize,
            from_lattice: bool,
        }
        // the copy continuations of each stream: reuse `pre_anchors` computed above and compute TAIL branch for lattice streams.
        struct CopyPlans {
            tail: (usize, Vec<u32>),
            anchor: (usize, Vec<u32>),
        }
        let copies: Vec<CopyPlans> = if tcfg.copy_min_match > 0 {
            self.active
                .iter_mut()
                .enumerate()
                .map(|(i, s)| {
                    let anchor = std::mem::take(&mut pre_anchors[i]);
                    if copy_bypass[i] {
                        return CopyPlans { tail: (0, Vec::new()), anchor };
                    }
                    match &proposals[i].lattice {
                        Some(_) if maxes[i] > 0 && !proposals[i].tokens.is_empty() => {
                            let cd = s.copy.get_or_insert_with(|| CopyDrafter::new(tcfg.copy_min_match, tcfg.max_copy));
                            let tail = cd.propose_after(&s.tokens, &proposals[i].tokens, tcfg.max_copy);
                            let tail = if tail.1.len() >= 3 { tail } else { (0, Vec::new()) };
                            CopyPlans { tail, anchor }
                        }
                        _ => CopyPlans { tail: (0, Vec::new()), anchor: (0, Vec::new()) },
                    }
                })
                .collect()
        } else {
            (0..n).map(|_| CopyPlans { tail: (0, Vec::new()), anchor: (0, Vec::new()) }).collect()
        };
        let mut cands: Vec<Cand> = Vec::with_capacity(n);
        for (i, s) in self.active.iter().enumerate() {
            let p = &proposals[i];
            let f = s.tree_cal.factor(CALIBRATION_PRIOR);
            let c = if maxes[i] == 0 {
                Cand {
                    tree: DraftTree::chain(&[]),
                    model: vec![],
                    probs: vec![],
                    copied: vec![],
                    tree_nodes: 0,
                    from_lattice: false,
                }
            } else if copy_bypass[i] {
                let (am, acont) = &copies[i].anchor;
                let left = s.req.max_new - s.generated();
                let k = acont.len().min(tcfg.max_nodes).min(left.saturating_sub(1)).min(self.cfg.max_rows.saturating_sub(1));
                let mut model = Vec::with_capacity(k);
                let mut p_cum = 1.0f64;
                for j in 0..k {
                    p_cum *= gb_spec::tree::copy_q(*am, j);
                    model.push(p_cum);
                }
                let probs = model.clone();
                Cand {
                    tree: DraftTree::chain(&acont[..k]),
                    model,
                    probs,
                    copied: vec![true; k],
                    tree_nodes: k,
                    from_lattice: true,
                }
            } else if let Some(l) = &p.lattice {
                let keyed = (s.req.sampling.temperature > 0.0).then_some((&s.req.sampling, s.tokens.len() as u64));
                let plain = best_first(l, keyed, &tcfg.policy, tcfg.max_nodes);
                let (tm, tcont) = &copies[i].tail;
                let (am, acont) = &copies[i].anchor;
                let copying = !tcont.is_empty() || !acont.is_empty();
                let branch = (!tcont.is_empty()).then_some(CopyBranch { picks: &p.tokens, copy: tcont, match_len: *tm });
                let anchor = (!acont.is_empty()).then_some(AnchorCopy { copy: acont, match_len: *am });
                // order the merged tree with lattice nodes scaled by this stream's factor while copied nodes keep their full
                // `copy_q` price, so a confident copy chain is not ranked below weak lattice nodes after `f < 1`
                let (tree, model, copied) = with_copies_scaled(&plain, l, keyed, &tcfg.policy, s.mode, branch, anchor, f);
                // a stream with `left` tokens to go gains nothing from nodes deeper than left - 1 (a draft is at most as deep
                // as its block unless it carries a copy branch), and a tree window is never deeper than `--window-rows`
                let left = s.req.max_new - s.generated();
                let cap = (if copying { left.saturating_sub(1) } else { maxes[i] }).min(self.cfg.max_rows.saturating_sub(1));
                let (tree, model, copied) = limit_depth_with(tree, model, copied, cap);
                // the copy chains are MERGED into the search's tree after `best_first` capped it at `max_nodes`, so the merged
                // tree can hold more nodes than `max_nodes` (up to 64 extra copied nodes): cut the (already probability-ordered)
                // merged tree back to `max_nodes` so `REXL3_TREE_NODES` bounds the nodes VERIFIED, not just the lattice ones
                let n = tree.len().min(tcfg.max_nodes);
                let (tree, model, copied) = if n < tree.len() {
                    (tree.prefix(n), model[..n].to_vec(), copied[..n].to_vec())
                } else {
                    (tree, model, copied)
                };
                let probs = tree_probs(&tree, &model, &copied, f);
                let tree_nodes = tree.len();
                Cand { tree, model, probs, copied, tree_nodes, from_lattice: true }
            } else {
                let k = p.tokens.len().min(maxes[i]).min(tcfg.max_nodes);
                let demand = Demand::from_conditional(&s.curve.curve(&priors[s.mode as usize], PRIOR_WEIGHT), k);
                let model: Vec<f64> = (1..=k).map(|j| demand.marginal(j)).collect();
                Cand {
                    tree: DraftTree::chain(&p.tokens[..k]),
                    probs: model.clone(),
                    model,
                    copied: vec![false; k],
                    tree_nodes: k,
                    from_lattice: false,
                }
            };
            cands.push(c);
        }
        // move each stream's allocation probabilities into the planner's demand: no per-round clone of the probability vectors
        let demands: Vec<TreeDemand> = self
            .active
            .iter()
            .zip(cands.iter_mut())
            .zip(&proposals)
            .map(|((s, c), p)| TreeDemand {
                probs: std::mem::take(&mut c.probs),
                head_rows: p.tokens.len(),
                kv_tokens: s.tokens.len() as u64,
            })
            .collect();
        let plan = plan_trees(&self.round_cost, &demands, self.cfg.max_rows, DraftCharge::Spent(spent_draft_ms));
        let mut alloc = plan.alloc;
        if alloc.len() == 1 {
            bucket_fill_alloc(&mut alloc, &tcfg, cands[0].tree.len(), self.cfg.max_rows);
        }
        // move the whole tree when the planner kept all of its nodes (no prefix clone on the common full-allocation path)
        let kept: Vec<DraftTree> = cands
            .iter_mut()
            .zip(&alloc)
            .map(
                |(c, &k)| {
                    if k >= c.tree.len() {
                        std::mem::replace(&mut c.tree, DraftTree::chain(&[]))
                    } else {
                        c.tree.prefix(k)
                    }
                },
            )
            .collect();
        let plan_ns = t_plan.elapsed().as_nanos() as u64;
        let reqs: Vec<TreeRequest> = self
            .active
            .iter()
            .zip(&kept)
            .map(|(s, t)| {
                let (tokens, parents) = t.rows(*s.tokens.last().unwrap());
                TreeRequest { slot: s.slot, tokens, parents, first_position: (s.tokens.len() - 1) as u64 }
            })
            .collect();
        let vocab = self.backend.vocab_size();
        let cand_count = self.active.iter().map(|s| s.candidates(vocab)).max().unwrap();
        let greedy: Vec<bool> = self.active.iter().map(Seq::device_greedy).collect();
        let t_verify = Instant::now();
        let outs = self.backend.step_tree_verified(&reqs, cand_count, &greedy);
        let verify_ns = t_verify.elapsed().as_nanos() as u64;
        if let Some(m) = self.backend_fault()? {
            return Err(StepError::Backend(m.message()));
        }
        if outs.len() != reqs.len() {
            return Err(StepError::BackendShape(format!("{} outputs for {} requests", outs.len(), reqs.len())));
        }
        for (i, (rows, req)) in outs.iter().zip(&reqs).enumerate() {
            if rows.len() != req.tokens.len() {
                return Err(StepError::BackendShape(format!("request {i}: {} rows for {} tokens", rows.len(), req.tokens.len())));
            }
        }
        // every row is sampled at its OWN position (the sequence's length plus its depth): siblings share the draw of their depth
        // a constrained or penalised stream's rows are sampled lazily along the accepted path, each at the state its branch reached
        // (`constraint::walk_with`): a node's penalties read its OWN root path, never a sibling's
        let (backend, penalty_stats) = (&mut self.backend, &mut self.penalty_stats);
        let all_samples: Vec<Result<Vec<u32>, Failure>> = self
            .active
            .iter_mut()
            .zip(&outs)
            .zip(&reqs)
            .enumerate()
            .map(|(i, ((s, rows), req))| {
                let (base, depth) = (s.tokens.len() as u64, req.depths());
                let at = |j: usize| base + depth[j] as u64;
                sample_window(s, i, rows, &req.tokens, Some(&req.parents), at, vocab, backend, penalty_stats)
            })
            .collect();
        let mut still = Vec::with_capacity(n);
        let mut fatal: Option<StepError> = None;
        let streams = reqs.len();
        let rows: usize = reqs.iter().map(|r| r.tokens.len()).sum();
        let mut commit_ns = 0u64;
        for (i, (((mut s, req), samples), cand)) in
            std::mem::take(&mut self.active).into_iter().zip(&reqs).zip(all_samples).zip(&cands).enumerate()
        {
            if fatal.is_some() {
                still.push(s); // the engine is stopping: leave the rest as they were
                continue;
            }
            let samples = match samples {
                Ok(v) => v,
                Err(e) => {
                    self.fail_seq(s.slot, s.out.id, e);
                    continue;
                }
            };
            let mut samples = samples;
            let mut path = accept_tree(&req.tokens, &req.parents, &samples);
            // the reasoning budget on the committed path (as in `decode_round`): a forced close ends the path there
            if let Some(b) = s.budget {
                if let Some(j) = budget_force_in_run(b, s.generated(), path.len() - 1, |i| samples[path[i]]) {
                    samples[path[j]] = b.close;
                    self.budget_stats.forced += 1;
                    if j + 1 < path.len() {
                        self.budget_stats.cut_runs += 1;
                    }
                    path.truncate(j + 1);
                }
            }
            let a = path.len() - 1;
            let verified = req.tokens.len() - 1;
            // the depth-adaptive block's inputs: how deep this round's window went and whether its last level was kept
            let window_depth = req.depths().into_iter().max().unwrap_or(0);
            s.kept_depth = a;
            s.last_level_kept = a >= window_depth.max(1) && verified > 0;
            if verified == 0 {
                s.tree_cal.relax();
                s.curve.relax();
            } else {
                // the model expected the verified nodes' probabilities (without this stream's own factor, so the factor tracks the model)
                s.tree_cal.update_tree(cand.model[..verified].iter().sum(), a);
                if !cand.from_lattice {
                    s.curve.update(verified, a);
                }
            }
            self.spec.trees[s.mode as usize].record(&req.parents, &path, cand.tree_nodes, cand.model[..verified].iter().sum());
            self.spec.trees[s.mode as usize].record_copy(&cand.copied[..verified], &cand.model[..verified], &path);
            // the per-position counters (what `tools/spec_hist.py` and the B6 tables read) see a tree round as the chain it contains: the window's
            // depth is what was verified, the accepted path's length what was accepted (positions past MAX_POSITIONS only reach the tree counters)
            self.spec.record(s.mode, streams, proposals[i].tokens.len().max(window_depth), &[], &[], window_depth, a);
            s.out.rounds += 1;
            s.out.drafted += verified as u64;
            s.out.accepted += a as u64;
            let mut finished = false;
            for (idx, &r) in path.iter().enumerate() {
                if s.push(samples[r]) {
                    finished = true;
                    s.out.stopped_in_draft = s.out.stopped && idx > 0;
                    break;
                }
            }
            if let Some(m) = s.constraint_error.take() {
                // the rule could not follow a committed token: the sequence ends here (its slot is released, nothing more is committed)
                self.fail_seq(s.slot, s.out.id, Failure::Constraint(m));
            } else if finished {
                // no commit: the slot's rows are dropped with the slot
                self.finish(s);
            } else {
                let t = Instant::now();
                self.backend.commit_path(s.slot, &path);
                commit_ns += t.elapsed().as_nanos() as u64;
                match self.backend_fault() {
                    Ok(None) => {
                        Self::report_progress(&mut self.events, &mut s);
                        still.push(s);
                    }
                    // its state may be half-committed: this sequence ends here, the others are unaffected
                    Ok(Some(f)) => self.fail_seq(s.slot, s.out.id, f),
                    Err(e) => {
                        fatal = Some(e);
                        still.push(s);
                    }
                }
            }
        }
        self.spec.phases.record(streams, rows, asks.len(), draft_ns, verify_ns, commit_ns);
        self.spec.phases.record_plan(streams, plan_ns);
        self.active = still;
        match fatal {
            Some(e) => Err(e),
            None => Ok(!self.active.is_empty()),
        }
    }

    pub fn run(&mut self) -> Result<(), StepError> {
        while self.step()? {}
        Ok(())
    }

    /// Drop every running sequence and give back its slot and memory (after a `StepError`, or at shutdown).
    /// Returns how many were dropped; their partial output is discarded.
    pub fn abort_all(&mut self) -> usize {
        let n = self.active.len() + self.prefilling.len();
        for s in std::mem::take(&mut self.active) {
            self.free_slot(s.slot);
        }
        for mut p in std::mem::take(&mut self.prefilling) {
            self.prefix_discard(p.cache.take(), Vec::new());
            self.free_slot(p.slot);
        }
        n
    }

    pub fn admission(&self) -> &Admission {
        &self.admission
    }

    pub fn take_outputs(&mut self) -> Vec<Output> {
        let mut v = std::mem::take(&mut self.done);
        v.sort_by_key(|o| o.id);
        v
    }

    pub fn active(&self) -> usize {
        self.active.len()
    }
}

/// The object-safe view of an [`Engine`] that a serving loop needs.
///
/// A model family's `build` returns `Box<dyn ServeEngine>`: this is the one place the backend type is erased, once, at startup.
/// `Engine<B>` and every `Backend` call inside it stay monomorphised; the loop above it makes one virtual call per engine step
/// (a step is tens of milliseconds of GPU work), never one per row or kernel.
pub trait ServeEngine {
    /// Deadline boundary; defaults preserve third-party family source compatibility. Unknown work must be refused near expiry.
    fn set_slice_deadline(&mut self, _deadline: Option<std::time::Instant>) {}
    /// True only when the engine refuses projected over-budget work at safe boundaries.
    fn supports_slice_deadline(&self) -> bool {
        false
    }
    fn quiesce(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn score_supported(&self) -> bool {
        false
    }
    /// Whether the `prompt_logprobs` readout (`ScoreRequest { all_rows: true }`) is served; a separate capability from
    /// [`ServeEngine::score_supported`].
    fn score_rows_supported(&self) -> bool {
        false
    }
    /// The named reason a `prompt_logprobs` readout is refused, when the build refuses it by configuration ([`Backend::score_rows_refusal`]).
    fn score_rows_refusal(&self) -> Option<String> {
        None
    }
    fn score_validate(&self, _req: &score::ScoreRequest) -> Result<(), SubmitError> {
        Err(score::unsupported())
    }
    fn score_would_admit(&self, _req: &score::ScoreRequest) -> Result<(), AdmitError> {
        Err(AdmitError::NoSlot)
    }
    fn score_submit(&mut self, _req: score::ScoreRequest) -> Result<u64, SubmitError> {
        Err(score::unsupported())
    }
    /// Whether a bidirectional decision prefill with readouts at explicit rows is served.
    fn decision_score_supported(&self) -> bool {
        false
    }
    fn decision_score_validate(&self, _req: &score::ScoreRequest, _decision: &score::DecisionScore) -> Result<(), SubmitError> {
        Err(score::unsupported())
    }
    fn decision_score_submit(&mut self, _req: score::ScoreRequest, _decision: score::DecisionScore) -> Result<u64, SubmitError> {
        Err(score::unsupported())
    }
    fn take_scores(&mut self) -> Vec<(u64, score::Scored)> {
        Vec::new()
    }
    /// Reserved KV tokens and declared capacity; absent if not declared.
    fn kv_stats(&self) -> Option<(u64, u64)> {
        None
    }
    /// Admission bytes used (including pinned cache), and capacity; not GPU allocator memory.
    fn admission_stats(&self) -> Option<(u64, u64)> {
        None
    }
    /// Actual successful prefill slice progress; absent for an engine without this instrumentation.
    fn prefill_stats(&self) -> Option<PrefillStats> {
        None
    }
    /// What no running sequence can change about a request: malformed fields and a size that can never be admitted. Pure.
    fn validate(&self, req: &Request) -> Result<(), SubmitError>;
    /// What admitting `req` would answer right now, without reserving anything. Pure.
    fn would_admit(&self, req: &Request) -> Result<(), AdmitError>;
    fn submit_deferred(&mut self, req: Request) -> Result<u64, SubmitError>;
    /// `submit_deferred` with a reasoning budget ([`ReasoningBudget`]). The default enforces nothing, so it refuses a budget (fails closed)
    /// and passes a request without one to `submit_deferred` unchanged.
    fn submit_deferred_with_budget(&mut self, req: Request, budget: Option<ReasoningBudget>) -> Result<u64, SubmitError> {
        match budget {
            None => self.submit_deferred(req),
            Some(_) => Err(SubmitError::Invalid("this engine does not enforce a reasoning budget".into())),
        }
    }
    /// `submit_deferred_with_budget` with a token constraint ([`TokenConstraint`]). The default enforces none, so it refuses one (fails
    /// closed) and passes a request without one on unchanged.
    fn submit_deferred_constrained(
        &mut self,
        req: Request,
        budget: Option<ReasoningBudget>,
        constraint: Option<Box<dyn TokenConstraint>>,
    ) -> Result<u64, SubmitError> {
        match constraint {
            None => self.submit_deferred_with_budget(req, budget),
            Some(_) => Err(SubmitError::Invalid("this engine does not enforce a token constraint".into())),
        }
    }
    /// Whether this engine applies the sampling penalties `p` (neutral ones always pass). Pure. The default applies none, so it
    /// refuses any that are not neutral, naming the field.
    fn validate_penalties(&self, p: &Penalties) -> Result<(), SubmitError> {
        match p.first_field() {
            None => Ok(()),
            Some(f) => Err(SubmitError::Invalid(format!("{f} is not supported by this engine"))),
        }
    }
    /// `submit_deferred_constrained` with sampling penalties ([`penalty`]): the one submit path that carries every per-request rule. The
    /// default applies no penalties: it refuses penalties that are not neutral (fails closed) and passes the request on unchanged otherwise.
    fn submit_deferred_with_penalties(
        &mut self,
        req: Request,
        budget: Option<ReasoningBudget>,
        constraint: Option<Box<dyn TokenConstraint>>,
        penalties: Option<Penalties>,
    ) -> Result<u64, SubmitError> {
        match penalties.as_ref().and_then(Penalties::first_field) {
            None => self.submit_deferred_constrained(req, budget, constraint),
            Some(f) => Err(SubmitError::Invalid(format!("{f} is not supported by this engine"))),
        }
    }
    /// Whether this engine holds a reply to a token constraint ([`TokenConstraint`]). Pure. The default enforces none.
    fn validate_constraint(&self) -> Result<(), SubmitError> {
        Err(SubmitError::Invalid("this engine does not enforce a token constraint".into()))
    }
    /// Whether this engine samples with no `top_k` cutoff exactly. The default does not.
    fn validate_uncapped(&self) -> Result<(), SubmitError> {
        Err(SubmitError::Invalid("uncapped_top_k is not supported by this engine".into()))
    }
    /// `submit_deferred_with_penalties` that samples with no `top_k` cutoff when `uncapped` ([`Engine::submit_deferred_with_rules`]).
    /// The default fails closed: it refuses `uncapped` wherever it could change a token, and passes the request on otherwise.
    fn submit_deferred_with_rules(
        &mut self,
        req: Request,
        budget: Option<ReasoningBudget>,
        constraint: Option<Box<dyn TokenConstraint>>,
        penalties: Option<Penalties>,
        uncapped: bool,
    ) -> Result<u64, SubmitError> {
        if uncapped && constraint.is_none() && gb_sampling::uncapped::applies(&req.sampling) {
            self.validate_uncapped()?;
        }
        self.submit_deferred_with_penalties(req, budget, constraint, penalties)
    }
    /// The sampling penalties' and the uncapped sampler's counters ([`PenaltyStats`]); `None` until a penalised or uncapped row was
    /// sampled (and for an engine without them).
    fn penalty_stats(&self) -> Option<PenaltyStats> {
        None
    }
    fn busy(&self) -> bool;
    fn step(&mut self) -> Result<bool, StepError>;
    fn cancel(&mut self, id: u64) -> bool;
    fn abort_all(&mut self) -> usize;
    /// Fail every decoding sequence (queued prefills stay) after a recoverable `StepError`; returns how many.
    fn fail_active(&mut self, why: &str) -> usize;
    fn active(&self) -> usize;
    /// Prompts still being prefilled.
    fn prefilling(&self) -> usize;
    fn take_events(&mut self) -> Vec<Event>;
    fn take_failed(&mut self) -> Vec<(u64, String)>;
    fn take_outputs(&mut self) -> Vec<Output>;
    /// A copy of the speculation counters (per-position acceptance, phase timers). Cheap enough to take once a step.
    fn spec_stats(&self) -> SpecStats;
    /// The prefix cache's counters and gauges (`enabled == false` and zeros when the engine has no cache). Cheap enough to take once a step.
    fn prefix_stats(&self) -> PrefixStats {
        PrefixStats::default()
    }
    /// The most tokens (prompt plus generation) one request may hold on this engine: the smaller of the context window and the KV pool the
    /// plan allocated (`Admission::request_limit`). `None` when the engine declares no limit. What a client needs to decide whether a prompt
    /// fits; the server reports it as `max_model_len`.
    fn request_limit(&self) -> Option<u64> {
        None
    }
    /// The backend's CUDA-graph cache counters (`Backend::graph_counters`); `None` for an engine without graphs.
    fn graph_counters(&self) -> Option<GraphCounters> {
        None
    }
    /// A lower bound on the time `req`'s prefill takes from the longest prefix the cache holds now (`Backend::prefill_floor`); `None` when the
    /// backend states none. Pure: the cache is only peeked.
    fn prefill_floor(&self, _req: &Request) -> Option<std::time::Duration> {
        None
    }
}

impl<B: Backend> ServeEngine for Engine<B> {
    fn set_slice_deadline(&mut self, deadline: Option<std::time::Instant>) {
        self.slice_deadline = deadline;
    }
    fn supports_slice_deadline(&self) -> bool {
        true
    }
    fn quiesce(&mut self) -> Result<(), String> {
        self.backend.quiesce()
    }
    fn score_supported(&self) -> bool {
        Engine::score_supported(self)
    }
    fn score_rows_supported(&self) -> bool {
        Engine::score_rows_supported(self)
    }
    fn score_rows_refusal(&self) -> Option<String> {
        Engine::score_rows_refusal(self)
    }
    fn score_validate(&self, req: &score::ScoreRequest) -> Result<(), SubmitError> {
        Engine::score_validate(self, req)
    }
    fn score_would_admit(&self, req: &score::ScoreRequest) -> Result<(), AdmitError> {
        Engine::score_would_admit(self, req)
    }
    fn score_submit(&mut self, req: score::ScoreRequest) -> Result<u64, SubmitError> {
        Engine::score_submit(self, req)
    }
    fn decision_score_supported(&self) -> bool {
        self.backend.decision_score_supported()
    }
    fn decision_score_validate(&self, req: &score::ScoreRequest, decision: &score::DecisionScore) -> Result<(), SubmitError> {
        Engine::decision_score_validate(self, req, decision)
    }
    fn decision_score_submit(&mut self, req: score::ScoreRequest, decision: score::DecisionScore) -> Result<u64, SubmitError> {
        Engine::decision_score_submit(self, req, decision)
    }
    fn take_scores(&mut self) -> Vec<(u64, score::Scored)> {
        Engine::take_scores(self)
    }
    fn kv_stats(&self) -> Option<(u64, u64)> {
        self.admission.kv_tokens().map(|total| (self.admission.kv_tokens_in_use(), total))
    }
    fn admission_stats(&self) -> Option<(u64, u64)> {
        let total = self.admission.capacity();
        Some((total.saturating_sub(self.admission.available()), total))
    }
    fn prefill_stats(&self) -> Option<PrefillStats> {
        Some(self.prefill_stats)
    }
    fn validate(&self, req: &Request) -> Result<(), SubmitError> {
        Engine::validate(self, req)
    }
    fn would_admit(&self, req: &Request) -> Result<(), AdmitError> {
        Engine::would_admit(self, req)
    }
    fn fail_active(&mut self, why: &str) -> usize {
        Engine::fail_active(self, why)
    }
    fn prefilling(&self) -> usize {
        Engine::prefilling(self)
    }
    fn submit_deferred(&mut self, req: Request) -> Result<u64, SubmitError> {
        Engine::submit_deferred(self, req)
    }
    fn submit_deferred_with_budget(&mut self, req: Request, budget: Option<ReasoningBudget>) -> Result<u64, SubmitError> {
        Engine::submit_deferred_with_budget(self, req, budget)
    }
    fn submit_deferred_constrained(
        &mut self,
        req: Request,
        budget: Option<ReasoningBudget>,
        constraint: Option<Box<dyn TokenConstraint>>,
    ) -> Result<u64, SubmitError> {
        Engine::submit_deferred_constrained(self, req, budget, constraint)
    }
    fn validate_penalties(&self, p: &Penalties) -> Result<(), SubmitError> {
        Engine::validate_penalties(self, p)
    }
    fn submit_deferred_with_penalties(
        &mut self,
        req: Request,
        budget: Option<ReasoningBudget>,
        constraint: Option<Box<dyn TokenConstraint>>,
        penalties: Option<Penalties>,
    ) -> Result<u64, SubmitError> {
        Engine::submit_deferred_with_penalties(self, req, budget, constraint, penalties)
    }
    fn validate_constraint(&self) -> Result<(), SubmitError> {
        Engine::validate_constraint(self)
    }
    fn validate_uncapped(&self) -> Result<(), SubmitError> {
        Engine::validate_uncapped(self)
    }
    fn submit_deferred_with_rules(
        &mut self,
        req: Request,
        budget: Option<ReasoningBudget>,
        constraint: Option<Box<dyn TokenConstraint>>,
        penalties: Option<Penalties>,
        uncapped: bool,
    ) -> Result<u64, SubmitError> {
        Engine::submit_deferred_with_rules(self, req, budget, constraint, penalties, uncapped)
    }
    fn penalty_stats(&self) -> Option<PenaltyStats> {
        let s = Engine::penalty_stats(self);
        (s.rows > 0 || s.uncapped_rows > 0).then_some(s)
    }
    fn busy(&self) -> bool {
        Engine::busy(self)
    }
    fn step(&mut self) -> Result<bool, StepError> {
        Engine::step(self)
    }
    fn cancel(&mut self, id: u64) -> bool {
        Engine::cancel(self, id)
    }
    fn abort_all(&mut self) -> usize {
        Engine::abort_all(self)
    }
    fn active(&self) -> usize {
        Engine::active(self)
    }
    fn take_events(&mut self) -> Vec<Event> {
        Engine::take_events(self)
    }
    fn take_failed(&mut self) -> Vec<(u64, String)> {
        Engine::take_failed(self)
    }
    fn take_outputs(&mut self) -> Vec<Output> {
        Engine::take_outputs(self)
    }
    fn spec_stats(&self) -> SpecStats {
        Engine::spec_stats(self).clone()
    }
    fn prefix_stats(&self) -> PrefixStats {
        Engine::prefix_stats(self)
    }
    fn request_limit(&self) -> Option<u64> {
        self.admission.request_limit()
    }
    fn graph_counters(&self) -> Option<GraphCounters> {
        self.backend.graph_counters().counted()
    }
    fn prefill_floor(&self, req: &Request) -> Option<std::time::Duration> {
        Engine::prefill_floor(self, req)
    }
}

#[cfg(test)]
mod tree_block_tests {
    use super::*;
    use crate::mock::{Fault, MockBackend};
    use std::cell::RefCell;
    use std::rc::Rc;

    const VOCAB: usize = 389;
    const SLOTS: usize = 16;
    const K: usize = 16;

    fn admission() -> gb_sched::Admission {
        let mm = gb_sched::ModelMemory {
            weights_bytes: 0,
            kv_bytes_per_token: 65536,
            state_bytes_per_slot: 150 << 20,
            activation_reserve: 0,
        };
        gb_sched::Admission::new(64 << 30, 0, mm, SLOTS).unwrap()
    }

    fn hash(a: u64, b: u64) -> u64 {
        let mut x = a ^ (b.wrapping_mul(0x9E3779B97F4A7C15));
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58476D1CE4E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D049BB133111EB);
        x ^ (x >> 31)
    }

    /// A lattice of `rows` levels over the mock's own logits, so its chain is the mock's greedy text;
    /// `wrong` shifts every candidate token by one so the target rejects the root on the first round.
    fn lattice(tokens: &[u32], rows: usize, wrong: bool) -> (Vec<u32>, Lattice) {
        let mut ids = vec![0u32; rows * K];
        let mut unary = vec![0f32; rows * K];
        let mut edge = vec![0f32; rows * K * K];
        let mut ctx = tokens.to_vec();
        let mut chain = Vec::new();
        let mut parent = 0usize;
        for d in 0..rows {
            let parents: Vec<Vec<f32>> = if d == 0 {
                vec![crate::mock::mock_logits(&ctx, VOCAB)]
            } else {
                let mut base = ctx.clone();
                base.pop();
                (0..K)
                    .map(|p| {
                        let mut c = base.clone();
                        c.push(ids[(d - 1) * K + p]);
                        crate::mock::mock_logits(&c, VOCAB)
                    })
                    .collect()
            };
            let own = crate::mock::mock_logits(&ctx, VOCAB);
            let mut score: Vec<(f32, u32)> =
                (0..VOCAB).map(|t| (parents.iter().map(|l| l[t]).fold(f32::NEG_INFINITY, f32::max), t as u32)).collect();
            score.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut cands: Vec<u32> = score.iter().take(K).map(|s| s.1).collect();
            let noisy = |t: u32| {
                own[t as usize] + ((hash(d as u64 * 7919 + ctx.len() as u64, t as u64) >> 40) as f32 / 16777216.0 - 0.5) * 3.0
            };
            cands.sort_by(|&a, &b| noisy(b).total_cmp(&noisy(a)).then(a.cmp(&b)));
            for (c, &t) in cands.iter().enumerate() {
                let t = if wrong { (t + 1) % VOCAB as u32 } else { t };
                ids[d * K + c] = t;
                unary[d * K + c] = noisy(t);
                for p in 0..K {
                    edge[(d * K + p) * K + c] = if d == 0 { 0.0 } else { parents[p][t as usize] };
                }
            }
            let s = |c: usize| unary[d * K + c] + edge[(d * K + parent) * K + c];
            let best = (1..K).fold(0, |b, c| if s(c) > s(b) { c } else { b });
            chain.push(ids[d * K + best]);
            ctx.push(ids[d * K + best]);
            parent = best;
        }
        (chain, Lattice { rows, k: K, ids, unary, edge, restricted_head: false })
    }

    #[derive(Default)]
    struct Seen {
        /// One entry per draft round: the ask of each stream in it.
        asks: Vec<Vec<usize>>,
        /// One entry per draft round: the slots passed to `propose_batch_scored`.
        draft_slots: Vec<Vec<usize>>,
        /// One entry per tree window: the deepest row depth verified in it.
        depths: Vec<usize>,
        /// One entry per tree window: the nodes (rows past the anchor) verified in it.
        nodes: Vec<usize>,
    }

    /// A tree-round mock backend serving `max`-level lattices and recording every ask and verified depth.
    struct Rec {
        inner: MockBackend,
        wrong: bool,
        seen: Rc<RefCell<Seen>>,
    }

    impl Backend for Rec {
        crate::plain_hooks!(set_prefill_row_limit, step_budget, graph_counters, prefix_store, prefix_free_pages, full_row);
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn supports_trees(&self) -> bool {
            self.inner.supports_trees()
        }
        fn step_tree(&mut self, reqs: &[TreeRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
            let mut seen = self.seen.borrow_mut();
            for r in reqs {
                seen.depths.push(r.depths().into_iter().max().unwrap_or(0));
                seen.nodes.push(r.tokens.len().saturating_sub(1));
            }
            drop(seen);
            self.inner.step_tree(reqs, candidates)
        }
        fn commit_path(&mut self, slot: usize, path: &[usize]) {
            self.inner.commit_path(slot, path)
        }
        fn take_error(&mut self) -> Option<BackendError> {
            self.inner.take_error()
        }
        fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
            self.inner.prefill(slot, start, tokens, candidates)
        }
        fn prefill_slice(
            &mut self,
            slot: usize,
            prompt: &[u32],
            images: &[ImageSpan],
            done: usize,
            candidates: usize,
        ) -> PrefillStep {
            self.inner.prefill_slice(slot, prompt, images, done, candidates)
        }
        fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
            self.inner.step(reqs, candidates)
        }
        fn commit(&mut self, slot: usize, keep: usize) {
            self.inner.commit(slot, keep)
        }
        fn release(&mut self, slot: usize) {
            self.inner.release(slot)
        }
        fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
            {
                let mut s = self.seen.borrow_mut();
                s.asks.push(reqs.iter().map(|r| r.max).collect());
                s.draft_slots.push(reqs.iter().map(|r| r.slot).collect());
            }
            reqs.iter()
                .map(|r| {
                    let (chain, l) = lattice(r.tokens, r.max.max(1), self.wrong);
                    Some(Proposal { tokens: chain, lattice: Some(l), ..Default::default() })
                })
                .collect()
        }
    }

    fn engine(wrong: bool, tcfg: TreeConfig) -> (Engine<Rec>, Rc<RefCell<Seen>>) {
        let seen = Rc::new(RefCell::new(Seen::default()));
        let inner = MockBackend::new(VOCAB, SLOTS, Fault::None).with_trees();
        let backend = Rec { inner, wrong, seen: seen.clone() };
        let cfg = EngineConfig {
            max_rows: 64,
            max_drafts: 7,
            cost: gb_sched::CostModel::from_table(vec![(1, 70.0), (256, 71.0)]),
            drafting: true,
        };
        let no_drafts: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>);
        let e = Engine::new(backend, admission(), cfg, no_drafts).with_trees(tcfg);
        (e, seen)
    }

    fn greedy_request() -> Request {
        Request {
            sampling: Sampling { seed: 7, temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0 },
            prompt: (0..12u32).map(|j| (j * 17 + 11) % VOCAB as u32).collect(),
            max_new: 24,
            stop: vec![],
            draft: true,
            images: vec![],
            cache: true,
        }
    }

    #[test]
    fn fixed_block_depth_keeps_full_lattice_while_default_keeps_adaptive() {
        let legacy = TreeConfig::default();
        assert_eq!(legacy.fixed_block_depth, None, "the default leaves every other family on the adaptive rule");
        assert_eq!(tree_block(&legacy, 0, false, 1), 4, "legacy round 1: the 4-row floor");
        assert_eq!(tree_block(&legacy, 5, false, 2), 7);
        assert_eq!(tree_block(&legacy, 15, true, 1), 16);
        assert_eq!(tree_block(&legacy, 15, true, 5), 4, "past DEEP_BLOCK_STREAMS the adaptive floor applies");

        let fixed = TreeConfig { fixed_block_depth: Some(15), ..TreeConfig::default() };
        for kept in [0usize, 1, 7, 15] {
            assert_eq!(tree_block(&fixed, kept, false, 1), 16, "kept {kept}: the fixed 16-row block always asks all 15 levels");
        }
        assert_eq!(tree_block(&fixed, 0, false, gb_sched::DEEP_BLOCK_STREAMS), 16);
        assert_eq!(
            tree_block(&fixed, 0, false, gb_sched::DEEP_BLOCK_STREAMS + 1),
            4,
            "past DEEP_BLOCK_STREAMS the group limit still drops the block to the floor"
        );
        let tiny = TreeConfig { fixed_block_depth: Some(1), ..TreeConfig::default() };
        assert_eq!(tree_block(&tiny, 0, false, 1), gb_sched::MIN_DRAFT_BLOCK, "clamped up to the kernels' smallest block");
        let huge = TreeConfig { fixed_block_depth: Some(31), ..TreeConfig::default() };
        assert_eq!(tree_block(&huge, 0, false, 1), gb_sched::MAX_DRAFT_BLOCK, "clamped down to the kernels' largest block");
    }

    #[test]
    fn copied_nodes_keep_their_price_and_stay_parent_capped() {
        // a lattice root scaled to .45, then a copied child priced at .5 (not .25: copy_q is not multiplied by the .5 stream factor)
        // capped at its parent's .45, then a copied grandchild .4 capped at .4: the order stays parent-first and non-increasing
        let tree = DraftTree {
            tokens: vec![1, 2, 3],
            parents: vec![-1, 0, 1],
            depth: vec![1, 2, 3],
            cand: vec![0; 3],
            neg_log_p: vec![0.0; 3],
        };
        let probs = tree_probs(&tree, &[0.9, 0.5, 0.4], &[false, true, true], 0.5);
        assert_eq!(probs, vec![0.45, 0.45, 0.4]);
        // zero copy branch (`copied` all false): the factor applies to every node exactly as before
        let scaled = tree_probs(&tree, &[0.9, 0.5, 0.4], &[false, false, false], 0.5);
        assert_eq!(scaled, vec![0.45, 0.25, 0.2]);
    }

    #[test]
    fn fixed_block_depth_asks_and_verifies_fifteen_levels_on_round_one() {
        let tcfg = TreeConfig { fixed_block_depth: Some(15), ..TreeConfig::default() };
        let (mut e, seen) = engine(false, tcfg);
        e.submit(greedy_request()).unwrap();
        e.run().unwrap();
        let seen = seen.borrow();
        assert!(seen.asks.len() >= 2, "expected several tree rounds, got {}", seen.asks.len());
        assert_eq!(seen.asks[0], vec![15], "round 1 (kept_depth == 0) asks all 15 levels, not adaptive_block's 3");
        assert_eq!(seen.depths[0], 15, "the round-1 tree verifies a depth-15 node: limit_depth_with at maxes=15 keeps it");

        let (mut e, seen) = engine(false, TreeConfig::default());
        e.submit(greedy_request()).unwrap();
        e.run().unwrap();
        let seen = seen.borrow();
        assert_eq!(seen.asks[0], vec![3], "legacy default: round 1 asks 3 levels (block 4)");
        assert!(seen.depths[0] <= 3, "legacy default: round-1 tree is capped at 3 levels, got {}", seen.depths[0]);
    }

    #[test]
    fn fixed_block_depth_keeps_fifteen_levels_after_a_zero_kept_round() {
        // `wrong`: the target rejects the draft's root, so the round keeps 0 levels (kept_depth == 0)
        let tcfg = TreeConfig { fixed_block_depth: Some(15), ..TreeConfig::default() };
        let (mut e, seen) = engine(true, tcfg);
        e.submit(greedy_request()).unwrap();
        e.run().unwrap();
        let seen = seen.borrow();
        assert!(seen.asks.len() >= 3, "expected several zero-kept rounds, got {}", seen.asks.len());
        assert!(seen.asks[..3].iter().all(|a| a == &vec![15]), "every ask stays at 15, got {:?}", &seen.asks[..3]);
        assert!(
            seen.depths[0] > 3,
            "the zero-kept round verifies past adaptive_block's 3-level cap, got depth {}",
            seen.depths[0]
        );

        let (mut e, seen) = engine(true, TreeConfig::default());
        e.submit(greedy_request()).unwrap();
        e.run().unwrap();
        let seen = seen.borrow();
        assert!(
            seen.asks[..3].iter().all(|a| a == &vec![3]),
            "legacy default: after every zero-kept round the ask falls back to 3 (block 4), got {:?}",
            &seen.asks[..3]
        );
    }

    /// A prompt holding one 28-token body between two copies of a 3-token marker, so the committed context's suffix matches its own
    /// head and the anchor copy has a long continuation straight off the root (the body the mock target then repeats).
    fn repeated_request() -> Request {
        let mut prompt: Vec<u32> = vec![31, 32, 33];
        prompt.extend((0..25u32).map(|j| 40 + j));
        prompt.extend([31, 32, 33]);
        Request {
            sampling: Sampling { seed: 11, temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0 },
            prompt,
            max_new: 40,
            stop: vec![],
            draft: true,
            images: vec![],
            cache: true,
        }
    }

    #[test]
    fn an_anchor_copy_chain_fires_from_the_root_and_keeps_committed_tokens_exact() {
        // the same prompt with no copy branch at all: the reference committed stream
        let (mut plain_e, _) = engine(false, TreeConfig { fixed_block_depth: Some(15), ..TreeConfig::default() });
        plain_e.submit(repeated_request()).unwrap();
        plain_e.run().unwrap();
        let want = plain_e.take_outputs();
        assert_eq!(want.len(), 1);

        // `wrong`: the target rejects the draft's root on every round, so only the anchor copy chain can reach past depth 15
        let tcfg = TreeConfig { copy_min_match: 3, max_copy: 32, fixed_block_depth: Some(15), ..TreeConfig::default() };
        let (mut e, seen) = engine(false, tcfg);
        e.submit(repeated_request()).unwrap();
        e.run().unwrap();
        let got = e.take_outputs();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].tokens, want[0].tokens, "the anchor copy branch never changes a committed token");
        let stats = e.spec_stats();
        let trees = &stats.trees[0];
        assert!(trees.copy_rounds > 0, "the anchor copy branch fired");
        assert!(trees.copy_verified > 0, "anchor copy rows were verified");
        let deepest = seen.borrow().depths.iter().copied().max().unwrap_or(0);
        assert!(deepest > 15, "the anchor copy extends the verify window past the draft's 15 levels, got deepest {deepest}");
    }

    /// A prompt whose 4-token suffix repeats its head: the anchor copy continuation comes straight out of the PROMPT tokens (the mock
    /// target continues the earlier occurrence, so the copied chain is what the target samples next).
    fn prompt_copy_request() -> Request {
        let mut prompt: Vec<u32> = vec![31, 32, 33, 34];
        prompt.extend((0..20u32).map(|j| 60 + j));
        prompt.extend([31, 32, 33, 34]);
        Request {
            sampling: Sampling { seed: 11, temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0 },
            prompt,
            max_new: 8,
            stop: vec![],
            draft: true,
            images: vec![],
            cache: true,
        }
    }

    #[test]
    fn copy_drafter_matches_a_four_token_prompt_suffix_and_the_anchor_copy_fires_in_the_first_rounds() {
        let r = prompt_copy_request();
        let body: Vec<u32> = (0..20u32).map(|j| 60 + j).collect();
        // the copy index built over the PROMPT ALONE matches the suffix's earlier occurrence: the continuation is the prompt body
        let mut cd = CopyDrafter::new(4, 32);
        let (m, cont) = cd.propose_after(&r.prompt, &[], 32);
        assert_eq!(m, 4, "the 4-token suffix 31,32,33,34 matches its occurrence at the head of the prompt");
        assert_eq!(&cont[..body.len()], &body[..], "the anchor continuation is the prompt body after the earlier match");
        assert_eq!(cont.len(), r.prompt.len() - 4, "the continuation runs to the end of the committed prompt");

        // the engine's anchor copy branch fires on the first round (max_new 8 leaves one or two rounds) and commits tokens exactly
        let plain_cfg = TreeConfig { fixed_block_depth: Some(15), ..TreeConfig::default() };
        let (mut plain_e, _) = engine(false, plain_cfg);
        plain_e.submit(r.clone()).unwrap();
        plain_e.run().unwrap();
        let want = plain_e.take_outputs().remove(0).tokens;

        let tcfg = TreeConfig { copy_min_match: 4, max_copy: 32, fixed_block_depth: Some(15), ..TreeConfig::default() };
        let (mut e, _) = engine(false, tcfg);
        e.submit(r).unwrap();
        e.run().unwrap();
        let got = e.take_outputs().remove(0).tokens;
        assert_eq!(got, want, "the anchor copy branch never changes a committed token");
        let stats = e.spec_stats();
        let trees = &stats.trees[0];
        assert!(trees.rounds >= 1 && trees.rounds <= 2, "max_new 8 runs one or two rounds, got {}", trees.rounds);
        assert!(trees.copy_rounds >= 1, "the anchor-root copy branch fired on round 1/2");
        assert!(trees.copy_verified > 0, "anchor copy rows were verified");
        assert!(trees.copy_accepted > 0, "the prompt-suffix copy continuation was accepted (round 1/2)");
    }

    #[test]
    fn bucket_sizes_fill_only_the_paid_bucket_with_real_candidates() {
        // `&[]` (the default) leaves the planner's allocation untouched
        let plain = TreeConfig { fixed_block_depth: Some(15), ..TreeConfig::default() };
        assert!(plain.bucket_sizes.is_empty(), "the default bucket list is empty for every family that does not opt in");
        let mut alloc = [25usize];
        bucket_fill_alloc(&mut alloc, &plain, 63, 64);
        assert_eq!(alloc, [25]);
        let mut alloc = [17usize];
        bucket_fill_alloc(&mut alloc, &plain, 63, 64);
        assert_eq!(alloc, [17]);

        // bucketed: 25 nodes (26 rows) already pays the 32-row bucket, so the free tail fills to 31 nodes
        let bucketed = TreeConfig { fixed_block_depth: Some(15), bucket_sizes: &[8, 16, 24, 32], ..TreeConfig::default() };
        let mut alloc = [25usize];
        bucket_fill_alloc(&mut alloc, &bucketed, 63, 64);
        assert_eq!(alloc, [31], "25 nodes (26 rows) fill the 32-row bucket to 31 nodes");
        let mut alloc = [17usize];
        bucket_fill_alloc(&mut alloc, &bucketed, 63, 64);
        assert_eq!(alloc, [23], "17 nodes (18 rows) fill the 24-row bucket to 23 nodes");

        // bounded by the real tree, max_nodes and max_rows - 1; a bucket edge is a no-op
        let mut alloc = [25usize];
        bucket_fill_alloc(&mut alloc, &bucketed, 20, 64);
        assert_eq!(alloc, [25], "no real candidates past 20: nothing to fill");
        let mut alloc = [17usize];
        bucket_fill_alloc(&mut alloc, &bucketed, 63, 20);
        assert_eq!(alloc, [19], "max_rows - 1 caps the fill");
        let capped = TreeConfig { max_nodes: 27, ..bucketed };
        let mut alloc = [25usize];
        bucket_fill_alloc(&mut alloc, &capped, 63, 64);
        assert_eq!(alloc, [27], "max_nodes caps the fill");
        let mut alloc = [31usize];
        bucket_fill_alloc(&mut alloc, &bucketed, 63, 64);
        assert_eq!(alloc, [31]);
        let mut alloc = [25usize, 8];
        bucket_fill_alloc(&mut alloc, &bucketed, 63, 64);
        assert_eq!(alloc, [25, 8], "multi-stream rounds keep their planned allocation");
    }

    #[test]
    fn bucket_fill_keeps_committed_tokens_exact_and_fills_the_free_tail() {
        // a steep tree-cost step past row 26 makes the planner buy 25 nodes (26 rows), inside the 32-row bucket
        let rc = || RoundCost {
            verify: StepCost::rows_only(CostModel::from_table(vec![(1, 70.0), (256, 71.0)])),
            tree_verify: Some(StepCost::from_grid(vec![(1, 1, 10.0), (1, 26, 10.0), (1, 27, 100.0), (1, 64, 100.0)])),
            draft: None,
            kv_ms_per_token: 0.0,
            kv_pass_ms_per_token: 0.0,
            fixed_ms: 0.0,
        };
        let plain_cfg = TreeConfig { fixed_block_depth: Some(15), ..TreeConfig::default() };
        let (plain_e, plain_seen) = engine(false, plain_cfg);
        let mut plain_e = plain_e.with_budget(BudgetPolicy::Legacy, rc());
        plain_e.submit(greedy_request()).unwrap();
        plain_e.run().unwrap();
        let want = plain_e.take_outputs();
        assert_eq!(want.len(), 1);
        assert_eq!(plain_seen.borrow().nodes[0], 25, "the planner buys 25 nodes (26 rows) on round 1");

        let bucketed_cfg =
            TreeConfig { fixed_block_depth: Some(15), bucket_sizes: &[8, 16, 24, 32, 48, 64], ..TreeConfig::default() };
        let (e, seen) = engine(false, bucketed_cfg);
        let mut e = e.with_budget(BudgetPolicy::Legacy, rc());
        e.submit(greedy_request()).unwrap();
        e.run().unwrap();
        let got = e.take_outputs();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].tokens, want[0].tokens, "filling the bucket tail with real candidates never changes a committed token");

        let plain = plain_seen.borrow();
        let filled = seen.borrow();
        assert_eq!(filled.nodes[0], 31, "25 planned nodes fill the 32-row bucket to 31 real candidates at 0.000 ms extra");
        assert!(
            filled.nodes.iter().sum::<usize>() > plain.nodes.iter().sum::<usize>(),
            "bucket fill verified more real candidates inside the same paid buckets: {:?} vs {:?}",
            filled.nodes,
            plain.nodes
        );
        for &n in &filled.nodes {
            let rows = n + 1;
            if let Some(b) = [8usize, 16, 24, 32, 48, 64].into_iter().find(|&b| b >= rows) {
                assert!(n <= b - 1, "{n} nodes overflowed the {b}-row bucket");
            }
        }
    }

    #[test]
    fn max_nodes_caps_the_verified_tree_even_after_the_copy_branches_are_merged() {
        // the copy chains are merged after `best_first` caps the lattice at `max_nodes`; the merged tree is cut back to `max_nodes`
        let tcfg =
            TreeConfig { copy_min_match: 3, max_copy: 32, max_nodes: 23, fixed_block_depth: Some(15), ..TreeConfig::default() };
        let (mut e, seen) = engine(false, tcfg);
        e.submit(repeated_request()).unwrap();
        e.run().unwrap();
        let seen = seen.borrow();
        assert!(seen.nodes.iter().all(|&n| n <= 23), "a window verified more than max_nodes nodes: {:?}", seen.nodes);
        assert!(seen.nodes.iter().any(|&n| n == 23), "the cap bound (the tree wanted its full max_nodes), got {:?}", seen.nodes);
        let stats = e.spec_stats();
        let trees = &stats.trees[0];
        assert!(trees.copy_verified > 0, "the copy nodes were part of the capped tree");
    }

    #[test]
    fn copy_bypass_skips_gpu_draft_for_copying_stream_while_sibling_drafts() {
        // Two concurrent greedy streams: stream A repeats a 10-token suffix of its prompt with a >= 24-token
        // continuation (matching AnchorCopy with match_len >= 8), while stream B has no repeated suffix and
        // must keep drafting through `propose_batch_scored`.
        let make_copy_req = || {
            let mut prompt: Vec<u32> = (10..20u32).collect();
            prompt.extend(20..52u32);
            prompt.extend(10..20u32);
            Request {
                sampling: Sampling { seed: 11, temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0 },
                prompt,
                max_new: 32,
                stop: vec![],
                draft: true,
                images: vec![],
                cache: true,
            }
        };
        let make_plain_req = || Request {
            sampling: Sampling { seed: 19, temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0 },
            prompt: vec![7, 13, 29, 41, 53],
            max_new: 32,
            stop: vec![],
            draft: true,
            images: vec![],
            cache: true,
        };

        let run_pair = |bypass_min: usize| {
            let tcfg = TreeConfig {
                copy_min_match: 4,
                max_copy: 32,
                max_nodes: 31,
                fixed_block_depth: Some(7),
                copy_bypass_min_match: bypass_min,
                ..TreeConfig::default()
            };
            let (mut eng, seen) = engine(false, tcfg);
            let id_copy = eng.submit(make_copy_req()).unwrap();
            let id_plain = eng.submit(make_plain_req()).unwrap();
            eng.run().unwrap();
            let mut out_copy = Vec::new();
            let mut out_plain = Vec::new();
            for o in eng.take_outputs() {
                if o.id == id_copy {
                    out_copy = o.tokens;
                } else if o.id == id_plain {
                    out_plain = o.tokens;
                }
            }
            let slots = seen.borrow().draft_slots.clone();
            (out_copy, out_plain, slots)
        };

        let (copy_off_a, copy_off_b, slots_off) = run_pair(0);
        let (copy_on_a, copy_on_b, slots_on) = run_pair(8);

        assert_eq!(copy_on_a, copy_off_a, "copying stream tokens must be exact under copy_bypass");
        assert_eq!(copy_on_b, copy_off_b, "sibling drafting stream tokens must be exact under copy_bypass");
        assert!(
            slots_off.first().is_some_and(|s| s.len() == 2 && s.contains(&0) && s.contains(&1)),
            "without bypass both streams draft together on round 1: {slots_off:?}"
        );
        assert!(
            slots_on.first().is_some_and(|s| s == &[1]),
            "expected slot 0 to bypass GPU draft while sibling slot 1 drafts on round 1, got {slots_on:?}"
        );
    }
}
