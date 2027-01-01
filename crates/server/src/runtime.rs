//! The engine thread. One OS thread owns the `Engine` (and through it the GPU context); HTTP handlers talk to it over a channel.
//!
//! Requests wait in a FIFO queue **inside the engine thread**: a request is validated and queued when the thread next looks at its
//! inbox (the answer to `EngineHandle::submit` is that verdict: queued, or refused with the reason), admitted strictly in arrival order
//! as slots and memory free up, and its tokens then stream back over the channel it brought. A request can leave the queue four ways:
//! admitted, `--queue-timeout`, the client went away, or the server is shutting down.
//!
//! Failure policy ("never a zombie"): a recoverable step error fails the sequences of that step and is counted, readiness drops after
//! `unready_after` of them in a row, and the engine is declared failed after `exit_after`; a fatal backend error, a panic (also while
//! booting) or too many step errors end the process through `RuntimeConfig::on_fatal` (default: log, give the HTTP side a moment to
//! deliver the errors, exit non-zero), and every request in flight or queued is answered with an error, never with a normal finish.

use crate::flow::Sender as StreamSender;
use gb_engine::score::{DecisionScore, ScoreRequest, Scored};
use gb_engine::{Backend, Engine, FinishReason, Request, ServeEngine, SubmitError};
pub use gb_model::exit::FatalExit;
use gb_sampling::Sampling;
use gb_sched::backfill::{self, may_overtake, Backfill, HeadAging};
use gb_sched::AdmitError;
use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

#[derive(Debug, Clone)]
pub struct GenRequest {
    pub prompt: Vec<u32>,
    pub sampling: Sampling,
    pub max_new: usize,
    pub stop: Vec<u32>,
    pub draft: bool,
    /// Images of the prompt (placeholders already expanded in `prompt`); empty for text.
    pub images: Vec<gb_engine::ImageSpan>,
    /// May use the prefix cache (`"prefix_cache": false` in the request opts out).
    pub cache: bool,
    /// The reply's reasoning budget (`gb_engine::ReasoningBudget`): `None` for every request that did not ask for one.
    pub reasoning_budget: Option<gb_engine::ReasoningBudget>,
    /// The reply's token rule (a `response_format` grammar): empty for every request without one.
    pub constraint: SharedConstraint,
    /// The reply's sampling penalties (`gb_engine::penalty`): `None` for every request whose penalties are neutral.
    pub penalties: Option<gb_engine::Penalties>,
    /// Sample with no `top_k` cutoff, exactly (`"uncapped_top_k": true`, `gb_sampling::uncapped`): `false` for every other request.
    pub uncapped: bool,
}

/// A request's token rule on its way to the engine thread ([`gb_engine::TokenConstraint`]). A rule is stateful and belongs to one
/// sequence: the engine takes it once; a clone of the request shares the same (then empty) slot.
#[derive(Clone, Default)]
pub struct SharedConstraint(Option<Arc<Mutex<Option<Box<dyn gb_engine::TokenConstraint>>>>>);

impl SharedConstraint {
    pub fn new(rule: Box<dyn gb_engine::TokenConstraint>) -> Self {
        Self(Some(Arc::new(Mutex::new(Some(rule)))))
    }
    /// The rule, once; `None` without one.
    pub fn take(&self) -> Option<Box<dyn gb_engine::TokenConstraint>> {
        self.0.as_ref().and_then(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take())
    }
    pub fn is_some(&self) -> bool {
        self.0.is_some()
    }
}

impl std::fmt::Debug for SharedConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() { "SharedConstraint(rule)" } else { "SharedConstraint(none)" })
    }
}

/// What a running sequence sends back.
#[derive(Debug, Clone, PartialEq)]
pub enum SeqMsg {
    Tokens(Vec<u32>),
    Done(DoneInfo),
}

impl crate::flow::Message for SeqMsg {
    fn retained_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + match self {
                Self::Tokens(v) => v.capacity().saturating_mul(4),
                Self::Done(d) => d.error.as_ref().map_or(0, |e| e.message.capacity()),
            }
    }
    fn failure(e: SeqError) -> Self {
        Self::Done(DoneInfo::failed(e))
    }
}

/// Why a request that was accepted did not finish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailKind {
    /// The engine failed this sequence (a step error, a row that could not be sampled, a prefill error).
    Engine,
    /// It waited in the queue longer than `--queue-timeout`.
    QueueTimeout,
    /// The server is shutting down: it was still queued, or its reply was cut off at the end of the grace period.
    Shutdown,
    /// The engine stopped (a fatal error or a panic) or went away.
    EngineDown,
    RequestTimeout,
    Backpressure,
}

impl FailKind {
    /// The word the request log uses (`observability::RequestLine`).
    pub fn word(self) -> &'static str {
        match self {
            FailKind::Engine => "engine_error",
            FailKind::QueueTimeout => "queue_timeout",
            FailKind::Shutdown => "shutdown",
            FailKind::EngineDown => "engine_down",
            FailKind::RequestTimeout => "request_timeout",
            FailKind::Backpressure => "backpressure",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeqError {
    pub kind: FailKind,
    pub message: String,
}

impl SeqError {
    fn new(kind: FailKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into() }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DoneInfo {
    pub finish: Option<FinishReason>,
    /// Set when the sequence did not finish: the reply is cut short and must be reported as an error.
    pub error: Option<SeqError>,
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// Prompt tokens a prefix-cache hit supplied.
    pub cached_tokens: usize,
}

impl DoneInfo {
    pub fn failed(e: SeqError) -> Self {
        Self { finish: None, error: Some(e), rounds: 0, drafted: 0, accepted: 0, cached_tokens: 0 }
    }
}

/// Why `EngineHandle::submit` did not queue a request.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// The queue is at `--queue-depth`: try again later.
    QueueFull {
        depth: usize,
    },
    /// The engine is still loading.
    NotReady,
    /// The server is shutting down.
    ShuttingDown,
    /// The engine stopped, or is no longer running.
    EngineDown(String),
    RequestTimeout,
    /// Even a lower bound on the request's prefill (`ServeEngine::prefill_floor`, from the longest cached prefix) exceeds what is left of its
    /// deadline (`--request-timeout`): it could never finish, so it is refused before it holds a slot or a page.
    DeadlineTooShort {
        floor: Duration,
        left: Duration,
    },
    /// The engine refused the request itself: malformed, or it can never fit (see `Engine::validate`).
    Rejected(SubmitError),
}

/// A queued request's handle for `EngineHandle::cancel`; valid from the moment `submit` returns it.
pub type Ticket = u64;

enum Cmd {
    Score {
        ticket: Ticket,
        req: ScoreRequest,
        decision: Option<DecisionScore>,
        out: oneshot::Sender<Result<Scored, SeqError>>,
        ack: oneshot::Sender<Result<(), Refusal>>,
        deadline: Instant,
    },
    Submit {
        ticket: Ticket,
        deadline: Instant,
        req: GenRequest,
        events: StreamSender<SeqMsg>,
        ack: oneshot::Sender<Result<(), Refusal>>,
    },
    Cancel(Ticket),
    /// Stop admitting, finish what is running until `deadline`, then end the rest as errors and stop.
    Drain {
        deadline: Instant,
    },
    /// Stop now.
    Shutdown,
}

/// What the server reports as its state: `/health` is 200 only in `Ready`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Loading = 0,
    Ready = 1,
    /// Shutting down: not admitting, finishing what runs.
    Draining = 2,
    /// Consecutive recoverable step errors: still serving, but not to be sent traffic.
    Degraded = 3,
    /// The engine stopped for good.
    Failed = 4,
}

impl State {
    pub fn name(self) -> &'static str {
        match self {
            State::Loading => "loading",
            State::Ready => "ok",
            State::Draining => "draining",
            State::Degraded => "degraded",
            State::Failed => "failed",
        }
    }
}

#[derive(Default)]
pub struct Metrics {
    pub decisions_admitted: AtomicU64,
    pub decisions_completed: AtomicU64,
    pub decisions_cancelled: AtomicU64,
    pub decision_prompt_tokens: AtomicU64,
    pub decisions_cached_tokens: AtomicU64,
    score_supported: std::sync::atomic::AtomicBool,
    score_rows_supported: std::sync::atomic::AtomicBool,
    /// The build's named reason for refusing the readout (`Backend::score_rows_refusal`), set once at boot.
    score_rows_refusal: std::sync::Mutex<Option<String>>,
    decision_score_supported: std::sync::atomic::AtomicBool,
    /// Whether the engine applies non-neutral sampling penalties (its backend reads full logits rows back): set once at boot.
    penalties_applied: std::sync::atomic::AtomicBool,
    /// Whether the engine holds a reply to a token constraint (its backend reads full logits rows back): set once at boot.
    constraints_applied: std::sync::atomic::AtomicBool,
    pub observability: crate::observability::Observability,
    /// Requests admitted to the engine (they got a slot).
    pub requests: AtomicU64,
    /// Requests that never ran: queue full, can never fit, malformed, server shutting down, queue timeout. Once per request.
    pub rejected: AtomicU64,
    pub queue_full: AtomicU64,
    pub queue_timeouts: AtomicU64,
    pub request_timeouts: AtomicU64,
    /// Requests refused at once because even a lower bound on their prefill exceeded their deadline (`Refusal::DeadlineTooShort`).
    pub deadline_refusals: AtomicU64,
    pub stream_failures: AtomicU64,
    progress: Mutex<Option<(Instant, Duration, &'static str)>>,
    /// Engine cancellations before normal completion (client departures or server stop-string cuts).
    pub cancelled: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub drafted: AtomicU64,
    pub accepted: AtomicU64,
    pub rounds: AtomicU64,
    /// Sequences decoding, sequences still prefilling, requests waiting for a slot.
    pub active: AtomicU64,
    pub prefilling: AtomicU64,
    pub queued: AtomicU64,
    /// Engine rounds that returned an error (recoverable or fatal).
    pub step_errors: AtomicU64,
    /// Sequences the engine failed (one bad row, a prefill or commit error, a failed step).
    pub failed_sequences: AtomicU64,
    state: AtomicU8,
    /// Submits sent and not yet looked at by the engine thread: bounds the inbox while a long prefill slice runs.
    inbox: AtomicU64,
    /// The most tokens (prompt plus generation) one request may hold, as the engine reported when it was built (`ServeEngine::request_limit`);
    /// 0 until then and for an engine that declares none.
    request_limit: AtomicU64,
    /// The engine's speculation counters, refreshed after every step (per-position acceptance, round phase times).
    pub spec: std::sync::Mutex<gb_spec::stats::SpecStats>,
    /// The prefix cache's counters and gauges, refreshed after every step.
    pub prefix: std::sync::Mutex<gb_engine::PrefixStats>,
    /// The backend's CUDA-graph cache counters, refreshed after every step; `None` for an engine without graphs (nothing is exported then).
    pub graphs: std::sync::Mutex<Option<gb_engine::GraphCounters>>,
    /// The sampling penalties' counters (`gb_engine::PenaltyStats`), refreshed after every step; `None` until a penalised row was sampled
    /// (nothing is exported then).
    pub penalties: std::sync::Mutex<Option<gb_engine::PenaltyStats>>,
    /// The whole boot, including a component's warm preflight. Defaults to complete; a component
    /// that must finish before readiness holds it false, and the runtime sets it once `make` returns.
    ready_complete: std::sync::atomic::AtomicBool,
}

impl Metrics {
    pub fn state(&self) -> State {
        match self.state.load(Ordering::Acquire) {
            0 => State::Loading,
            1 => State::Ready,
            2 => State::Draining,
            3 => State::Degraded,
            _ => State::Failed,
        }
    }
    fn set_state(&self, s: State) {
        self.state.store(s as u8, Ordering::Release);
    }
    /// The engine's per-request limit in tokens (the smaller of its window and its KV pool), once it is built; `None` before that, or when it
    /// declares none. Published before the server turns ready, so a request that is accepted always sees it.
    pub fn request_limit(&self) -> Option<u64> {
        Some(self.request_limit.load(Ordering::Acquire)).filter(|&n| n > 0)
    }
    /// Whether this server applies non-neutral sampling penalties (`presence_penalty`, `frequency_penalty`, `repetition_penalty`,
    /// `logit_bias`): its backend reads full logits rows back. False until the engine is built.
    pub fn penalties_applied(&self) -> bool {
        self.penalties_applied.load(Ordering::Acquire)
    }
    /// Whether this server holds a reply to a format (`response_format`, a forced `tool_choice`): its backend reads full logits rows back.
    /// False until the engine is built.
    pub fn constraints_applied(&self) -> bool {
        self.constraints_applied.load(Ordering::Acquire)
    }

    /// The limit a client should plan against: the engine's, never above the configured `window`; the window until the engine has said.
    pub fn effective_limit(&self, window: usize) -> usize {
        self.request_limit().map_or(window, |n| (n as usize).min(window))
    }
    fn set_request_limit(&self, limit: Option<u64>) {
        self.request_limit.store(limit.unwrap_or(0), Ordering::Release);
    }
    /// Move from `from` to `to` unless something else (a drain, a failure) has changed the state meanwhile.
    fn transition(&self, from: State, to: State) -> bool {
        self.state.compare_exchange(from as u8, to as u8, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }
    /// The engine is up and healthy: what `/health` and `/health/ready` report.
    pub fn ready(&self) -> bool {
        self.state() == State::Ready && !self.wedged() && self.ready_complete()
    }
    /// Whether the whole boot is complete, including the warm preflight. A serving component
    /// (e.g. Qwen n-gram warm) may keep this false until it has finished, so readiness and
    /// admission stay closed. Default: complete (set by the runtime once `make` returns).
    pub fn set_ready_complete(&self, complete: bool) {
        self.ready_complete.store(complete, Ordering::Release);
    }
    pub fn ready_complete(&self) -> bool {
        self.ready_complete.load(Ordering::Acquire)
    }
    fn heartbeat(&self, phase: &'static str, budget: Duration) {
        *self.progress.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), budget, phase));
    }
    /// Enter a busy phase without inventing progress on every no-op engine iteration.
    fn begin_work(&self, phase: &'static str, budget: Duration) {
        let mut progress = self.progress.lock().unwrap_or_else(|e| e.into_inner());
        match progress.as_mut() {
            Some((at, old_budget, old_phase)) if *old_phase != "idle" => {
                let _ = at;
                *old_budget = budget;
                *old_phase = phase;
            }
            _ => *progress = Some((Instant::now(), budget, phase)),
        }
    }
    pub fn heartbeat_age(&self) -> Duration {
        self.progress.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(Duration::ZERO, |(t, _, _)| t.elapsed())
    }
    pub fn wedged(&self) -> bool {
        self.progress.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|(t, b, p)| *p != "idle" && t.elapsed() > *b)
    }
}

/// Most submits that may wait unseen in the inbox (the engine thread cannot answer while a prefill slice runs).
// Bound unseen retained prompt vectors independently of raw-body credits.
// At the advertised 262K context, 128 pending vectors occupy at most 128 MiB.
// Image features retain their separate allocation-owned weighted leases.
const INBOX_CAP: u64 = 128;

/// Cloneable front for the engine thread.
#[derive(Clone)]
pub struct EngineHandle {
    tx: Sender<Cmd>,
    pub metrics: Arc<Metrics>,
    tickets: Arc<AtomicU64>,
    queue_depth: usize,
    pub request_timeout: Duration,
    pub write_stall: Duration,
    boot_cancel: Arc<AtomicBool>,
    decision_timeout: Duration,
}

impl EngineHandle {
    /// The most submits that may wait unseen in the inbox: [`INBOX_CAP`], or `--queue-depth` when the operator raised it past that (a wide
    /// decode window seats more than 128 streams, and a burst of that many requests arrives while the engine thread is inside one step).
    fn inbox_cap(&self) -> u64 {
        INBOX_CAP.max(self.queue_depth as u64)
    }

    pub fn decision_timeout(&self) -> Duration {
        self.decision_timeout
    }
    pub fn score_supported(&self) -> bool {
        self.metrics.score_supported.load(Ordering::Acquire)
    }
    /// Guard exists BEFORE enqueue acknowledgement: aborting either await withdraws the score job.
    pub async fn score(&self, req: ScoreRequest) -> Result<(CancelGuard, oneshot::Receiver<Result<Scored, SeqError>>), Refusal> {
        self.score_with_timeout(req, self.decision_timeout).await
    }
    pub async fn score_with_timeout(
        &self,
        req: ScoreRequest,
        timeout: Duration,
    ) -> Result<(CancelGuard, oneshot::Receiver<Result<Scored, SeqError>>), Refusal> {
        self.score_job(req, None, timeout).await
    }

    pub fn decision_score_supported(&self) -> bool {
        self.metrics.decision_score_supported.load(Ordering::Acquire)
    }

    /// Queue a prefill-only bidirectional decision read. The response is the same `Scored` container; its
    /// `decision_rows` are in the request's readout-position order.
    pub async fn decision_score_with_timeout(
        &self,
        req: ScoreRequest,
        decision: DecisionScore,
        timeout: Duration,
    ) -> Result<(CancelGuard, oneshot::Receiver<Result<Scored, SeqError>>), Refusal> {
        self.score_job(req, Some(decision), timeout).await
    }

    async fn score_job(
        &self,
        req: ScoreRequest,
        decision: Option<DecisionScore>,
        timeout: Duration,
    ) -> Result<(CancelGuard, oneshot::Receiver<Result<Scored, SeqError>>), Refusal> {
        match self.metrics.state() {
            State::Loading => return Err(Refusal::NotReady),
            State::Draining => return Err(Refusal::ShuttingDown),
            State::Failed => return Err(Refusal::EngineDown("the engine has stopped".into())),
            _ => {}
        }
        if !self.metrics.ready_complete() {
            return Err(Refusal::NotReady);
        }
        if decision.is_some() {
            if !self.decision_score_supported() {
                return Err(Refusal::Rejected(gb_engine::score::unsupported()));
            }
        } else {
            // two capabilities: the teacher-forced readout (`all_rows`) and last-row scoring
            if req.all_rows && !self.metrics.score_rows_supported.load(Ordering::Acquire) {
                let reason = self.metrics.score_rows_refusal.lock().unwrap_or_else(|e| e.into_inner()).clone();
                return Err(Refusal::Rejected(gb_engine::score::rows_refused(reason)));
            }
            if !req.all_rows && !self.score_supported() {
                return Err(Refusal::Rejected(gb_engine::score::unsupported()));
            }
        }
        if self.metrics.inbox.fetch_add(1, Ordering::AcqRel) >= self.inbox_cap() {
            self.metrics.inbox.fetch_sub(1, Ordering::AcqRel);
            self.metrics.rejected.fetch_add(1, Ordering::Relaxed);
            self.metrics.queue_full.fetch_add(1, Ordering::Relaxed);
            return Err(Refusal::QueueFull { depth: self.queue_depth });
        }
        let ticket = self.tickets.fetch_add(1, Ordering::Relaxed) + 1;
        let guard = CancelGuard::new(self.clone(), ticket);
        let (ack, verdict) = oneshot::channel();
        let (out, row) = oneshot::channel();
        let deadline = Instant::now().checked_add(timeout).unwrap_or_else(Instant::now);
        if self.tx.send(Cmd::Score { ticket, req, decision, out, ack, deadline }).is_err() {
            self.metrics.inbox.fetch_sub(1, Ordering::AcqRel);
            return Err(Refusal::EngineDown("the engine has stopped".into()));
        }
        match tokio::time::timeout_at(deadline.into(), verdict).await {
            Ok(Ok(Ok(()))) => Ok((guard, row)),
            Ok(Ok(Err(e))) => Err(e),
            Ok(Err(_)) => Err(Refusal::EngineDown("the engine stopped before score acknowledgement".into())),
            Err(_) => Err(Refusal::RequestTimeout),
        }
    }
    /// Queue a request. Resolves when the engine thread has looked at it: `Ok` means it is queued (it runs when a slot and memory are
    /// free, in arrival order; tokens, errors and the end arrive on `events`), `Err` says why it was refused. A streaming client can
    /// be given its response headers as soon as this resolves.
    pub async fn submit(&self, req: GenRequest, events: StreamSender<SeqMsg>) -> Result<Ticket, Refusal> {
        self.submit_until(req, events, Instant::now() + self.request_timeout).await
    }

    pub async fn submit_until(
        &self,
        req: GenRequest,
        events: StreamSender<SeqMsg>,
        deadline: Instant,
    ) -> Result<Ticket, Refusal> {
        match self.metrics.state() {
            State::Loading => return Err(Refusal::NotReady),
            State::Draining => return Err(Refusal::ShuttingDown),
            State::Failed => return Err(Refusal::EngineDown("the engine has stopped".into())),
            State::Ready | State::Degraded => {}
        }
        if !self.metrics.ready_complete() {
            return Err(Refusal::NotReady);
        }
        if self.metrics.inbox.fetch_add(1, Ordering::AcqRel) >= self.inbox_cap() {
            self.metrics.inbox.fetch_sub(1, Ordering::AcqRel);
            self.metrics.rejected.fetch_add(1, Ordering::Relaxed);
            self.metrics.queue_full.fetch_add(1, Ordering::Relaxed);
            return Err(Refusal::QueueFull { depth: self.queue_depth });
        }
        let ticket = self.tickets.fetch_add(1, Ordering::Relaxed) + 1;
        let (ack, verdict) = oneshot::channel();
        let mut guard = CancelGuard::new(self.clone(), ticket);
        if self.tx.send(Cmd::Submit { ticket, deadline, req, events, ack }).is_err() {
            self.metrics.inbox.fetch_sub(1, Ordering::AcqRel);
            return Err(Refusal::EngineDown("the engine has stopped".into()));
        }
        match tokio::time::timeout_at(deadline.into(), verdict).await {
            Ok(Ok(Ok(()))) => {
                guard.armed = false;
                Ok(ticket)
            }
            Ok(Ok(Err(r))) => Err(r),
            Ok(Err(_)) => Err(Refusal::EngineDown("the engine stopped before it looked at the request".into())),
            Err(_) => Err(Refusal::RequestTimeout),
        }
    }

    /// Withdraw a request: out of the queue, or (admitted, prefilling or decoding) stopped with its slot and KV released. A ticket
    /// that is finished or unknown is ignored.
    pub fn cancel(&self, ticket: Ticket) {
        let _ = self.tx.send(Cmd::Cancel(ticket));
    }

    /// Begin a graceful stop: no new requests, queued ones get a 503, running ones finish for up to `grace`, after which what is left
    /// is ended as errors and the engine thread returns.
    pub fn drain(&self, grace: Duration) {
        self.boot_cancel.store(true, Ordering::Release);
        // readiness drops and new requests are refused at once, not when the engine thread next looks at its inbox (a prefill slice
        // can take seconds)
        for from in [State::Ready, State::Degraded, State::Loading] {
            if self.metrics.transition(from, State::Draining) {
                break;
            }
        }
        let _ = self.tx.send(Cmd::Drain { deadline: Instant::now() + grace });
    }

    /// Stop the engine now.
    pub fn shutdown(&self) {
        self.boot_cancel.store(true, Ordering::Release);
        let _ = self.tx.send(Cmd::Shutdown);
    }
}

/// Ends a request when dropped: hold one for as long as someone is waiting for the reply, so a client that disconnects while its
/// request is queued or prefilling gives its slot and KV back within one round (nothing else notices before the first token).
pub struct CancelGuard {
    handle: EngineHandle,
    ticket: Ticket,
    armed: bool,
}

impl CancelGuard {
    pub fn new(handle: EngineHandle, ticket: Ticket) -> Self {
        Self { handle, ticket, armed: true }
    }
    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.handle.cancel(self.ticket);
        }
    }
}

/// Why the engine cannot go on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FatalInfo {
    pub reason: String,
    /// The engine thread panicked (as opposed to a reported fatal error).
    pub panicked: bool,
    /// The engine refused to boot by name (`gb_engine::boot::refuse`: a memory plan that does not fit, a pack it will not serve); not a
    /// panic, but it ends the process with the same 101 a boot refusal always had (`docs/REQUEST_CONTRACT.md`).
    pub boot_refused: bool,
    /// How the process ends (`RuntimeConfig::fatal_exit`): a tensor-parallel group's ends with `_exit`, not `exit`.
    pub exit: FatalExit,
}

impl FatalInfo {
    /// The process exit status for this failure: 101 for a panic (Rust's own) or a refused boot, 70 (EX_SOFTWARE) otherwise.
    pub fn exit_code(&self) -> i32 {
        if self.panicked || self.boot_refused {
            101
        } else {
            70
        }
    }
}

#[derive(Clone)]
pub struct RuntimeConfig {
    /// Whole decisions request deadline (HTTP preprocessing + all question prefills).
    pub decision_timeout: Duration,
    /// Requests that may wait for a slot; one more is refused (429).
    pub queue_depth: usize,
    /// How long a request may wait for a slot before it is answered 503.
    pub queue_timeout: Duration,
    pub request_timeout: Duration,
    pub write_stall: Duration,
    pub heartbeat_stale: Duration,
    pub loading_budget: Duration,
    pub prefill_budget: Duration,
    /// Consecutive recoverable step errors after which readiness drops until a step succeeds.
    pub unready_after: u32,
    /// Consecutive recoverable step errors after which the engine is declared failed (a not-ready server that sees no traffic would
    /// otherwise never recover): the process exits for its supervisor to restart.
    pub exit_after: u32,
    /// Called once, on the engine thread, after every request in flight has been answered with an error, when the engine cannot go on.
    /// The default exits the process with `FatalInfo::exit_code` after giving the HTTP side a moment to deliver the errors.
    pub on_fatal: Arc<dyn Fn(&FatalInfo) + Send + Sync>,
    /// On a fatal engine exit, leak the engine instead of dropping it. Set for a tensor-parallel group: a destructor that frees device
    /// memory can block behind a collective that a lost peer will never join, and `die` (which fails the requests by name and ends the
    /// process) would then never run. A fatal exit is a returned `Exit::Fatal` or a panic once the engine is built (see [`Held`]); a
    /// boot cancelled before the server turned ready still drops it. Off elsewhere: every other family drops its engine as before.
    pub leak_engine_on_fatal: bool,
    /// How the default `on_fatal` ends the process. `FatalExit::Immediate` (a tensor-parallel group, `gb_model::exit::fatal_exit_mode`):
    /// stderr flushed and `_exit`, with no atexit handler, so the CUDA runtime's exit-time teardown of a context whose communicator was
    /// aborted and whose engine was leaked cannot fault (observed: status 139 where 70 was logged). Every other family keeps `exit`.
    pub fatal_exit: FatalExit,
    /// Opt-in backfill past a blocked queue head (`gb_sched::backfill`). A request that fits may be admitted past a front that
    /// does not fit, for as long as the front has waited `max_wait_rounds` admission rounds, and only into the room the front
    /// does not need (`may_overtake`). The default is strict FIFO, as before: nothing overtakes a request that does not fit.
    pub admission_backfill: Backfill,
    /// Why this server needs a runtime that applies sampling penalties (a profile's `--sampling-defaults` sets a penalty default):
    /// the boot is refused by name, before the server turns ready, when the engine cannot apply them. `None`: no such need.
    pub require_penalties: Option<String>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            decision_timeout: Duration::from_secs(1800),
            queue_depth: 64,
            queue_timeout: Duration::from_secs(300),
            request_timeout: Duration::from_secs(1800),
            write_stall: Duration::from_secs(30),
            heartbeat_stale: Duration::from_secs(60),
            loading_budget: Duration::from_secs(1800),
            prefill_budget: Duration::from_secs(1800),
            unready_after: 3,
            exit_after: 10,
            leak_engine_on_fatal: false,
            fatal_exit: FatalExit::Exit,
            admission_backfill: Backfill::default(),
            require_penalties: None,
            on_fatal: Arc::new(|info| {
                eprintln!("rexl3 level=fatal event=exit code={} reason=\"{}\"", info.exit_code(), info.reason);
                if info.exit == FatalExit::Exit {
                    // `exit` runs the CUDA runtime's atexit teardown, which a faulted context may never finish: do not stay a zombie then
                    std::thread::spawn(|| {
                        std::thread::sleep(Duration::from_secs(5));
                        std::process::abort()
                    });
                }
                gb_model::exit::end_process(info.exit_code(), info.exit)
            }),
        }
    }
}

/// Start the engine thread. `make` runs on that thread, so a CUDA context is created where it is used.
pub fn spawn<B, F>(make: F) -> (EngineHandle, JoinHandle<()>)
where
    B: Backend + 'static,
    F: FnOnce() -> Engine<B> + Send + 'static,
{
    spawn_cfg(make, RuntimeConfig::default())
}

/// [`spawn`] with a configuration. The one place a concrete `Engine<B>` is erased on the server's side: the loop (`run`) is written
/// once, over `dyn ServeEngine`, and serves this, [`spawn_dyn`] and [`spawn_with`] alike.
pub fn spawn_cfg<B, F>(make: F, cfg: RuntimeConfig) -> (EngineHandle, JoinHandle<()>)
where
    B: Backend + 'static,
    F: FnOnce() -> Engine<B> + Send + 'static,
{
    spawn_with(Box::new(move || Box::new(make()) as Box<dyn ServeEngine>), cfg)
}

/// [`spawn`] for an engine whose backend type is erased: a model family's `build` returns `Box<dyn ServeEngine>`, so the server
/// does not name any family. `make` runs on the engine thread.
pub fn spawn_dyn(make: Box<dyn FnOnce() -> Box<dyn ServeEngine> + Send>) -> (EngineHandle, JoinHandle<()>) {
    spawn_with(make, RuntimeConfig::default())
}

/// The engine of the engine thread, from the boot's last checkpoint on. A panic that unwinds out of the thread's closure would drop it
/// on the way, before `die` has answered a single request; with `leak_on_unwind` (`RuntimeConfig::leak_engine_on_fatal`) the unwind
/// leaks it instead, so a panic leaves a group's rank the way a returned fatal exit does (REXL3/REXL3#101). Without the flag, and on
/// every way out that is not an unwind, the engine is dropped as before; a returned fatal exit of a group forgets the whole guard.
struct Held {
    engine: Option<Box<dyn ServeEngine>>,
    leak_on_unwind: bool,
}

impl Drop for Held {
    fn drop(&mut self) {
        if self.leak_on_unwind && std::thread::panicking() {
            std::mem::forget(self.engine.take());
        }
    }
}

/// [`spawn_dyn`] with a configuration.
pub fn spawn_with(make: Box<dyn FnOnce() -> Box<dyn ServeEngine> + Send>, cfg: RuntimeConfig) -> (EngineHandle, JoinHandle<()>) {
    let (tx, rx) = mpsc::channel();
    let metrics = Arc::new(Metrics::default());
    let m = metrics.clone();
    let queue_depth = cfg.queue_depth;
    let request_timeout = cfg.request_timeout;
    let write_stall = cfg.write_stall;
    let boot_cancel = Arc::new(AtomicBool::new(false));
    let abort_boot = boot_cancel.clone();
    m.heartbeat("loading", cfg.loading_budget);
    let decision_timeout = cfg.decision_timeout;
    let th = std::thread::Builder::new()
        .name("rexl3-engine".into())
        .spawn(move || {
            // The queue and the streams live outside the unwind boundary: after a panic they are still here to be answered.
            let mut lp = Loop::default();
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                gb_engine::boot::install_cancel(abort_boot);
                gb_engine::boot::checkpoint();
                let engine = make();
                gb_engine::boot::checkpoint();
                // from here on a panic is a fatal exit like a returned one, and must not drop a group's engine either (`Held`); a boot
                // cancelled at the checkpoint above still drops it
                let mut held = Held { engine: Some(engine), leak_on_unwind: cfg.leak_engine_on_fatal };
                let engine = held.engine.as_mut().expect("the engine is held until the closure ends");
                let probe = gb_engine::Penalties { presence: 1.0, ..Default::default() };
                let penalties = engine.validate_penalties(&probe);
                if let (Some(why), Err(e)) = (&cfg.require_penalties, &penalties) {
                    // before the server turns ready: a profile whose defaults would refuse every request that leaves a field out
                    gb_engine::boot::refuse(format!("{why}, but this runtime does not apply sampling penalties: {e}"));
                }
                m.set_ready_complete(true);
                m.score_supported.store(engine.score_supported(), Ordering::Release);
                m.score_rows_supported.store(engine.score_rows_supported(), Ordering::Release);
                *m.score_rows_refusal.lock().unwrap_or_else(|e| e.into_inner()) = engine.score_rows_refusal();
                m.decision_score_supported.store(engine.decision_score_supported(), Ordering::Release);
                m.penalties_applied.store(penalties.is_ok(), Ordering::Release);
                m.constraints_applied.store(engine.validate_constraint().is_ok(), Ordering::Release);
                snapshot(engine.as_ref(), &m);
                m.set_request_limit(engine.request_limit()); // before the server turns ready: no accepted request sees the window alone
                gb_engine::boot::mark("ready", None);
                m.heartbeat("idle", cfg.heartbeat_stale);
                m.transition(State::Loading, State::Ready); // not if a drain began while the weights loaded
                let mut exit = run(engine.as_mut(), &rx, &mut lp, &m, &cfg);
                if matches!(exit, Exit::Stopped) {
                    if let Err(e) = engine.quiesce() {
                        // A fatal exit like any other, and it must reach the leak below: this used to `return` from here, which dropped
                        // the engine (its device buffers, its graphs, the communicator) while the group's abort thread was still inside
                        // the communicator, the one fatal path of a lost group that freed the device state before the process ended.
                        exit = Exit::Fatal(format!("engine quiescence failed: {e}"));
                    }
                }
                if cfg.leak_engine_on_fatal && matches!(exit, Exit::Fatal(_)) {
                    // The engine is not dropped on the way out: `die` below fails every request by name and ends the process, and a
                    // destructor that frees device memory can block on a device that is stuck (a tensor-parallel rank in a collective
                    // with a lost peer: the clients would see no error for the whole progress-watchdog budget, and `die` never ran).
                    std::mem::forget(held);
                }
                exit
            }));
            let info = match outcome {
                Ok(Exit::Stopped) => return,
                Ok(Exit::Fatal(reason)) => FatalInfo { reason, panicked: false, boot_refused: false, exit: cfg.fatal_exit },
                Err(payload) if payload.is::<gb_engine::boot::Cancelled>() => {
                    eprintln!("rexl3 level=info event=boot_cancelled quiesced=true");
                    m.set_state(State::Draining);
                    return;
                }
                Err(payload) => match payload.downcast::<gb_engine::boot::Refused>() {
                    Ok(refused) => FatalInfo { reason: refused.0, panicked: false, boot_refused: true, exit: cfg.fatal_exit },
                    Err(payload) => FatalInfo {
                        reason: panic_message(payload.as_ref()),
                        panicked: true,
                        boot_refused: false,
                        exit: cfg.fatal_exit,
                    },
                },
            };
            die(&info, &rx, &mut lp, &m, &cfg);
        })
        .expect("spawn the engine thread");
    (
        EngineHandle {
            tx,
            metrics,
            tickets: Arc::new(AtomicU64::new(0)),
            queue_depth,
            request_timeout,
            write_stall,
            boot_cancel,
            decision_timeout,
        },
        th,
    )
}

#[cfg(test)]
mod last_progress_tests {
    use super::*;
    #[test]
    fn empty_busy_iterations_do_not_invent_progress_or_idle() {
        let m = Metrics::default();
        m.set_state(State::Ready);
        m.heartbeat("idle", Duration::from_millis(10));
        m.begin_work("decode", Duration::from_millis(10));
        std::thread::sleep(Duration::from_millis(25));
        for _ in 0..100 {
            m.begin_work("decode", Duration::from_millis(10));
        }
        assert!(m.wedged());
        assert!(!m.ready());
        m.heartbeat("decode", Duration::from_millis(10)); // actual successful engine progress
        assert!(!m.wedged());
    }
    #[test]
    fn legitimate_prefill_and_true_idle_have_distinct_allowances() {
        let m = Metrics::default();
        m.heartbeat("idle", Duration::from_millis(5));
        m.begin_work("prefill", Duration::from_millis(200));
        std::thread::sleep(Duration::from_millis(20));
        m.begin_work("prefill", Duration::from_millis(200));
        assert!(!m.wedged());
        assert!(m.heartbeat_age() >= Duration::from_millis(20));
        m.heartbeat("idle", Duration::from_millis(1));
        std::thread::sleep(Duration::from_millis(5));
        assert!(!m.wedged(), "sleeping with no engine work is legitimate idle");
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use gb_engine::{Event, Output, StepError};
    use gb_sched::{Admission, ModelMemory};
    use gb_spec::stats::SpecStats;

    /// A `ServeEngine` that admits the way the engine does today: `prompt + max_new` tokens reserved up front in a pool of
    /// `kv_tokens`. It exercises the admission hook. It does not decode.
    struct Pool {
        admission: Admission,
        /// Running sequences by id: their slot and the tokens they reserved.
        running: HashMap<u64, (usize, u64)>,
        next: u64,
        /// Prompt lengths in the order the engine admitted them.
        admitted: Vec<usize>,
        kv_tokens: u64,
    }

    impl Pool {
        fn new(kv_tokens: u64, slots: usize) -> Self {
            let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 0, activation_reserve: 0 };
            let admission = Admission::new(kv_tokens * 1024, 0, mm, slots).unwrap().with_kv_tokens(kv_tokens);
            Self { admission, running: HashMap::new(), next: 1, admitted: Vec::new(), kv_tokens }
        }

        /// A running sequence ends: its reservation returns to the pool.
        fn finish(&mut self, id: u64) {
            let (slot, _) = self.running.remove(&id).expect("a running sequence");
            self.admission.release(slot);
        }
    }

    impl ServeEngine for Pool {
        fn validate(&self, _req: &Request) -> Result<(), SubmitError> {
            Ok(())
        }
        fn would_admit(&self, req: &Request) -> Result<(), AdmitError> {
            self.admission.can_admit((req.prompt.len() + req.max_new) as u64).map(|_| ())
        }
        fn submit_deferred(&mut self, req: Request) -> Result<u64, SubmitError> {
            let tokens = (req.prompt.len() + req.max_new) as u64;
            let slot = self.admission.admit(tokens)?;
            let id = self.next;
            self.next += 1;
            self.running.insert(id, (slot, tokens));
            self.admitted.push(req.prompt.len());
            Ok(id)
        }
        fn kv_stats(&self) -> Option<(u64, u64)> {
            let reserved = self.running.values().map(|&(_, tokens)| tokens).sum();
            Some((reserved, self.kv_tokens))
        }
        fn busy(&self) -> bool {
            !self.running.is_empty()
        }
        fn step(&mut self) -> Result<bool, StepError> {
            Ok(false)
        }
        fn cancel(&mut self, id: u64) -> bool {
            if self.running.contains_key(&id) {
                self.finish(id);
                true
            } else {
                false
            }
        }
        fn abort_all(&mut self) -> usize {
            0
        }
        fn fail_active(&mut self, _why: &str) -> usize {
            0
        }
        fn active(&self) -> usize {
            self.running.len()
        }
        fn prefilling(&self) -> usize {
            0
        }
        fn take_events(&mut self) -> Vec<Event> {
            Vec::new()
        }
        fn take_failed(&mut self) -> Vec<(u64, String)> {
            Vec::new()
        }
        fn take_outputs(&mut self) -> Vec<Output> {
            Vec::new()
        }
        fn spec_stats(&self) -> SpecStats {
            SpecStats::default()
        }
    }

    fn request(prompt: usize, max_new: usize) -> Request {
        Request {
            prompt: vec![0; prompt],
            sampling: Sampling::default(),
            max_new,
            stop: Vec::new(),
            draft: false,
            images: Vec::new(),
            cache: false,
        }
    }

    fn queued(ticket: Ticket, prompt: usize, max_new: usize) -> Queued {
        let (events, _rx) = crate::flow::channel::<SeqMsg>();
        Queued {
            score: None,
            ticket,
            req: request(prompt, max_new),
            budget: None,
            constraint: None,
            penalties: None,
            uncapped: false,
            events,
            since: Instant::now(),
            deadline: Instant::now() + Duration::from_secs(3600),
        }
    }

    /// A 262,144-token pool with a 200,000-token request running, so 62,144 tokens are left. The queue holds a 128K-prompt
    /// head (132,096 tokens, blocked) and three short requests (2,560 tokens each, all fitting).
    fn blocked_head() -> (Pool, u64, Loop) {
        let mut pool = Pool::new(262_144, 8);
        let running = pool.submit_deferred(request(199_488, 512)).unwrap();
        let mut lp = Loop::default();
        lp.queue.push_back(queued(1, 131_072, 1_024));
        lp.queue.push_back(queued(2, 2_048, 512));
        lp.queue.push_back(queued(3, 2_048, 512));
        lp.queue.push_back(queued(4, 2_048, 512));
        (pool, running, lp)
    }

    fn tickets(lp: &Loop) -> Vec<Ticket> {
        lp.queue.iter().map(|q| q.ticket).collect()
    }

    #[test]
    fn a_cancel_run_counts_each_live_ticket_once_and_stops_at_drain() {
        let mut pool = Pool::new(4096, 1);
        let mut lp = Loop::default();
        let m = Metrics::default();
        lp.queue.push_back(queued(1, 10, 1));
        admit(&mut pool, &mut lp, &m, Backfill::default());
        let (out, mut reply) = oneshot::channel();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut score = queued(3, 1, 0);
        score.score = Some((ScoreRequest { prompt: vec![1], cache: false, all_rows: false }, None, out, deadline));
        lp.queue.extend([queued(2, 10, 1), score, queued(4, 10, 1), queued(5, 10, 1)]);

        let mut cmds: Vec<_> = (100..150).map(Cmd::Cancel).collect();
        cmds.extend([Cmd::Cancel(1), Cmd::Cancel(3), Cmd::Cancel(5), Cmd::Cancel(1), Cmd::Drain { deadline }, Cmd::Cancel(2)]);
        let mut cmds = cmds.into_iter();
        cancel_run(&mut pool, &mut lp, &m, 3, &mut cmds);

        assert!(matches!(cmds.next(), Some(Cmd::Drain { .. })));
        assert_eq!(tickets(&lp), [2, 4]);
        assert!(matches!(reply.try_recv(), Err(oneshot::error::TryRecvError::Closed)));
        assert!(!pool.busy());
        assert!(lp.admitted.is_empty() && lp.streams.is_empty());
        assert_eq!(m.cancelled.load(Ordering::Relaxed), 3);
        assert_eq!(m.decisions_cancelled.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn default_policy_holds_the_line_behind_a_blocked_128k_head() {
        let (mut pool, _running, mut lp) = blocked_head();
        let before = pool.admitted.len();
        admit(&mut pool, &mut lp, &Metrics::default(), Backfill::default());
        assert!(pool.admitted[before..].is_empty(), "no request overtook the head");
        assert_eq!(tickets(&lp), vec![1, 2, 3, 4]);
    }

    #[test]
    fn opt_in_backfill_passes_the_shorts_inside_its_window_and_holds_the_line_after_it() {
        let (mut pool, running, mut lp) = blocked_head();
        let policy = Backfill { max_wait_rounds: 2 };
        let before = pool.admitted.len();
        // round 1: the head is first seen blocked; the room it does not need takes the three shorts
        admit(&mut pool, &mut lp, &Metrics::default(), policy);
        assert_eq!(
            pool.admitted[before..].to_vec(),
            vec![2_048, 2_048, 2_048],
            "the shorts fit in the room the head does not need"
        );
        assert_eq!(tickets(&lp), vec![1], "the head waits");
        // round 2: still inside the window of 2 rounds
        lp.queue.push_back(queued(5, 2_048, 512));
        admit(&mut pool, &mut lp, &Metrics::default(), policy);
        assert_eq!(pool.admitted.len(), before + 4, "round 2 is inside the window");
        // round 3: the window has closed, so a short that fits waits behind the head
        lp.queue.push_back(queued(6, 2_048, 512));
        admit(&mut pool, &mut lp, &Metrics::default(), policy);
        assert_eq!(pool.admitted.len(), before + 4, "round 3: the window has closed");
        assert_eq!(tickets(&lp), vec![1, 6]);
        // the running request ends: the head fits, goes first, and the late short follows
        pool.finish(running);
        admit(&mut pool, &mut lp, &Metrics::default(), policy);
        assert_eq!(pool.admitted[before..].to_vec(), vec![2_048, 2_048, 2_048, 2_048, 131_072, 2_048]);
        assert!(lp.queue.is_empty());
    }

    #[test]
    fn the_reservation_refuses_an_overtaker_that_would_take_the_heads_room() {
        // 100,000 and 50,000 tokens run. The head (132,096) is blocked with 112,144 free, so a 40,000 request overtakes it.
        // Once the 50,000 ends, 122,144 are free: a second 100,000 request fits, but with the 40,000 overtaker running it would
        // leave the head short when the running work ends (40,000 + 100,000 + 132,096 > 262,144), so it waits.
        let mut pool = Pool::new(262_144, 8);
        let big = pool.submit_deferred(request(99_488, 512)).unwrap();
        let mid = pool.submit_deferred(request(49_488, 512)).unwrap();
        let before = pool.admitted.len();
        let mut lp = Loop::default();
        lp.queue.push_back(queued(1, 131_072, 1_024));
        lp.queue.push_back(queued(2, 39_488, 512));
        let policy = Backfill { max_wait_rounds: 9 };
        admit(&mut pool, &mut lp, &Metrics::default(), policy);
        assert_eq!(pool.admitted[before..].to_vec(), vec![39_488], "the overtaker fits past the blocked head");
        pool.finish(mid);
        lp.queue.push_back(queued(3, 99_488, 512));
        admit(&mut pool, &mut lp, &Metrics::default(), policy);
        assert_eq!(pool.admitted[before..].to_vec(), vec![39_488], "the 100,000 request fits, but it would take the head's room");
        assert_eq!(tickets(&lp), vec![1, 3]);
        // the big request ends: the head fits behind the overtaker and goes; the 100,000 request still waits for room
        pool.finish(big);
        admit(&mut pool, &mut lp, &Metrics::default(), policy);
        assert_eq!(pool.admitted[before..].to_vec(), vec![39_488, 131_072], "the head goes once its room is free");
        assert_eq!(tickets(&lp), vec![3]);
    }

    #[test]
    fn a_cancel_burst_closes_queued_and_admitted_replies_in_command_order() {
        use std::future::Future;
        use std::task::{Context, Wake, Waker};

        struct Notice(Ticket, Arc<Mutex<Vec<Ticket>>>);
        impl Wake for Notice {
            fn wake(self: Arc<Self>) {
                self.1.lock().unwrap().push(self.0);
            }
        }

        let mut pool = Pool::new(4096, 1);
        let mut lp = Loop::default();
        let deadline = Instant::now() + Duration::from_secs(60);
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut replies = Vec::new();
        for ticket in [1, 2, 3] {
            let (out, mut reply) = oneshot::channel();
            let waker = Waker::from(Arc::new(Notice(ticket, order.clone())));
            assert!(std::pin::Pin::new(&mut reply).poll(&mut Context::from_waker(&waker)).is_pending());
            replies.push(reply);
            if ticket == 2 {
                let id = pool.submit_deferred(request(1, 0)).unwrap();
                lp.admitted.insert(ticket, id);
                lp.scores.insert(id, ScoreStream { ticket, out, deadline, charged: 0 });
            } else {
                let mut q = queued(ticket, 1, 0);
                q.score = Some((ScoreRequest { prompt: vec![1], cache: false, all_rows: false }, None, out, deadline));
                lp.queue.push_back(q);
            }
        }
        lp.queue.extend((4..260).rev().map(|t| queued(t, 1, 1)));
        let mut cmds = vec![Cmd::Cancel(2), Cmd::Cancel(3), Cmd::Cancel(1)];
        cmds.extend((300..400).map(Cmd::Cancel));
        cmds.extend([Cmd::Drain { deadline }, Cmd::Cancel(5)]);
        let mut cmds = cmds.into_iter();
        cancel_run(&mut pool, &mut lp, &Metrics::default(), 3, &mut cmds);

        assert_eq!(*order.lock().unwrap(), [3, 2, 1]);
        assert!(matches!(cmds.next(), Some(Cmd::Drain { .. })));
        assert!(lp.queue.iter().map(|q| q.ticket).eq((4..260).rev()));
    }

    #[test]
    fn a_queue_that_all_fits_is_admitted_in_arrival_order_under_either_policy() {
        for policy in [Backfill::default(), Backfill { max_wait_rounds: 4 }] {
            let mut pool = Pool::new(262_144, 8);
            let mut lp = Loop::default();
            for (t, prompt) in [(1, 4_096), (2, 1_024), (3, 8_192)] {
                lp.queue.push_back(queued(t, prompt, 512));
            }
            admit(&mut pool, &mut lp, &Metrics::default(), policy);
            assert_eq!(pool.admitted, vec![4_096, 1_024, 8_192], "{policy:?}");
            assert!(lp.queue.is_empty());
        }
    }

    #[test]
    fn the_page_size_matches_the_kv_pool_page() {
        assert_eq!(gb_sched::pages::KV_PAGE_TOKENS, gb_model::kvtables::BLOCK_TOKENS);
    }
}

fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
    format!("the engine thread panicked: {}", msg.unwrap_or_else(|| "(no message)".into()))
}

type QueuedScore = (ScoreRequest, Option<DecisionScore>, oneshot::Sender<Result<Scored, SeqError>>, Instant);
struct Queued {
    score: Option<QueuedScore>,
    ticket: Ticket,
    req: Request,
    /// The request's reasoning budget, handed to the engine with it.
    budget: Option<gb_engine::ReasoningBudget>,
    /// The request's token rule, handed to the engine with it.
    constraint: Option<Box<dyn gb_engine::TokenConstraint>>,
    /// The request's sampling penalties, handed to the engine with it.
    penalties: Option<gb_engine::Penalties>,
    /// The request samples with no `top_k` cutoff ([`GenRequest::uncapped`]), handed to the engine with it.
    uncapped: bool,
    events: StreamSender<SeqMsg>,
    since: Instant,
    deadline: Instant,
}

impl Queued {
    fn closed(&self) -> bool {
        self.score.as_ref().map_or_else(|| self.events.is_closed(), |s| s.2.is_closed())
    }
    fn fail(self, e: SeqError) {
        if let Some((_, _, out, _)) = self.score {
            let _ = out.send(Err(e));
        } else {
            let _ = self.events.send(SeqMsg::Done(DoneInfo::failed(e)));
        }
    }
}
struct ScoreStream {
    ticket: Ticket,
    out: oneshot::Sender<Result<Scored, SeqError>>,
    deadline: Instant,
    /// Tokens this request reserved while it overtook a blocked head (0 otherwise): see `gb_sched::backfill::may_overtake`.
    charged: u64,
}
struct Stream {
    ticket: Ticket,
    tx: StreamSender<SeqMsg>,
    deadline: Instant,
    /// Tokens this request reserved while it overtook a blocked head (0 otherwise): see `gb_sched::backfill::may_overtake`.
    charged: u64,
}

#[derive(Default)]
struct Loop {
    queue: VecDeque<Queued>,
    /// Admitted sequences by engine id.
    streams: HashMap<u64, Stream>,
    scores: HashMap<u64, ScoreStream>,
    /// Ticket to engine id, for the admitted ones.
    admitted: HashMap<Ticket, u64>,
    draining: Option<Instant>,
    /// Recoverable step errors in a row.
    consecutive: u32,
    /// Admission rounds so far: the clock the backfill window counts (`gb_sched::backfill`).
    round: u64,
    /// The queue's front request, as `RuntimeConfig::admission_backfill` tracks it.
    aging: HeadAging,
}

enum Exit {
    /// Shut down on request, or drained: not a failure.
    Stopped,
    Fatal(String),
}

fn run(engine: &mut dyn ServeEngine, rx: &Receiver<Cmd>, lp: &mut Loop, m: &Metrics, cfg: &RuntimeConfig) -> Exit {
    loop {
        // Idle: sleep until a command arrives or the next deadline (a queue timeout, the end of the drain) falls due. Busy: take
        // whatever is waiting and keep stepping.
        let mut cmds = Vec::new();
        if !engine.busy() {
            let wake = next_deadline(lp, cfg);
            let got = match wake {
                Some(at) => rx.recv_timeout(at.saturating_duration_since(Instant::now())),
                None => rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };
            match got {
                Ok(c) => cmds.push(c),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Exit::Stopped, // every sender is gone
            }
        }
        while let Ok(c) = rx.try_recv() {
            cmds.push(c);
        }
        let mut cmds = cmds.into_iter();
        while let Some(c) = cmds.next() {
            match c {
                Cmd::Shutdown => {
                    engine.abort_all();
                    fail_everything(lp, SeqError::new(FailKind::Shutdown, "the server is shutting down"));
                    return Exit::Stopped;
                }
                Cmd::Cancel(t) if batch_cancels(&lp.queue, t, cmds.as_slice()) => cancel_run(engine, lp, m, t, &mut cmds),
                Cmd::Cancel(t) => cancel(engine, lp, m, t),
                Cmd::Drain { deadline } => start_drain(lp, m, deadline),
                Cmd::Submit { ticket, deadline, req, events, ack } => {
                    enqueue(engine, lp, m, cfg, ticket, deadline, req, events, ack)
                }
                Cmd::Score { ticket, req, decision, out, ack, deadline } => {
                    enqueue_score(engine, lp, m, cfg, ticket, req, decision, out, ack, deadline)
                }
            }
        }
        reap_closed(engine, lp, m);
        expire_scores(engine, lp, m);
        expire_requests(engine, lp, m);
        expire_queue(lp, m, cfg);
        admit(engine, lp, m, cfg.admission_backfill);
        let request_deadline = lp.streams.values().map(|s| s.deadline).chain(lp.scores.values().map(|s| s.deadline)).min();
        let work_deadline = lp.draining.into_iter().chain(request_deadline).min();
        engine.set_slice_deadline(work_deadline);
        if lp.draining.is_some() && !engine.supports_slice_deadline() {
            engine.abort_all();
            fail_everything(lp, SeqError::new(FailKind::Shutdown, "this engine cannot bound draining work"));
            return Exit::Stopped;
        }
        if lp.draining.is_some_and(|d| Instant::now() >= d) {
            engine.abort_all();
            fail_everything(lp, SeqError::new(FailKind::Shutdown, "the server shut down before this reply was complete"));
            return Exit::Stopped;
        }
        if engine.busy() {
            // only a round that decoded proves the device is sound: a step that merely advanced a prefill does not clear the count
            let decoding = engine.active() > 0;
            let phase = if engine.prefilling() > 0 { "prefill" } else { "decode" };
            let budget = if engine.prefilling() > 0 { cfg.prefill_budget } else { cfg.heartbeat_stale };
            m.begin_work(phase, budget);
            let prefill = engine.prefilling() > 0;
            let step_at = Instant::now();
            let result = engine.step();
            if prefill {
                m.observability.prefill_slice.record(step_at.elapsed());
            }
            match result {
                Ok(progress) => {
                    if progress {
                        m.heartbeat(phase, budget);
                    }
                    if !progress && engine.busy() {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    if decoding {
                        lp.consecutive = 0;
                        if m.transition(State::Degraded, State::Ready) {
                            eprintln!("rexl3 level=info event=recovered");
                        }
                    }
                }
                Err(e) if e.is_fatal() => {
                    m.step_errors.fetch_add(1, Ordering::Relaxed);
                    return Exit::Fatal(e.to_string());
                }
                Err(e) => {
                    m.step_errors.fetch_add(1, Ordering::Relaxed);
                    lp.consecutive += 1;
                    let n = engine.fail_active(&e.to_string());
                    eprintln!(
                        "rexl3 level=error event=step_failed failed_sequences={n} consecutive={} error=\"{e}\"",
                        lp.consecutive
                    );
                    if lp.consecutive >= cfg.exit_after {
                        return Exit::Fatal(format!("{} consecutive step errors, the last: {e}", lp.consecutive));
                    }
                    if lp.consecutive >= cfg.unready_after && m.transition(State::Ready, State::Degraded) {
                        eprintln!("rexl3 level=error event=degraded consecutive={}", lp.consecutive);
                    }
                }
            }
        }
        expire_scores(engine, lp, m);
        expire_requests(engine, lp, m);
        route(engine, lp, m);
        if !engine.busy() {
            m.heartbeat("idle", cfg.heartbeat_stale);
        }
        snapshot(engine, m);
        m.active.store(engine.active() as u64, Ordering::Relaxed);
        m.prefilling.store(engine.prefilling() as u64, Ordering::Relaxed);
        m.queued.store(lp.queue.len() as u64, Ordering::Relaxed);
        if let Ok(mut g) = m.spec.lock() {
            *g = engine.spec_stats();
        }
        if let Some(deadline) = lp.draining {
            if !engine.busy() && lp.queue.is_empty() {
                return Exit::Stopped;
            }
            if Instant::now() >= deadline {
                let n = engine.abort_all();
                eprintln!("rexl3 level=warn event=drain_deadline truncated={n}");
                fail_everything(lp, SeqError::new(FailKind::Shutdown, "the server shut down before this reply was complete"));
                return Exit::Stopped;
            }
        }
    }
}

fn snapshot(engine: &dyn ServeEngine, m: &Metrics) {
    let o = &m.observability;
    *o.capacity.lock().unwrap_or_else(|e| e.into_inner()) = engine.kv_stats();
    *o.admission_bytes.lock().unwrap_or_else(|e| e.into_inner()) = engine.admission_stats();
    *o.prefill.lock().unwrap_or_else(|e| e.into_inner()) = engine.prefill_stats();
    *m.prefix.lock().unwrap_or_else(|e| e.into_inner()) = engine.prefix_stats();
    *m.graphs.lock().unwrap_or_else(|e| e.into_inner()) = engine.graph_counters();
    *m.penalties.lock().unwrap_or_else(|e| e.into_inner()) = engine.penalty_stats();
    *o.snapshot_at.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
}

/// The next moment the loop must wake while idle.
fn next_deadline(lp: &Loop, cfg: &RuntimeConfig) -> Option<Instant> {
    let queue = lp.queue.front().map(|q| q.since + cfg.queue_timeout);
    queue
        .into_iter()
        .chain(lp.draining)
        .chain(lp.queue.iter().map(|q| q.deadline))
        .chain(lp.streams.values().map(|s| s.deadline))
        .chain(lp.scores.values().map(|s| s.deadline))
        .min()
}

#[allow(clippy::too_many_arguments)]
fn enqueue_score(
    engine: &dyn ServeEngine,
    lp: &mut Loop,
    m: &Metrics,
    cfg: &RuntimeConfig,
    ticket: Ticket,
    req: ScoreRequest,
    decision: Option<DecisionScore>,
    out: oneshot::Sender<Result<Scored, SeqError>>,
    ack: oneshot::Sender<Result<(), Refusal>>,
    deadline: Instant,
) {
    m.inbox.fetch_sub(1, Ordering::AcqRel);
    let refusal = if lp.draining.is_some() {
        Some(Refusal::ShuttingDown)
    } else if let Err(e) = match &decision {
        Some(d) => engine.decision_score_validate(&req, d),
        None => engine.score_validate(&req),
    } {
        Some(Refusal::Rejected(e))
    } else if lp.queue.len() >= cfg.queue_depth {
        m.queue_full.fetch_add(1, Ordering::Relaxed);
        Some(Refusal::QueueFull { depth: cfg.queue_depth })
    } else {
        None
    };
    if let Some(e) = refusal {
        m.rejected.fetch_add(1, Ordering::Relaxed);
        let _ = ack.send(Err(e));
        return;
    }
    if ack.is_closed() || out.is_closed() {
        m.decisions_cancelled.fetch_add(1, Ordering::Relaxed);
        return;
    }
    // The ordinary FIFO holds BOTH job kinds; this inert container is never validated/submitted as generation.
    let placeholder = Request {
        prompt: vec![],
        sampling: Default::default(),
        max_new: 0,
        stop: vec![],
        draft: false,
        images: vec![],
        cache: false,
    };
    let (events, _rx) = crate::flow::channel();
    lp.queue.push_back(Queued {
        ticket,
        req: placeholder,
        budget: None,
        constraint: None,
        penalties: None,
        uncapped: false,
        events,
        since: Instant::now(),
        deadline,
        score: Some((req, decision, out, deadline)),
    });
    let _ = ack.send(Ok(()));
}
fn expire_scores(engine: &mut dyn ServeEngine, lp: &mut Loop, m: &Metrics) {
    let now = Instant::now();
    let mut keep = VecDeque::new();
    for q in lp.queue.drain(..) {
        if q.score.as_ref().is_some_and(|s| now >= s.3) {
            m.decisions_cancelled.fetch_add(1, Ordering::Relaxed);
            q.fail(SeqError::new(FailKind::RequestTimeout, "decision request deadline exceeded"));
        } else {
            keep.push_back(q);
        }
    }
    lp.queue = keep;
    let ids: Vec<u64> = lp.scores.iter().filter(|(_, s)| now >= s.deadline).map(|(id, _)| *id).collect();
    for id in ids {
        let s = lp.scores.remove(&id).unwrap();
        lp.admitted.remove(&s.ticket);
        engine.cancel(id);
        m.decisions_cancelled.fetch_add(1, Ordering::Relaxed);
        let _ = s.out.send(Err(SeqError::new(FailKind::RequestTimeout, "decision request deadline exceeded")));
    }
}

#[allow(clippy::too_many_arguments)]
fn enqueue(
    engine: &dyn ServeEngine,
    lp: &mut Loop,
    m: &Metrics,
    cfg: &RuntimeConfig,
    ticket: Ticket,
    deadline: Instant,
    req: GenRequest,
    events: StreamSender<SeqMsg>,
    ack: oneshot::Sender<Result<(), Refusal>>,
) {
    m.inbox.fetch_sub(1, Ordering::AcqRel);
    let refuse = |ack: oneshot::Sender<Result<(), Refusal>>, why: Refusal| {
        m.rejected.fetch_add(1, Ordering::Relaxed);
        let _ = ack.send(Err(why));
    };
    if events.is_closed() || ack.is_closed() {
        m.cancelled.fetch_add(1, Ordering::Relaxed);
        let _ = ack.send(Err(Refusal::EngineDown("the reply consumer disconnected".into())));
        return;
    }
    if Instant::now() >= deadline {
        events.fail(SeqError::new(FailKind::RequestTimeout, "the request deadline expired before admission"));
        if !events.has_failure_hook() {
            m.request_timeouts.fetch_add(1, Ordering::Relaxed);
        }
        return refuse(ack, Refusal::RequestTimeout);
    }
    if lp.draining.is_some() {
        return refuse(ack, Refusal::ShuttingDown);
    }
    let req_budget = req.reasoning_budget;
    let constraint = req.constraint.take();
    let penalties = req.penalties;
    let uncapped = req.uncapped;
    let req = Request {
        prompt: req.prompt,
        sampling: req.sampling,
        max_new: req.max_new,
        stop: req.stop,
        draft: req.draft,
        images: req.images,
        cache: req.cache,
    };
    let budget = req_budget;
    if let Err(e) = engine.validate(&req) {
        return refuse(ack, Refusal::Rejected(e));
    }
    // penalties this engine cannot apply exactly are refused now, by field name, not after the request waited for a slot
    if let Some(e) = penalties.as_ref().and_then(|p| engine.validate_penalties(p).err()) {
        return refuse(ack, Refusal::Rejected(e));
    }
    // and so is a reply held to a format on an engine that cannot choose among all the allowed tokens
    if let Some(e) = constraint.as_ref().and_then(|_| engine.validate_constraint().err()) {
        return refuse(ack, Refusal::Rejected(e));
    }
    // and a request for no top_k cutoff on an engine that cannot serve it exactly (where the cutoff could change a token)
    if uncapped && constraint.is_none() && gb_sampling::uncapped::applies(&req.sampling) {
        if let Err(e) = engine.validate_uncapped() {
            return refuse(ack, Refusal::Rejected(e));
        }
    }
    // a request whose prefill cannot finish before its deadline, even at the backend's optimistic rate and from the longest cached prefix, is
    // refused now instead of holding a slot and the pool for the whole deadline and failing at its end (an engine that states no bound: never)
    if let Some(floor) = engine.prefill_floor(&req) {
        let left = deadline.saturating_duration_since(Instant::now());
        if floor > left {
            m.deadline_refusals.fetch_add(1, Ordering::Relaxed);
            return refuse(ack, Refusal::DeadlineTooShort { floor, left });
        }
    }
    if lp.queue.len() >= cfg.queue_depth {
        m.queue_full.fetch_add(1, Ordering::Relaxed);
        return refuse(ack, Refusal::QueueFull { depth: cfg.queue_depth });
    }
    lp.queue.push_back(Queued {
        ticket,
        req,
        budget,
        constraint,
        penalties,
        uncapped,
        events,
        since: Instant::now(),
        deadline,
        score: None,
    });
    let _ = ack.send(Ok(()));
}

/// What admitting a queued request would answer now, without reserving anything: a score or a generation request.
fn fits(engine: &dyn ServeEngine, q: &Queued) -> Result<(), AdmitError> {
    q.score.as_ref().map_or_else(|| engine.would_admit(&q.req), |s| engine.score_would_admit(&s.0))
}

/// What a queued request reserves from the KV pool, in tokens: a score its prompt, a generation its whole budget.
fn needs(q: &Queued) -> u64 {
    match &q.score {
        Some((req, _, _, _)) => req.prompt.len() as u64,
        None => (q.req.prompt.len() + q.req.max_new) as u64,
    }
}

/// The tokens the requests admitted past a blocked head still hold. Each leaves the count when its stream ends.
fn overtaken_tokens(lp: &Loop) -> u64 {
    lp.streams.values().map(|s| s.charged).chain(lp.scores.values().map(|s| s.charged)).sum()
}

/// Move requests from the queue into the engine while they fit, the front first. By default this is strict: a request that does
/// not fit yet holds the line, and a later, smaller one never overtakes it. With `policy` set, a later request that fits may
/// overtake a blocked front for as long as the front has waited `policy.max_wait_rounds` rounds, and only into the room the front
/// does not need (`gb_sched::backfill`).
fn admit(engine: &mut dyn ServeEngine, lp: &mut Loop, m: &Metrics, policy: Backfill) {
    lp.round += 1;
    loop {
        let Some(front) = lp.queue.front() else { return };
        let head = front.ticket;
        let head_fits = match fits(&*engine, front) {
            Ok(()) => true,
            // the head waits for a running sequence to give its KV memory back; each pass that defers it for that is counted
            Err(AdmitError::NoMemory { .. }) if engine.busy() => {
                m.observability.kv_waits.fetch_add(1, Ordering::Relaxed);
                false
            }
            Err(AdmitError::NoSlot) if engine.busy() => false, // wait for a running sequence to finish
            Err(e) => {
                // idle and still no room (or an error `validate` should have caught): waiting cannot help
                let q = lp.queue.pop_front().unwrap();
                m.rejected.fetch_add(1, Ordering::Relaxed);
                q.fail(SeqError::new(FailKind::Engine, format!("no capacity for this request: {e:?}")));
                continue;
            }
        };
        let queued = lp.queue.len();
        // The room the head does not need is what overtakers may take (`may_overtake`), counted against the tokens the
        // overtakers already run with. Without a capacity to reserve against, nothing overtakes.
        let capacity = engine.kv_stats().map(|(_, total)| total);
        let head_need = needs(&lp.queue[0]);
        let charged = overtaken_tokens(lp);
        let Some(at) = backfill::pick(policy, &mut lp.aging, head, lp.round, queued, head_fits, |i| {
            let q = &lp.queue[i];
            fits(&*engine, q).is_ok() && capacity.is_some_and(|c| may_overtake(c, head_need, charged, needs(q)))
        }) else {
            return;
        };
        let q = lp.queue.remove(at).expect("pick returns a queued position");
        let charged_now = if at > 0 { needs(&q) } else { 0 };
        if let Some((req, decision, out, deadline)) = q.score {
            let plen = req.prompt.len() as u64;
            let submitted = match decision {
                Some(d) => engine.decision_score_submit(req, d),
                None => engine.score_submit(req),
            };
            match submitted {
                Ok(id) => {
                    m.decisions_admitted.fetch_add(1, Ordering::Relaxed);
                    m.decision_prompt_tokens.fetch_add(plen, Ordering::Relaxed);
                    lp.admitted.insert(q.ticket, id);
                    lp.scores.insert(id, ScoreStream { ticket: q.ticket, out, deadline, charged: charged_now });
                }
                Err(e) => {
                    m.rejected.fetch_add(1, Ordering::Relaxed);
                    let _ = out.send(Err(SeqError::new(FailKind::Engine, e.to_string())));
                }
            }
            continue;
        }
        let plen = q.req.prompt.len() as u64;
        match engine.submit_deferred_with_rules(q.req, q.budget, q.constraint, q.penalties, q.uncapped) {
            Ok(id) => {
                m.observability.queue.record(q.since.elapsed());
                m.requests.fetch_add(1, Ordering::Relaxed);
                m.prompt_tokens.fetch_add(plen, Ordering::Relaxed);
                lp.admitted.insert(q.ticket, id);
                lp.streams.insert(id, Stream { ticket: q.ticket, tx: q.events, deadline: q.deadline, charged: charged_now });
            }
            Err(e) => {
                m.rejected.fetch_add(1, Ordering::Relaxed);
                let _ = q.events.send(SeqMsg::Done(DoneInfo::failed(SeqError::new(FailKind::Engine, e.to_string()))));
            }
        }
    }
}

/// Answer the requests that have waited past `--queue-timeout` (the queue is in arrival order, so the oldest is in front).
fn expire_requests(engine: &mut dyn ServeEngine, lp: &mut Loop, m: &Metrics) {
    let now = Instant::now();
    lp.queue.retain(|q| {
        if now < q.deadline {
            return true;
        }
        q.events.fail(SeqError::new(FailKind::RequestTimeout, "the request deadline expired while queued"));
        if !q.events.has_failure_hook() {
            m.request_timeouts.fetch_add(1, Ordering::Relaxed);
        }
        false
    });
    let expired: Vec<_> = lp.streams.iter().filter(|(_, s)| now >= s.deadline).map(|(&id, _)| id).collect();
    for id in expired {
        let s = lp.streams.remove(&id).unwrap();
        lp.admitted.remove(&s.ticket);
        s.tx.fail(SeqError::new(FailKind::RequestTimeout, "the request deadline expired"));
        engine.cancel(id);
        if !s.tx.has_failure_hook() {
            m.request_timeouts.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn expire_queue(lp: &mut Loop, m: &Metrics, cfg: &RuntimeConfig) {
    while lp.queue.front().is_some_and(|q| q.since.elapsed() >= cfg.queue_timeout) {
        let q = lp.queue.pop_front().unwrap();
        m.rejected.fetch_add(1, Ordering::Relaxed);
        m.queue_timeouts.fetch_add(1, Ordering::Relaxed);
        q.fail(SeqError::new(
            FailKind::QueueTimeout,
            format!("the request waited {}s for a free slot", cfg.queue_timeout.as_secs()),
        ));
    }
}

// Small queues and short runs are cheaper to scan. A head removal is already constant time.
fn batch_cancels(queue: &VecDeque<Queued>, first: Ticket, rest: &[Cmd]) -> bool {
    const MIN_BATCH: usize = 32;
    queue.len() >= 128
        && rest.len() >= MIN_BATCH - 1
        && queue[0].ticket != first
        && rest[..MIN_BATCH - 1].iter().all(|c| matches!(c, Cmd::Cancel(_)))
}

/// Put queued cancellations at the front in command order, followed by survivors in FIFO order.
/// Nothing is dropped yet: a queued sender must close at its turn, even between two engine cancellations.
/// Scratch is bounded by the queue, not by the number of stale or duplicate commands in the inbox.
fn order_cancellations(queue: &mut VecDeque<Queued>, first: Ticket, rest: &[Cmd]) {
    // Tickets can be submitted out of order. Sort only the compact index, never the requests.
    let mut positions: Vec<_> = queue.iter().enumerate().map(|(i, q)| (q.ticket, i)).collect();
    positions.sort_unstable();
    let mut dest = vec![usize::MAX; queue.len()];
    let mut next = 0;
    let adjacent = rest.iter().map_while(|cmd| match cmd {
        Cmd::Cancel(t) => Some(*t),
        _ => None,
    });
    for ticket in std::iter::once(first).chain(adjacent) {
        if let Ok(i) = positions.binary_search_by_key(&ticket, |&(t, _)| t) {
            let slot = &mut dest[positions[i].1];
            if *slot == usize::MAX {
                *slot = next;
                next += 1;
            }
        }
    }
    for slot in &mut dest {
        if *slot == usize::MAX {
            *slot = next;
            next += 1;
        }
    }
    // Each swap puts one request in its final position.
    for i in 0..dest.len() {
        while dest[i] != i {
            let j = dest[i];
            queue.swap(i, j);
            dest.swap(i, j);
        }
    }
}

fn cancel_run(engine: &mut dyn ServeEngine, lp: &mut Loop, m: &Metrics, first: Ticket, cmds: &mut std::vec::IntoIter<Cmd>) {
    order_cancellations(&mut lp.queue, first, cmds.as_slice());
    let mut ticket = first;
    loop {
        if lp.queue.front().is_some_and(|q| q.ticket == ticket) {
            cancel_queued(lp.queue.pop_front().unwrap(), m);
        } else {
            cancel_admitted(engine, lp, m, ticket);
        }
        let Some(&Cmd::Cancel(next)) = cmds.as_slice().first() else { break };
        ticket = next;
        cmds.next();
    }
}

fn cancel(engine: &mut dyn ServeEngine, lp: &mut Loop, m: &Metrics, ticket: Ticket) {
    if let Some(at) = lp.queue.iter().position(|q| q.ticket == ticket) {
        cancel_queued(lp.queue.remove(at).unwrap(), m);
    } else {
        cancel_admitted(engine, lp, m, ticket);
    }
}

fn cancel_queued(q: Queued, m: &Metrics) {
    if q.score.is_some() {
        m.decisions_cancelled.fetch_add(1, Ordering::Relaxed);
    }
    m.cancelled.fetch_add(1, Ordering::Relaxed);
}

fn cancel_admitted(engine: &mut dyn ServeEngine, lp: &mut Loop, m: &Metrics, ticket: Ticket) {
    if let Some(id) = lp.admitted.remove(&ticket) {
        if lp.scores.remove(&id).is_some() {
            m.decisions_cancelled.fetch_add(1, Ordering::Relaxed);
        }
        if engine.cancel(id) {
            m.cancelled.fetch_add(1, Ordering::Relaxed);
            route(engine, lp, m);
        }
        lp.streams.remove(&id);
    }
}

/// Drop requests whose reply nobody is listening for any more. The handlers' `CancelGuard` and the sender-closed checks in their tasks
/// are the fast paths; this is the net under them.
fn reap_closed(engine: &mut dyn ServeEngine, lp: &mut Loop, m: &Metrics) {
    let before = lp.queue.len();
    lp.queue.retain(|q| {
        if q.closed() && q.score.is_some() {
            m.decisions_cancelled.fetch_add(1, Ordering::Relaxed);
        }
        !q.closed()
    });
    let score_gone: Vec<Ticket> = lp.scores.values().filter(|s| s.out.is_closed()).map(|s| s.ticket).collect();
    for t in score_gone {
        cancel_admitted(engine, lp, m, t);
    }
    m.cancelled.fetch_add((before - lp.queue.len()) as u64, Ordering::Relaxed);
    let gone: Vec<(u64, Ticket)> = lp.streams.iter().filter(|(_, s)| s.tx.is_closed()).map(|(id, s)| (*id, s.ticket)).collect();
    for (id, ticket) in gone {
        lp.streams.remove(&id);
        lp.admitted.remove(&ticket);
        if engine.cancel(id) {
            m.cancelled.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn start_drain(lp: &mut Loop, m: &Metrics, deadline: Instant) {
    if lp.draining.is_some() {
        return;
    }
    lp.draining = Some(deadline);
    for from in [State::Ready, State::Degraded, State::Loading] {
        m.transition(from, State::Draining);
    }
    let n = lp.queue.len();
    for q in lp.queue.drain(..) {
        m.rejected.fetch_add(1, Ordering::Relaxed);
        q.fail(SeqError::new(FailKind::Shutdown, "the server is shutting down"));
    }
    eprintln!("rexl3 level=info event=draining queued_refused={n} running={}", lp.streams.len());
}

/// Answer everything still waiting or running with `why` (the engine's own state is the caller's business).
fn fail_everything(lp: &mut Loop, why: SeqError) {
    for q in lp.queue.drain(..) {
        q.fail(why.clone());
    }
    for (_, s) in lp.streams.drain() {
        let _ = s.tx.send(SeqMsg::Done(DoneInfo::failed(why.clone())));
    }
    for (_, s) in lp.scores.drain() {
        let _ = s.out.send(Err(why.clone()));
    }
    lp.admitted.clear();
}

/// The engine cannot go on: refuse everything, answer every request with an error, and hand over to `on_fatal`.
fn die(info: &FatalInfo, rx: &Receiver<Cmd>, lp: &mut Loop, m: &Metrics, cfg: &RuntimeConfig) {
    m.set_state(State::Failed);
    eprintln!(
        "rexl3 level=fatal event=engine_failed panicked={} boot_refused={} reason=\"{}\"",
        info.panicked, info.boot_refused, info.reason
    );
    let why = SeqError::new(FailKind::EngineDown, format!("the engine failed: {}", info.reason));
    let watch: Vec<StreamSender<SeqMsg>> =
        lp.streams.values().map(|s| s.tx.clone()).chain(lp.queue.iter().map(|q| q.events.clone())).collect();
    fail_everything(lp, why.clone());
    // submits that arrived meanwhile
    while let Ok(c) = rx.try_recv() {
        if let Cmd::Submit { ack, .. } | Cmd::Score { ack, .. } = c {
            m.inbox.fetch_sub(1, Ordering::AcqRel);
            m.rejected.fetch_add(1, Ordering::Relaxed);
            let _ = ack.send(Err(Refusal::EngineDown(info.reason.clone())));
        }
    }
    // Give the HTTP side a moment to write the errors out before `on_fatal` (which normally ends the process): a reply's task drops
    // its receiver once it has seen the end of the stream, and the socket write follows within a few milliseconds.
    let t0 = Instant::now();
    while !watch.iter().all(|t| t.is_closed()) && t0.elapsed() < Duration::from_millis(1500) {
        std::thread::sleep(Duration::from_millis(10));
    }
    if !watch.is_empty() {
        std::thread::sleep(Duration::from_millis(150));
    }
    (cfg.on_fatal)(info);
}

/// Send new tokens to their streams, finish the ones that ended, cancel the ones whose client left.
fn route(engine: &mut dyn ServeEngine, lp: &mut Loop, m: &Metrics) {
    let mut gone = Vec::new();
    for ev in engine.take_events() {
        m.completion_tokens.fetch_add(ev.tokens.len() as u64, Ordering::Relaxed);
        if !ev.tokens.is_empty() {
            m.observability.token_batches.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(s) = lp.streams.get(&ev.id) {
            if !ev.tokens.is_empty() && s.tx.send(SeqMsg::Tokens(ev.tokens)).is_err() {
                gone.push(ev.id);
            }
        }
    }
    for id in gone.drain(..) {
        if let Some(s) = lp.streams.remove(&id) {
            lp.admitted.remove(&s.ticket);
            engine.cancel(id);
            m.cancelled.fetch_add(1, Ordering::Relaxed);
            if !s.tx.has_failure_hook() {
                m.stream_failures.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    for (id, row) in engine.take_scores() {
        if let Some(s) = lp.scores.remove(&id) {
            lp.admitted.remove(&s.ticket);
            let cached = row.cached_tokens as u64;
            if s.out.send(Ok(row)).is_ok() {
                m.decisions_completed.fetch_add(1, Ordering::Relaxed);
                m.decisions_cached_tokens.fetch_add(cached, Ordering::Relaxed);
            } else {
                m.decisions_cancelled.fetch_add(1, Ordering::Relaxed);
                m.cancelled.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    for (id, reason) in engine.take_failed() {
        if let Some(s) = lp.scores.remove(&id) {
            lp.admitted.remove(&s.ticket);
            let _ = s.out.send(Err(SeqError::new(FailKind::Engine, reason.clone())));
        }
        m.failed_sequences.fetch_add(1, Ordering::Relaxed);
        if let Some(s) = lp.streams.remove(&id) {
            lp.admitted.remove(&s.ticket);
            let _ = s.tx.send(SeqMsg::Done(DoneInfo::failed(SeqError::new(FailKind::Engine, reason))));
        }
    }
    for o in engine.take_outputs() {
        m.drafted.fetch_add(o.drafted, Ordering::Relaxed);
        m.accepted.fetch_add(o.accepted, Ordering::Relaxed);
        m.rounds.fetch_add(o.rounds, Ordering::Relaxed);
        if let Some(s) = lp.streams.remove(&o.id) {
            let cancelled = o.finish == Some(gb_engine::FinishReason::Cancelled);
            if !cancelled {
                m.observability.completed.fetch_add(1, Ordering::Relaxed);
            }
            lp.admitted.remove(&s.ticket);
            let _ = s.tx.send(SeqMsg::Done(DoneInfo {
                finish: if cancelled { None } else { o.finish },
                error: None,
                rounds: o.rounds,
                drafted: o.drafted,
                accepted: o.accepted,
                cached_tokens: o.cached_tokens,
            }));
        }
    }
    for id in gone {
        if let Some(s) = lp.streams.remove(&id) {
            lp.admitted.remove(&s.ticket);
            if engine.cancel(id) {
                m.cancelled.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    // cancelling produced final events and outputs; nobody is listening for those, drop them
    let _ = engine.take_events();
    let _ = engine.take_outputs();
}

#[cfg(test)]
mod decision_runtime_tests {
    use super::*;
    use gb_engine::mock::{Fault, MockBackend};
    use gb_engine::score::{DecisionAttention, DecisionScore};
    use gb_engine::{Engine, EngineConfig, NoDrafts};
    use gb_sched::{Admission, CostModel, ModelMemory};

    fn engine() -> Engine<MockBackend> {
        Engine::new(
            MockBackend::new(256, 2, Fault::None),
            Admission::new(
                4096,
                0,
                ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1, state_bytes_per_slot: 0, activation_reserve: 0 },
                2,
            )
            .unwrap()
            .with_max_context(256),
            EngineConfig { max_rows: 64, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (64, 2.0)]), drafting: false },
            Box::new(|| Box::new(NoDrafts)),
        )
    }

    /// Drive a decision through `score_job` → `enqueue_score` → `admit` on a mock engine that reports the capability.
    #[tokio::test]
    async fn a_decision_score_runs_through_score_job_enqueue_and_admit() {
        let (handle, thread) = spawn_cfg(engine, RuntimeConfig::default());
        for _ in 0..2000 {
            if handle.metrics.state() == State::Ready {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(handle.metrics.state(), State::Ready, "the engine never became ready");
        assert!(handle.decision_score_supported());
        let prompt: Vec<u32> = (0..7u32).map(|i| (i * 19 + 3) % 256).collect();
        let decision =
            DecisionScore { attention: DecisionAttention::Packed { layout: vec![3, 2, 2] }, readout_positions: vec![4, 6] };
        let (_guard, rx) = handle
            .decision_score_with_timeout(
                ScoreRequest { prompt, cache: false, all_rows: false },
                decision,
                Duration::from_secs(30),
            )
            .await
            .expect("score_job queued the decision");
        let scored = tokio::time::timeout(Duration::from_secs(30), rx)
            .await
            .expect("the admitted decision finished")
            .expect("the score channel stayed open")
            .expect("the decision succeeded");
        assert_eq!(scored.decision_rows.len(), 2);
        assert_eq!(handle.metrics.decisions_admitted.load(Ordering::Relaxed), 1);
        handle.shutdown();
        thread.join().unwrap();
    }
}
