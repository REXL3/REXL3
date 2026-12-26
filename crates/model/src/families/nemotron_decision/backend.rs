//! The engine backend of Nemotron Decision: a prefill-only model behind `gb_engine::Backend`.
//!
//! A decision read reaches a backend as a score request with a [`DecisionScore`] attached
//! (`Engine::decision_score_submit`): `decision_begin` hands the slot its attention geometry and readout rows, the one
//! `score_slice` that follows runs the complete prefill, and `take_decision_rows` returns the full-vocabulary logits
//! of the readout rows. There is no KV cache to keep, no slice to resume (a bidirectional read cannot be cut: every
//! row attends rows after it) and no token to generate, so everything else a backend is asked for is refused by name:
//! generation, causal last-row scoring, the teacher-forced readout, the prefix cache, full rows.
//!
//! [`DecisionBackend`] is generic over the forward's operations (`trunk::TrunkOps`), so the same backend drives the
//! device (`device::CudaOps`) and the CPU reference (`trunk::HostOps`), and the tests below run the real backend and
//! the real engine on the CPU.

use super::config::YarnRope;
use super::mask::{PackedMask, RowKeys};
use super::trunk::{self, Read, TrunkOps};
use super::yarn;
use gb_engine::score::{DecisionAttention, DecisionScore, ScoreStep};
use gb_engine::{
    Backend, BackendError, FreePages, FullRow, FullRows, GraphTelemetry, PrefixStore, RowAt, RowLimit, RowOutput, RowRequest,
    StepBudgetSource,
};
use std::collections::BTreeMap;

const NO_GENERATION: &str =
    "nemotron_decision: this checkpoint answers decisions in one prefill and generates no text; use /v1/decisions";
const NO_ROWS: &str = "nemotron_decision: a decision read returns only its readout rows";
const NO_PREFIX: &str =
    "nemotron_decision: a bidirectional read has no prefix state to reuse (every row attends the rows after it)";
const WHOLE_READS: &str = "nemotron_decision: a bidirectional read is one complete prefill and cannot be sliced";

/// The most rows one decision read may take.
///
/// A GB10 run of this PR's 6.0-bit pack measured one read at 7,534 tokens in 40 s and at 32,223 tokens
/// in 715 s. Time grows with the square of the length: 4.3 times the tokens took 17.8 times as long.
/// The quadratic fit of those two points puts the default `--prefill-budget` of 1,800 s at about
/// 51,000 tokens. A read is one slice, so the server cannot report progress or stop it early; when
/// it outlasts the budget the client gets a 504, and the progress watchdog then ends the process.
///
/// 32,768 is the power-of-two cap with a clear margin below that break-even. The same fit puts a
/// 32,768-token read near 740 s, well inside the default 1,800 s budget. `--prefill-budget` is a
/// server runtime flag and is not on `ServeOptions`, so the cap is this documented constant for the
/// default budget rather than a value derived from the configured budget. The model's
/// `max_position_embeddings` and 131,072-token window stay unchanged; only one decision read is
/// capped. A faster attention kernel can raise this cap. Serving the full 131,072 window needs that
/// kernel.
pub const DECISION_READ_ROW_CAP: usize = 32_768;

/// The rows one decision read may take: the window this server was started for, capped at
/// [`DECISION_READ_ROW_CAP`].
pub fn decision_read_rows(window_tokens: usize) -> usize {
    window_tokens.min(DECISION_READ_ROW_CAP)
}

/// The positions, key ranges and readout rows of one read, from the engine's description of it.
pub fn read_geometry(decision: &DecisionScore, rows: usize) -> Result<(Vec<i32>, RowKeys), String> {
    decision.validate(rows)?;
    match &decision.attention {
        DecisionAttention::FullBidirectional => Ok(((0..rows as i32).collect(), RowKeys::full(rows))),
        DecisionAttention::Packed { layout } => {
            let mask = PackedMask::new(layout.clone())?;
            if mask.len != rows || mask.readout_positions != decision.readout_positions {
                return Err("a packed decision layout does not describe its prompt".into());
            }
            Ok((mask.positions.iter().map(|&p| p as i32).collect(), mask.row_keys()))
        }
    }
}

pub struct DecisionBackend<O: TrunkOps> {
    ops: O,
    rope: YarnRope,
    /// The longest read the operations' buffers and tables hold.
    max_rows: usize,
    /// The reads admitted and not yet run, by slot.
    pending: BTreeMap<usize, DecisionScore>,
    /// The readout rows of the reads that ran, by slot, until the engine takes them.
    rows: BTreeMap<usize, Vec<Vec<f32>>>,
    error: Option<BackendError>,
    reads: u64,
}

impl<O: TrunkOps> DecisionBackend<O> {
    pub fn new(ops: O, rope: YarnRope, max_rows: usize) -> Self {
        Self { ops, rope, max_rows, pending: BTreeMap::new(), rows: BTreeMap::new(), error: None, reads: 0 }
    }

    pub fn ops(&self) -> &O {
        &self.ops
    }

    /// Reads run since the backend was built.
    pub fn reads(&self) -> u64 {
        self.reads
    }

    fn refuse(&mut self, why: &str) {
        if self.error.is_none() {
            self.error = Some(BackendError::retryable(why));
        }
    }

    fn run(&mut self, prompt: &[u32], decision: &DecisionScore) -> Result<Vec<Vec<f32>>, String> {
        if prompt.len() > self.max_rows {
            return Err(format!(
                "nemotron_decision: a read of {} tokens is longer than the {} this server was started for",
                prompt.len(),
                self.max_rows
            ));
        }
        let (positions, keys) = read_geometry(decision, prompt.len())?;
        let gains = yarn::query_gains(&self.rope, &positions);
        let read =
            Read { tokens: prompt, positions: &positions, gains: &gains, keys: &keys, readouts: &decision.readout_positions };
        let rows = trunk::forward(&mut self.ops, &read)?;
        if rows.len() != decision.readout_positions.len() {
            return Err(format!(
                "nemotron_decision: {} readout rows for {} readouts",
                rows.len(),
                decision.readout_positions.len()
            ));
        }
        Ok(rows)
    }
}

impl<O: TrunkOps> Backend for DecisionBackend<O> {
    fn set_prefill_row_limit(&mut self, _rows: Option<usize>) -> RowLimit {
        RowLimit::Unsupported(WHOLE_READS)
    }

    fn step_budget(&self) -> StepBudgetSource {
        StepBudgetSource::BORROWED_GB10_QWEN
    }

    fn score_supported(&self) -> bool {
        false
    }

    fn score_rows_supported(&self) -> bool {
        false
    }

    fn decision_score_supported(&self) -> bool {
        true
    }

    /// A read is one forward over buffers and rotary tables sized at boot, so their row count is the single-call cap,
    /// and never more than [`DECISION_READ_ROW_CAP`].
    fn decision_max_rows(&self) -> Option<usize> {
        Some(decision_read_rows(self.max_rows))
    }

    fn score_begin(&mut self, slot: usize, _all_rows: bool) {
        self.pending.remove(&slot);
        self.rows.remove(&slot);
    }

    fn decision_begin(&mut self, slot: usize, decision: &DecisionScore) {
        self.pending.insert(slot, decision.clone());
    }

    fn take_decision_rows(&mut self, slot: usize) -> Vec<Vec<f32>> {
        self.rows.remove(&slot).unwrap_or_default()
    }

    fn score_slice(&mut self, slot: usize, prompt: &[u32], done: usize, _cuts: &[usize]) -> Result<ScoreStep, BackendError> {
        let Some(decision) = self.pending.remove(&slot) else {
            // an ordinary score request: this model has no causal last row to score
            return Err(BackendError::retryable(NO_ROWS));
        };
        if done != 0 {
            return Err(BackendError::retryable(WHOLE_READS));
        }
        match self.run(prompt, &decision) {
            Ok(rows) => {
                self.reads += 1;
                // the engine's score carries one row of its own: the read's last readout
                let last = rows.last().cloned().unwrap_or_default();
                self.rows.insert(slot, rows);
                Ok(ScoreStep { done: prompt.len(), row: Some(last), captured: Vec::new() })
            }
            Err(message) if self.ops.poisoned() => Err(BackendError::fatal(message)),
            Err(message) => Err(BackendError::retryable(message)),
        }
    }

    fn vocab_size(&self) -> usize {
        self.ops.geometry().vocab
    }

    fn full_rows(&self) -> FullRows {
        FullRows::Unsupported(NO_ROWS)
    }

    fn full_row(&mut self, _at: RowAt) -> FullRow {
        FullRow::Unsupported(NO_ROWS)
    }

    fn watch_full_rows(&mut self, _slot: usize, _on: bool) {}

    fn take_error(&mut self) -> Option<BackendError> {
        self.error.take()
    }

    /// Generation is not served: the call records the refusal the engine fails the sequence with.
    fn prefill(&mut self, _slot: usize, _start: u64, _tokens: &[u32], _candidates: usize) -> RowOutput {
        self.refuse(NO_GENERATION);
        RowOutput { ids: Vec::new(), values: Vec::new() }
    }

    fn step(&mut self, reqs: &[RowRequest], _candidates: usize) -> Vec<Vec<RowOutput>> {
        self.refuse(NO_GENERATION);
        reqs.iter().map(|r| r.tokens.iter().map(|_| RowOutput { ids: Vec::new(), values: Vec::new() }).collect()).collect()
    }

    fn commit(&mut self, _slot: usize, _keep: usize) {}

    fn release(&mut self, slot: usize) {
        self.pending.remove(&slot);
        self.rows.remove(&slot);
    }

    fn graph_counters(&self) -> GraphTelemetry {
        GraphTelemetry::NoGraphs
    }

    fn prefix_store(&self) -> PrefixStore {
        PrefixStore::Off(NO_PREFIX)
    }

    fn prefix_free_pages(&self) -> FreePages {
        FreePages::NotReported(NO_PREFIX)
    }
}

#[cfg(test)]
mod tests {
    use super::super::trunk::tests::{run, tiny_geometry, tiny_ops, tiny_rope};
    use super::super::trunk::HostOps;
    use super::*;
    use gb_engine::score::ScoreRequest;
    use gb_engine::{Engine, EngineConfig, NoDrafts};
    use gb_sched::{Admission, CostModel, KvLayerClass, KvLayout, MemoryModel, MemoryProfile, ModelMemory, StepShape};

    struct TinyMemory;
    impl MemoryModel for TinyMemory {
        fn family(&self) -> &str {
            "nemotron_decision"
        }
        fn kv_layout(&self) -> KvLayout {
            KvLayout::new().with(KvLayerClass::gqa(1, 1, 64, 4))
        }
        fn recurrent_layers(&self) -> u64 {
            0
        }
        fn state_bytes_per_seq(&self) -> u64 {
            0
        }
        fn window_record_bytes_per_row(&self) -> u64 {
            0
        }
        fn scratch_bytes(&self, rows: u64) -> u64 {
            rows * 64
        }
        fn activation_reserve(&self) -> u64 {
            1 << 16
        }
        fn drafter_state_bytes_per_slot(&self) -> u64 {
            0
        }
        fn vision(&self) -> Option<gb_sched::VisionMemory> {
            None
        }
    }

    fn engine(seed: u64) -> Engine<DecisionBackend<HostOps>> {
        let backend = DecisionBackend::new(tiny_ops(seed, false), tiny_rope(), 64);
        let profile = MemoryProfile::new(&TinyMemory, StepShape { page_tokens: 256, window_rows: 8, scratch_rows: 64 }).unwrap();
        let admission = Admission::new(1 << 30, 0, ModelMemory::from_profile(&profile, 0, 0), 4).unwrap();
        Engine::new(
            backend,
            admission,
            EngineConfig { max_rows: 8, max_drafts: 0, cost: CostModel::from_table(vec![(1, 1.0), (8, 2.0)]), drafting: false },
            Box::new(|| Box::new(NoDrafts) as Box<dyn gb_engine::Drafter>),
        )
    }

    fn drive(e: &mut Engine<DecisionBackend<HostOps>>) {
        while e.busy() {
            e.step().unwrap();
        }
    }

    /// The whole prefill-only path on the CPU: the engine admits a decision read, the backend runs the forward once and
    /// the score carries exactly the readout rows a direct run of the forward gives.
    #[test]
    fn the_engine_serves_an_accurate_read_through_the_backend() {
        let mut e = engine(41);
        assert!(e.backend.decision_score_supported() && !e.score_supported() && !e.score_rows_supported());
        let prompt: Vec<u32> = vec![3, 17, 5, 40, 22, 9, 31];
        let id = e
            .decision_score_submit(
                ScoreRequest { prompt: prompt.clone(), cache: false, all_rows: false },
                DecisionScore::full(prompt.len()),
            )
            .unwrap();
        drive(&mut e);
        let scores = e.take_scores();
        let (_, s) = scores.iter().find(|(i, _)| *i == id).expect("the read finished");
        let positions: Vec<i32> = (0..prompt.len() as i32).collect();
        let want = run(&mut tiny_ops(41, false), &prompt, &positions, &RowKeys::full(prompt.len()), &[prompt.len() - 1]);
        assert_eq!(s.decision_rows, want);
        assert_eq!(s.logits_row, want[0], "the score's own row is the last readout");
        assert!(s.logits_rows.is_empty() && s.records.is_none() && s.cached_tokens == 0);
        assert_eq!(e.backend.reads(), 1, "one prefill, no decode step");
        assert!(e.take_events().is_empty() && e.take_outputs().is_empty(), "nothing was generated");
    }

    #[test]
    fn the_engine_serves_a_packed_read_with_one_row_per_question_in_order() {
        let mut e = engine(43);
        // a state of 5 tokens and questions of 3, 4 and 2 tokens
        let prompt: Vec<u32> = vec![3, 17, 5, 40, 22, 9, 31, 2, 44, 7, 12, 30, 6, 1];
        let layout = vec![5usize, 3, 4, 2];
        let mask = PackedMask::new(layout.clone()).unwrap();
        let decision =
            DecisionScore { attention: DecisionAttention::Packed { layout }, readout_positions: mask.readout_positions.clone() };
        let id =
            e.decision_score_submit(ScoreRequest { prompt: prompt.clone(), cache: false, all_rows: false }, decision).unwrap();
        drive(&mut e);
        let scores = e.take_scores();
        let s = &scores.iter().find(|(i, _)| *i == id).unwrap().1;
        assert_eq!(s.decision_rows.len(), 3);
        let positions: Vec<i32> = mask.positions.iter().map(|&p| p as i32).collect();
        assert_eq!(
            positions,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 5, 6, 7, 8, 5, 6],
            "every question's positions restart after the state"
        );
        let want = run(&mut tiny_ops(43, false), &prompt, &positions, &mask.row_keys(), &mask.readout_positions);
        assert_eq!(s.decision_rows, want);
        // each question alone behind the state gives the same row: the packed read isolates them
        for (i, (start, end)) in [(5usize, 8usize), (8, 12), (12, 14)].into_iter().enumerate() {
            let alone: Vec<u32> = prompt[..5].iter().chain(&prompt[start..end]).copied().collect();
            let m = PackedMask::new(vec![5, end - start]).unwrap();
            let d = DecisionScore {
                attention: DecisionAttention::Packed { layout: m.layout.clone() },
                readout_positions: m.readout_positions.clone(),
            };
            let id = e.decision_score_submit(ScoreRequest { prompt: alone, cache: false, all_rows: false }, d).unwrap();
            drive(&mut e);
            let scores = e.take_scores();
            assert_eq!(scores.iter().find(|(x, _)| *x == id).unwrap().1.decision_rows[0], want[i], "question {i}");
        }
    }

    #[test]
    fn several_reads_in_flight_keep_their_own_rows() {
        let mut e = engine(47);
        let prompts: Vec<Vec<u32>> = vec![vec![3, 17, 5], vec![40, 22, 9, 31, 2], vec![44, 7, 12, 30]];
        let ids: Vec<u64> = prompts
            .iter()
            .map(|p| {
                e.decision_score_submit(
                    ScoreRequest { prompt: p.clone(), cache: false, all_rows: false },
                    DecisionScore::full(p.len()),
                )
                .unwrap()
            })
            .collect();
        drive(&mut e);
        let scores = e.take_scores();
        for (id, p) in ids.iter().zip(&prompts) {
            let positions: Vec<i32> = (0..p.len() as i32).collect();
            let want = run(&mut tiny_ops(47, false), p, &positions, &RowKeys::full(p.len()), &[p.len() - 1]);
            assert_eq!(scores.iter().find(|(i, _)| i == id).unwrap().1.decision_rows, want);
        }
    }

    #[test]
    fn what_a_decision_model_cannot_do_is_refused_by_name() {
        let mut e = engine(53);
        // causal scoring and the teacher-forced readout: refused before anything is reserved
        let before = e.admission().available();
        assert!(e.score_submit(ScoreRequest { prompt: vec![1; 4], cache: false, all_rows: false }).is_err());
        assert!(e.score_submit(ScoreRequest { prompt: vec![1; 4], cache: false, all_rows: true }).is_err());
        assert_eq!(e.admission().available(), before);
        // a read longer than the server was started for is refused before a slot or KV is reserved, and the engine goes on
        assert_eq!(e.backend.decision_max_rows(), Some(64));
        let long = ScoreRequest { prompt: vec![1u32; 65], cache: false, all_rows: false };
        let err = e.decision_score_submit(long, DecisionScore::full(65)).unwrap_err();
        assert!(format!("{err}").contains("exceeds this backend's single-call prefill of 64 rows"), "{err}");
        assert_eq!(e.admission().available(), before, "the over-long read reserves nothing");
        assert!(!e.busy(), "the over-long read queues nothing");
        let full = ScoreRequest { prompt: vec![1u32; 64], cache: false, all_rows: false };
        e.decision_score_validate(&full, &DecisionScore::full(64)).unwrap();
        let ok = e
            .decision_score_submit(ScoreRequest { prompt: vec![1, 2, 3], cache: false, all_rows: false }, DecisionScore::full(3))
            .unwrap();
        drive(&mut e);
        assert!(e.take_scores().iter().any(|(i, _)| *i == ok));
        // the backend's own answers
        let b = &mut e.backend;
        assert_eq!(b.set_prefill_row_limit(Some(8)), RowLimit::Unsupported(WHOLE_READS));
        assert_eq!(b.full_rows(), FullRows::Unsupported(NO_ROWS));
        assert_eq!(b.prefix_store(), PrefixStore::Off(NO_PREFIX));
        assert_eq!(b.vocab_size(), tiny_geometry().vocab);
        // generation records a refusal the engine fails the sequence with
        let row = b.prefill(0, 0, &[1, 2], 4);
        assert!(row.values.is_empty());
        assert!(b.take_error().unwrap().message.contains("generates no text"));
        assert!(b.take_error().is_none());
        // a score slice with no decision attached, and a resumed one
        assert!(b.score_slice(0, &[1, 2], 0, &[]).err().unwrap().message.contains("readout rows"));
        b.decision_begin(0, &DecisionScore::full(2));
        assert!(b.score_slice(0, &[1, 2], 1, &[]).err().unwrap().message.contains("cannot be sliced"));
    }

    #[test]
    fn read_geometry_is_the_masks_positions_and_ranges() {
        let (positions, keys) = read_geometry(&DecisionScore::full(4), 4).unwrap();
        assert_eq!((positions, keys), (vec![0, 1, 2, 3], RowKeys::full(4)));
        let d = DecisionScore { attention: DecisionAttention::Packed { layout: vec![2, 2, 1] }, readout_positions: vec![3, 4] };
        let (positions, keys) = read_geometry(&d, 5).unwrap();
        assert_eq!(positions, vec![0, 1, 2, 3, 2]);
        assert_eq!((keys.shared, keys.tail_start, keys.tail_end), (2, vec![2, 2, 2, 2, 4], vec![2, 2, 4, 4, 5]));
        assert!(read_geometry(&d, 6).is_err());
        let bad = DecisionScore { attention: DecisionAttention::Packed { layout: vec![2, 2, 1] }, readout_positions: vec![2, 4] };
        assert!(read_geometry(&bad, 5).is_err());
    }
}

/// The per-read row cap: a longer read is refused before reservation, a read at the cap is admitted, and the
/// family's reported limit is the cap.
#[cfg(test)]
mod read_cap_tests {
    use super::super::trunk::tests::{tiny_ops, tiny_rope};
    use super::super::trunk::HostOps;
    use super::*;
    use gb_engine::score::ScoreRequest;
    use gb_engine::{Engine, EngineConfig, NoDrafts};
    use gb_sched::{Admission, CostModel, KvLayerClass, KvLayout, MemoryModel, MemoryProfile, ModelMemory, StepShape};

    struct TinyMemory;
    impl MemoryModel for TinyMemory {
        fn family(&self) -> &str {
            "nemotron_decision"
        }
        fn kv_layout(&self) -> KvLayout {
            KvLayout::new().with(KvLayerClass::gqa(1, 1, 64, 4))
        }
        fn recurrent_layers(&self) -> u64 {
            0
        }
        fn state_bytes_per_seq(&self) -> u64 {
            0
        }
        fn window_record_bytes_per_row(&self) -> u64 {
            0
        }
        fn scratch_bytes(&self, rows: u64) -> u64 {
            rows * 64
        }
        fn activation_reserve(&self) -> u64 {
            1 << 16
        }
        fn drafter_state_bytes_per_slot(&self) -> u64 {
            0
        }
        fn vision(&self) -> Option<gb_sched::VisionMemory> {
            None
        }
    }

    fn engine_with_window(max_rows: usize) -> Engine<DecisionBackend<HostOps>> {
        let backend = DecisionBackend::new(tiny_ops(59, false), tiny_rope(), max_rows);
        let profile = MemoryProfile::new(
            &TinyMemory,
            StepShape { page_tokens: 256, window_rows: 8, scratch_rows: DECISION_READ_ROW_CAP as u64 },
        )
        .unwrap();
        let admission = Admission::new(1 << 30, 0, ModelMemory::from_profile(&profile, 0, 0), 4)
            .unwrap()
            .with_max_context(max_rows as u64)
            .with_kv_tokens(max_rows as u64);
        Engine::new(
            backend,
            admission,
            EngineConfig { max_rows: 8, max_drafts: 0, cost: CostModel::from_table(vec![(1, 1.0), (8, 2.0)]), drafting: false },
            Box::new(|| Box::new(NoDrafts) as Box<dyn gb_engine::Drafter>),
        )
    }

    #[test]
    fn the_read_cap_is_the_power_of_two_below_the_budget_break_even() {
        assert_eq!(DECISION_READ_ROW_CAP, 32_768);
        assert_eq!(decision_read_rows(131_072), DECISION_READ_ROW_CAP);
        assert_eq!(decision_read_rows(DECISION_READ_ROW_CAP), DECISION_READ_ROW_CAP);
        assert_eq!(decision_read_rows(4_096), 4_096);
    }

    #[test]
    fn the_family_reports_the_read_cap_when_the_window_is_wider() {
        let e = engine_with_window(131_072);
        assert_eq!(e.backend.decision_max_rows(), Some(DECISION_READ_ROW_CAP));
    }

    #[test]
    fn a_read_just_over_the_cap_is_refused_before_reservation() {
        let mut e = engine_with_window(131_072);
        let before = e.admission().available();
        let over = DECISION_READ_ROW_CAP + 1;
        let err = e
            .decision_score_submit(
                ScoreRequest { prompt: vec![1u32; over], cache: false, all_rows: false },
                DecisionScore::full(over),
            )
            .unwrap_err();
        assert!(
            format!("{err}").contains(&format!("exceeds this backend's single-call prefill of {DECISION_READ_ROW_CAP} rows")),
            "{err}"
        );
        assert_eq!(e.admission().available(), before, "the over-cap read reserves nothing");
        assert!(!e.busy(), "the over-cap read queues nothing");
    }

    #[test]
    fn a_read_exactly_at_the_cap_is_accepted() {
        let e = engine_with_window(131_072);
        let at = ScoreRequest { prompt: vec![1u32; DECISION_READ_ROW_CAP], cache: false, all_rows: false };
        e.decision_score_validate(&at, &DecisionScore::full(DECISION_READ_ROW_CAP)).unwrap();
    }
}
