//! Constrained greedy decoding through the engine on the Flash-Next backend. A greedy request whose rule refuses the argmax must commit
//! the highest-logit ALLOWED token, not the lowest-id allowed token the rule falls back to, and an unconstrained greedy request must
//! keep the device argmax gather. The runtime is a host stand-in: every window and prefill answers from one candidate table.
use gb_engine::{Drafter, Engine, EngineConfig, NoDrafts, Request, TokenConstraint, Verdict};
use gb_model::error::ModelError;
use gb_model::families::qwen_flash_next::backend::{FlashNextBackend, FlashNextRuntime};
use gb_model::forward::{Candidates, PrefillPath};
use gb_model::rows::RowBatch;
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const VOCAB: usize = 42;

/// The candidate table every row sees, sorted by (value DESC, id ASC): token 0 is the argmax (logit 9.0), then token 2 (5.0), then
/// token 1 (4.0), then the rest, all below 3.0. Of the tokens {1, 2} the best is 2, and the lowest-id one is 1.
fn table(rows: usize, count: usize) -> Candidates {
    let order: Vec<usize> = [0, 2, 1].into_iter().chain(3..VOCAB).collect();
    let logit = |t: usize| match t {
        0 => 9.0,
        2 => 5.0,
        1 => 4.0,
        t => 3.0 - t as f32 * 0.01,
    };
    let mut ids = Vec::with_capacity(rows * count);
    let mut vals = Vec::with_capacity(rows * count);
    for _ in 0..rows {
        for &t in &order[..count] {
            ids.push(t as i32);
            vals.push(logit(t));
        }
    }
    Candidates { rows, count, ids, vals }
}

/// A runtime whose every answer comes from [`table`]. The device gather packs column 0 of each row, and every gather ask is counted.
struct TableRuntime {
    gathers: Arc<AtomicUsize>,
}

impl FlashNextRuntime for TableRuntime {
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn has_mtp(&self) -> bool {
        false
    }
    fn begin_slot(&mut self, _: usize) -> Result<(), ModelError> {
        Ok(())
    }
    fn end_slot(&mut self, _: usize) {}
    fn prefill_chunk(&mut self, _: &RowBatch, _: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        Ok(want.map(|count| table(1, count)))
    }
    fn mtp_after_prefill(&mut self, _: usize, _: usize, _: &[u32], _: Option<u32>, _: PrefillPath) -> Result<(), ModelError> {
        Ok(())
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        Ok(table(b.rows, count))
    }
    fn window_candidates_dv(&mut self, b: &RowBatch, count: usize) -> Result<Option<Candidates>, ModelError> {
        self.gathers.fetch_add(1, Ordering::SeqCst);
        let full = table(b.rows, count);
        Ok(Some(Candidates {
            rows: b.rows,
            count: 1,
            ids: full.ids.iter().step_by(count).copied().collect(),
            vals: full.vals.iter().step_by(count).copied().collect(),
        }))
    }
    fn commit(&mut self, _: usize, _: usize) {}
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn mtp_propose(&mut self, _: usize, _: &[u32], k: usize) -> Result<Vec<u32>, ModelError> {
        Ok(vec![0; k])
    }
}

/// The first token is forced to 5. After it, the argmax (token 0) is refused, tokens 1 and 2 are allowed, and the rule's own fallback
/// is the lowest-id allowed token, 1.
#[derive(Default)]
struct RefuseArgmax {
    committed: usize,
}

impl TokenConstraint for RefuseArgmax {
    fn verdict(&mut self, _path: &[u32], ids: &[u32]) -> Result<Verdict, String> {
        if self.committed == 0 {
            return Ok(Verdict::Forced(5));
        }
        Ok(Verdict::Allowed { keep: ids.iter().map(|&t| t == 1 || t == 2).collect(), otherwise: Some(1) })
    }
    fn commit(&mut self, _token: u32) -> Result<(), String> {
        self.committed += 1;
        Ok(())
    }
}

/// One greedy request of two tokens (no drafts) through a fresh engine. Returns the reply and how many device gathers ran.
fn run(constraint: Option<Box<dyn TokenConstraint>>) -> (Vec<u32>, usize) {
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 65536,
        state_bytes_per_slot: 150 << 20,
        activation_reserve: 1 << 30,
    };
    let admission = Admission::new(64 << 30, 6 << 30, mm, 8).unwrap();
    let gathers = Arc::new(AtomicUsize::new(0));
    let backend = FlashNextBackend::with_runtime(TableRuntime { gathers: gathers.clone() }, 64, 0, true);
    let make: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>);
    let cfg =
        EngineConfig { max_rows: 8, max_drafts: 7, cost: CostModel::from_table(vec![(1, 70.0), (8, 90.0)]), drafting: false };
    let mut e = Engine::new(backend, admission, cfg, make);
    let req = Request {
        prompt: vec![1, 2, 3],
        sampling: Sampling { temperature: 0.0, ..Sampling::default() },
        max_new: 2,
        stop: vec![],
        draft: false,
        images: vec![],
        cache: false,
    };
    e.submit_deferred_constrained(req, None, constraint).unwrap();
    e.run().unwrap();
    assert!(e.take_failed().is_empty(), "the sequence must not fail");
    let outs = e.take_outputs();
    assert_eq!(outs.len(), 1);
    (outs[0].tokens.clone(), gathers.load(Ordering::SeqCst))
}

#[test]
fn constrained_greedy_commits_the_highest_logit_allowed_token_not_the_lowest_id() {
    let (tokens, gathers) = run(Some(Box::new(RefuseArgmax::default())));
    assert_eq!(tokens, vec![5, 2], "the forced token, then the best allowed one (logit 5.0 beats token 1's 4.0)");
    assert_eq!(gathers, 0, "a constrained request must not take the device argmax gather");
}

#[test]
fn unconstrained_greedy_still_takes_the_device_gather_and_commits_the_argmax() {
    let (tokens, gathers) = run(None);
    assert_eq!(tokens, vec![0, 0], "the argmax at both steps");
    assert!(gathers > 0, "an unconstrained greedy request must keep the device gather");
}
