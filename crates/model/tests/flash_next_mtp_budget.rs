//! The planned MTP budget of a Flash-Next server (`qwen_flash_next::mtp_budget`), through the real engine and backend over a stand-in
//! runtime: with a round cost where the head's per-stream cost outweighs what a crowd's drafts bring, a lone stream still drafts and
//! lands its drafts, a round of several streams asks the head for nothing, and every reply equals the serial one without drafts. The
//! first-release budget over the same runtime does ask the head in those rounds, so the plan is what turns it off.

use gb_engine::harness::drafted_equals_serial;
use gb_engine::{BudgetPolicy, Drafter, Engine, EngineConfig, NoDrafts, Request};
use gb_model::error::ModelError;
use gb_model::families::qwen_flash_next::backend::{FlashNextBackend, FlashNextRuntime};
use gb_model::families::qwen_flash_next::mtp_budget::MtpCost;
use gb_model::forward::{Candidates, PrefillPath};
use gb_model::rows::RowBatch;
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};

/// Every candidate is 7 and the head proposes 7s, so every draft lands.
#[derive(Default)]
struct Sevens;

impl FlashNextRuntime for Sevens {
    fn vocab_size(&self) -> usize {
        42
    }
    fn has_mtp(&self) -> bool {
        true
    }
    fn begin_slot(&mut self, _: usize) -> Result<(), ModelError> {
        Ok(())
    }
    fn end_slot(&mut self, _: usize) {}
    fn prefill_chunk(&mut self, _: &RowBatch, _: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        Ok(want.map(|count| Candidates { rows: 1, count, ids: vec![7; count], vals: vec![1.0; count] }))
    }
    fn mtp_after_prefill(&mut self, _: usize, _: usize, _: &[u32], _: Option<u32>, _: PrefillPath) -> Result<(), ModelError> {
        Ok(())
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        Ok(Candidates { rows: b.rows, count, ids: vec![7; b.rows * count], vals: vec![1.0; b.rows * count] })
    }
    fn commit(&mut self, _: usize, _: usize) {}
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn mtp_propose(&mut self, _: usize, _: &[u32], k: usize) -> Result<Vec<u32>, ModelError> {
        Ok(vec![7; k])
    }
}

/// One stream gains from drafting; two or more do not (each drafting stream adds 5 to 6 ms of head, a row past the streams 5 to 7 ms).
const CROWD_PAYS_NOTHING: MtpCost = MtpCost {
    verify: &[(1, 1, 16.0), (1, 4, 20.0), (1, 8, 26.0), (2, 2, 20.0), (2, 8, 60.0), (8, 8, 40.0), (8, 16, 90.0), (8, 64, 400.0)],
    draft_streams: &[(1, 2.0), (2, 12.0), (8, 48.0)],
    draft_rows: &[(1, 0.05), (64, 3.2)],
    default_policy: BudgetPolicy::Plan,
};

fn engine(drafting: bool, planned: bool) -> Engine<FlashNextBackend<Sevens>> {
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 65536,
        state_bytes_per_slot: 150 << 20,
        activation_reserve: 1 << 30,
    };
    let admission = Admission::new(64 << 30, 6 << 30, mm, 8).unwrap();
    let backend = FlashNextBackend::with_runtime(Sevens, 64, 6, true);
    let make: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(|| Box::new(NoDrafts));
    let e = Engine::new(
        backend,
        admission,
        EngineConfig {
            max_rows: 64,
            max_drafts: 7,
            cost: CostModel::from_table(vec![(1, 16.0), (8, 40.0), (64, 400.0)]),
            drafting,
        },
        make,
    );
    if planned {
        e.with_budget(BudgetPolicy::Plan, CROWD_PAYS_NOTHING.round_cost())
    } else {
        e
    }
}

fn requests(n: usize) -> Vec<Request> {
    (0..n)
        .map(|i| Request {
            sampling: Sampling { seed: 3 + i as u64, temperature: 0.0, ..Default::default() },
            prompt: vec![7; 24],
            max_new: 40,
            stop: vec![],
            draft: true,
            images: vec![],
            cache: false,
        })
        .collect()
}

/// Head asks summed over rounds of two or more streams, and the number of such rounds.
fn crowded(planned: bool) -> (u64, u64) {
    let mut e = engine(true, planned);
    for r in requests(8) {
        e.submit(r).unwrap();
    }
    e.run().unwrap();
    let ph = &e.spec_stats().phases;
    (ph.draft_streams[1..].iter().sum(), ph.rounds[1..].iter().sum())
}

#[test]
fn the_planned_mtp_budget_drafts_a_lone_stream_and_no_stream_of_a_crowd() {
    let lone = drafted_equals_serial(&|d| engine(d, true), &requests(1)).unwrap();
    assert!(lone.drafted > 0 && lone.accepted > 0, "a lone stream keeps drafting: {lone:?}");
    let crowd = drafted_equals_serial(&|d| engine(d, true), &requests(8)).unwrap();
    assert_eq!(crowd.sequences, 8);
    let (asks, rounds) = crowded(true);
    assert!(rounds > 0, "the test needs rounds of several streams");
    assert_eq!(asks, 0, "no head ask in a round of several streams ({rounds} such rounds)");
    let (legacy_asks, _) = crowded(false);
    assert!(legacy_asks > 0, "the first-release budget asks the head in those rounds");
}
