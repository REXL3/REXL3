//! The image-span contract of `Engine::validate`: an `ImageSpan` is accepted only with the length the backend lays out for its grid.
//! A backend without a span layout of its own (the trait's default: one position per encoder row) is held to exactly that, so a span of
//! any other length is refused. A backend that declares a longer span (DeepSeek-V4.1: IMAGE_START, a row separator after each row, and
//! IMAGE_END as well) is held to that one, and the encoder's row count is refused for it, as is a span one position short or long.

use gb_engine::mock::{Fault, MockBackend};
use gb_engine::{Backend, Drafter, Engine, EngineConfig, ImageSpan, NoDrafts, Request, RowOutput, RowRequest, SubmitError};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};
use std::any::Any;
use std::sync::Arc;

const VOCAB: usize = 512;
const SLOTS: usize = 4;

/// The required methods only: `image_span_tokens` keeps the trait's default, one position per encoder row.
struct Rows(MockBackend);

/// The same backend with DeepSeek-V4.1's declared span: `n_llm_h * (n_llm_w + 1) + 2`.
struct Dsv41(MockBackend);

impl Backend for Rows {
    gb_engine::plain_hooks!(
        set_prefill_row_limit,
        step_budget,
        graph_counters,
        take_error,
        prefix_store,
        prefix_free_pages,
        full_row
    );
    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.0.prefill(slot, start, tokens, candidates)
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.0.step(reqs, candidates)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.0.commit(slot, keep)
    }
    fn release(&mut self, slot: usize) {
        self.0.release(slot)
    }
}

impl Backend for Dsv41 {
    gb_engine::plain_hooks!(
        set_prefill_row_limit,
        step_budget,
        graph_counters,
        take_error,
        prefix_store,
        prefix_free_pages,
        full_row
    );
    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.0.prefill(slot, start, tokens, candidates)
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.0.step(reqs, candidates)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.0.commit(slot, keep)
    }
    fn release(&mut self, slot: usize) {
        self.0.release(slot)
    }
    fn image_span_tokens(&self, (h, w): (usize, usize)) -> usize {
        h * (w + 1) + 2
    }
}

fn engine<B: Backend>(backend: B) -> Engine<B> {
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 65536,
        state_bytes_per_slot: 150 << 20,
        activation_reserve: 1 << 30,
    };
    let admission = Admission::new(100 << 30, 6 << 30, mm, SLOTS).unwrap();
    let cfg =
        EngineConfig { max_rows: 64, max_drafts: 7, cost: CostModel::from_table(vec![(1, 70.0), (64, 80.0)]), drafting: false };
    let make: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>);
    Engine::new(backend, admission, cfg, make)
}

/// A prompt of `len` text tokens (the ids are never read by `validate`, only the spans' geometry), with `images` in it.
fn request(len: usize, images: Vec<ImageSpan>) -> Request {
    Request {
        prompt: vec![1; len],
        sampling: Sampling::default(),
        max_new: 4,
        stop: Vec::new(),
        draft: false,
        images,
        cache: false,
    }
}

/// An image span of `tokens` positions from `start` over the `merged` grid. Its features are not read by `validate`.
fn image(start: usize, tokens: usize, merged: (usize, usize)) -> ImageSpan {
    ImageSpan { start, tokens, merged, features: Arc::new(()) as Arc<dyn Any + Send + Sync>, key: 1 }
}

fn refusal(r: Result<(), SubmitError>) -> String {
    match r {
        Err(SubmitError::Invalid(message)) => message,
        other => panic!("expected an invalid-request refusal, got {other:?}"),
    }
}

/// With no layout of its own, a 13 x 13 image is its 169 encoder rows. A span of the family's 184 positions, or any other length, is refused.
#[test]
fn a_backend_without_a_span_layout_is_held_to_one_position_per_encoder_row() {
    let e = engine(Rows(MockBackend::new(VOCAB, SLOTS, Fault::None)));
    assert!(e.validate(&request(1 + 169 + 2, vec![image(1, 169, (13, 13))])).is_ok());
    let msg = refusal(e.validate(&request(1 + 184 + 2, vec![image(1, 184, (13, 13))])));
    assert!(msg.contains("is not the 169 positions"), "{msg}");
    let msg = refusal(e.validate(&request(1 + 168 + 2, vec![image(1, 168, (13, 13))])));
    assert!(msg.contains("is not the 169 positions"), "{msg}");
}

/// DeepSeek-V4.1's span: a 13 x 13 image is 184 positions. The 169 encoder rows, a span one short and a span one long are refused.
#[test]
fn a_declared_layout_is_the_only_span_accepted_for_its_grid() {
    let e = engine(Dsv41(MockBackend::new(VOCAB, SLOTS, Fault::None)));
    assert!(e.validate(&request(1 + 184 + 2, vec![image(1, 184, (13, 13))])).is_ok());
    for (tokens, why) in [(169, "the encoder's rows"), (183, "one short"), (185, "one long")] {
        let msg = refusal(e.validate(&request(1 + 185 + 2, vec![image(1, tokens, (13, 13))])));
        assert!(msg.contains(&format!("of {tokens} tokens")) && msg.contains("is not the 184 positions"), "{why}: {msg}");
    }
}

/// Two spans are checked in prompt order, each to its own grid: [text] [13 x 13: 184] [text] [2 x 3: 10] [text, text].
#[test]
fn two_spans_are_each_checked_to_their_grid_and_must_fit_in_order() {
    let e = engine(Dsv41(MockBackend::new(VOCAB, SLOTS, Fault::None)));
    let ok = [image(1, 184, (13, 13)), image(186, 10, (2, 3))];
    assert!(e.validate(&request(198, ok.to_vec())).is_ok());
    let msg = refusal(e.validate(&request(198, vec![image(1, 169, (13, 13)), image(186, 10, (2, 3))])));
    assert!(msg.contains("is not the 184 positions"), "the first span at the rows' count: {msg}");
    let msg = refusal(e.validate(&request(198, vec![image(1, 184, (13, 13)), image(184, 10, (2, 3))])));
    assert!(msg.contains("does not fit the prompt"), "overlapping: {msg}");
    let msg = refusal(e.validate(&request(198, vec![image(1, 184, (13, 13)), image(196, 10, (2, 3))])));
    assert!(msg.contains("does not fit the prompt"), "past the end of the prompt: {msg}");
}
