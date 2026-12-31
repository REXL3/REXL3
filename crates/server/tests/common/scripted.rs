//! An engine that writes a given reply in the toy `mistral_v15` tokenizer, drafted or not: for tests of what a request does to the reply of a
//! model whose blocks and calls are control tokens. Needs `common` and `toy_tekken` in the test's crate.
use crate::common::{self, Opts};
use crate::toy_tekken::{self, bytes, id};
use gb_engine::mock::MockBackend;
use gb_engine::{
    Backend, Drafter, Engine, EngineConfig, FullRow, FullRows, ImageSpan, PrefillStep, RowAt, RowOutput, RowRequest, ServeEngine,
};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

/// What the model ranks at each position of its reply, best first. It depends on the position alone, so a drafted row and a serial row of
/// one position are equal whatever was drafted before them.
pub type Script = Vec<Vec<u32>>;

/// The control token `t` as one position of a script.
pub fn control(t: &str) -> Script {
    vec![vec![id(t)]]
}

pub fn text(t: &str) -> Script {
    bytes(t).into_iter().map(|b| vec![b]).collect()
}

struct Scripted {
    inner: MockBackend,
    script: Arc<Script>,
    /// What it writes after the script: the end of its turn.
    end: u32,
    prompt: Arc<AtomicUsize>,
    /// The first reply position of each request of the last step.
    stepped: Vec<usize>,
}

impl Scripted {
    /// The candidates of the reply's position `at`; past the script, the end.
    fn row(&self, at: usize) -> RowOutput {
        let ids = self.script.get(at).cloned().unwrap_or_else(|| vec![self.end]);
        RowOutput { values: (0..ids.len()).map(|i| 30.0 - i as f32).collect(), ids }
    }
}

impl Backend for Scripted {
    gb_engine::plain_hooks!(set_prefill_row_limit, step_budget, graph_counters, take_error, prefix_store, prefix_free_pages);
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn full_rows(&self) -> FullRows {
        FullRows::Readable
    }
    fn full_row(&mut self, at: RowAt) -> FullRow {
        let at = match at {
            RowAt::Step { req, row } => self.stepped[req] + row,
            RowAt::Prefill { .. } => 0,
        };
        common::whole_row(self.vocab_size(), &self.row(at))
    }
    fn watch_full_rows(&mut self, _slot: usize, _on: bool) {}
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.inner.prefill(slot, start, tokens, candidates);
        self.prompt.store(start as usize + tokens.len(), Relaxed);
        self.row(0)
    }
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        self.prompt.store(prompt.len(), Relaxed);
        let mut step = self.inner.prefill_slice(slot, prompt, images, done, candidates);
        step.row = step.row.map(|_| self.row(0));
        step
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.inner.step(reqs, candidates);
        // a reply passes a channel of 64 messages: on a busy machine an engine without step time fills it before the server reads
        std::thread::sleep(std::time::Duration::from_millis(3));
        let prompt = self.prompt.load(Relaxed);
        self.stepped = reqs.iter().map(|r| r.first_position as usize + 1 - prompt).collect();
        reqs.iter().zip(&self.stepped).map(|(r, at)| (0..r.tokens.len()).map(|i| self.row(at + i)).collect()).collect()
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.inner.commit(slot, keep)
    }
    fn commit_path(&mut self, slot: usize, path: &[usize]) {
        self.inner.commit_path(slot, path)
    }
    fn release(&mut self, slot: usize) {
        self.inner.release(slot)
    }
}

/// Drafts the script's first choices, every fifth one wrong.
struct ScriptDrafter {
    script: Arc<Script>,
    prompt: Arc<AtomicUsize>,
}

impl Drafter for ScriptDrafter {
    fn propose(&mut self, tokens: &[u32], _: &Sampling, max: usize) -> Vec<u32> {
        let at = tokens.len() - self.prompt.load(Relaxed);
        (at..at + max).map_while(|i| self.script.get(i).map(|c| if i % 5 == 4 { c[0] + 1 } else { c[0] })).collect()
    }
}

/// A server whose model writes `script`, in the toy tokenizer.
pub fn server(script: Script) -> common::Server {
    let dir = toy_tekken::dir();
    let vocab = gb_server::tokenizer::Tok::from_dir_tekken(&dir).unwrap().vocab;
    server_of(dir, vocab, id("</s>"), script)
}

/// A server of the model folder `dir`, with `vocab` tokens of which `end` ends a turn, whose model writes `script`.
#[allow(dead_code)] // not every test that includes this file has a tokenizer of its own
pub fn server_of(dir: std::path::PathBuf, vocab: usize, end: u32, script: Script) -> common::Server {
    let script = Arc::new(script);
    let make = Arc::new(move || {
        let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 1 << 20, activation_reserve: 0 };
        let prompt = Arc::new(AtomicUsize::new(0));
        let inner = MockBackend::new(vocab, 1, gb_engine::mock::Fault::None);
        let (s, p) = (script.clone(), prompt.clone());
        let engine = Engine::new(
            Scripted { inner, script: script.clone(), end, prompt, stepped: vec![] },
            Admission::new(1u64 << 30, 0, mm, 1).unwrap(),
            EngineConfig { max_rows: 64, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (64, 2.0)]), drafting: true },
            Box::new(move || Box::new(ScriptDrafter { script: s.clone(), prompt: p.clone() }) as Box<dyn Drafter>),
        );
        Box::new(engine) as Box<dyn ServeEngine>
    });
    common::start(Opts { dir: Some(dir), slots: 1, engine: Some(make), ..Default::default() })
}
