//! DeepSeek-V4.1's image spans through the backend's own `Backend` surface: the span the family declares for a grid
//! (`image_span_tokens`) is the one the prompt must hold, and a 13 x 13 image reaches the model as the 184-position splice the
//! server expanded its placeholder to. A span of the aligner's row count, or one short, is refused before any chunk is prefilled.
//! The runtime is a recording mock of the model surface: the splices it is handed are what the device would be written with.

use gb_engine::RowOutput;
use gb_engine::{Backend, ImageSpan};
use gb_model::error::ModelError;
use gb_model::families::deepseek_v41::backend::Dsv41Backend;
use gb_model::families::deepseek_v41::model::DraftRound;
use gb_model::families::deepseek_v41::tp_runtime::Dsv41Runtime;
use gb_model::families::deepseek_v41::tree::TreeRoundHost;
use gb_model::families::deepseek_v41::vision::OUT_HIDDEN;
use gb_model::families::deepseek_v41::vision_serve::{Dsv41ImageFeatures, Dsv41Splice};
use gb_model::forward::Candidates;
use gb_model::rows::RowBatch;
use std::any::Any;
use std::sync::Arc;

/// DeepSeek-V4.1's image placeholder id in this pack's vocabulary.
const PLACEHOLDER: u32 = 129_264;

/// One multimodal prefill chunk as the model was handed it: its first row, its length, and the `(dst, n)` of each splice in it.
#[derive(Debug, PartialEq)]
struct Chunk {
    start: usize,
    len: usize,
    splices: Vec<(usize, usize)>,
}

/// Records every multimodal prefill chunk it is handed (the device side is not modelled).
#[derive(Default)]
struct Recording {
    chunks: Vec<Chunk>,
}

impl TreeRoundHost for Recording {
    fn tree_path_window(&mut self, _tokens: &[u32], _first: u64, _candidates: usize) -> Result<Vec<RowOutput>, String> {
        Err("no trees on this mock".into())
    }
    fn tree_commit_window(&mut self, _idx: usize, _rows: usize, _window: &[u32]) -> Result<(), String> {
        Err("no trees on this mock".into())
    }
    fn tree_drop_round(&mut self) -> Result<(), String> {
        Ok(())
    }
}

fn unused<T>() -> Result<T, ModelError> {
    Err(ModelError::Request("not used by the image-span tests".into()))
}

impl Dsv41Runtime for Recording {
    fn vocab_size(&self) -> usize {
        129_280
    }
    fn has_mtp(&self) -> bool {
        false
    }
    fn chunk_rows(&self) -> usize {
        512
    }
    fn begin_slot(&mut self, _slot: usize) -> Result<(), ModelError> {
        Ok(())
    }
    fn end_slot(&mut self, _slot: usize) {}
    fn prefill_chunk(
        &mut self,
        _slot: usize,
        _start: usize,
        _tokens: &[u32],
        _want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        unused()
    }
    fn prefill_chunk_mm(
        &mut self,
        _slot: usize,
        start: usize,
        tokens: &[u32],
        _want: Option<usize>,
        splices: Vec<Dsv41Splice>,
    ) -> Result<Option<Candidates>, ModelError> {
        self.chunks.push(Chunk { start, len: tokens.len(), splices: splices.iter().map(|s| (s.dst, s.n)).collect() });
        Ok(None)
    }
    fn window_candidates(&mut self, _b: &RowBatch, _candidates: usize) -> Result<Candidates, ModelError> {
        unused()
    }
    fn commit(&mut self, _slot: usize, _keep: usize) {}
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn prefill_logits_last_row(&mut self, _slot: usize, _start: usize, _tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        unused()
    }
    fn prefill_logits_rows(&mut self, _slot: usize, _start: usize, _tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        unused()
    }
    fn propose_mtp(&mut self, _slot: usize, _tokens: &[u32], _max: usize) -> Result<Option<DraftRound>, ModelError> {
        Ok(None)
    }
}

/// An image over `merged` grid cells, its span starting at `start` and holding `tokens` placeholders, with the tower's output for it.
fn image(start: usize, merged: (usize, usize), tokens: usize) -> ImageSpan {
    let rows = merged.0 * merged.1;
    let features: Arc<dyn Any + Send + Sync> =
        Arc::new(Dsv41ImageFeatures { rows: vec![0f32; rows * OUT_HIDDEN], tokens: rows, merged, key: 1, permit: None });
    ImageSpan { start, tokens, merged, features, key: 1 }
}

/// The server's expansion of `[text, image, chat, chat]` for one image of `span` positions: the text, the placeholder run, the chat tokens.
fn prompt(span: usize) -> Vec<u32> {
    let mut ids = vec![1u32];
    ids.extend(std::iter::repeat_n(PLACEHOLDER, span));
    ids.extend([2, 3]);
    ids
}

#[test]
fn the_family_declares_184_positions_for_a_13x13_grid_and_the_model_splices_all_of_them() {
    let mut b = Dsv41Backend::new(Recording::default());
    assert_eq!(
        b.image_span_tokens((13, 13)),
        184,
        "13 * (13 + 1) + 2: the rows, a separator after each row, IMAGE_START and IMAGE_END"
    );
    assert_eq!(b.image_span_tokens((2, 3)), 10);

    let ids = prompt(184);
    let step = b.prefill_slice(0, &ids, &[image(1, (13, 13), 184)], 0, 1);
    assert_eq!(step.done, ids.len());
    assert!(b.take_error().is_none(), "a span of the declared length is not an error");
    assert_eq!(
        b.m.chunks,
        vec![Chunk { start: 0, len: ids.len(), splices: vec![(1, 184)] }],
        "one chunk, one splice over the whole span from its first position"
    );
}

#[test]
fn the_aligner_row_count_is_refused_before_a_chunk_is_prefilled() {
    let mut b = Dsv41Backend::new(Recording::default());
    // the old expansion: the prompt holds the 169 rows only, and the span is what the engine would be handed under the old rule
    let ids = prompt(169);
    let _ = b.prefill_slice(0, &ids, &[image(1, (13, 13), 169)], 0, 1);
    let err = b.take_error().expect("a span of the aligner's row count is refused").message;
    assert!(err.contains("169 tokens for a 13x13 grid") && err.contains("is 184"), "{err}");
    assert!(b.m.chunks.is_empty(), "nothing is spliced when the span is refused");
}

#[test]
fn a_span_short_of_the_family_count_is_refused_not_written_over_the_chat_tokens() {
    let mut b = Dsv41Backend::new(Recording::default());
    let ids = prompt(183);
    let _ = b.prefill_slice(0, &ids, &[image(1, (13, 13), 183)], 0, 1);
    let err = b.take_error().expect("a truncated span is refused").message;
    assert!(err.contains("183 tokens for a 13x13 grid"), "{err}");
    assert!(b.m.chunks.is_empty());
}
