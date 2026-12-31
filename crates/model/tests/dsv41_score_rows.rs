//! The DeepSeek-V4.1 teacher-forced readout (`prompt_logprobs`) through the backend, over a runtime that holds the head's
//! `HEAD_ROWS` rows as the model does: a prompt longer than the head is read out in pieces of it (REXL3/REXL3#91).
use gb_engine::{Backend, RowOutput};
use gb_model::error::ModelError;
use gb_model::families::deepseek_v41::backend::Dsv41Backend;
use gb_model::families::deepseek_v41::model::{scratch_rows, DraftRound, HEAD_ROWS};
use gb_model::families::deepseek_v41::tp_runtime::Dsv41Runtime;
use gb_model::forward::Candidates;
use gb_model::rows::RowBatch;

/// A runtime whose all-rows readout holds `HEAD_ROWS` rows, as the model's head does, and answers row `r` of a
/// readout with `[position, token, 0 ...]`, so a stitched readout shows where every row came from. `compact` false is a
/// tensor-parallel group: every row comes back in full.
struct HeadRt {
    chunk: usize,
    compact: bool,
    reads: Vec<(usize, usize)>,
    last_row_reads: Vec<usize>,
}

impl gb_model::families::deepseek_v41::tree::TreeRoundHost for HeadRt {
    fn tree_path_window(&mut self, _t: &[u32], _p: u64, _c: usize) -> Result<Vec<RowOutput>, String> {
        Err("no trees".into())
    }
    fn tree_commit_window(&mut self, _i: usize, _r: usize, _w: &[u32]) -> Result<(), String> {
        Err("no trees".into())
    }
    fn tree_drop_round(&mut self) -> Result<(), String> {
        Ok(())
    }
}

impl Dsv41Runtime for HeadRt {
    fn vocab_size(&self) -> usize {
        1 << 20
    }
    fn has_mtp(&self) -> bool {
        false
    }
    fn chunk_rows(&self) -> usize {
        // the model's scratch depth, as `Dsv41Model::chunk_rows` reports it: a `--prefill-chunk` below 32 builds 32 rows
        scratch_rows(self.chunk)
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
        Err(ModelError::Request("no prefill on this mock".into()))
    }
    fn window_candidates(&mut self, _b: &RowBatch, _count: usize) -> Result<Candidates, ModelError> {
        Err(ModelError::Request("no windows on this mock".into()))
    }
    fn commit(&mut self, _slot: usize, _keep: usize) {}
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn prefill_logits_last_row(&mut self, _slot: usize, _start: usize, _tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        Err(ModelError::Request("no last row on this mock".into()))
    }
    fn prefill_logits_rows(&mut self, _slot: usize, start: usize, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if tokens.len() > HEAD_ROWS {
            return Err(ModelError::Request(format!("{} rows through a head of {}", tokens.len(), HEAD_ROWS)));
        }
        self.reads.push((start, tokens.len()));
        Ok(tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut row = vec![0.0f32; 32];
                row[0] = (start + i) as f32;
                row[1] = t as f32;
                row
            })
            .collect())
    }
    fn row_records_supported(&self) -> bool {
        self.compact
    }
    fn prefill_record_rows(
        &mut self,
        _slot: usize,
        start: usize,
        tokens: &[u32],
        chosen: &[i32],
        need_last_logits: bool,
        out: &mut gb_engine::score::RowRecords,
    ) -> Result<Vec<f32>, ModelError> {
        assert_eq!(tokens.len(), chosen.len());
        assert!(tokens.len() <= HEAD_ROWS);
        // a readout piece must fit the model's scratch, as `Dsv41Model::forward` requires; a build below one tile must never get here
        assert!(
            tokens.len() <= scratch_rows(self.chunk),
            "{} rows through a scratch of {}",
            tokens.len(),
            scratch_rows(self.chunk)
        );
        self.reads.push((start, tokens.len()));
        if need_last_logits {
            self.last_row_reads.push(start);
        }
        let prompt: Vec<u32> =
            std::iter::once(tokens[0]).chain(chosen.iter().filter_map(|&t| (t >= 0).then_some(t as u32))).collect();
        let rows: Vec<Vec<f32>> = tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut row = vec![0.0f32; 32];
                row[0] = (start + i) as f32;
                row[1] = t as f32;
                row
            })
            .collect();
        let rec = gb_engine::score::RowRecords::from_rows(&rows, &prompt);
        out.lse.extend(rec.lse);
        out.chosen.extend(rec.chosen);
        out.top_ids.extend(rec.top_ids);
        out.top_logits.extend(rec.top_logits);
        Ok(need_last_logits.then(|| rows.last().cloned().unwrap()).unwrap_or_default())
    }
    fn propose_mtp(&mut self, _slot: usize, _tokens: &[u32], _max: usize) -> Result<Option<DraftRound>, ModelError> {
        Ok(None)
    }
}

/// A `prompt_logprobs` readout of a prompt longer than the head (`HEAD_ROWS`) is read out in pieces of the head: every
/// readout call fits it, the pieces tile the prompt in order, and every prompt row comes back exactly once. Reading a
/// whole slice (512 rows on one node, 2048 on a group) through the 64-row head was an assert that ended the server.
#[test]
fn an_all_rows_score_reads_a_long_prompt_out_in_pieces_of_the_head() {
    for (chunk, n) in [(512usize, 1_100usize), (2048, 2_050), (512, HEAD_ROWS), (512, HEAD_ROWS + 1), (512, 3)] {
        let mut b = Dsv41Backend::new(HeadRt { chunk, compact: true, reads: Vec::new(), last_row_reads: Vec::new() });
        let prompt: Vec<u32> = (0..n as u32).map(|i| i * 7 + 1).collect();
        b.score_begin(0, true);
        let mut done = 0;
        while done < n {
            let step = b.score_slice(0, &prompt, done, &[]).unwrap_or_else(|e| panic!("chunk {chunk} n {n}: {e:?}"));
            assert!(step.done > done && step.done <= n, "chunk {chunk} n {n}: a slice moves forward");
            assert_eq!(step.row.is_some(), step.done == n, "chunk {chunk} n {n}: the last row ends the prompt");
            done = step.done;
        }
        let records = b.take_score_records(0).expect("compact records");
        let want_rows: Vec<Vec<f32>> = prompt
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut row = vec![0.0f32; 32];
                row[0] = i as f32;
                row[1] = t as f32;
                row
            })
            .collect();
        let want = gb_engine::score::RowRecords::from_rows(&want_rows, &prompt);
        assert_eq!(records, want, "chunk {chunk} n {n}: one compact record per prompt token, in order");
        let reads = &b.m.reads;
        assert!(reads.iter().all(|&(_, len)| (1..=HEAD_ROWS).contains(&len)), "chunk {chunk} n {n}: {reads:?}");
        let mut at = 0;
        for &(start, len) in reads {
            assert_eq!(start, at, "chunk {chunk} n {n}: the pieces tile the prompt");
            at += len;
        }
        assert_eq!(at, n, "chunk {chunk} n {n}");
        assert_eq!(reads.len(), n.div_ceil(HEAD_ROWS), "chunk {chunk} n {n}: no more pieces than needed");
        assert_eq!(
            b.m.last_row_reads,
            vec![(n - 1) / HEAD_ROWS * HEAD_ROWS],
            "chunk {chunk} n {n}: only the final tile asks for full-vocabulary logits"
        );
    }
}

#[test]
fn concurrent_slots_keep_their_own_compact_records() {
    for compact in [true, false] {
        two_readouts_at_once(compact);
    }
}

fn two_readouts_at_once(compact: bool) {
    let mut b = Dsv41Backend::new(HeadRt { chunk: 128, compact, reads: Vec::new(), last_row_reads: Vec::new() });
    let prompts: Vec<Vec<u32>> = (0..2).map(|slot| (0..150u32).map(|i| slot * 100_000 + i * 11 + 3).collect()).collect();
    b.score_begin(0, true);
    b.score_begin(1, true);
    let (mut d0, mut d1) = (0, 0);
    while d0 < prompts[0].len() || d1 < prompts[1].len() {
        if d0 < prompts[0].len() {
            d0 = b.score_slice(0, &prompts[0], d0, &[]).unwrap().done;
        }
        if d1 < prompts[1].len() {
            d1 = b.score_slice(1, &prompts[1], d1, &[]).unwrap().done;
        }
    }
    for slot in 0..2usize {
        let got = b.take_score_records(slot).expect("slot records");
        let rows: Vec<Vec<f32>> = prompts[slot]
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut row = vec![0.0f32; 32];
                row[0] = i as f32;
                row[1] = t as f32;
                row
            })
            .collect();
        assert_eq!(got, gb_engine::score::RowRecords::from_rows(&rows, &prompts[slot]), "slot {slot} was contaminated");
        b.release(slot);
        assert!(b.take_score_records(slot).is_none());
    }
}

/// A tensor-parallel group returns every row in full. The backend reduces each tile as it arrives and keeps only the records: a
/// prompt's rows kept together would take the vocabulary's four bytes a token each.
#[test]
fn a_group_reduces_each_tile_of_full_rows_and_keeps_none_of_them() {
    let mut b = Dsv41Backend::new(HeadRt { chunk: 128, compact: false, reads: Vec::new(), last_row_reads: Vec::new() });
    assert!(b.score_rows_supported());
    let prompt: Vec<u32> = (0..150u32).map(|i| i * 7 + 1).collect();
    b.score_begin(0, true);
    let (mut done, mut last) = (0, None);
    while done < prompt.len() {
        let step = b.score_slice(0, &prompt, done, &[]).unwrap();
        (done, last) = (step.done, step.row);
    }
    let rows: Vec<Vec<f32>> = prompt
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let mut row = vec![0.0f32; 32];
            row[0] = i as f32;
            row[1] = t as f32;
            row
        })
        .collect();
    assert_eq!(last.as_ref(), rows.last(), "the prompt's last row comes back in full");
    assert_eq!(
        b.take_score_records(0),
        Some(gb_engine::score::RowRecords::from_rows(&rows, &prompt)),
        "one record a row, in order"
    );
    assert!(b.take_score_rows().is_empty(), "no full rows are kept");
    assert_eq!(b.m.reads, vec![(0, 64), (64, 64), (128, 22)]);
}

/// A long readout must not be taken in one slice: the first slice leaves rows for later slices so the
/// scheduler can run other slots (and a request timeout can act) between them, while the per-slot
/// records still stitch to the exact full-prompt result.
#[test]
fn readout_slices_advance_by_chunk_and_keep_per_slot_state() {
    let chunk = 128usize;
    let n = 1_000usize;
    let mut b = Dsv41Backend::new(HeadRt { chunk, compact: true, reads: Vec::new(), last_row_reads: Vec::new() });
    let prompt: Vec<u32> = (0..n as u32).map(|i| i * 7 + 1).collect();
    b.score_begin(0, true);
    b.score_begin(1, true);
    let p1: Vec<u32> = (0..n as u32).map(|i| i * 11 + 3).collect();
    let mut d0 = 0usize;
    let mut d1 = 0usize;
    let mut slices = 0usize;
    while d0 < n || d1 < n {
        if d0 < n {
            let before = d0;
            d0 = b.score_slice(0, &prompt, d0, &[]).unwrap().done;
            assert!(d0 > before && d0 <= n, "slot 0 must make progress");
            // A long prompt is never consumed by its first slice.
            if slices == 0 {
                assert!(d0 < n, "slot 0 first slice must not consume the whole prompt");
            }
        }
        if d1 < n {
            let before = d1;
            d1 = b.score_slice(1, &p1, d1, &[]).unwrap().done;
            assert!(d1 > before && d1 <= p1.len(), "slot 1 must make progress");
        }
        slices += 1;
    }
    assert!(slices > 1, "a long readout needs more than one slice");
    for (slot, prm) in [(0usize, &prompt), (1usize, &p1)] {
        let got = b.take_score_records(slot).expect("slot records");
        let rows: Vec<Vec<f32>> = prm
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut row = vec![0.0f32; 32];
                row[0] = i as f32;
                row[1] = t as f32;
                row
            })
            .collect();
        assert_eq!(got, gb_engine::score::RowRecords::from_rows(&rows, prm), "slot {slot} records");
        b.release(slot);
    }
}

/// A build whose prefill chunk cannot hold one 64-row head tile (`--prefill-chunk` below 64) refuses the readout by name at
/// validation, on both the single-node and the TP path, and reserves nothing: no slot records, no piece is read. A build at one
/// tile or more serves it, and its pieces are the 64-row tiles of the prompt.
#[test]
fn a_build_below_one_head_tile_refuses_the_readout_by_name_and_reserves_nothing() {
    let prompt: Vec<u32> = (0..100u32).map(|i| i * 7 + 1).collect();
    for compact in [true, false] {
        for chunk in [1usize, 32, 40, 63] {
            let mut b = Dsv41Backend::new(HeadRt { chunk, compact, reads: Vec::new(), last_row_reads: Vec::new() });
            assert!(!b.score_rows_supported(), "chunk {chunk} compact {compact}: the readout is not served");
            let why = b.score_rows_refusal().unwrap_or_else(|| panic!("chunk {chunk}: a named refusal"));
            assert!(why.contains("--prefill-chunk 64"), "chunk {chunk}: {why}");
            // a request the engine let through anyway is refused in the backend too, and reserves nothing
            b.score_begin(0, true);
            let Err(err) = b.score_slice(0, &prompt, 0, &[]) else { panic!("chunk {chunk}: a refused build must not read out") };
            assert!(err.message.contains("--prefill-chunk"), "chunk {chunk}: {}", err.message);
            assert!(b.m.reads.is_empty(), "chunk {chunk}: no piece was read");
            assert!(b.take_score_records(0).is_none(), "chunk {chunk}: no slot records were reserved");
        }
        for chunk in [HEAD_ROWS, 512, 2048] {
            let mut b = Dsv41Backend::new(HeadRt { chunk, compact, reads: Vec::new(), last_row_reads: Vec::new() });
            assert!(b.score_rows_supported() && b.score_rows_refusal().is_none(), "chunk {chunk} serves the readout");
            b.score_begin(0, true);
            let mut done = 0;
            while done < prompt.len() {
                done = b.score_slice(0, &prompt, done, &[]).unwrap().done;
            }
            assert_eq!(b.m.reads, vec![(0, 64), (64, 36)], "chunk {chunk}: the readout is cut in 64-row tiles");
        }
    }
}

/// A prompt whose last tile is one row (65 and 129 tokens) at the served chunk reads out as 64-row tiles and then one
/// one-row tile, and every prompt row comes back once, in order: the one-row tile is the prompt's last token.
#[test]
fn a_one_row_final_tile_is_its_own_piece_at_the_served_chunk() {
    for (n, want_reads) in [(65usize, vec![(0, 64), (64, 1)]), (129, vec![(0, 64), (64, 64), (128, 1)])] {
        let mut b = Dsv41Backend::new(HeadRt { chunk: 512, compact: true, reads: Vec::new(), last_row_reads: Vec::new() });
        let prompt: Vec<u32> = (0..n as u32).map(|i| i * 7 + 1).collect();
        b.score_begin(0, true);
        let mut done = 0;
        while done < n {
            done = b.score_slice(0, &prompt, done, &[]).unwrap().done;
        }
        assert_eq!(b.m.reads, want_reads, "n {n}: the final tile is one row");
        assert_eq!(b.m.last_row_reads, vec![(n - 1) / HEAD_ROWS * HEAD_ROWS], "n {n}: only the final tile asks for full logits");
        let rows: Vec<Vec<f32>> = prompt
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let mut row = vec![0.0f32; 32];
                row[0] = i as f32;
                row[1] = t as f32;
                row
            })
            .collect();
        let got = b.take_score_records(0).expect("compact records");
        assert_eq!(got, gb_engine::score::RowRecords::from_rows(&rows, &prompt), "n {n}: one record per row, in order");
    }
}

/// A cancelled readout leaves nothing behind once its slot is released: the next readout must not inherit its records.
#[test]
fn a_cancelled_readout_leaves_no_records_behind() {
    for compact in [true, false] {
        let mut b = Dsv41Backend::new(HeadRt { chunk: 64, compact, reads: Vec::new(), last_row_reads: Vec::new() });
        let prompt: Vec<u32> = (0..200u32).map(|i| i * 7 + 1).collect();
        b.score_begin(0, true);
        let step = b.score_slice(0, &prompt, 0, &[]).unwrap();
        assert!(step.done < prompt.len(), "one slice leaves the readout in flight");
        b.release(0);
        assert!(b.take_score_records(0).is_none(), "compact {compact}: a cancelled readout must not leave records");
    }
}
