//! Batched MTP drafting in the Flash-Next backend, through its public seam. One drafting call covers every stream of a round that can
//! draft; each stream's drafts are the ones it gets when drafted alone; a rollback moves only its own slot's depth; and a round where no
//! stream can draft makes no head call. The head is a stand-in whose drafts depend on the slot and the history, so the drafts of a
//! stream show which stream they were made for.

use gb_engine::{Backend, Proposal, ProposeRequest};
use gb_model::error::ModelError;
use gb_model::families::qwen_flash_next::backend::{FlashNextBackend, FlashNextRuntime};
use gb_model::forward::{Candidates, PrefillPath};
use gb_model::rows::RowBatch;

/// `calls` records every head call, `commits` every commit, and `idle` lists the slots whose trunk rows are no longer on the device.
#[derive(Default)]
struct Heads {
    calls: Vec<(usize, usize)>,
    commits: Vec<(usize, usize)>,
    idle: Vec<usize>,
}

impl FlashNextRuntime for Heads {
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
    fn prefill_chunk(&mut self, _: &RowBatch, _: PrefillPath, _: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        Ok(None)
    }
    fn mtp_after_prefill(&mut self, _: usize, _: usize, _: &[u32], _: Option<u32>, _: PrefillPath) -> Result<(), ModelError> {
        Ok(())
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        Ok(Candidates { rows: b.rows, count, ids: vec![7; b.rows * count], vals: vec![1.0; b.rows * count] })
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.commits.push((slot, keep));
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn mtp_propose(&mut self, slot: usize, tokens: &[u32], k: usize) -> Result<Vec<u32>, ModelError> {
        self.calls.push((slot, k));
        Ok((0..k).map(|j| (slot * 1000 + tokens.len() * 10 + j) as u32).collect())
    }
    fn mtp_can_draft(&self, slot: usize, _: usize, _: usize) -> bool {
        !self.idle.contains(&slot)
    }
}

#[test]
fn a_batched_round_drafts_each_stream_exactly_as_its_own_round_would() {
    let sampling = gb_sampling::Sampling::default();
    let histories: [(usize, Vec<u32>); 3] = [(1, vec![3, 4]), (2, vec![5, 6, 7]), (5, vec![8])];
    let reqs: Vec<ProposeRequest> = histories
        .iter()
        .map(|(slot, tokens)| ProposeRequest { slot: *slot, tokens: tokens.as_slice(), sampling: &sampling, max: 6 })
        .collect();
    let mut batch = FlashNextBackend::with_runtime(Heads::default(), 64, 6, true);
    let together = batch.propose_batch_scored(&reqs);
    // each stream alone, on a fresh backend: its drafts are the same bits
    let alone: Vec<Option<Proposal>> = reqs
        .iter()
        .map(|r| {
            FlashNextBackend::with_runtime(Heads::default(), 64, 6, true).propose_batch_scored(std::slice::from_ref(r)).remove(0)
        })
        .collect();
    assert_eq!(together, alone, "drafted in a batch == drafted serially");
    assert_eq!(together[1].as_ref().unwrap().tokens[0], 2 * 1000 + 3 * 10, "the stream's own history, not another stream's");
    assert_eq!(batch.m.calls, vec![(1, 4), (2, 4), (5, 4)], "one head call per drafting stream, in request order");
}

#[test]
fn mixed_accept_and_reject_rollbacks_give_each_slot_its_own_depth() {
    let sampling = gb_sampling::Sampling::default();
    let mut b = FlashNextBackend::with_runtime(Heads::default(), 64, 6, true);
    let streams = [
        ProposeRequest { slot: 1, tokens: &[3, 4], sampling: &sampling, max: 6 },
        ProposeRequest { slot: 2, tokens: &[5, 6, 7], sampling: &sampling, max: 6 },
        ProposeRequest { slot: 5, tokens: &[8], sampling: &sampling, max: 6 },
    ];
    let lens = |out: &[Option<Proposal>]| out.iter().map(|p| p.as_ref().unwrap().tokens.len()).collect::<Vec<_>>();
    assert_eq!(lens(&b.propose_batch_scored(&streams)), vec![4, 4, 4]);
    // slot 1 accepts all four drafts (keep 5), slot 2 rejects every draft (keep 1), slot 5 accepts one (keep 2): one commit call
    assert_eq!(b.commit_many(&[(1, 5), (2, 1), (5, 2)]), vec![None, None, None]);
    assert_eq!(b.m.commits, vec![(1, 5), (2, 1), (5, 2)], "the round's commits reach the head in order");
    // the depth is kept per slot: grown by the full accept, cut to the floor by the full reject, in between for the partial accept
    assert_eq!(lens(&b.propose_batch_scored(&streams)), vec![6, 2, 3]);
    assert_eq!(b.m.calls[3..].to_vec(), vec![(1, 6), (2, 2), (5, 3)]);
}

#[test]
fn a_round_that_cannot_draft_makes_no_head_call() {
    let sampling = gb_sampling::Sampling::default();
    let reqs = [
        ProposeRequest { slot: 1, tokens: &[3, 4], sampling: &sampling, max: 6 },
        ProposeRequest { slot: 2, tokens: &[5, 6], sampling: &sampling, max: 6 },
    ];
    // no stream's trunk rows are on the device: no head work, and every stream is left to its own drafter
    let mut idle = FlashNextBackend::with_runtime(Heads { idle: vec![1, 2], ..Default::default() }, 64, 6, true);
    assert_eq!(idle.propose_batch_scored(&reqs), vec![None, None]);
    assert!(idle.m.calls.is_empty(), "no stream can draft: no head call");
    // no MTP drafting (`mtp_k` 0): no call either
    let mut off = FlashNextBackend::with_runtime(Heads::default(), 64, 0, true);
    assert_eq!(off.propose_batch_scored(&reqs), vec![None, None]);
    assert!(off.m.calls.is_empty());
    // a stream whose request has nothing left to draft is planned out too
    let spent = [ProposeRequest { slot: 3, tokens: &[3, 4], sampling: &sampling, max: 0 }];
    let mut done = FlashNextBackend::with_runtime(Heads::default(), 64, 6, true);
    assert_eq!(done.propose_batch_scored(&spent), vec![None]);
    assert!(done.m.calls.is_empty());
    // a mixed round: only the stream the head can draft for reaches it
    let mut mixed = FlashNextBackend::with_runtime(Heads { idle: vec![2], ..Default::default() }, 64, 6, true);
    let out = mixed.propose_batch_scored(&reqs);
    assert!(out[0].is_some() && out[1].is_none());
    assert_eq!(mixed.m.calls, vec![(1, 4)]);
}
