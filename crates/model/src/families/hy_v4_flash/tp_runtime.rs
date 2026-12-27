//! Lockstep TP+EP runtime for HY4.1-Flash (`crate::lockstep` instantiated for `Hy4Model`).
//!
//! Uses only the core lockstep calls (`begin_slot`, `end_slot`, `prefill_chunk`, `window_candidates`, `commit`, `flush`),
//! so leader and followers stay bit-synchronized with zero custom wire commands. DFly2.1 speculative drafting (`propose`)
//! runs solo on rank 0 using replicated DFly weights and replicated sparse Q4 KV cache.

use super::graphs::GraphStats;
use super::model::{ForwardRow, Hy4Model};
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::lockstep;
use crate::rows::RowBatch;
use gb_engine::{RowOutput, RowRequest};
use gb_sched::prefix::PageId;
use sha2::{Digest, Sha256};
use std::path::Path;

pub use crate::lockstep::{
    boot_follower, boot_leader_group, run_follower, FollowerConfig, FollowerExit, Link, Rendezvous, TpTimeouts,
};

pub type BootGate = lockstep::BootGate<Hy4Call>;
pub type Msg = lockstep::Msg<Hy4Call>;

/// Empty family-call enum: every HY4.1-Flash group operation rides `lockstep`'s core protocol.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hy4Call {}

/// HY4.1-Flash boot facts verified across every rank during Hello before weights are read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hy4Facts {
    pub fp8: bool,
    pub p2p: bool,
    pub spec: String,
    pub chunk: u32,
}

impl Hy4Facts {
    pub fn of(o: &crate::serve::ServeOptions, chunk: usize) -> Self {
        Self {
            fp8: gb_cuda::b300_fp8::enabled(),
            p2p: gb_cuda::tp_p2p::env_enabled(),
            spec: format!("{}", o.spec),
            chunk: chunk as u32,
        }
    }
}

impl lockstep::FamilyCall for Hy4Call {
    type Facts = Hy4Facts;

    fn kind(&self) -> u8 {
        match *self {}
    }

    fn name(&self) -> &'static str {
        match *self {}
    }

    fn encode(&self, _e: &mut lockstep::Enc) {
        match *self {}
    }

    fn decode(_kind: u8, _d: &mut lockstep::Dec<'_>) -> Result<Option<Self>, lockstep::WireError> {
        Ok(None)
    }

    fn encode_facts(f: &Self::Facts, e: &mut lockstep::Enc) {
        e.bool(f.fp8);
        e.bool(f.p2p);
        e.str(&f.spec);
        e.u32(f.chunk);
    }

    fn decode_facts(d: &mut lockstep::Dec<'_>) -> Result<Self::Facts, lockstep::WireError> {
        Ok(Hy4Facts {
            fp8: d.bool("hy4 b300 fp8")?,
            p2p: d.bool("hy4 tp p2p")?,
            spec: d.str("hy4 spec mode")?,
            chunk: d.u32("hy4 prefill chunk")?,
        })
    }

    fn check_facts(leader: &Self::Facts, follower: &Self::Facts, who: u32) -> Vec<String> {
        [
            lockstep::fact_differs("REXL3_B300_FP8", leader.fp8, follower.fp8, who),
            lockstep::fact_differs("REXL3_HY4_TP_P2P", leader.p2p, follower.p2p, who),
            lockstep::fact_differs("--spec", &leader.spec, &follower.spec, who),
            lockstep::fact_differs("prefill chunk", leader.chunk, follower.chunk, who),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

/// Pack identity digest (`config.json` + safetensors index) for the boot gate.
pub fn pack_identity(dir: &Path) -> Result<String, String> {
    let mut h = Sha256::new();
    for name in ["config.json", "model.safetensors.index.json"] {
        let p = dir.join(name);
        if p.exists() {
            let data = std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
            h.update(name.as_bytes());
            h.update(&(data.len() as u64).to_le_bytes());
            h.update(&data);
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

pub fn gate_of(o: &crate::serve::ServeOptions, slots: usize, chunk: usize, facts: Hy4Facts) -> Result<BootGate, ModelError> {
    let pack = pack_identity(&o.model_dir).map_err(ModelError::Config)?;
    let tp = o.tp.as_ref().ok_or_else(|| ModelError::Config("missing --tp-ranks".into()))?;
    Ok(BootGate::new(pack, 0, slots as u32, 0, o.max_model_len as u64, chunk as u32, facts).at(tp.rank, tp.ranks))
}

/// Convert `Vec<Vec<RowOutput>>` (from `Hy4Model::forward`) into flat `Candidates`.
fn rows_to_candidates(out: Vec<Vec<RowOutput>>, want: usize) -> Result<Candidates, ModelError> {
    let flat: Vec<RowOutput> = out.into_iter().flatten().collect();
    let rows = flat.len();
    let count = flat.first().map_or(want, |r| r.ids.len());
    let mut ids = Vec::with_capacity(rows * count);
    let mut vals = Vec::with_capacity(rows * count);
    for r in flat {
        if r.ids.len() != count || r.values.len() != count {
            return Err(ModelError::StateLost(format!(
                "HY4 candidate count mismatch: got {}/{} expected {count}",
                r.ids.len(),
                r.values.len()
            )));
        }
        ids.extend(r.ids.into_iter().map(|id| id as i32));
        vals.extend(r.values);
    }
    Ok(Candidates { rows, count, ids, vals })
}

/// Unpack flat `Candidates` back into per-request `Vec<Vec<RowOutput>>`.
fn candidates_to_rows(c: Candidates, req_lens: &[usize]) -> Vec<Vec<RowOutput>> {
    let mut out = Vec::with_capacity(req_lens.len());
    let mut row = 0usize;
    for &len in req_lens {
        let mut seq = Vec::with_capacity(len);
        for _ in 0..len {
            let lo = row * c.count;
            let hi = lo + c.count;
            let ids = c.ids[lo..hi].iter().map(|&id| id as u32).collect();
            let values = c.vals[lo..hi].to_vec();
            seq.push(RowOutput { ids, values });
            row += 1;
        }
        out.push(seq);
    }
    out
}

fn prefill_batch(slot: usize, start: u64, tokens: &[u32]) -> RowBatch {
    let req = RowRequest { slot, first_position: start, tokens: tokens.to_vec() };
    RowBatch::from_requests(&[req])
}

fn prefill_of(b: &RowBatch) -> Result<(usize, u64, Vec<u32>), ModelError> {
    if b.n_seq() != 1 || b.rows == 0 {
        return Err(ModelError::Request(format!(
            "HY4 prefill batch expected 1 sequence, got {} seqs / {} rows",
            b.n_seq(),
            b.rows
        )));
    }
    let slot = b.seq_slot[0] as usize;
    let start = b.positions[0] as u64;
    let tokens: Vec<u32> = b.ids.iter().map(|&id| id as u32).collect();
    Ok((slot, start, tokens))
}

/// Adapter implementing `lockstep::LockstepRuntime` over `Hy4Model` (used on both leader and followers).
pub struct Hy4Rt {
    pub model: Hy4Model,
    pub drafting: bool,
}

impl Hy4Rt {
    pub fn new(model: Hy4Model, drafting: bool) -> Self {
        Self { model, drafting }
    }
}

impl lockstep::LockstepRuntime for Hy4Rt {
    type Call = Hy4Call;

    fn vocab_size(&self) -> usize {
        self.model.cfg.vocab
    }

    fn has_mtp(&self) -> bool {
        self.drafting
    }

    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.model.begin_prefill(slot);
        Ok(())
    }

    fn end_slot(&mut self, slot: usize) {
        self.model.release(slot);
    }

    fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        let (slot, start, tokens) = prefill_of(b)?;
        let need_output = want.is_some();
        let cand = want.unwrap_or(1);
        let row = ForwardRow { slot, first_position: start, tokens: &tokens };
        let out = self.model.forward_ext_with_next(&[row], cand, true, need_output, None).map_err(ModelError::StateLost)?;
        if !need_output {
            return Ok(None);
        }
        let last = out
            .into_iter()
            .next()
            .and_then(|mut v| v.pop())
            .ok_or_else(|| ModelError::StateLost("HY4 prefill returned no output row".into()))?;
        Ok(Some(rows_to_candidates(vec![vec![last]], cand)?))
    }

    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        let n_seq = b.n_seq();
        let mut tok_vecs: Vec<Vec<u32>> = Vec::with_capacity(n_seq);
        let mut slots_starts: Vec<(usize, u64)> = Vec::with_capacity(n_seq);
        for i in 0..n_seq {
            let r = b.seq_rows(i);
            let slot = b.seq_slot[i] as usize;
            let first_pos = b.positions[r.start] as u64;
            let toks: Vec<u32> = b.ids[r].iter().map(|&id| id as u32).collect();
            slots_starts.push((slot, first_pos));
            tok_vecs.push(toks);
        }
        let frows: Vec<ForwardRow<'_>> = slots_starts
            .iter()
            .zip(tok_vecs.iter())
            .map(|(&(slot, first_position), toks)| ForwardRow { slot, first_position, tokens: toks })
            .collect();
        let out = self.model.forward(&frows, count, false).map_err(ModelError::StateLost)?;
        rows_to_candidates(out, count)
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        if let Err(e) = self.model.commit(slot, keep) {
            eprintln!("rexl3 level=error event=hy4_tp_commit_err slot={slot} keep={keep} error=\"{e}\"");
        }
    }

    fn flush(&mut self) -> Result<(), ModelError> {
        self.model.stream.sync().map_err(|e| ModelError::StateLost(e.to_string()))
    }

    fn apply_call(&mut self, _seq: u64, call: Hy4Call) -> Result<lockstep::CallReply, ModelError> {
        match call {}
    }
}

/// Model surface driven by [`super::backend::Hy4Backend`]: implemented by both single-GPU [`Hy4Model`]
/// and multi-GPU leader [`Hy4TpLeader`].
pub trait Hy4Runtime {
    fn vocab_size(&self) -> usize;
    fn max_draft_tokens(&self) -> usize;
    fn prefill_chunk(&self) -> usize;
    fn quiesce(&mut self) -> Result<(), String>;
    fn begin_prefill(&mut self, slot: usize);
    fn release(&mut self, slot: usize);
    fn prefill_ext_with_next(
        &mut self,
        slot: usize,
        start: u64,
        tokens: &[u32],
        candidates: usize,
        need_output: bool,
        next: Option<&[u32]>,
    ) -> Result<Option<RowOutput>, String>;
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Result<Vec<Vec<RowOutput>>, String>;
    fn commit(&mut self, slot: usize, keep: usize) -> Result<(), String>;
    fn propose(&mut self, slot: usize, tokens: &[u32], max: usize) -> Result<Vec<u32>, String>;
    fn graph_stats(&self) -> GraphStats;
    fn enable_prefix_cache(&mut self, snapshot_slots: usize, floor: u64);
    fn prefix_free_snapshots(&self) -> usize;
    fn can_snapshot_prefix(&self, len: usize) -> bool;
    fn alloc_snapshot(&mut self) -> Option<u32>;
    fn prefix_snapshot(&mut self, slot: usize, snap: u32, len: usize) -> Result<Vec<PageId>, String>;
    fn restore_prefix(&mut self, slot: usize, snap: u32, len: usize) -> Result<(), String>;
    fn release_prefix(&mut self, snap: u32);
}

impl Hy4Runtime for Hy4Model {
    fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }
    fn max_draft_tokens(&self) -> usize {
        self.cfg.dfly.max_draft_tokens()
    }
    fn prefill_chunk(&self) -> usize {
        Hy4Model::prefill_chunk(self)
    }
    fn quiesce(&mut self) -> Result<(), String> {
        self.stream.sync().map_err(|e| e.to_string())
    }
    fn begin_prefill(&mut self, slot: usize) {
        Hy4Model::begin_prefill(self, slot)
    }
    fn release(&mut self, slot: usize) {
        Hy4Model::release(self, slot)
    }
    fn prefill_ext_with_next(
        &mut self,
        slot: usize,
        start: u64,
        tokens: &[u32],
        candidates: usize,
        need_output: bool,
        next: Option<&[u32]>,
    ) -> Result<Option<RowOutput>, String> {
        let row = ForwardRow { slot, first_position: start, tokens };
        let mut rows = Hy4Model::forward_ext_with_next(self, &[row], candidates, true, need_output, next)?;
        Ok(if need_output { rows.remove(0).pop() } else { None })
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Result<Vec<Vec<RowOutput>>, String> {
        let rows: Vec<ForwardRow<'_>> =
            reqs.iter().map(|r| ForwardRow { slot: r.slot, first_position: r.first_position, tokens: &r.tokens }).collect();
        self.forward(&rows, candidates, false)
    }
    fn commit(&mut self, slot: usize, keep: usize) -> Result<(), String> {
        Hy4Model::commit(self, slot, keep)
    }
    fn propose(&mut self, slot: usize, tokens: &[u32], max: usize) -> Result<Vec<u32>, String> {
        Hy4Model::propose(self, slot, tokens, max)
    }
    fn graph_stats(&self) -> GraphStats {
        Hy4Model::graph_stats(self)
    }
    fn enable_prefix_cache(&mut self, snapshot_slots: usize, floor: u64) {
        Hy4Model::enable_prefix_cache(self, snapshot_slots, floor)
    }
    fn prefix_free_snapshots(&self) -> usize {
        Hy4Model::prefix_free_snapshots(self)
    }
    fn can_snapshot_prefix(&self, len: usize) -> bool {
        Hy4Model::can_snapshot_prefix(self, len)
    }
    fn alloc_snapshot(&mut self) -> Option<u32> {
        Hy4Model::alloc_snapshot(self)
    }
    fn prefix_snapshot(&mut self, slot: usize, snap: u32, len: usize) -> Result<Vec<PageId>, String> {
        Hy4Model::prefix_snapshot(self, slot, snap, len)
    }
    fn restore_prefix(&mut self, slot: usize, snap: u32, len: usize) -> Result<(), String> {
        Hy4Model::restore_prefix(self, slot, snap, len)
    }
    fn release_prefix(&mut self, snap: u32) {
        Hy4Model::release_prefix(self, snap)
    }
}

/// Rank-0 lockstep group leader driving [`Hy4Backend`].
pub struct Hy4TpLeader {
    pub leader: lockstep::TpLeader<Hy4Rt>,
}

impl Hy4TpLeader {
    pub fn new(leader: lockstep::TpLeader<Hy4Rt>) -> Self {
        Self { leader }
    }
}

impl Hy4Runtime for Hy4TpLeader {
    fn vocab_size(&self) -> usize {
        self.leader.inner().model.cfg.vocab
    }
    fn max_draft_tokens(&self) -> usize {
        self.leader.inner().model.cfg.dfly.max_draft_tokens()
    }
    fn prefill_chunk(&self) -> usize {
        self.leader.inner().model.prefill_chunk()
    }
    fn quiesce(&mut self) -> Result<(), String> {
        self.leader.flush().map_err(|e| e.to_string())
    }
    fn begin_prefill(&mut self, slot: usize) {
        if let Err(e) = self.leader.begin_slot(slot) {
            eprintln!("rexl3 level=error event=hy4_tp_begin_slot_err slot={slot} error=\"{e}\"");
        }
    }
    fn release(&mut self, slot: usize) {
        self.leader.end_slot(slot);
    }
    fn prefill_ext_with_next(
        &mut self,
        slot: usize,
        start: u64,
        tokens: &[u32],
        candidates: usize,
        need_output: bool,
        _next: Option<&[u32]>,
    ) -> Result<Option<RowOutput>, String> {
        let batch = prefill_batch(slot, start, tokens);
        let want = need_output.then_some(candidates);
        let c = self.leader.prefill_chunk(&batch, want).map_err(|e| e.to_string())?;
        Ok(c.map(|cand| RowOutput { ids: cand.ids.into_iter().map(|id| id as u32).collect(), values: cand.vals }))
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Result<Vec<Vec<RowOutput>>, String> {
        let batch = RowBatch::from_requests(reqs);
        let lens: Vec<usize> = reqs.iter().map(|r| r.tokens.len()).collect();
        let c = self.leader.window_candidates(&batch, candidates).map_err(|e| e.to_string())?;
        Ok(candidates_to_rows(c, &lens))
    }
    fn commit(&mut self, slot: usize, keep: usize) -> Result<(), String> {
        self.leader.commit(slot, keep);
        self.leader.guard().map_err(|e| e.to_string())
    }
    fn propose(&mut self, slot: usize, tokens: &[u32], max: usize) -> Result<Vec<u32>, String> {
        // DFly2.1 runs 100% solo on rank 0 using replicated DFly weights and replicated sparse Q4 KV cache.
        self.leader.guard().map_err(|e| e.to_string())?;
        self.leader.inner_mut().model.propose(slot, tokens, max)
    }
    fn graph_stats(&self) -> GraphStats {
        self.leader.inner().model.graph_stats()
    }
    fn enable_prefix_cache(&mut self, _snapshot_slots: usize, _floor: u64) {}
    fn prefix_free_snapshots(&self) -> usize {
        0
    }
    fn can_snapshot_prefix(&self, _len: usize) -> bool {
        false
    }
    fn alloc_snapshot(&mut self) -> Option<u32> {
        None
    }
    fn prefix_snapshot(&mut self, _slot: usize, _snap: u32, _len: usize) -> Result<Vec<PageId>, String> {
        Err("prefix cache is disabled for HY4 TP groups".into())
    }
    fn restore_prefix(&mut self, _slot: usize, _snap: u32, _len: usize) -> Result<(), String> {
        Err("prefix cache is disabled for HY4 TP groups".into())
    }
    fn release_prefix(&mut self, _snap: u32) {}
}
