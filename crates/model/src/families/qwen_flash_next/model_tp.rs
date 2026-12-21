//! A Qwen3.8-Flash-Next model as ONE RANK of a tensor-parallel group: whole-expert ownership of the routed experts,
//! everything else replicated, deterministic for its topology, and row-invariant across prefill chunking (D125).
//! TP output is NOT promised to match TP=1: the local owned-slot combine and the cross-rank sum re-associate terms.
//!
//! **What changes on a rank.** Only the routed experts of a MoE layer (and the shared expert's slot in a window, which rank 0 computes).
//! The router runs on every rank (replicated weights, identical picks and weights). Windows and every prefill chunk — SP,
//! non-SP and an unaligned tail alike — combine owned slots locally into `[rows, hidden]` f32. The cross-rank reduction
//! then gathers the dense per-rank partials as bytes and adds them with `sum_slots_f32` in canonical rank order
//! `rank 0 + rank 1 + ... + rank R-1`. It never uses NCCL's size-dependent ring reduction order. Consequently every
//! row has the same association whether its chunk took SP or replicated prefill, at every offered rank count.
//!
//! The non-capturable loopback uses the same local-combine and canonical reduction as NCCL at every offered rank count.
//!
//! **What does not change.** The GDN and attention mixers with their KV, the QSA indexer, the PLE stage (its table is host-mapped), the
//! hyper-connection mixers, the embedding and the head (whole on every rank: the DFlash2 draft on rank 0 reads it). A model without
//! [`FlashNextModel::enable_tp`] never reads any of this.
//!
//! **Graphs.** With a capturable communicator (NCCL) a rank's windows are captured like one node's, the exchange inside the graph; a rank
//! captures only after it has issued a collective eagerly (NCCL connects its peers on the first), and the graph key is a function of the
//! batch, so all ranks capture and replay the same shapes in the same order. The loopback communicator synchronises the host: graphs off.

use super::FlashNextModel;
use crate::error::ModelError;
use crate::families::nemotron_h_omni::tp::TpComm;
use gb_cuda::moe::{ExpertOwnership, MoeDims, OwnScratch};
use gb_cuda::{fmoe, DevBuf, Stream};
use std::sync::Arc;

/// The rank's collective and its share of the routed experts.
pub struct FlashNextTp {
    comm: Arc<dyn TpComm>,
    own: ExpertOwnership,
    /// i32 `[experts + 1]`: 1 for the experts this rank computes in a window (the shared expert, entry `experts`, on rank 0).
    own_window: DevBuf,
    /// The grouped prefill's mask of the rank's experts over the whole bank.
    os: OwnScratch,
    graphs: bool,
    /// The `[rows, hidden]` local-combine path, overlapped with the replicated shared expert.
    partial: Option<PartialPrefill>,
    /// Dense rank partials for the fixed-order reduction. One allocation serves prefill and decode windows.
    canonical: Option<CanonicalReduce>,
    /// Bytes this rank put through the collective and how many exchanges (issued by the host: eagerly or into a graph being captured).
    pub exchanged_bytes: u64,
    pub exchanges: u64,
}

impl FlashNextTp {
    /// The rank's position in its group.
    pub fn rank_of(&self) -> (usize, usize) {
        let t = self.comm.topology();
        (t.rank, t.ranks)
    }

    /// The routed experts this rank owns.
    pub fn ownership(&self) -> &ExpertOwnership {
        &self.own
    }

    /// May this rank capture a window now: graphs are on for it and it has issued a collective eagerly.
    pub(super) fn graphs_ready(&self) -> bool {
        self.graphs && self.exchanges > 0
    }

    /// Whether prefill combines owned experts locally before a smaller, overlapped collective.
    pub(super) fn uses_partial_prefill(&self) -> bool {
        self.partial.is_some()
    }

    pub(super) fn allgather_bytes(
        &mut self,
        buf: &mut DevBuf,
        off: usize,
        rank_bytes: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        self.comm.allgather_bytes(buf, off, rank_bytes, st)?;
        self.exchanged_bytes += (rank_bytes * self.comm.topology().ranks) as u64;
        self.exchanges += 1;
        Ok(())
    }

    fn exchange(&mut self, buf: &mut DevBuf, off: usize, bytes: usize, st: &Stream) -> Result<(), ModelError> {
        if let Some(canonical) = self.canonical.as_mut() {
            Self::canonical_sum(self.comm.as_ref(), canonical, buf, off, bytes / 4, st)?;
            self.exchanged_bytes += (bytes * (self.comm.topology().ranks - 1)) as u64;
        } else {
            self.comm.allreduce_sum_f32(buf, off, bytes / 4, st)?;
            self.exchanged_bytes += bytes as u64;
        }
        self.exchanges += 1;
        Ok(())
    }

    /// Sum dense partials in canonical rank order. AllGather moves bytes only; the same fixed-order
    /// kernel on every rank performs every floating-point addition, independent of `count`.
    fn canonical_sum(
        comm: &dyn TpComm,
        canonical: &mut CanonicalReduce,
        buf: &mut DevBuf,
        off: usize,
        count: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let topo = comm.topology();
        let rank_bytes = count.checked_mul(4).ok_or_else(|| ModelError::Config("canonical reduction size overflow".into()))?;
        assert!(off % 4 == 0 && off + rank_bytes <= buf.bytes());
        assert!(topo.ranks * rank_bytes <= canonical.gathered.bytes());
        canonical.gathered.copy_range_from(topo.rank * rank_bytes, buf, off, rank_bytes, st)?;
        comm.allgather_bytes(&mut canonical.gathered, 0, rank_bytes, st)?;
        let operands: Vec<gb_cuda::nccl::SumOperand> =
            (0..topo.ranks).map(|rank| gb_cuda::nccl::SumOperand::Buf(&canonical.gathered, rank * rank_bytes)).collect();
        gb_cuda::nccl::sum_slots_f32(buf, off, &operands, count, st)?;
        Ok(())
    }

    /// A window's experts. Every group combines the owned slots locally and exchanges only `[rows, hidden]` f32 before casting
    /// to bf16. With no canonical scratch (a legacy test double) the pair-buffer path remains available.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn window_experts(
        &mut self,
        x: &DevBuf,
        logits: &DevBuf,
        shared_gate: &DevBuf,
        tables: &gb_cuda::fn_moe::ExpertTables<'_>,
        shape: fmoe::Shape,
        ws: &mut DevBuf,
        moe_out_f32: &mut DevBuf,
        out: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), ModelError> {
        if self.canonical.is_some() {
            fmoe::forward_pairs_unfilled(
                x,
                logits,
                fmoe::LogitsDtype::Bf16,
                shared_gate,
                tables,
                &self.own_window,
                shape,
                fmoe::SwigluLimit::default(),
                ws,
                st,
            )?;
            fmoe::combine_owned_f32(ws, &self.own_window, moe_out_f32, shape, st)?;
            self.exchange(moe_out_f32, 0, shape.t * shape.h * 4, st)?;
            fmoe::cast_f32_to_bf16(moe_out_f32, out, shape.t * shape.h, st)?;
        } else {
            fmoe::forward_pairs(
                x,
                logits,
                fmoe::LogitsDtype::Bf16,
                shared_gate,
                tables,
                &self.own_window,
                shape,
                fmoe::SwigluLimit::default(),
                ws,
                st,
            )?;
            let (off, bytes) = fmoe::pair_rows(shape);
            self.exchange(ws, off, bytes, st)?;
            fmoe::combine(ws, out, shape, st)?;
        }
        Ok(())
    }

    /// Start a prompt chunk's partial-combine collective. The caller runs the replicated shared expert on `st` before
    /// [`FlashNextTp::finish_prefill_partial`]. Only the compact `[rows, hidden]` output crosses the collective.
    pub(super) fn begin_prefill_partial(
        &mut self,
        ex: &gb_cuda::moe::MoeExperts,
        x: &DevBuf,
        rows: usize,
        dims: &MoeDims,
        pf: &mut gb_cuda::moe_prefill::PrefillScratch,
        out_f32: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), ModelError> {
        ex.run_prefill_pairs_unfilled(x, gb_cuda::exl3_linear::Dtype::BF16, rows, pf, &mut self.os, st)?;
        gb_cuda::moe::combine_pairs_local_f32(&pf.y_pairs, self.os.pick_local(), &pf.wts_f32, out_f32, rows, dims, st)?;
        let Self { comm, canonical, partial, exchanged_bytes, exchanges, .. } = self;
        let partial = partial.as_mut().expect("the caller checked uses_partial_prefill");
        partial.ready.record(st)?;
        gb_cuda::graph::wait(&partial.cs, &partial.ready)?;
        Self::canonical_sum(
            comm.as_ref(),
            canonical.as_mut().expect("partial implies canonical"),
            out_f32,
            0,
            rows * dims.hidden,
            &partial.cs,
        )?;
        partial.done.record(&partial.cs)?;
        *exchanged_bytes += (rows * dims.hidden * 4 * (comm.topology().ranks - 1)) as u64;
        *exchanges += 1;
        Ok(())
    }

    /// Sequence-parallel variant: the routed experts still cover every row. The same canonical full reduction as
    /// non-SP prefill runs before the caller reads only this rank's row slice; this deliberately avoids ReduceScatter's
    /// size-dependent association at 3+ ranks. The shared expert runs concurrently on the caller's stream.
    pub(super) fn begin_prefill_partial_sp(
        &mut self,
        ex: &gb_cuda::moe::MoeExperts,
        x: &DevBuf,
        rows: usize,
        dims: &MoeDims,
        pf: &mut gb_cuda::moe_prefill::PrefillScratch,
        out_f32: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), ModelError> {
        ex.run_prefill_pairs_unfilled(x, gb_cuda::exl3_linear::Dtype::BF16, rows, pf, &mut self.os, st)?;
        gb_cuda::moe::combine_pairs_local_f32(&pf.y_pairs, self.os.pick_local(), &pf.wts_f32, out_f32, rows, dims, st)?;
        let Self { comm, canonical, partial, exchanged_bytes, exchanges, .. } = self;
        let partial = partial.as_mut().expect("the caller checked uses_partial_prefill");
        partial.ready.record(st)?;
        gb_cuda::graph::wait(&partial.cs, &partial.ready)?;
        Self::canonical_sum(
            comm.as_ref(),
            canonical.as_mut().expect("partial implies canonical"),
            out_f32,
            0,
            rows * dims.hidden,
            &partial.cs,
        )?;
        partial.done.record(&partial.cs)?;
        *exchanged_bytes += (rows * dims.hidden * 4 * (comm.topology().ranks - 1)) as u64;
        *exchanges += 1;
        Ok(())
    }

    /// Order `st` after the partial-combine collective. This also protects `out_f32` from the next layer's writer.
    pub(super) fn finish_prefill_partial(&mut self, st: &Stream) -> Result<(), ModelError> {
        let partial = self.partial.as_mut().expect("the caller checked uses_partial_prefill");
        gb_cuda::graph::wait(st, &partial.done)?;
        Ok(())
    }

    /// A prompt chunk's routed experts on the picks and f32 weights in `pf`: pairs, exchange, the f32-weight combine into `out_f32`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_experts(
        &mut self,
        ex: &gb_cuda::moe::MoeExperts,
        x: &DevBuf,
        rows: usize,
        dims: &MoeDims,
        pf: &mut gb_cuda::moe_prefill::PrefillScratch,
        out_f32: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), ModelError> {
        ex.run_prefill_pairs(x, gb_cuda::exl3_linear::Dtype::BF16, rows, pf, &mut self.os, st)?;
        let bytes = rows * dims.topk * dims.hidden * 4;
        self.exchange(&mut pf.y_pairs, 0, bytes, st)?;
        gb_cuda::moe::combine_pairs_f32(&pf.y_pairs, &pf.pick, &pf.wts_f32, None, out_f32, rows, dims, st)?;
        Ok(())
    }
}

/// `[ranks][max_rows][hidden]` f32: every rank's dense local combine, gathered without arithmetic.
/// The reduction kernel reads these slices in ascending rank order. This is larger than ReduceScatter
/// scratch but is the explicit price of row-invariant dense summation at arbitrary rank counts.
struct CanonicalReduce {
    gathered: DevBuf,
}

impl CanonicalReduce {
    fn new(dims: &MoeDims, max_rows: usize, ranks: usize) -> Result<Self, ModelError> {
        let bytes = ranks
            .checked_mul(max_rows)
            .and_then(|n| n.checked_mul(dims.hidden))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| ModelError::Config("canonical reduction allocation overflow".into()))?;
        Ok(Self { gathered: DevBuf::zeroed(bytes)? })
    }

    fn bytes(&self) -> u64 {
        self.gathered.bytes() as u64
    }
}

/// A compact partial-combine collective on its own stream. Events and streams allocate no model VRAM.
struct PartialPrefill {
    cs: Stream,
    ready: gb_cuda::rt::Event,
    done: gb_cuda::rt::Event,
}

impl PartialPrefill {
    fn new() -> Result<Self, ModelError> {
        Ok(Self { cs: Stream::new_nonblocking()?, ready: gb_cuda::rt::Event::new()?, done: gb_cuda::rt::Event::new()? })
    }
}

/// Device bytes reserved by `NcclTp` for the process-wide collective policy's one-shot staging slots,
/// plus this model's dense canonical-reduction gather. The latter also covers a 64-row decode window
/// when a test uses a smaller prefill chunk.
pub fn rank_extra_bytes(dims: &MoeDims, max_rows: usize, ranks: usize) -> Result<u64, ModelError> {
    let policy = crate::families::nemotron_h_omni::tp_comm::CollectivePolicy::process()
        .map_err(|e| ModelError::Config(format!("collective policy: {e}")))?;
    if ranks < 2 {
        return Ok(0);
    }
    let staging =
        if policy.max_bytes == 0 { 0 } else { (ranks - 1) * gb_cuda::nccl::NcclComm::oneshot_slot_bytes(policy.max_bytes) };
    let canonical = ranks
        .checked_mul(max_rows.max(super::WINDOW_ROWS))
        .and_then(|n| n.checked_mul(dims.hidden))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| ModelError::Config("canonical reduction allocation overflow".into()))?;
    Ok((staging + canonical) as u64)
}

/// Whether a rank with a communicator that is `capturable` runs its windows through graphs: the model's own graphs on (`REXL3_GRAPHS`,
/// a Hello fact) and a collective that can be captured (NCCL; the loopback group synchronises the host).
pub fn rank_graphs(capturable: bool, model_graphs: bool) -> bool {
    capturable && model_graphs
}

impl FlashNextModel {
    /// Make this model one rank of a group whose collective is `comm`: it owns `ExpertOwnership::range(experts, rank, ranks)` of every MoE
    /// layer's routed experts (the shared expert's window slot on rank 0). Must come before the first forward. Needs the grouped prefill
    /// on every MoE layer (the CoopMK fallback has no pairs stage), and no MTP head (its layer's prompt chunk runs CoopMK).
    pub fn enable_tp(&mut self, comm: Arc<dyn TpComm>) -> Result<(), ModelError> {
        let topo = comm.topology();
        let (rank, ranks) = (topo.rank, topo.ranks);
        if self.tp.is_some() {
            return Err(ModelError::Config("this model is a rank of a group already".into()));
        }
        if !self.graphs.is_empty() {
            return Err(ModelError::Config("a model joins its group before its first window".into()));
        }
        if self.w.mtp.is_some() {
            return Err(ModelError::NotBuilt(
                "the MTP head is not built for tensor parallelism (its prompt chunks run the fused CoopMK experts): boot the group \
                 with --draft (the DFlash2 draft drafts on rank 0)"
                    .into(),
            ));
        }
        let (ne, topk, h, inter) = (self.cfg.experts, self.cfg.experts_per_tok, self.cfg.hidden, self.cfg.moe_intermediate);
        let dims = super::flash_next_moe_dims(h, inter, ne, topk)
            .ok_or_else(|| ModelError::Config("the Flash-Next MoE shape has no grouped prefill".into()))?;
        if self.moe_pf.is_none() || self.moe_experts.iter().any(Option::is_none) {
            return Err(ModelError::Config(
                "a rank of a group runs the grouped MoE prefill on every layer (REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL must stay on)".into(),
            ));
        }
        let own = ExpertOwnership::range(ne, rank, ranks).map_err(|e| ModelError::Config(format!("expert ownership: {e:?}")))?;
        if self.w.own.as_ref().is_some_and(|loaded| loaded != &own) {
            return Err(ModelError::Config(format!(
                "the loaded expert ownership does not match rank {rank} of {ranks}: reload with this rank's ExpertOwnership"
            )));
        }
        let reduced = self.moe_experts.iter().all(|ex| ex.as_ref().is_some_and(|e| e.ownership() == Some(&own)));
        if self.w.own.is_some() && !reduced {
            return Err(ModelError::Config(
                "a reduced rank load did not build every grouped prefill bank with its ownership".into(),
            ));
        }
        let window: Vec<i32> = (0..=ne).map(|e| i32::from(if e == ne { rank == 0 } else { own.owns(e) })).collect();
        let os = if reduced {
            OwnScratch::new(&dims, self.opts.prefill_rows)?
        } else {
            OwnScratch::masked(&dims, self.opts.prefill_rows, &own)?
        };
        let capturable = comm.capturable();
        let graphs = rank_graphs(capturable, self.use_graphs);
        // Every group, including the in-process loopback gate, uses the same combine and canonical reduction.
        let partial = (ranks >= 2).then(|| PartialPrefill::new()).transpose()?;
        let canonical = (ranks >= 2)
            .then(|| CanonicalReduce::new(&dims, self.opts.prefill_rows.max(super::WINDOW_ROWS), ranks))
            .transpose()?;
        eprintln!(
            "rexl3 event=flash_next_tp rank={rank} ranks={ranks} experts={:?} shared_expert_window={} graphs={graphs} reduction=canonical-rank-order",
            own.owned().first().zip(own.owned().last()).map(|(a, b)| *a..*b + 1),
            rank == 0
        );
        self.tp = Some(FlashNextTp {
            comm,
            own,
            own_window: DevBuf::from_slice(&window)?,
            os,
            graphs,
            partial,
            canonical,
            exchanged_bytes: 0,
            exchanges: 0,
        });
        Ok(())
    }

    pub fn tp(&self) -> Option<&FlashNextTp> {
        self.tp.as_ref()
    }
}

impl FlashNextTp {
    /// Device bytes this rank's group machinery allocated besides the model's own.
    pub fn allocated_bytes(&self) -> u64 {
        self.canonical.as_ref().map_or(0, CanonicalReduce::bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_plan_the_dense_canonical_gather_instead_of_pair_swap_scratch() {
        let dims = MoeDims { hidden: 2560, inter: 640, experts: 512, topk: 10, scale: 1.0, limit: 0.0 };
        for ranks in 2..=8 {
            assert_eq!(rank_extra_bytes(&dims, 1024, ranks).unwrap(), (ranks * 1024 * 2560 * 4) as u64, "TP={ranks}");
        }
        assert_eq!(rank_extra_bytes(&dims, 1, 1).unwrap(), 0);
        assert_eq!(rank_extra_bytes(&dims, 1, 4).unwrap(), (4 * 64 * 2560 * 4) as u64, "decode window coverage");
    }
}
