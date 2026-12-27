//! Tensor-parallel boot and follower loop for HY4.1-Flash (`R in {2, 4}`).
//!
//! Mirrors `deepseek_v41/tp_boot.rs`: exchanges `NcclUniqueId` via `Rendezvous`, initializes `NcclTp`,
//! opportunistically upgrades small-message collectives to single-kernel NVLink 5 P2P (`TpP2p`),
//! registers abort/health watchdog hooks, and drives follower lockstep replay until leader shutdown.

use super::tp::{self, Hy4TpComm, TpTopology};
use super::tp_runtime::{self, BootGate, FollowerConfig, Rendezvous, TpTimeouts};
use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyPlan};
use crate::serve::TpOptions;
use gb_cuda::nccl::{NcclComm, NcclUniqueId};
use gb_cuda::rt::Stream;
use gb_cuda::tp_p2p::TpP2p;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn topology(tp: &TpOptions) -> TpTopology {
    TpTopology { rank: tp.rank, ranks: tp.ranks }
}

pub fn timeouts(tp: &TpOptions) -> TpTimeouts {
    TpTimeouts {
        connect: tp.connect_timeout,
        ready: tp.ready_timeout,
        peer: tp.peer_timeout,
        write: tp.peer_timeout,
        ..TpTimeouts::default()
    }
}

static GROUP_COMM: Mutex<Option<Arc<Hy4TpComm>>> = Mutex::new(None);

pub fn abort_group_comm() {
    let Some(c) = GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()).clone() else {
        return;
    };
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let _ = std::thread::Builder::new().name("hy4-tp-abort".into()).spawn(move || {
        c.abort();
        let _ = tx.send(());
    });
    let _ = rx.recv_timeout(Duration::from_secs(5));
}

pub fn group_comm_health() -> Option<String> {
    let c = GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()).clone();
    c.and_then(|c| c.async_error())
}

/// Establish `NcclTp` + optional direct NVLink P2P (`TpP2p`) over `Rendezvous`.
pub fn make_comm(topo: TpTopology, rv: &mut Rendezvous<'_, tp_runtime::Hy4Call>) -> Result<Arc<Hy4TpComm>, ModelError> {
    let n = NcclUniqueId::BYTES;
    let offer = if topo.rank == 0 {
        let id = NcclComm::new_unique_id()
            .map_err(|e| ModelError::Config(format!("ncclGetUniqueId: {e} (is libnccl on LD_LIBRARY_PATH / REXL3_NCCL_LIB?)")))?;
        Some(id.as_bytes().to_vec())
    } else {
        None
    };
    let bytes = rv.exchange_checked(offer, move |b: &[u8]| {
        if b.len() == n {
            return Ok(());
        }
        Err(format!("NCCL bootstrap is {} bytes, expected {n}", b.len()))
    })?;
    let id = NcclUniqueId::from_bytes(&bytes).ok_or_else(|| ModelError::Config("malformed NCCL unique id".into()))?;
    gb_cuda::rt::init_context()?;
    let t0 = std::time::Instant::now();
    let nccl = crate::families::nemotron_h_omni::tp_comm::NcclTp::init(topo, &id).map_err(|e| {
        ModelError::Config(format!("rank {}: ncclCommInitRank failed: {e} (library {})", topo.rank, NcclComm::library_path()))
    })?;
    let init_st = Stream::new_nonblocking().map_err(|e| ModelError::Config(format!("p2p init stream: {e}")))?;
    let p2p = match TpP2p::try_init_over_nccl(nccl.comm(), &init_st) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("rexl3 level=warn event=hy4_tp_p2p_fallback rank={} error=\"{e}\"", topo.rank);
            None
        }
    };
    eprintln!(
        "rexl3 event=hy4_tp_comm rank={} ranks={} transport={} library={} version={} init_s={:.2} env=\"{}\"",
        topo.rank,
        topo.ranks,
        if p2p.is_some() { "nvlink_p2p+nccl" } else { "nccl" },
        NcclComm::library_path(),
        NcclComm::version().unwrap_or(0),
        t0.elapsed().as_secs_f64(),
        gb_cuda::nccl::nccl_environment().join(" ")
    );
    let comm = Arc::new(Hy4TpComm::new(Arc::new(nccl), p2p));
    *GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()) = Some(comm.clone());
    Ok(comm)
}

/// Follower process entry point (rank >= 1 of `--tp-ranks 2|4`).
pub fn follow(_plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<(), ModelError> {
    let o = ctx.options;
    let tp =
        o.tp.as_ref()
            .filter(|t| t.is_group() && t.rank >= 1)
            .ok_or_else(|| ModelError::Config("a tensor-parallel follower needs --tp-ranks 2|4 --tp-rank R (R >= 1)".into()))?;
    tp::check_tp_plain(o)?;
    let t = timeouts(tp);
    let mut link = crate::lockstep::connect_leader_as(tp.rank, &tp.peer, t.connect, t.write)?;
    let planned = super::engine::plan_rank(o, Some(tp));
    let (plan, gate) = match planned {
        Ok(p) => p,
        Err(e) => {
            link.refuse(&format!("rank {}: {e}", tp.rank));
            return Err(e);
        }
    };
    eprintln!(
        "rexl3 event=hy4_tp_follower_plan rank={} peer={} slots={} max_context={} chunk={}",
        tp.rank, tp.peer, gate.slots, gate.max_context, gate.prefill_rows
    );
    gb_engine::boot::mark("tp_follower_planned", None);
    let topo = topology(tp);
    let t0 = std::time::Instant::now();
    let (rt, link) = tp_runtime::boot_follower(
        link,
        &gate,
        &t,
        |rv| make_comm(topo, rv),
        move |gate: &BootGate, comm| {
            super::engine::load_rank_rt(o, plan, gate.slots as usize, gate.prefill_rows as usize, Some(comm))
        },
    )?;
    eprintln!("rexl3 event=hy4_tp_follower_ready rank={} boot_s={:.1}", tp.rank, t0.elapsed().as_secs_f64());
    gb_engine::boot::mark("tp_follower_ready", None);
    let mut fc = FollowerConfig::new(t).with_rank(tp.rank);
    fc.stop = crate::serve::follower_stop_flag();
    fc.abort_hook = Some(Box::new(abort_group_comm));
    fc.health = Some(Arc::new(group_comm_health));
    let rank = tp.rank;
    fc.on_progress = Some(Box::new(move |s| {
        eprintln!(
            "rexl3 event=hy4_tp_follower_stats rank={rank} applied={} errors={} prefills={} windows={}",
            s.applied, s.errors, s.prefills, s.windows
        );
    }));
    match tp_runtime::run_follower(rt, link, fc)? {
        tp_runtime::FollowerExit::Shutdown(why) => {
            eprintln!("rexl3 event=hy4_tp_follower_exit rank={rank} reason=\"leader shutdown: {why}\"");
            Ok(())
        }
        tp_runtime::FollowerExit::Stopped => {
            eprintln!("rexl3 event=hy4_tp_follower_exit rank={rank} reason=\"stopped\"");
            Ok(())
        }
        tp_runtime::FollowerExit::LeaderLost(why) => Err(ModelError::StateLost(format!("rank 0 was lost: {why}"))),
    }
}
