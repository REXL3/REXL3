//! The boot of a Qwen3.8-Flash-Next group (`--tp-ranks 2..=8`): what a group cannot run is refused by name before the rendezvous; the
//! communicator (NCCL) is bootstrapped over the lockstep link; rank 0's engine runs over the leader ([`build_leader`]) and followers run
//! [`follow`]. The runtime and protocol are `tp.rs`; a rank's model is `model_tp.rs`.
//!
//! Every rank plans through `engine::plan_boot`: the non-expert trunk plus only its owned routed experts, no MTP head, and the DFlash2
//! draft on rank 0. The geometry rank 0 planned (slots, KV pages with the prefix cache's, context, prefill rows) is the gate's; a follower
//! must hold at least as much and is built with exactly rank 0's; the snapshot arena is sized on every rank by rank 0's budget
//! (`EnableSnapshots`). Without a TP group nothing here runs.

use super::backend::FlashNextBackend;
use super::engine::{finish_engine, plan_boot, Planned};
use super::model::FlashNextModel;
use super::tp::{self, BootGate, FnCall, FnFacts, Rendezvous, TpTimeouts};
use crate::error::ModelError;
use crate::families::nemotron_h_omni::tp::{TpComm, TpTopology};
use crate::families::nemotron_h_omni::tp_comm::NcclTp;
use crate::family::BuildCtx;
use crate::lockstep::{self, FollowerConfig, FollowerExit};
use crate::serve::{gib, ServeOptions, TpOptions};
use gb_cuda::nccl::{NcclComm, NcclUniqueId};
use gb_engine::{boot, ServeEngine};
use std::sync::{Arc, Mutex};

/// The most ranks a Flash-Next group supports with whole-expert ranges and owned-only loading.
pub const MAX_TP_RANKS: usize = 8;

/// The flags byte rank 0 appends to the NCCL unique id: the expert rule (`1` = `ExpertOwnership::range`, the only one built).
const FLAG_RANGE: u8 = 1;

pub fn timeouts(tp: &TpOptions) -> TpTimeouts {
    TpTimeouts {
        connect: tp.connect_timeout,
        ready: tp.ready_timeout,
        peer: tp.peer_timeout,
        write: tp.peer_timeout,
        ..TpTimeouts::default()
    }
}

/// What a Flash-Next group cannot run, refused by name before the rendezvous (rank 0 before it binds, a follower before it connects).
pub fn check_tp_options(o: &ServeOptions) -> Result<(), ModelError> {
    let Some(t) = o.tp.as_ref().filter(|t| t.is_group()) else { return Ok(()) };
    let mut why: Vec<String> = Vec::new();
    if t.ranks > MAX_TP_RANKS {
        why.push(format!("--tp-ranks {}: a Flash-Next group has at most {MAX_TP_RANKS} ranks", t.ranks));
    }
    if o.spec == gb_spec::SpecMode::Mtp {
        why.push(
            "--spec mtp (the MTP head is not built for a group: its prompt chunks run the fused CoopMK experts, which have no pairs \
             stage; boot the group with --spec auto and --draft DIR, the DFlash2 draft drafting on rank 0)"
                .into(),
        );
    }
    if o.slots_auto {
        why.push("a slot count left to the planner (pass --slots N, the same on every rank)".into());
    }
    if why.is_empty() {
        Ok(())
    } else {
        Err(ModelError::Config(format!("a Flash-Next tensor-parallel group does not support: {}", why.join("; "))))
    }
}

/// The group's communicator, kept for the abort hooks.
static GROUP_COMM: Mutex<Option<Arc<dyn TpComm>>> = Mutex::new(None);

/// Aborts this process's communicator, if one was made: the leader's `on_group_lost` hook and the follower's `abort_hook`.
pub fn abort_group_comm() {
    let c = GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()).clone();
    if let Some(c) = c {
        c.abort();
    }
}

/// The communicator's health as every rank asks it after a step and the lockstep watchdog polls it (`TpComm::async_error`), `None`
/// before a communicator exists.
pub fn group_comm_health() -> Option<String> {
    let c = GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()).clone();
    c.and_then(|c| c.async_error())
}

/// The communicator (`NcclTp`), bootstrapped over the rendezvous: rank 0 offers the unique id and the flags byte, every follower checks it
/// before it acknowledges, nobody joins a communicator another rank refused.
pub fn make_comm(topo: TpTopology, rv: &mut Rendezvous<'_>) -> Result<Arc<dyn TpComm>, ModelError> {
    let n = NcclUniqueId::BYTES;
    let offer = if topo.rank == 0 {
        let id = NcclComm::new_unique_id()
            .map_err(|e| ModelError::Config(format!("ncclGetUniqueId: {e} (is libnccl on LD_LIBRARY_PATH / REXL3_NCCL_LIB?)")))?;
        let mut b = id.as_bytes().to_vec();
        b.push(FLAG_RANGE);
        Some(b)
    } else {
        None
    };
    let check = move |b: &[u8]| -> Result<(), String> {
        if b.len() != n + 1 || b[n] != FLAG_RANGE {
            return Err(format!(
                "the communicator's bootstrap is {} bytes with flags {:?}, expected {} with {FLAG_RANGE} (the ranks run different builds)",
                b.len(),
                b.get(n),
                n + 1
            ));
        }
        Ok(())
    };
    let bytes = rv.exchange_checked(offer, check)?;
    let id = NcclUniqueId::from_bytes(&bytes[..n]).ok_or_else(|| ModelError::Config("the NCCL unique id is malformed".into()))?;
    gb_cuda::rt::init_context()?;
    let t0 = std::time::Instant::now();
    let comm = NcclTp::init(topo, &id).map_err(|e| {
        ModelError::Config(format!("rank {}: ncclCommInitRank failed: {e} (library {})", topo.rank, NcclComm::library_path()))
    })?;
    eprintln!(
        "rexl3 event=tp_comm family=qwen_flash_next rank={} ranks={} status=nccl experts=range init_s={:.2} env=\"{}\"",
        topo.rank,
        topo.ranks,
        t0.elapsed().as_secs_f64(),
        gb_cuda::nccl::nccl_environment().join(" ")
    );
    let comm: Arc<dyn TpComm> = Arc::new(comm);
    *GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()) = Some(comm.clone());
    Ok(comm)
}

/// This rank's gate: the pack's identity (computed whatever the cache), the geometry it planned, its facts.
fn gate_of(o: &ServeOptions, p: &Planned, tp: &TpOptions) -> Result<BootGate, ModelError> {
    let pack = super::engine::pack_header_fingerprint_of(&o.model_dir, &p.pack.as_ref().expect("planned pack").ck)?;
    let graphs = super::model::arithmetic_switches().iter().any(|(k, v)| *k == "REXL3_GRAPHS" && *v);
    Ok(BootGate::new(
        pack,
        0,
        p.slots as u32,
        p.pool_pages as u64,
        p.max_context as u64,
        o.prefill_chunk as u32,
        FnFacts::of(o, graphs),
    )
    .at(tp.rank, tp.ranks))
}

/// One rank's model: its trunk and owned routed experts without the MTP head, made a rank of the group over `comm`.
fn load_rank(
    o: &ServeOptions,
    p: &mut Planned,
    mo: super::model::ModelOptions,
    comm: Arc<dyn TpComm>,
) -> Result<FlashNextModel, ModelError> {
    let mut m = FlashNextModel::load_from(
        &o.model_dir,
        p.pack.as_ref().expect("planned pack"),
        p.weights.as_ref().expect("planned weight map"),
        mo,
        false,
    )
    .map_err(|e| {
        crate::serve::allocation_error(
            "Flash-Next weights and engine buffers",
            e,
            p.weight_bytes.saturating_add(p.plan.planned_bytes(p.slots)),
            o.floor_bytes,
            p.host.as_ref(),
        )
    })?;
    // The rank's load is the last consumer of its shared scan.
    p.pack = None;
    p.weights = None;
    m.enable_tp(comm)?;
    // Started after the rank's last boot allocation: rank 0's engine build (`finish_engine`), a follower's first applied call
    // (`tp::FnRt::apply_call`).
    if p.background_warm {
        super::ngram::defer_background_warm(m.ngram_table());
    }
    Ok(m)
}

/// Rank 0: plans, waits for every follower at the gate, boots the group (each rank loads), then builds the engine over the leader exactly
/// as one node builds it over its model.
pub fn build_leader(
    o: &ServeOptions,
    listener: &std::net::TcpListener,
    tp_o: &TpOptions,
) -> Result<Box<dyn ServeEngine>, ModelError> {
    let t = timeouts(tp_o);
    let mut p = plan_boot(o, Some(0))?;
    let gate = gate_of(o, &p, tp_o)?;
    eprintln!(
        "rexl3 event=tp_leader_waiting family=qwen_flash_next peer={} ranks={} slots={} kv_pages={} max_context={} prefill_rows={} weights_gib={:.2} draft={} nccl=\"{}\"",
        tp_o.peer,
        tp_o.ranks,
        gate.slots,
        gate.kv_pages,
        gate.max_context,
        gate.prefill_rows,
        gib(p.weight_bytes),
        p.draft.is_some(),
        gate.nccl
    );
    let links = lockstep::accept_group(listener, &gate, &t)?;
    let topo = TpTopology { rank: tp_o.rank, ranks: tp_o.ranks };
    let t0 = std::time::Instant::now();
    let mut draft = p.draft.take();
    let mo = p.model_options(o.prefill_chunk);
    let leader = lockstep::boot_leader_group(
        links,
        &gate,
        &t,
        |rv| make_comm(topo, rv),
        |comm| {
            let mut m = load_rank(o, &mut p, mo, comm)?;
            // before the snapshot arena (`EnableSnapshots`, after the boot) and before any forward (the taps)
            if let Some(d) = draft.take() {
                m.enable_dflash(d.draft, d.weight_bytes, d.sub_head_bytes)?;
            }
            Ok(tp::FnRt::new(m))
        },
    )?;
    leader.on_group_lost(Box::new(abort_group_comm));
    leader.on_comm_health(Arc::new(group_comm_health));
    boot::mark("tp_group_ready", None);
    eprintln!("rexl3 event=tp_group_ready family=qwen_flash_next ranks={} boot_s={:.1}", tp_o.ranks, t0.elapsed().as_secs_f64());
    let engine = finish_engine(o, p, |_, _| {
        let adaptive = std::env::var("REXL3_MTP_ADAPT").map_or(true, |v| v != "0");
        Ok(FlashNextBackend::with_runtime(leader, o.prefill_chunk, 0, adaptive))
    })?;
    Ok(Box::new(engine))
}

/// A follower: connects first (so a planning failure is told to rank 0), plans as rank 0 does, boots with rank 0's geometry and replays its
/// calls until it shuts down.
pub fn follow(ctx: &BuildCtx<'_>) -> Result<(), ModelError> {
    let o = ctx.options;
    let tp_o =
        o.tp.as_ref()
            .filter(|t| t.is_group() && t.rank >= 1)
            .ok_or_else(|| ModelError::Config("a tensor-parallel follower needs --tp-ranks 2..=8 and --tp-rank >= 1".into()))?;
    check_tp_options(o)?;
    let t = timeouts(tp_o);
    let mut link = lockstep::connect_leader_as::<FnCall>(tp_o.rank, &tp_o.peer, t.connect, t.write)?;
    let planned = plan_boot(o, Some(tp_o.rank)).and_then(|p| gate_of(o, &p, tp_o).map(|g| (p, g)));
    let (mut p, gate) = match planned {
        Ok(x) => x,
        Err(e) => {
            link.refuse(&format!("rank {} cannot plan: {e}", tp_o.rank));
            return Err(e);
        }
    };
    eprintln!(
        "rexl3 event=tp_follower_plan family=qwen_flash_next rank={} peer={} slots={} kv_pages={} max_context={} prefill_rows={} weights_gib={:.2}",
        tp_o.rank,
        tp_o.peer,
        gate.slots,
        gate.kv_pages,
        gate.max_context,
        gate.prefill_rows,
        gib(p.weight_bytes)
    );
    boot::mark("tp_follower_planned", None);
    let topo = TpTopology { rank: tp_o.rank, ranks: tp_o.ranks };
    let t0 = std::time::Instant::now();
    let (rt, link) = lockstep::boot_follower(
        link,
        &gate,
        &t,
        |rv| make_comm(topo, rv),
        |leader: &BootGate, comm| {
            // rank 0's geometry, exactly (this rank may hold more)
            let mo = super::model::ModelOptions {
                slots: leader.slots as usize,
                kv_pages: leader.kv_pages as usize,
                max_context: leader.max_context as usize,
                prefill_rows: leader.prefill_rows as usize,
                warm: p.want_warm,
                kv_fmt: p.kv_fmt,
            };
            let m = load_rank(o, &mut p, mo, comm)?;
            Ok(tp::FnRt::new(m).with_deferred_warm(p.background_warm))
        },
    )?;
    eprintln!("rexl3 event=tp_follower_ready family=qwen_flash_next boot_s={:.1}", t0.elapsed().as_secs_f64());
    boot::mark("tp_follower_ready", None);
    let mut fc = FollowerConfig::new(t).with_rank(tp_o.rank);
    fc.stop = crate::serve::follower_stop_flag();
    fc.abort_hook = Some(Box::new(abort_group_comm));
    fc.health = Some(Arc::new(group_comm_health));
    let rank = tp_o.rank;
    fc.on_progress = Some(Box::new(move |s| {
        eprintln!(
            "rexl3 event=tp_follower_stats family=qwen_flash_next applied={} errors={} prefills={} windows={} rank={rank}",
            s.applied, s.errors, s.prefills, s.windows
        );
    }));
    match lockstep::run_follower(rt, link, fc)? {
        FollowerExit::Shutdown(why) => {
            eprintln!("rexl3 event=tp_follower_exit reason=\"leader shutdown: {why}\"");
            Ok(())
        }
        FollowerExit::Stopped => {
            eprintln!("rexl3 event=tp_follower_exit reason=\"stopped\"");
            Ok(())
        }
        FollowerExit::LeaderLost(why) => Err(ModelError::StateLost(format!("rank 0 was lost: {why}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_group_accepts_two_through_eight_ranks_and_refuses_unsupported_options_by_name() {
        let mut o = ServeOptions::new("/nonexistent".into());
        assert!(check_tp_options(&o).is_ok(), "one node: nothing to refuse");
        o.tp = Some(TpOptions::new(2, 0, "127.0.0.1:29600"));
        o.spec = gb_spec::SpecMode::Auto;
        o.slots_auto = false;
        assert!(check_tp_options(&o).is_ok(), "{:?}", check_tp_options(&o));
        o.spec = gb_spec::SpecMode::Mtp;
        let e = check_tp_options(&o).unwrap_err().to_string();
        assert!(e.contains("--spec mtp") && e.contains("--draft"), "{e}");
        o.spec = gb_spec::SpecMode::Auto;
        o.slots_auto = true;
        assert!(check_tp_options(&o).unwrap_err().to_string().contains("--slots N"));
        o.slots_auto = false;
        for ranks in 2..=MAX_TP_RANKS {
            o.tp = Some(TpOptions::new(ranks, 0, "127.0.0.1:29600"));
            assert!(check_tp_options(&o).is_ok(), "TP={ranks}: {:?}", check_tp_options(&o));
        }
        o.tp = Some(TpOptions::new(9, 0, "127.0.0.1:29600"));
        assert!(check_tp_options(&o).unwrap_err().to_string().contains("--tp-ranks 9"));
    }
}
