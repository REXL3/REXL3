//! The boot of a two-rank NemoChonk group: the communicator, one rank's half of the model, rank 0's engine ([`build_group`]) and
//! the follower process ([`follow`]).
//!
//! **Both ranks run one function** ([`load_rank`]) after the gate. It loads the rank's share, and sizes the slots and the prefix
//! cache from the free memory of the rank that has least: each rank computes what it could hold and the ranks take the smaller
//! figure over the communicator ([`agree`]), so slot `i`, snapshot `j` and page `p` exist on both. A rank that fails before such a
//! point votes [`FAILED`], so its peer refuses at once instead of waiting inside a collective. With `--prefix-cache pool` the ranks agree on
//! the smaller room before either allocates, plan the pool from it, and refuse unless both plans have the same pages and snapshots
//! ([`agreed_pool`]).
//!
//! **Images are rank 0's.** It alone loads the tower and holds what the images take ([`ImageTerms`]), so its room is the smaller one and the
//! group's slots and cache follow from it. The other rank gets each slice's rows with the call (`tp_runtime`); what it was asked about
//! images is neither read nor compared.
//!
//! **The transport is the group's, never a rank's.** `REXL3_TP_TRANSPORT` is compared in the Hello, and `auto` takes RoCE only when
//! both ranks connected it; which path a message takes is then a function of its size, the same on both ranks.

use super::backend::{Drafter, NemoChonkBackend};
use super::config::{NemoChonkConfig, VOCAB};
use super::engine::{
    boot_room_with, cache_budget, check_before_load, memory_plan_with, pool_cache_fact, pool_plan, prefix_cache_line,
    prompt_call_rows, publish_images, resident_tensor_bytes, slot_terms, slots_for, weight_count, ImageTerms, COPY_DRAFTS,
    CUT_POLICY,
};
use super::forward::{Forward, ForwardError, MAX_ROWS};
use super::memory::{boot_reserve, fixed_buffer_lines_of, graph_cache_lines_of, memory_profile_for, prefix_unit_bytes_of};
use super::mtp_device::DeviceMtp;
use super::split::Share;
use super::tp_arm::Arms;
use super::tp_runtime::{pack_identity, BootGate, Facts, Group, Rank, Rendezvous};
use super::vision::ImageTower;
use super::weights::{MtpWeights, NemoChonkWeights};
use crate::error::ModelError;
use crate::families::nemotron_h_omni::tp::{TpComm, TpTopology};
use crate::families::nemotron_h_omni::tp_boot::{abort_bounded, default_nccl_channels, timeouts, topology, ABORT_BOUND};
use crate::families::nemotron_h_omni::tp_comm::NcclTp;
use crate::families::nemotron_h_omni::tp_roce::{self, Connected, RoceTp, SitePlan, Transport};
use crate::family::BuildCtx;
use crate::loadctx::LoadCtx;
use crate::lockstep::{self, FollowerConfig, FollowerExit};
use crate::memory::MemoryOptions;
use crate::pack::Pack;
use crate::plan::MemoryPlan;
use crate::serve::{gib, mem_available, memory_options, ServeOptions, TpOptions};
use gb_cuda::nccl::{NcclComm, NcclUniqueId};
use gb_cuda::nck_geom::Geom;
use gb_cuda::rt::HostStage;
use gb_cuda::{DevBuf, Stream};
use gb_engine::{boot, Drafter as EngineDrafter, Engine, EngineConfig, NoDrafts};
use gb_sched::prefix::CacheBudget;
use gb_sched::{CostModel, MemoryProfile, ModelMemory};
use gb_spec::CopyDrafter;
use std::sync::{Arc, Mutex};

/// The RoCE transport's sites, bytes. A decode row's exchanges are 2.5 KiB (the Gated DeltaProduct), 5.5 KiB (a feed-forward's
/// output), 8 KiB (the attention), 22 KiB (the dense hidden row), 60 KiB (the experts' pairs) and 512 KiB (the logits); a verify
/// window multiplies them by its rows. Larger messages (a prompt call's) go over NCCL.
pub const ROCE_SITES: [usize; 11] =
    [8 << 10, 16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 512 << 10, 1 << 20, 2 << 20, 4 << 20, 8 << 20];

fn site_plan() -> SitePlan {
    SitePlan::step(&ROCE_SITES).with_sum_max(8 << 20)
}

fn config_error(what: &str) -> impl Fn(ForwardError) -> ModelError + '_ {
    move |e| match e {
        ForwardError::Cuda(c) => ModelError::Cuda(c),
        ForwardError::Shape(s) => ModelError::Config(format!("{what}: {s}")),
    }
}

// ------------------------------------------------------------------------------------------------------------- the communicator

/// This process's communicator, for the watchdog's abort and health poll.
static GROUP_COMM: Mutex<Option<Arc<dyn TpComm>>> = Mutex::new(None);

fn group_comm() -> Option<Arc<dyn TpComm>> {
    GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

/// Ends every collective of this process (a stuck one returns with an error), waiting a bounded time.
pub fn abort_group_comm() {
    if let Some(c) = group_comm() {
        abort_bounded(c, ABORT_BOUND);
    }
}

/// What the communicator recorded of a failed exchange: asked after every call ([`Rank::watched`]) and by the watchdog.
pub fn group_comm_health() -> Option<String> {
    group_comm().and_then(|c| c.async_error())
}

/// Joins the group's communicator: rank 0 offers the NCCL id over the rendezvous, every rank checks it before any joins, and RoCE is
/// connected over NCCL when the setting asks for it or allows it.
pub fn make_comm(topo: TpTopology, rv: &mut Rendezvous<'_>) -> Result<Arc<dyn TpComm>, ModelError> {
    default_nccl_channels();
    let offer = match topo.rank {
        0 => Some(
            NcclComm::new_unique_id()
                .map_err(|e| {
                    ModelError::Config(format!("ncclGetUniqueId: {e} (is libnccl on LD_LIBRARY_PATH / REXL3_NCCL_LIB?)"))
                })?
                .as_bytes()
                .to_vec(),
        ),
        _ => None,
    };
    let bytes = rv.exchange_checked(offer, |b: &[u8]| match b.len() == NcclUniqueId::BYTES {
        true => Ok(()),
        false => Err(format!("the communicator's bootstrap is {} bytes, expected {}", b.len(), NcclUniqueId::BYTES)),
    })?;
    let id = NcclUniqueId::from_bytes(&bytes).ok_or_else(|| ModelError::Config("the NCCL unique id is malformed".into()))?;
    gb_cuda::rt::init_context()?;
    let refuse = |what: &str, e: String| ModelError::Config(format!("rank {}: {what}: {e}", topo.rank));
    let nccl = NcclTp::init(topo, &id)
        .map_err(|e| refuse("ncclCommInitRank failed", format!("{e} (library {})", NcclComm::library_path())))?;
    let setting = tp_roce::transport(Transport::Auto).map_err(ModelError::Config)?;
    let (comm, took): (Arc<dyn TpComm>, String) = match setting {
        Transport::Nccl => (Arc::new(nccl), "nccl".into()),
        Transport::Roce | Transport::Auto => {
            match RoceTp::connect_over_nccl_soft(nccl, &site_plan(), setting == Transport::Roce)
                .map_err(|e| refuse("the RoCE transport", e.to_string()))?
            {
                Connected::Roce(r) => {
                    let took = format!("roce {}", r.fingerprint());
                    (Arc::new(r), took)
                }
                Connected::Nccl { nccl, why } => (Arc::new(nccl), format!("nccl (no RoCE: {why})")),
            }
        }
    };
    eprintln!("rexl3 event=nemochonk_tp_comm rank={} setting={} transport=\"{took}\"", topo.rank, setting.name());
    *GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()) = Some(comm.clone());
    Ok(comm)
}

// ------------------------------------------------------------------------------------------------------------- the agreement

/// The vote of a rank that cannot go on.
pub const FAILED: u64 = 0;

/// The boot's votes: one number a rank, exchanged at the same points of the boot.
///
/// **A vote waits for the slower rank**, which may read its half of a cold pack for minutes after the other is done. So it goes
/// over the group's NCCL communicator, which waits for its peer. The calls' RoCE transport gives a message up after
/// `REXL3_ROCE_TIMEOUT_MS` (30 s unless set) and would take the slow rank for a dead one. A peer that never votes is bounded by
/// the boot's guard ([`lockstep::BootGuard`]: `--tp-ready-timeout` and [`lockstep::BOOT_SLACK`]); `rexl3-cluster` ends the start
/// as soon as a rank's process has gone.
///
/// **A vote allocates nothing.** Its buffers and its stream are made before the load, so a rank that ran out of memory can still
/// say so.
pub struct Ballot<'a> {
    comm: &'a dyn TpComm,
    st: Stream,
    stage: HostStage,
    mine: DevBuf,
    theirs: DevBuf,
}

impl<'a> Ballot<'a> {
    pub fn new(comm: &'a dyn TpComm) -> Result<Self, ModelError> {
        let comm: &dyn TpComm = match comm.roce_tp() {
            Some(r) => r.nccl(),
            None => comm,
        };
        Ok(Self { comm, st: Stream::new()?, stage: HostStage::new(), mine: DevBuf::alloc(8)?, theirs: DevBuf::alloc(8)? })
    }

    /// The smaller of the two ranks' `mine`; both ranks call it at the same point of the boot.
    fn smaller(&mut self, mine: u64) -> Result<u64, ModelError> {
        self.stage.upload(&mut self.mine, &[mine], &self.st)?;
        self.comm.swap_bytes(&self.mine, 0, 8, &mut self.theirs, 0, 8, &self.st)?;
        self.stage.sync(&self.st)?;
        // a failed exchange leaves the buffer as it was, which is no answer of the peer's
        match self.comm.async_error() {
            Some(why) => Err(ModelError::Config(format!("the ranks could not agree: {why}"))),
            None => Ok(mine.min(self.theirs.to_vec::<u64>()?[0])),
        }
    }
}

/// Meets the peer with what this rank reached: its value and the smaller of the ranks' `size` of it. A rank with an error returns it
/// after its peer has been told; the peer then refuses by name.
pub fn agree<T>(
    ballot: &mut Ballot<'_>,
    what: &str,
    mine: Result<T, ModelError>,
    size: impl Fn(&T) -> u64,
) -> Result<(T, u64), ModelError> {
    // a size of 0 is a size: votes are one above it
    let vote = mine.as_ref().map_or(FAILED, |v| size(v).saturating_add(1));
    match (mine, ballot.smaller(vote)) {
        (Err(e), _) | (Ok(_), Err(e)) => Err(e),
        (Ok(_), Ok(FAILED)) => Err(ModelError::Config(format!("{what}: the other rank failed (its log says why)"))),
        (Ok(v), Ok(n)) => Ok((v, n - 1)),
    }
}

// ------------------------------------------------------------------------------------------------------------- one rank

/// One loaded rank, and what rank 0's engine needs to know of it.
pub struct Loaded {
    pub backend: NemoChonkBackend<'static>,
    pub slots: usize,
    pub profile: MemoryProfile,
    /// The plan of what the rank allocated: its slots, its prefix cache, and what it held back for the call buffers, the graphs and the
    /// exchanges.
    pub plan: MemoryPlan,
    pub verify_rows: usize,
    pub max_drafts: usize,
    /// Rank 0's image tower, when the group serves images. What its images may hold is the plan's `vision_reserve_bytes`.
    pub tower: Option<ImageTower>,
}

/// What images take on this rank: nothing on any but rank 0, which also sends their rows. The other is not asked whether the group
/// serves images; what a slice's rows take of its host memory (the frame, the rows in it and the upload's staging, three times the rows of
/// a call) is the floor's to cover.
fn rank_images(cfg: &NemoChonkConfig, o: &ServeOptions, rank: usize) -> Result<ImageTerms, ModelError> {
    match rank {
        0 => Ok(ImageTerms::of(cfg, o)?.sent(prompt_call_rows(o), cfg.geom.dim)),
        _ => Ok(ImageTerms::default()),
    }
}

fn drafts_with_mtp(o: &ServeOptions, cfg: &NemoChonkConfig) -> bool {
    o.drafting && o.spec.uses_mtp() && cfg.mtp.is_some()
}

/// What a rank's process takes beside its device allocations: the program, the driver's and the communicator's host memory. Measured as
/// the drop of `MemAvailable` a rank causes over what the driver reports for it: 1.2 and 1.5 GiB on two GB10s (the 9-sublayer pack, both
/// ranks serving over RoCE).
pub const PROCESS_BYTES: u64 = 3 << 29;

/// What a rank holds back beside what its memory model prices: the exchanges' staging, the buffers that model leaves out
/// ([`fixed_buffer_lines_of`]) and the process.
fn rank_extra(cfg: &NemoChonkConfig, share: &Share, opts: &MemoryOptions) -> u64 {
    let fixed: u64 = fixed_buffer_lines_of(cfg, share, opts).iter().map(|l| l.1).sum();
    Arms::staging_bytes(cfg, share, opts.prefill_rows, VOCAB) as u64 + fixed + PROCESS_BYTES
}

/// The drafts a round of the MTP block: `REXL3_MTP_DEPTH`, 1 to the checkpoint's depth, which is the default. One node reads it
/// too; in a group it is in the gate, so both ranks draft alike.
pub(super) fn draft_depth(cfg: &NemoChonkConfig) -> Result<usize, ModelError> {
    let most = cfg.mtp.as_ref().map_or(0, |m| m.depth.min(super::mtp::MAX_DEPTH));
    parse_depth(std::env::var("REXL3_MTP_DEPTH").ok().as_deref(), most).map_err(ModelError::Config)
}

fn parse_depth(asked: Option<&str>, most: usize) -> Result<usize, String> {
    match asked {
        None => Ok(most),
        Some(v) => match v.trim().parse::<usize>() {
            Ok(d) if (1..=most).contains(&d) => Ok(d),
            _ => Err(format!("REXL3_MTP_DEPTH={v:?} must be a number from 1 to {most}, the depth of this pack's drafter")),
        },
    }
}

fn graphs_wanted() -> bool {
    std::env::var("REXL3_GRAPHS").map(|v| v != "0").unwrap_or(true)
}

/// The pool of a `--prefix-cache pool` group ([`pool_plan`]), from the smaller of the ranks' rooms. Both ranks call it at the same point. A
/// rank whose plan is not the group's returns the refusal, for its next vote. The pages and the snapshot slots are compared because they
/// alone decide which page a call takes and when an entry goes. What a rank thinks a snapshot costs is not: it is a function of the
/// configuration and the drafter, which the boot gate compares, and of the share, whose parts are equal ([`Share::of`]); a rank that got it
/// wrong would misjudge its own spare and nothing the group does.
#[allow(clippy::too_many_arguments)]
fn agreed_pool(
    ballot: &mut Ballot<'_>,
    profile: &MemoryProfile,
    reserve: u64,
    room: u64,
    slots: usize,
    window: usize,
    snapshot_bytes: u64,
) -> Result<Result<MemoryPlan, ModelError>, ModelError> {
    let (_, room) = agree(ballot, "the page pool's room", Ok(room), |r| *r)?;
    let mine = pool_plan(profile, reserve, room, slots, window, snapshot_bytes).map_err(ModelError::Config);
    let shape = |p: &MemoryPlan| (p.kv_blocks as u64) << 16 | p.cache.snapshot_slots as u64;
    let (plan, least) = agree(ballot, "the page pool's plan", mine, shape)?;
    Ok(if shape(&plan) == least {
        Ok(plan)
    } else {
        Err(ModelError::Config(format!(
            "--prefix-cache pool: this rank plans {} pages and {} snapshots, the other fewer: a group's pools are one size",
            plan.kv_blocks, plan.cache.snapshot_slots
        )))
    })
}

/// The terms of the images a rank serves, and what the rank holds back beside its weights and slots: its model's reserve and the memory it
/// sends image rows from.
fn rank_terms(
    cfg: &NemoChonkConfig,
    o: &ServeOptions,
    share: &Share,
    profile: &MemoryProfile,
) -> Result<(ImageTerms, u64), ModelError> {
    let images = rank_images(cfg, o, share.rank)?;
    Ok((images, boot_reserve(cfg, share, profile) + images.wire))
}

/// Loads this rank's share of `o.model_dir` and builds its backend. Every rank of the group calls it at the same point.
pub fn load_rank(o: &ServeOptions, cfg: &NemoChonkConfig, comm: Arc<dyn TpComm>) -> Result<Loaded, ModelError> {
    let topo = comm.topology();
    let window = o.max_model_len;
    let with_mtp = drafts_with_mtp(o, cfg);
    let call_rows = prompt_call_rows(o);
    let t = std::time::Instant::now();
    let start = mem_available();

    let share = Share::of(cfg, topo.rank, topo.ranks).map_err(ModelError::Config)?;
    let staging = Arms::staging_bytes(cfg, &share, call_rows, VOCAB) as u64;
    let (snapshot_bytes, page_bytes) = prefix_unit_bytes_of(cfg, &share, with_mtp);

    let mut ballot = Ballot::new(&*comm)?;

    // voted before either rank loads: when one has no room, neither fills its memory first
    let planned = (|| {
        let mut opts = memory_options(o, with_mtp);
        (opts.prefill_rows, opts.max_context) = (call_rows, window);
        let profile = memory_profile_for(cfg, &share, rank_extra(cfg, &share, &opts), &opts)
            .map_err(|e| ModelError::Config(e.to_string()))?;
        let (images, reserve) = rank_terms(cfg, o, &share, &profile)?;
        let (slot_bytes, fixed) = slot_terms(&profile, window, o.prefix_pool.then_some(snapshot_bytes), o.slots);
        let per_slot = slot_bytes + images.rows_per_slot;
        let pack = Pack::open(&o.model_dir)?;
        // half of a split tensor, half of a layer's experts (all of one width) and the whole of the rest: never less than half; and the
        // whole tower
        let least = resident_tensor_bytes(&pack.ck, with_mtp) / topo.ranks as u64 + images.tower;
        check_before_load(start, least, o, reserve, (per_slot, fixed)).map_err(ModelError::Config)?;
        Ok((pack, profile, reserve, images, (per_slot, fixed)))
    })();
    let ((pack, profile, reserve, images, (per_slot, fixed)), _) =
        agree(&mut ballot, "the room for the weights", planned, |_| 0)?;

    let weights = (|| {
        let mut ctx = LoadCtx::from_env();
        let trunk = NemoChonkWeights::load_share(&mut ctx, &pack, cfg, &share)?;
        let mtp = if with_mtp { MtpWeights::load_share(&mut ctx, &pack, cfg, &share)? } else { None };
        let (_, arena, _) = ctx.arena_stats();
        ctx.finish()?;
        // a serial load has no arena to count: the whole pack's bytes, above what the rank holds
        let held = weight_count(arena, &pack.ck, with_mtp) + images.tower;
        let tower = images.load(&pack, cfg, o)?;
        let room = boot_room_with(start, held, o.floor_bytes, reserve);
        let slots = slots_for(o.slots, o.slots_auto, room.saturating_sub(fixed), per_slot).map_err(ModelError::Config)?;
        eprintln!(
            "rexl3 event=nemochonk_tp_share rank={} gdp_heads={:?} attention_heads={:?} experts={:?} vocabulary={:?} weights_gib={:.2} \
             staging_gib={:.3} reserve_gib={:.2} modelled_gib={:.2} slot_gib={:.2} slots={slots} load_s={:.1}",
            topo.rank,
            share.gdp_heads(),
            share.attn_heads(),
            share.experts(),
            share.head(VOCAB),
            gib(held - images.tower),
            gib(staging),
            gib(reserve),
            gib(profile.scratch_bytes() + profile.window_record_bytes()),
            gib(per_slot - images.rows_per_slot),
            t.elapsed().as_secs_f64()
        );
        Ok((trunk, mtp, held, room, slots, tower))
    })();
    let ((trunk, mtp, held, room, _, tower), slots) = agree(&mut ballot, "the load of the weights", weights, |w| w.4 as u64)?;
    let slots = slots as usize;
    let rows = images.rows(slots);
    let pooled = match o.prefix_pool {
        true => Some(agreed_pool(&mut ballot, &profile, reserve, room.saturating_sub(rows), slots, window, snapshot_bytes)?),
        false => None,
    };
    boot::mark("target_loaded", None);

    // leaked: the engine's worker holds the backend for the life of the process
    let trunk: &'static NemoChonkWeights = Box::leak(Box::new(trunk));
    let mtp: Option<&'static MtpWeights> = mtp.map(|m| &*Box::leak(Box::new(m)));
    // the same answer on both ranks: the communicator is of one kind, and the switch is in the gate
    let graphs = graphs_wanted() && comm.capturable();
    let built = (|| {
        crate::serve::boot_checkpoint()?;
        let pooled = pooled.transpose()?;
        let depth = if mtp.is_some() { draft_depth(cfg)? } else { 0 };
        let max_drafts = if mtp.is_some() { depth } else { COPY_DRAFTS };
        let verify_rows = if o.drafting { (slots * (1 + max_drafts)).min(MAX_ROWS) } else { 0 };
        let arms = Arc::new(Arms::new(comm.clone(), cfg, call_rows, VOCAB)?);
        let pages = pooled.as_ref().map(|p| p.kv_blocks);
        let f = Forward::with_pages(cfg, trunk, slots, window, call_rows, arms.clone(), pages)
            .map_err(config_error("the forward"))?;
        let drafter = match mtp {
            Some(m) => Some(Drafter::new(
                DeviceMtp::with_table(cfg, m, &trunk.embed, &trunk.head, slots, window, arms, f.pool_table())
                    .map_err(config_error("the MTP drafter"))?,
                slots,
                depth,
            )),
            None => None,
        };
        let mut backend = NemoChonkBackend::new(f, drafter, verify_rows).map_err(config_error("the backend"))?;
        if graphs {
            backend = backend.with_graphs().map_err(config_error("the decode graphs"))?;
        }
        let spare = mem_available().unwrap_or(0).saturating_sub(o.floor_bytes).saturating_sub(reserve).saturating_sub(rows);
        Ok((backend, spare, pooled, verify_rows, max_drafts))
    })();
    let ((mut backend, _, pooled, verify_rows, max_drafts), spare) = agree(&mut ballot, "the forward's buffers", built, |b| b.1)?;
    boot::fact("graphs", if graphs { "on" } else { "off" });

    // the smaller spare on both ranks, so the same pages and snapshots
    let budget = match pooled.as_ref() {
        Some(p) => Some(p.cache),
        None => cache_budget(o.prefix_cache, spare, snapshot_bytes, page_bytes, window, slots).map_err(ModelError::Config)?,
    };
    if let Some(b) = budget {
        let ns = crate::serve::prefix_namespace(&pack, None);
        backend = match pooled.is_some() {
            true => backend.with_pool_prefix_cache(ns, b),
            false => backend.with_prefix_cache(ns, b.snapshot_slots, b.page_blocks),
        }
        .map_err(config_error("the prefix cache"))?;
    }
    if let (0, Some(b)) = (topo.rank, &budget) {
        eprintln!("{}", prefix_cache_line(b, pooled.as_ref().map(|p| p.kv_blocks), spare));
    }
    let cache = match (budget, pooled.as_ref()) {
        (_, Some(p)) => pool_cache_fact(p, slots, window),
        (Some(b), None) => format!("on: {} snapshots, {} pages of 256 positions", b.snapshot_slots, b.page_blocks),
        (None, None) => "off".into(),
    };
    let mut plan =
        pooled.unwrap_or_else(|| memory_plan_with(&profile, reserve, slots, window, budget.unwrap_or(CacheBudget::NONE), spare));
    plan.vision_reserve_bytes = rows;
    // what the plan says the process holds once booted: everything but the graphs, which the first calls capture
    let graph_bytes: u64 = graph_cache_lines_of(cfg, with_mtp).iter().map(|l| l.1).sum();
    let planned = held + plan.planned_bytes(slots) - reserve
        + (profile.scratch_bytes() + profile.window_record_bytes()).saturating_sub(graph_bytes);
    eprintln!(
        "rexl3 event=nemochonk_tp_rank rank={} slots={slots} window={window} verify_rows={verify_rows} graphs={graphs} spare_gib={:.2} planned_boot_gib={:.2} \
         graphs_later_gib={:.2} held_gib={:.2} \
         prefix_cache=\"{cache}\" boot_s={:.1}",
        topo.rank,
        gib(spare),
        gib(planned),
        gib(graph_bytes),
        // the drop of MemAvailable since the rank began to load, whatever else ran on the node
        gib(start.unwrap_or(0).saturating_sub(mem_available().unwrap_or(0))),
        t.elapsed().as_secs_f64()
    );
    boot::fact("prefix_cache", cache);
    boot::fact("slots", slots.to_string());
    Ok(Loaded { backend, slots, profile, plan, verify_rows, max_drafts, tower })
}

/// Refuses what a group does not run: any geometry but Flash's (a smaller model fits one node, and its halves have no kernels).
pub fn check(cfg: &NemoChonkConfig, tp: &TpOptions) -> Result<(), ModelError> {
    if cfg.geom != Geom::FLASH || tp.ranks != 2 {
        return Err(ModelError::Config(format!(
            "nemochonk: a group is two ranks of the Flash geometry, not {} ranks of a model of width {} (leave --tp-ranks out)",
            tp.ranks, cfg.geom.dim
        )));
    }
    Ok(())
}

/// What this rank tells the other of itself before anything is loaded.
pub fn gate(o: &ServeOptions, cfg: &NemoChonkConfig, tp: &TpOptions) -> Result<BootGate, ModelError> {
    check(cfg, tp)?;
    default_nccl_channels();
    let window = o.max_model_len;
    let facts = Facts {
        spec: match drafts_with_mtp(o, cfg) {
            true => format!(
                "{:?}, {} drafts of the MTP block, {} cache rows",
                o.spec,
                draft_depth(cfg)?,
                cfg.mtp.map_or("no", |m| m.kv.name())
            ),
            false => format!("{:?}, drafting {}", o.spec, o.drafting),
        },
        graphs: graphs_wanted().to_string(),
        transport: format!(
            "{} {} {}",
            tp_roce::transport(Transport::Auto).map_err(ModelError::Config)?.name(),
            site_plan().fact(),
            tp_roce::policy_fingerprint()
        ),
        cache: format!("{:?}{}", o.prefix_cache, if o.prefix_pool { ", in the KV pool" } else { "" }),
        slots: format!("{}{}", o.slots, if o.slots_auto { " or fewer" } else { "" }),
    };
    // the slots and the pages both ranks end with are agreed after the load; the gate carries what was asked
    let pages = (o.slots * window.div_ceil(crate::kvtables::BLOCK_TOKENS)) as u64;
    Ok(BootGate::new(
        pack_identity(&o.model_dir).map_err(ModelError::Config)?,
        cfg.blocks.len() as u32,
        o.slots as u32,
        pages,
        window as u64,
        prompt_call_rows(o) as u32,
        facts,
    )
    .at(tp.rank, tp.ranks))
}

fn group_options(o: &ServeOptions) -> Result<&TpOptions, ModelError> {
    o.tp.as_ref()
        .filter(|t| t.is_group())
        .ok_or_else(|| ModelError::Config("a group needs --tp-ranks 2, --tp-rank and --tp-peer HOST:PORT".into()))
}

// ------------------------------------------------------------------------------------------------------------- rank 0

pub type GroupEngine = Engine<Group<NemoChonkBackend<'static>>>;

/// Rank 0: accepts and gates the follower, loads its half beside it, and builds the engine over the group.
pub fn build_group(o: &ServeOptions, listener: std::net::TcpListener) -> Result<GroupEngine, ModelError> {
    let tp = group_options(o)?;
    let cfg = NemoChonkConfig::from_dir(&o.model_dir).map_err(ModelError::Config)?;
    let t = timeouts(tp);
    let gate = gate(o, &cfg, tp)?;
    crate::shapes::check_driver(&gb_cuda::rt::versions()).map_err(ModelError::Config)?;
    eprintln!("rexl3 event=tp_leader_waiting peer={} ranks={} pack={}", tp.peer, tp.ranks, gate.pack);
    let links = lockstep::accept_group(&listener, &gate, &t)?;
    let topo = topology(tp);
    let mut parts = None;
    let leader = lockstep::boot_leader_group(
        links,
        &gate,
        &t,
        |rv| make_comm(topo, rv),
        |comm| {
            let l = load_rank(o, &cfg, comm)?;
            parts = Some((l.slots, l.profile, l.plan, l.verify_rows, l.max_drafts, l.tower));
            Ok(Rank::new(l.backend).watched(group_comm_health))
        },
    )?;
    leader.on_group_lost(Box::new(abort_group_comm));
    leader.on_comm_health(Arc::new(group_comm_health));
    boot::mark("tp_group_ready", None);
    let (slots, profile, plan, verify_rows, max_drafts, tower) = parts.expect("the load ran");

    let window = o.max_model_len;
    let pools =
        plan.pools(ModelMemory::from_profile(&profile, 0, 0), slots, window).map_err(|e| ModelError::Config(e.to_string()))?;
    let drafting = o.drafting;
    let make: Box<dyn Fn() -> Box<dyn EngineDrafter>> = match drafting {
        true => Box::new(move || Box::new(CopyDrafter::new(8, max_drafts)) as Box<dyn EngineDrafter>),
        false => Box::new(|| Box::new(NoDrafts) as Box<dyn EngineDrafter>),
    };
    let cost = CostModel::from_table(vec![(1, 1.0), (MAX_ROWS, 1.0)]);
    let max_rows = verify_rows.max(slots).min(MAX_ROWS);
    let engine =
        gb_engine::EngineBuilder::new(Group::new(leader), pools, EngineConfig { max_rows, max_drafts, cost, drafting }, make)
            .build();
    publish_images(o, &cfg, tower, plan.vision_reserve_bytes)?;
    boot::mark("engine_ready", None);
    Ok(match plan.cache.snapshot_slots {
        0 => engine,
        _ => engine.with_prefix_cache(crate::serve::prefix_config_from_env_with(CUT_POLICY)?),
    })
}

// ------------------------------------------------------------------------------------------------------------- the follower

/// Rank 1's process: connects, is gated, loads its half and replays rank 0's calls until the group ends.
pub fn follow(ctx: &BuildCtx<'_>) -> Result<(), ModelError> {
    let o = ctx.options;
    let tp = group_options(o)?;
    let t = timeouts(tp);
    // connected first, so a refusal here reaches rank 0 at once
    let mut link = lockstep::connect_leader_as(tp.rank, &tp.peer, t.connect, t.write)?;
    let planned = (|| {
        let cfg = NemoChonkConfig::from_dir(&o.model_dir).map_err(ModelError::Config)?;
        crate::shapes::check_driver(&gb_cuda::rt::versions()).map_err(ModelError::Config)?;
        Ok::<_, ModelError>((gate(o, &cfg, tp)?, cfg))
    })();
    let (gate, cfg) = match planned {
        Ok(p) => p,
        Err(e) => {
            link.refuse(&format!("rank {}: {e}", tp.rank));
            return Err(e);
        }
    };
    let topo = topology(tp);
    let (rank, link) = lockstep::boot_follower(
        link,
        &gate,
        &t,
        |rv| make_comm(topo, rv),
        |_, comm| Ok(Rank::new(load_rank(o, &cfg, comm)?.backend).watched(group_comm_health)),
    )?;
    boot::mark("tp_follower_ready", None);
    eprintln!("rexl3 event=tp_follower_ready rank={}", tp.rank);
    let mut fc = FollowerConfig::new(t).with_rank(tp.rank);
    fc.stop = crate::serve::follower_stop_flag();
    fc.abort_hook = Some(Box::new(abort_group_comm));
    fc.health = Some(Arc::new(group_comm_health));
    fc.on_progress = Some(Box::new(|s| {
        eprintln!("rexl3 event=tp_follower_stats applied={} errors={} prefills={}", s.applied, s.errors, s.prefills)
    }));
    let why = match lockstep::run_follower(rank, link, fc)? {
        FollowerExit::Shutdown(why) => format!("rank 0 shut down: {why}"),
        FollowerExit::Stopped => "stopped".into(),
        FollowerExit::LeaderLost(why) => return Err(ModelError::StateLost(format!("rank 0 was lost: {why}"))),
    };
    eprintln!("rexl3 event=tp_follower_exit reason=\"{why}\"");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::nemotron_h_omni::tp_comm::LoopbackGroup;
    use crate::serve::PrefixCacheOption;
    use std::time::Duration;

    /// Two ranks on two threads of one device, each with its own answer.
    fn both<T: Send>(f: impl Fn(usize, &dyn TpComm) -> T + Sync) -> Vec<T> {
        let (a, b) = LoopbackGroup::pair_with_timeout(Duration::from_secs(20));
        let f = &f;
        std::thread::scope(|s| {
            let h: Vec<_> = [a, b].into_iter().enumerate().map(|(r, c)| s.spawn(move || f(r, &c))).collect();
            h.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    /// What a rank holds back at the windows a profile may ask for: more than the blanket only where the model says so.
    #[test]
    fn a_ranks_reserve_at_the_profile_windows() {
        let cfg = super::super::config::tests::flash();
        let share = Share::of(&cfg, 0, 2).unwrap();
        let mut last = 0;
        for window in [131_072, 262_144, 524_288, 1_048_576] {
            let opts = crate::memory::MemoryOptions {
                mtp: true,
                vision: None,
                max_context: window,
                prefill_rows: 2_048,
                ..crate::memory::MemoryOptions::serving_defaults()
            };
            let p = memory_profile_for(&cfg, &share, rank_extra(&cfg, &share, &opts), &opts).unwrap();
            let (modelled, reserve) = (p.scratch_bytes() + p.window_record_bytes(), boot_reserve(&cfg, &share, &p));
            let slot = window as u64 * p.kv_bytes_per_token() + p.state_bytes_per_slot();
            eprintln!(
                "window {window}: modelled {:.2} GiB, reserve {:.2} GiB, a slot {:.2} GiB, a snapshot {:.1} MiB",
                gib(modelled),
                gib(reserve),
                gib(slot),
                prefix_unit_bytes_of(&cfg, &share, true).0 as f64 / 1048576.0
            );
            assert!(reserve >= modelled && modelled > rank_extra(&cfg, &share, &opts) && modelled > last);
            last = modelled;
        }
    }

    /// The bytes of weights a rank loads from a whole pack: the layout's tensors, the split ones halved, the routed experts at `experts`
    /// (`layers.N` to the bits of w1 and w2; the drafter's at 2), the latent projections at 8, every other linear at `trunk`.
    fn rank_weights(cfg: &NemoChonkConfig, trunk: usize, experts: &std::collections::BTreeMap<String, String>) -> u64 {
        use crate::pack_layout::Rule;
        const HALVES: [&str; 14] = [
            ".attention.wq",
            ".attention.wk",
            ".attention.wv",
            ".attention.wo_gate",
            ".ffn.ffn.w1",
            ".ffn.ffn.w2",
            ".shared_experts.w2",
            "output",
            "w_decay.weight",
            "w_beta.weight",
            "_conv1d.weight",
            "o_norm.weight",
            ".A_log",
            ".dt_bias",
        ];
        let dsa: Vec<String> = cfg
            .blocks
            .iter()
            .filter(|b| b.mixer == super::super::config::MixerKind::Dsa)
            .map(|b| format!("layers.{}.", b.mixer_sublayer))
            .chain(["mtp_layers.0.".into()])
            .collect();
        let mut bytes = 0u64;
        for e in super::super::inventory::layout(cfg).entries {
            match e.rule {
                Rule::Exl3 { name, k, n, .. } => {
                    let (layer, expert) = match name.split_once(".experts.") {
                        Some((l, _)) => (l, true),
                        None => (name.as_str(), false),
                    };
                    let bits = if expert {
                        let w = experts.get(layer).map_or("2,2", String::as_str);
                        w.split(',').nth(name.ends_with("w2") as usize).unwrap().parse().unwrap()
                    } else if name.contains("routed_expert_") {
                        8
                    } else {
                        trunk
                    };
                    let whole_kv = dsa.iter().any(|d| name.starts_with(d)) && (name.ends_with(".wk") || name.ends_with(".wv"));
                    let (trellis, suh, svh) = ((k * n * bits / 8) as u64, 2 * k as u64, 2 * n as u64);
                    bytes += if expert {
                        (trellis + suh + svh) / 2
                    } else if !whole_kv && HALVES.iter().any(|h| name.ends_with(h)) {
                        trellis / 2 + suh + svh / 2
                    } else {
                        trellis + suh + svh
                    };
                }
                Rule::Stored { name, dtype, shape } => {
                    let all = shape.iter().product::<usize>() as u64 * if dtype.accepts("BF16") { 2 } else { 4 };
                    bytes += if HALVES.iter().any(|h| name.ends_with(h)) { all / 2 } else { all };
                }
                _ => {}
            }
        }
        bytes
    }

    /// The 9-sublayer pack a rank was seen to load: 6.562 GiB of tensors on each of two ranks.
    #[test]
    fn a_ranks_weights_by_the_layout_are_what_a_rank_loaded() {
        use super::super::config::{tests::flash, Truncation};
        let cfg = flash().cut(&Truncation { sublayers: 9, mtp: false, vision: false }).unwrap();
        let got = gib(rank_weights(&cfg, 6, &Default::default()));
        assert!((got - 6.562).abs() < 0.002, "{got}");
    }

    /// The plan of a group over a whole pack at the expert widths `NEMOCHONK_WIDTHS` names, as a table; nothing is loaded.
    #[test]
    fn the_plan_of_a_whole_pack() {
        let Some(p) = std::env::var_os("NEMOCHONK_WIDTHS") else {
            eprintln!("NEMOCHONK_WIDTHS is not set: not run");
            return;
        };
        let experts = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let cfg = super::super::config::tests::flash();
        let share = Share::of(&cfg, 0, 2).unwrap();
        // the node, and what it offers with nothing of ours running (MemAvailable on two GB10s beside an encode, the encode's bytes added)
        let of = |g: f64| (g * (1u64 << 30) as f64) as u64;
        let (node, free, floor) = (of(121.7), of(111.2), of(5.0));
        for (trunk, rows) in [(6, 2_048), (5, 2_048), (5, 4_096)] {
            let weights = rank_weights(&cfg, trunk, &experts);
            for window in [131_072usize, 262_144, 1_048_576] {
                for slots in [1usize, 2, 4] {
                    let opts = crate::memory::MemoryOptions {
                        mtp: true,
                        vision: None,
                        max_context: window,
                        prefill_rows: rows,
                        ..crate::memory::MemoryOptions::serving_defaults()
                    };
                    let p = memory_profile_for(&cfg, &share, rank_extra(&cfg, &share, &opts), &opts).unwrap();
                    let reserve = boot_reserve(&cfg, &share, &p);
                    let kv = (slots * window) as u64 * p.kv_bytes_per_token();
                    let state = slots as u64 * p.state_bytes_per_slot();
                    let left = |of: u64| of as i64 - (floor + weights + reserve + kv + state) as i64;
                    let g = |b: i64| b as f64 / (1u64 << 30) as f64;
                    let (snapshot, page) = prefix_unit_bytes_of(&cfg, &share, true);
                    let spare = left(free).max(0) as u64;
                    let cache = match cache_budget(PrefixCacheOption::Auto, spare, snapshot, page, window, slots).unwrap() {
                        Some(b) => format!(
                            "{:.2} ({} snapshots, {} tokens of pages)",
                            gib(b.snapshot_slots as u64 * snapshot + b.page_blocks as u64 * page),
                            b.snapshot_slots,
                            b.page_blocks * 256
                        ),
                        None => "none".into(),
                    };
                    if window == 262_144 && slots == 4 {
                        eprintln!(
                            "rows {rows}: allowance {} B a row, staging {} B, modelled {} B",
                            super::super::memory::scratch_row_allowance(&cfg, &share),
                            Arms::staging_bytes(&cfg, &share, rows, VOCAB),
                            p.scratch_bytes() + p.window_record_bytes()
                        );
                    }
                    eprintln!(
                        "| {trunk} | {rows} | {window} | {slots} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {cache} |",
                        gib(weights),
                        gib(reserve),
                        gib(kv),
                        gib(state),
                        g(left(node)),
                        g(left(free))
                    );
                }
            }
        }
    }

    #[test]
    fn the_drafts_a_round_are_the_packs_or_fewer() {
        assert_eq!((parse_depth(None, 3), parse_depth(Some("1"), 3), parse_depth(Some(" 3 "), 3)), (Ok(3), Ok(1), Ok(3)));
        for bad in ["0", "4", "", "two", "-1"] {
            assert!(parse_depth(Some(bad), 3).unwrap_err().contains("from 1 to 3"), "{bad}");
        }
    }

    #[test]
    fn only_two_ranks_of_flash_are_a_group() {
        use super::super::config::tests::{flash, real};
        let two = |ranks| TpOptions::new(ranks, 0, "h:1");
        assert!(check(&flash(), &two(2)).is_ok());
        for (cfg, ranks) in [(real(), 2), (flash(), 4)] {
            assert!(check(&cfg, &two(ranks)).unwrap_err().to_string().contains("two ranks of the Flash geometry"));
        }
    }

    #[test]
    fn the_ranks_take_the_smaller_figure_and_a_failure_reaches_the_peer() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let got = both(|r, c| agree(&mut Ballot::new(c).unwrap(), "slots", Ok([3u64, 0][r]), |v| *v).unwrap());
        assert_eq!(got, [(3, 0), (0, 0)]);
        // one ballot for a boot's votes, a failure among them
        let said = both(|r, c| {
            let mut b = Ballot::new(c).unwrap();
            assert_eq!(agree(&mut b, "the room", Ok(()), |_| 7 + r as u64).unwrap().1, 7);
            let mine = if r == 1 { Err(ModelError::Config("no room".into())) } else { Ok(5u64) };
            agree(&mut b, "the load", mine, |v| *v).unwrap_err().to_string()
        });
        assert!(said[0].contains("the load: the other rank failed") && said[1].contains("no room"), "{said:?}");
    }

    /// An exchange that failed is no answer: the buffer's old bytes (a zero reads as "the other rank failed") say nothing of the
    /// peer.
    #[test]
    fn a_vote_that_was_not_exchanged_is_not_the_peers() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (a, b) = LoopbackGroup::pair_with_timeout(Duration::from_secs(20));
        a.inject_async_error(gb_cuda::nccl::NCCL_ERROR_BASE + 6);
        let said: Vec<String> = std::thread::scope(|s| {
            let ranks = [&a, &b].map(|c| {
                s.spawn(move || agree(&mut Ballot::new(c).unwrap(), "the load", Ok(5u64), |v| *v).unwrap_err().to_string())
            });
            ranks.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for e in said {
            assert!(e.contains("the ranks could not agree: NCCL reports") && !e.contains("the other rank failed"), "{e}");
        }
    }

    /// Only rank 0 asks for a tower, whatever the other was started with. It has one node's terms and the memory to send a slice's rows
    /// from: the rows, and a frame that grew by doubling. A group that serves no image has none of it on either rank.
    #[test]
    fn a_follower_has_no_image_terms() {
        let cfg = super::super::config::tests::flash();
        let mut o = ServeOptions::new("/nonexistent".into());
        for rank in [0, 1] {
            assert_eq!(rank_images(&cfg, &o, rank).unwrap(), ImageTerms::default());
        }
        o.vision = Some(Default::default());
        assert_eq!(rank_images(&cfg, &o, 1).unwrap(), ImageTerms::default());
        let (rank0, one) = (rank_images(&cfg, &o, 0).unwrap(), ImageTerms::of(&cfg, &o).unwrap());
        assert!(rank0.tower > 3 << 30 && rank0.rows_per_slot > 100 << 20 && rank0.max_patches > 0, "{rank0:?}");
        assert_eq!(rank0, ImageTerms { wire: 4 * 2048 * 11_264, ..one });
        assert_eq!(one.wire, 0, "one node sends nothing");
        // and a boot holds it back: rank 0 beside its model's reserve, the follower that reserve alone
        let opts = memory_options(&o, true);
        for (rank, wire) in [(0, 4 * 2048 * 11_264), (1, 0)] {
            let share = Share::of(&cfg, rank, 2).unwrap();
            let p = memory_profile_for(&cfg, &share, rank_extra(&cfg, &share, &opts), &opts).unwrap();
            let (images, reserve) = rank_terms(&cfg, &o, &share, &p).unwrap();
            assert_eq!((images.wire, reserve), (wire, boot_reserve(&cfg, &share, &p) + wire), "rank {rank}");
        }
        o.prefill_chunk = 512;
        assert_eq!(rank_images(&cfg, &o, 0).unwrap().wire, 4 * 512 * 11_264);
    }

    /// The ranks of a pool-page group plan from the smaller room, so their pools are one size; ranks whose plans still differ refuse.
    #[test]
    fn the_ranks_agree_on_one_pool() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let cfg = super::super::config::tests::flash();
        let share = Share::of(&cfg, 0, 2).unwrap();
        let (window, slots, gib) = (262_144usize, 4usize, 1u64 << 30);
        let opts =
            MemoryOptions { mtp: true, vision: None, max_context: window, trees: false, ..MemoryOptions::serving_defaults() };
        let p = memory_profile_for(&cfg, &share, 0, &opts).unwrap();
        let snapshot = prefix_unit_bytes_of(&cfg, &share, true).0;
        assert_eq!(
            snapshot,
            prefix_unit_bytes_of(&cfg, &Share::of(&cfg, 1, 2).unwrap(), true).0,
            "the ranks price a snapshot alike"
        );
        let (per_slot, fixed) = slot_terms(&p, window, Some(snapshot), slots);
        let least = slots as u64 * per_slot + fixed;
        let rooms = [least + 20 * gib, least + gib];
        // a ballot of its own for each case
        let pool = |c: &dyn TpComm, room: u64, window: usize, snapshot: u64| {
            agreed_pool(&mut Ballot::new(c).unwrap(), &p, 0, room, slots, window, snapshot)
        };
        let plans = both(|r, c| pool(c, rooms[r], window, snapshot).unwrap().unwrap());
        assert_eq!((plans[0].kv_blocks, plans[0].cache.snapshot_slots), (plans[1].kv_blocks, plans[1].cache.snapshot_slots));
        assert_eq!(plans[0].cache.snapshot_slots, 2, "what the smaller room holds");
        // a rank that prices a snapshot differently plans another count from the same room, and says so at its next vote
        let got = both(|r, c| pool(c, least + 16 * gib, window, snapshot << (6 * r)).unwrap().is_ok());
        assert_eq!(got, [false, true]);
        // neither goes on when one has no plan
        let got = both(|r, c| pool(c, least, window + r * window, snapshot).is_err());
        assert_eq!(got, [true, true]);
    }
}
