//! Mistral 5 Flash (`NemoChonk-Flash-422B-A24B`) model family for REXL3.
//!
//! Supports hybrid Gated Delta Product (GDP, 3 Householder reflections) + Sparse-MQA (32 Q / 1 KV
//! heads, dim=256, NoPE) + DSA Lightning Indexer (8 heads, dim=128, top-2048) + 3-stream wide
//! residual + Shortcut Latent MoE (512 experts, top-10, K=3 Mul1 EXL3, clamped ReLU² at 16.0).
//!
//! Tensor parallelism (TP=2/4/8, any divisor of 512) shards routed EXL3 experts evenly across ranks
//! while replicating the MXFP8-packed trunk, requiring only one `[rows, 1536]` F32 AllReduce per
//! MoE layer (6 KiB/token at decode).

pub mod backend;
pub mod config;
mod forward;
pub mod model;
mod mtp;
pub mod weights;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, MemorySource, ModelFamily};
use crate::hostmem;
use crate::lockstep::{self, BootGate, FollowerConfig, Rendezvous, Role, TpTimeouts};
use crate::memory::MemoryOptions;
use crate::serve::{ServeOptions, TpOptions};
use backend::{M5Call, Mistral5Backend, Mistral5Runtime};
use config::{Mistral5Config, Mistral5MemorySource};
use gb_cuda::mistral5::M5_LATENT_DIM;
use gb_cuda::nccl::{NcclComm, NcclUniqueId};
use gb_cuda::roce::{RoceComm, RoceConfig};
use gb_cuda::rt::{DevBuf, Stream};
use gb_engine::{Drafter, EngineBuilder, EngineConfig, NoDrafts, ServeEngine};
use gb_sched::prefix::CacheBudget;
use gb_sched::{CostModel, ModelMemory, PlannedPool, Pools};
use model::Mistral5Model;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use weights::Mistral5Weights;

pub const REQUIRED: &[&str] = &["exl3_linear", "mistral5_gdp", "mistral5_sparse_mqa", "mistral5_shortcut_moe"];

const STEP_MS: &[(usize, f64)] = &[(1, 35.0), (2, 42.0), (4, 52.0), (8, 70.0), (16, 105.0), (32, 175.0)];
pub const PREFILL_MAX_ROWS: usize = 256;

static GROUP_COMM: Mutex<Option<Arc<NcclComm>>> = Mutex::new(None);
static GROUP_ROCE: Mutex<Option<Arc<RoceComm>>> = Mutex::new(None);

fn abort_group_comm() {
    if let Some(r) = GROUP_ROCE.lock().unwrap_or_else(|p| p.into_inner()).clone() {
        r.abort();
    }
    if let Some(c) = GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()).clone() {
        c.abort();
    }
}

fn group_comm_health() -> Option<String> {
    if let Some(err) = GROUP_ROCE.lock().unwrap_or_else(|p| p.into_inner()).as_ref().and_then(|r| r.async_error()) {
        return Some(err);
    }
    GROUP_COMM
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .and_then(|c| c.async_error())
        .map(|rc| format!("nccl async error {rc}"))
}

fn nccl_swap_bytes(comm: &NcclComm, st: &Stream, mine: &[u8]) -> Result<Vec<u8>, ModelError> {
    let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("roce swap cuda: {e}"));
    let send = DevBuf::from_slice(mine).map_err(ce)?;
    let mut recv = DevBuf::zeroed(mine.len()).map_err(ce)?;
    comm.sendrecv_bytes(&send, 0, mine.len(), &mut recv, 0, mine.len(), st).map_err(ce)?;
    st.sync().map_err(ce)?;
    recv.to_vec::<u8>().map_err(ce)
}

fn maybe_init_roce(rank: usize, ranks: usize, comm: &NcclComm) -> Option<Arc<RoceComm>> {
    if ranks != 2 || std::env::var_os("REXL3_M5_NO_ROCE").is_some() {
        return None;
    }
    if let Err(why) = gb_cuda::roce::available() {
        eprintln!("rexl3 level=warn event=mistral5_tp_roce_skip rank={rank} reason=\"{why}\"");
        return None;
    }
    let cfg = match RoceConfig::from_env() {
        Ok(c) => c,
        Err(why) => {
            eprintln!("rexl3 level=warn event=mistral5_tp_roce_skip rank={rank} reason=\"{why}\"");
            return None;
        }
    };
    let sites = [65536usize, 1 << 20];
    let mut rc = match RoceComm::new(rank, &cfg, &sites) {
        Ok(r) => r,
        Err(why) => {
            eprintln!("rexl3 level=warn event=mistral5_tp_roce_skip rank={rank} reason=\"{why}\"");
            return None;
        }
    };
    let st = match Stream::new_nonblocking() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rexl3 level=warn event=mistral5_tp_roce_skip rank={rank} reason=\"stream: {e}\"");
            return None;
        }
    };
    let peer_blob = match nccl_swap_bytes(comm, &st, &rc.blob()) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("rexl3 level=warn event=mistral5_tp_roce_skip rank={rank} reason=\"blob swap: {e}\"");
            return None;
        }
    };
    if let Err(why) = rc.connect(&peer_blob) {
        eprintln!("rexl3 level=warn event=mistral5_tp_roce_skip rank={rank} reason=\"connect: {why}\"");
        return None;
    }
    let _ = nccl_swap_bytes(comm, &st, &[1u8; 4]);
    if let Err(why) = rc.start() {
        eprintln!("rexl3 level=warn event=mistral5_tp_roce_skip rank={rank} reason=\"start: {why}\"");
        return None;
    }
    let _ = nccl_swap_bytes(comm, &st, &[2u8; 4]);
    eprintln!(
        "rexl3 event=mistral5_tp_roce rank={rank}/{ranks} rails={} region_bytes={} sites={sites:?}",
        rc.rails(),
        rc.region_bytes()
    );
    let arc = Arc::new(rc);
    *GROUP_ROCE.lock().unwrap_or_else(|p| p.into_inner()) = Some(arc.clone());
    Some(arc)
}

fn default_nccl_channels(group: bool) {
    if group && std::env::var_os("NCCL_MAX_NCHANNELS").is_none() {
        std::env::set_var("NCCL_MAX_NCHANNELS", lockstep::DEFAULT_NCCL_CHANNELS);
    }
}

fn tp_timeouts(tp: &TpOptions) -> TpTimeouts {
    TpTimeouts {
        connect: tp.connect_timeout,
        ready: tp.ready_timeout,
        peer: tp.peer_timeout,
        write: tp.peer_timeout,
        ..TpTimeouts::default()
    }
}

fn make_nccl_comm(
    rank: usize,
    ranks: usize,
    rdv: &mut Rendezvous<'_, M5Call>,
) -> Result<(Arc<NcclComm>, Option<Arc<RoceComm>>), ModelError> {
    let t0 = Instant::now();
    let id = match rdv.role() {
        Role::Leader => {
            let uid = NcclComm::new_unique_id().map_err(|e| ModelError::Config(format!("nccl unique id: {e}")))?;
            rdv.exchange(Some(uid.as_bytes().to_vec()))?;
            uid
        }
        Role::Follower => {
            let raw = rdv.exchange_checked(None, |b| {
                if b.len() == NcclUniqueId::BYTES {
                    Ok(())
                } else {
                    Err(format!("expected {} NCCL id bytes, got {}", NcclUniqueId::BYTES, b.len()))
                }
            })?;
            NcclUniqueId::from_bytes(&raw).ok_or_else(|| ModelError::Config("invalid NCCL unique id bytes".into()))?
        }
    };
    let comm = NcclComm::init(rank, ranks, &id).map_err(|e| ModelError::Config(format!("nccl init rank {rank}/{ranks}: {e}")))?;
    // Reserve oneshot staging for [PREFILL_MAX_ROWS, 5632 + 1536] F32 = 1.75 MiB (covers fused mixer+routed AllReduce in 1 hop!)
    let _ = comm.reserve_oneshot_staging(64 * (5632 + M5_LATENT_DIM) * 4);
    eprintln!(
        "rexl3 event=mistral5_tp_nccl rank={rank}/{ranks} init_s={:.2} oneshot_cap={}B",
        t0.elapsed().as_secs_f64(),
        comm.oneshot_capacity_bytes()
    );
    let arc = Arc::new(comm);
    *GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()) = Some(arc.clone());
    let roce = maybe_init_roce(rank, ranks, &arc);
    Ok((arc, roce))
}

fn pack_identity(_dir: &Path, cfg: &Mistral5Config) -> String {
    format!("mistral5_flash:dim={}:blocks={}:vocab={}", cfg.dim, cfg.blocks.len(), cfg.vocab_size)
}

fn build_pools(
    cfg: &Mistral5Config,
    o: &ServeOptions,
    weights_bytes: u64,
    slots: usize,
    max_ctx: usize,
) -> Result<Pools, ModelError> {
    let mut opts = MemoryOptions::serving_defaults();
    opts.window_rows = o.window_rows.max(1);
    opts.prefill_rows = o.prefill_chunk.min(PREFILL_MAX_ROWS).max(1);
    opts.max_context = max_ctx;
    let profile = Mistral5MemorySource(cfg.clone()).profile(&opts).map_err(|e| ModelError::Config(e.to_string()))?;
    let mm = ModelMemory::from_profile(&profile, weights_bytes, 0);
    let (cuda_free, _) = gb_cuda::rt::mem_info().unwrap_or((0, 0));
    let host = hostmem::MemInfo::read();
    let allocatable = hostmem::planning_free_exact(cuda_free as u64, host.as_ref()).saturating_add(weights_bytes);
    let page_tokens = 16usize;
    let kv_tokens = (slots * max_ctx) as u64;
    let kv_blocks = (slots * max_ctx).div_ceil(page_tokens).max(1);
    let plan = PlannedPool {
        admit_bytes: allocatable.max(weights_bytes + (4 << 30)),
        kv_tokens,
        kv_blocks,
        page_tokens,
        cache: CacheBudget::NONE,
    };
    Pools::planned(plan, mm, slots, max_ctx).map_err(|e| ModelError::Config(e.to_string()))
}

fn load_model_for_rank(
    o: &ServeOptions,
    cfg: &Mistral5Config,
    rank: usize,
    ranks: usize,
    comm: Option<Arc<NcclComm>>,
    roce: Option<Arc<RoceComm>>,
    slots: usize,
    max_ctx: usize,
    max_rows: usize,
) -> Result<Mistral5Model, ModelError> {
    let ck = gb_exl3::checkpoint::scan(&o.model_dir, false)
        .map_err(|e| ModelError::Config(format!("scanning checkpoint {}: {e}", o.model_dir.display())))?;
    let weights = Mistral5Weights::load(&ck, cfg, rank, ranks)?;
    drop(ck);
    Mistral5Model::new(cfg.clone(), weights, rank, ranks, comm, roce, slots, max_ctx, max_rows)
}

pub struct Mistral5FlashFamily;

impl ModelFamily for Mistral5FlashFamily {
    fn id(&self) -> &'static str {
        "mistral5_flash"
    }

    fn architectures(&self) -> &'static [&'static str] {
        &["Mistral5FlashForCausalLM", "MistralLarge5ForCausalLM", "MistralLarge5ForConditionalGeneration"]
    }

    fn model_types(&self) -> &'static [&'static str] {
        &["mistral5_flash", "mistral_large5"]
    }

    fn quantization_from_tensors(&self) -> bool {
        true
    }

    fn max_tp_ranks(&self) -> usize {
        512
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let cfg = Mistral5Config::from_dir(dir).map_err(FamilyError::Config)?;
        Ok(FamilyPlan {
            family: self.id(),
            dir: dir.to_path_buf(),
            layers: cfg.layers.clone(),
            mtp_layers: Vec::new(),
            memory: Box::new(Mistral5MemorySource(cfg)),
            vision: None,
            chat_format: "mistral5",
            drafters: vec!["mtp", "copy"],
            required_components: REQUIRED.to_vec(),
        })
    }

    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        let o = ctx.options;
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("the Mistral 5 Flash engine"));
        }
        let cfg = Mistral5Config::from_dir(&o.model_dir).map_err(ModelError::Config)?;
        let slots = o.slots.max(1);
        let max_ctx = o.max_model_len.min(cfg.max_position_embeddings).max(2048);
        let max_rows = o.prefill_chunk.clamp(1, PREFILL_MAX_ROWS).max(o.window_rows.clamp(1, PREFILL_MAX_ROWS));

        let (backend, weights_bytes) = if let Some(tp) = o.tp.as_ref().filter(|t| t.is_group()) {
            if tp.rank != 0 {
                return Err(ModelError::Config("rank > 0 must boot via run_follower".into()));
            }
            default_nccl_channels(true);
            let t = tp_timeouts(tp);
            let listener = lockstep::listen(&tp.peer)?;
            let gate = BootGate::<M5Call>::new(
                pack_identity(&o.model_dir, &cfg),
                cfg.blocks.len() as u32,
                slots as u32,
                (slots * max_ctx / 16) as u64,
                max_ctx as u64,
                max_rows as u32,
                (),
            )
            .at(0, tp.ranks);
            let links = lockstep::accept_group(&listener, &gate, &t)?;
            let ranks = tp.ranks;
            let cfg_c = cfg.clone();
            let leader = lockstep::boot_leader_group(
                links,
                &gate,
                &t,
                |rdv| make_nccl_comm(0, ranks, rdv),
                |(comm, roce)| {
                    let m = load_model_for_rank(o, &cfg_c, 0, ranks, Some(comm), roce, slots, max_ctx, max_rows)?;
                    Ok(Mistral5Runtime { model: m })
                },
            )?;
            leader.on_group_lost(Box::new(abort_group_comm));
            leader.on_comm_health(Arc::new(group_comm_health));
            let wb = 90u64 << 30;
            (Mistral5Backend::tp(leader, cfg.vocab_size, max_rows, max_rows), wb)
        } else {
            let model = load_model_for_rank(o, &cfg, 0, 1, None, None, slots, max_ctx, max_rows)?;
            let wb = model.weights.device_bytes;
            (Mistral5Backend::single(model, max_rows), wb)
        };

        let pools = build_pools(&cfg, o, weights_bytes, slots, max_ctx)?;
        let has_mtp = backend.has_mtp() && o.spec != crate::serve::SpecMode::Copy;
        let drafting = o.drafting && o.spec.drafts() && has_mtp;
        let max_drafts: usize = if drafting {
            std::env::var("REXL3_M5_MTP_DEPTH").ok().and_then(|s| s.parse().ok()).unwrap_or(3).clamp(1, 7)
        } else {
            0
        };
        let win_rows = o.window_rows.clamp(1, PREFILL_MAX_ROWS);
        let cost = if drafting {
            CostModel::from_table(vec![(1, 1.0), (win_rows, 1.0)])
        } else {
            CostModel::from_table(STEP_MS.to_vec())
        };
        eprintln!("rexl3 event=mistral5_engine drafting={drafting} has_mtp={has_mtp} max_drafts={max_drafts} spec={:?}", o.spec);
        let make: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(|| Box::new(NoDrafts));
        let engine =
            EngineBuilder::new(backend, pools, EngineConfig { max_rows: win_rows, max_drafts, cost, drafting }, make).build();
        Ok(Box::new(engine))
    }

    fn run_follower(&self, _plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<(), ModelError> {
        let o = ctx.options;
        let tp =
            o.tp.as_ref()
                .filter(|t| t.is_group() && t.rank >= 1)
                .ok_or_else(|| ModelError::Config("mistral5_flash follower needs --tp-ranks N --tp-rank R (R >= 1)".into()))?;
        default_nccl_channels(true);
        let t = tp_timeouts(tp);
        let cfg = Mistral5Config::from_dir(&o.model_dir).map_err(ModelError::Config)?;
        let slots = o.slots.max(1);
        let max_ctx = o.max_model_len.min(cfg.max_position_embeddings).max(2048);
        let max_rows = o.prefill_chunk.clamp(1, PREFILL_MAX_ROWS).max(o.window_rows.clamp(1, PREFILL_MAX_ROWS));

        let link = lockstep::connect_leader_as::<M5Call>(tp.rank, &tp.peer, t.connect, t.write)?;
        let gate = BootGate::<M5Call>::new(
            pack_identity(&o.model_dir, &cfg),
            cfg.blocks.len() as u32,
            slots as u32,
            (slots * max_ctx / 16) as u64,
            max_ctx as u64,
            max_rows as u32,
            (),
        )
        .at(tp.rank, tp.ranks);

        let rank = tp.rank;
        let ranks = tp.ranks;
        let cfg_c = cfg.clone();
        let (rt, link) = lockstep::boot_follower(
            link,
            &gate,
            &t,
            |rdv| make_nccl_comm(rank, ranks, rdv),
            |leader_gate, (comm, roce)| {
                let m = load_model_for_rank(
                    o,
                    &cfg_c,
                    rank,
                    ranks,
                    Some(comm),
                    roce,
                    leader_gate.slots as usize,
                    leader_gate.max_context as usize,
                    leader_gate.prefill_rows as usize,
                )?;
                Ok(Mistral5Runtime { model: m })
            },
        )?;

        let mut fcfg = FollowerConfig::new(t).with_rank(rank);
        fcfg.abort_hook = Some(Box::new(abort_group_comm));
        fcfg.health = Some(Arc::new(group_comm_health));
        let _exit = lockstep::run_follower(rt, link, fcfg)?;
        Ok(())
    }
}
