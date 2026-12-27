//! Host execution engine boundary. CUDA serving is deliberately gated in `mod.rs`.

use super::alloc::{DflySnapshots, Scratch, State};
use super::backend::Hy4Backend;
use super::config::HyV4FlashConfig;
use super::device::DeviceWeights;
use super::engram::{engram_cache_bytes, EngramStore};
use super::model::{run_admission_through_l01, Hy4Model, StepEvent};
use super::prefix;
use crate::error::ModelError;
use crate::hostmem;
use crate::pack::PackError;
use crate::serve::{gib, memory_options, ServeOptions};
use gb_engine::{Engine, EngineConfig};
use gb_exl3::checkpoint::scan;
use gb_sched::{Admission, ModelMemory};
use std::sync::Arc;

pub type Hy4Engine = Engine<Hy4Backend>;
pub type Hy4GroupEngine = Engine<Hy4Backend<super::tp_runtime::Hy4TpLeader>>;

pub(crate) struct RankPlan {
    pub cfg: HyV4FlashConfig,
    pub ck: gb_exl3::checkpoint::Checkpoint,
    pub shard: Option<super::tp::Hy4ShardTable>,
    pub slots: usize,
    pub chunk: usize,
    pub admission: Admission,
}

pub(crate) fn plan_rank(
    o: &ServeOptions,
    tp: Option<&crate::serve::TpOptions>,
) -> Result<(RankPlan, super::tp_runtime::BootGate), ModelError> {
    gb_cuda::rt::init_context().map_err(|e| ModelError::Config(e.to_string()))?;
    let cfg = HyV4FlashConfig::from_dir(&o.model_dir).map_err(ModelError::Config)?;
    let shard = match tp {
        Some(t) => Some(super::tp::Hy4ShardTable::for_config(super::tp_boot::topology(t), &cfg).map_err(ModelError::Config)?),
        None => None,
    };
    let ck = scan(&o.model_dir, false).map_err(|e| ModelError::Pack(PackError::Io(e.to_string())))?;
    let inv = crate::families::hy_v4_flash::inventory::PackInventory::from_checkpoint(&o.model_dir)
        .map_err(|e| ModelError::Config(format!("pack inventory: {e}")))?;
    let raw_weights_bytes: u64 = inv.primary.values().map(|t| t.bytes).sum();
    drop(inv);
    let ranks = tp.map_or(1, |t| t.ranks) as u64;
    let weights_bytes = if ranks > 1 {
        // Sharded weights scale down by 1/ranks; reserve ~6 GiB for replicated tensors.
        (raw_weights_bytes / ranks).saturating_add(6u64 << 30)
    } else {
        raw_weights_bytes
    };

    let mem_opts = memory_options(o, o.drafting);
    let source = crate::families::hy_v4_flash::memory::HyV4FlashMemorySource(cfg.clone());
    let (cuda_free, _) = gb_cuda::rt::mem_info().unwrap_or((0, 0));
    evict_safetensors_page_cache(&o.model_dir);
    let host = hostmem::MemInfo::read();
    let engram_plane = crate::families::hy_v4_flash::memory::engram_lru_plane_bytes(engram_cache_bytes() as u64);
    let free = hostmem::planning_free(cuda_free as u64, host.as_ref()).saturating_sub(weights_bytes).saturating_sub(engram_plane);
    let slots = if !o.slots_auto { o.slots.max(1) } else { 1 };
    let candidates = crate::families::hy_v4_flash::alloc::prefill_chunk_candidates(
        crate::families::hy_v4_flash::alloc::requested_prefill_chunk_of_process(),
    );
    let budget = free.saturating_sub(o.floor_bytes);
    let chunk = crate::families::hy_v4_flash::alloc::first_fitting(&candidates, |chunk| {
        crate::families::hy_v4_flash::memory::prefill_chunk_fits(&cfg, chunk, slots, o.max_model_len, budget)
    })
    .map_err(ModelError::Config)?;
    let profile = source.profile_for_chunk(&mem_opts, chunk).map_err(|e| ModelError::Config(e.to_string()))?;
    let mm = ModelMemory::from_profile(&profile, 0, 0);
    let admission = Admission::new(free, o.floor_bytes, mm, slots)
        .map_err(|e| ModelError::Config(e.to_string()))?
        .with_max_context(o.max_model_len as u64);
    let facts = super::tp_runtime::Hy4Facts::of(o, chunk);
    let gate = super::tp_runtime::gate_of(o, slots, chunk, facts)?;
    Ok((RankPlan { cfg, ck, shard, slots, chunk, admission }, gate))
}

pub(crate) fn load_rank_rt_parts(
    o: &ServeOptions,
    cfg: HyV4FlashConfig,
    ck: gb_exl3::checkpoint::Checkpoint,
    shard: Option<super::tp::Hy4ShardTable>,
    slots: usize,
    chunk: usize,
    comm: Option<Arc<super::tp::Hy4TpComm>>,
) -> Result<super::tp_runtime::Hy4Rt, ModelError> {
    let engram = Arc::new(
        EngramStore::open_with_rows(&o.model_dir, cfg.engram.table_rows, engram_cache_bytes()).map_err(ModelError::Config)?,
    );
    let weights = DeviceWeights::load_sharded(&o.model_dir, &ck, &cfg, shard.as_ref()).map_err(ModelError::Config)?;
    drop(ck);
    let state = State::alloc(&cfg, slots, o.max_model_len, chunk).map_err(ModelError::Config)?;
    let scratch = Scratch::alloc(&cfg, o.max_model_len, chunk).map_err(ModelError::Config)?;
    let snapshots = DflySnapshots::alloc(slots, cfg.hidden).map_err(ModelError::Config)?;
    if let Err(e) = engram.try_load_gpu(&o.model_dir, cfg.engram.table_rows) {
        eprintln!("rexl3 level=warn event=hy4_engram_gpu_failed error={e:?} fallback=cpu_pread");
    }
    let mut model = Hy4Model::with_slots(cfg, weights, state, scratch, snapshots, engram, slots).map_err(ModelError::Config)?;
    if let Some(c) = comm {
        model = model.with_tp(c);
    }
    let drafting = o.drafting && o.spec.uses_mtp();
    Ok(super::tp_runtime::Hy4Rt::new(model, drafting))
}

pub(crate) fn load_rank_rt(
    o: &ServeOptions,
    plan: RankPlan,
    slots: usize,
    chunk: usize,
    comm: Option<Arc<super::tp::Hy4TpComm>>,
) -> Result<super::tp_runtime::Hy4Rt, ModelError> {
    load_rank_rt_parts(o, plan.cfg, plan.ck, plan.shard, slots, chunk, comm)
}

pub fn build_engine_group(o: &ServeOptions, listener: std::net::TcpListener) -> Result<Hy4GroupEngine, ModelError> {
    let tp =
        o.tp.as_ref()
            .filter(|t| t.is_group() && t.rank == 0)
            .ok_or_else(|| ModelError::Config("hy_v4_flash group build needs --tp-ranks 2|4 --tp-rank 0".into()))?;
    super::tp::check_tp_plain(o)?;
    let (plan, gate) = plan_rank(o, Some(tp))?;
    let RankPlan { cfg, ck, shard, slots, chunk, admission } = plan;
    let max_draft_tokens = cfg.dfly.max_draft_tokens();
    let drafting = o.drafting && o.spec.uses_mtp();
    eprintln!(
        "rexl3 event=hy4_tp_leader_plan ranks={} slots={} max_context={} chunk={} drafting={drafting}",
        tp.ranks, slots, o.max_model_len, chunk
    );
    let t = super::tp_boot::timeouts(tp);
    let links = crate::lockstep::accept_group(&listener, &gate, &t)?;
    let topo = super::tp_boot::topology(tp);
    let t0 = std::time::Instant::now();
    let leader = super::tp_runtime::boot_leader_group(
        links,
        &gate,
        &t,
        |rv| super::tp_boot::make_comm(topo, rv),
        move |comm| load_rank_rt_parts(o, cfg, ck, shard, slots, chunk, Some(comm)),
    )?;
    eprintln!("rexl3 event=hy4_tp_leader_ready ranks={} boot_s={:.1}", tp.ranks, t0.elapsed().as_secs_f64());
    leader.on_group_lost(Box::new(super::tp_boot::abort_group_comm));
    leader.on_comm_health(Arc::new(super::tp_boot::group_comm_health));
    let backend = Hy4Backend::new(super::tp_runtime::Hy4TpLeader::new(leader), drafting);
    let make: Box<dyn Fn() -> Box<dyn gb_engine::Drafter>> = if drafting {
        Box::new(move || Box::new(Hy4DflyDrafter::new(max_draft_tokens)) as Box<dyn gb_engine::Drafter>)
    } else {
        Box::new(|| Box::new(gb_engine::NoDrafts) as Box<dyn gb_engine::Drafter>)
    };
    let pools = gb_sched::Pools::hand_derived("hy4_flash tp group admission plan", gb_sched::KvPoolSpec::unsized_(), admission);
    let engine = gb_engine::EngineBuilder::new(
        backend,
        pools,
        EngineConfig {
            max_rows: crate::families::hy_v4_flash::alloc::MAX_ROWS,
            max_drafts: if drafting { max_draft_tokens } else { 0 },
            cost: gb_sched::CostModel::from_table(vec![(1, 1.0), (crate::families::hy_v4_flash::alloc::MAX_ROWS, 1.0)]),
            drafting,
        },
        make,
    )
    .build();
    Ok(engine)
}

/// A real (non-`NoDrafts`) drafter used for 5-step DFly2 speculative decoding.
/// The DFly2 model path itself runs through `Hy4Backend::propose`; this drafter
/// is the engine-side fallback that keeps copy-style speculation available.
pub struct Hy4DflyDrafter {
    inner: gb_spec::CopyDrafter,
    max: usize,
}

impl Hy4DflyDrafter {
    pub fn new(max: usize) -> Self {
        Self { inner: gb_spec::CopyDrafter::new(8, 7), max: max.max(1) }
    }
}

impl Default for Hy4DflyDrafter {
    fn default() -> Self {
        Self::new(5)
    }
}

impl gb_engine::Drafter for Hy4DflyDrafter {
    fn propose(&mut self, tokens: &[u32], _sampling: &gb_sampling::Sampling, max: usize) -> Vec<u32> {
        self.inner.propose(tokens, max.min(self.max))
    }
}

pub fn build_engine(o: &ServeOptions) -> Result<Hy4Engine, ModelError> {
    gb_cuda::rt::init_context().map_err(|e| ModelError::Config(e.to_string()))?;

    let cfg = HyV4FlashConfig::from_dir(&o.model_dir).map_err(ModelError::Config)?;
    let ck = scan(&o.model_dir, false).map_err(|e| ModelError::Pack(PackError::Io(e.to_string())))?;
    let fingerprint = crate::fingerprint::fingerprint(&ck);
    let inv = crate::families::hy_v4_flash::inventory::PackInventory::from_checkpoint(&o.model_dir)
        .map_err(|e| ModelError::Config(format!("pack inventory: {e}")))?;
    let weights_bytes: u64 = inv.primary.values().map(|t| t.bytes).sum();
    drop(inv);

    let mem_opts = memory_options(o, o.drafting);
    let source = crate::families::hy_v4_flash::memory::HyV4FlashMemorySource(cfg.clone());

    let (cuda_free, _) = gb_cuda::rt::mem_info().unwrap_or((0, 0));
    evict_safetensors_page_cache(&o.model_dir);
    let host = hostmem::MemInfo::read();
    // The Engram cache fills after admission, so its plane comes out of the boot budget here, not out of the KV headroom.
    let engram_plane = crate::families::hy_v4_flash::memory::engram_lru_plane_bytes(engram_cache_bytes() as u64);
    let free = hostmem::planning_free(cuda_free as u64, host.as_ref()).saturating_sub(weights_bytes).saturating_sub(engram_plane);
    let slots = if !o.slots_auto { o.slots.max(1) } else { 1 };
    // The prefill chunk: the first of 2048, 1024 and 512 whose build bytes fit above the server's floor.
    let candidates = crate::families::hy_v4_flash::alloc::prefill_chunk_candidates(
        crate::families::hy_v4_flash::alloc::requested_prefill_chunk_of_process(),
    );
    let budget = free.saturating_sub(o.floor_bytes);
    let chunk = crate::families::hy_v4_flash::alloc::first_fitting(&candidates, |chunk| {
        crate::families::hy_v4_flash::memory::prefill_chunk_fits(&cfg, chunk, slots, o.max_model_len, budget)
    })
    .map_err(ModelError::Config)?;
    eprintln!("rexl3 event=hy4_prefill_chunk_admitted chunk={chunk}");
    let profile = source.profile_for_chunk(&mem_opts, chunk).map_err(|e| ModelError::Config(e.to_string()))?;
    let mm = ModelMemory::from_profile(&profile, 0, 0);
    let admission = Admission::new(free, o.floor_bytes, mm, slots)
        .map_err(|e| ModelError::Config(e.to_string()))?
        .with_max_context(o.max_model_len as u64);

    let engram = Arc::new(
        EngramStore::open_with_rows(&o.model_dir, cfg.engram.table_rows, engram_cache_bytes()).map_err(ModelError::Config)?,
    );

    let weights = DeviceWeights::load(&o.model_dir, &ck, &cfg).map_err(ModelError::Config)?;
    drop(ck);
    if gb_cuda::rt::device_is_integrated() {
        evict_safetensors_page_cache(&o.model_dir);
        #[cfg(target_os = "linux")]
        unsafe {
            libc::malloc_trim(0);
        }
    }
    let state = State::alloc(&cfg, slots, o.max_model_len, chunk).map_err(ModelError::Config)?;
    let scratch = Scratch::alloc(&cfg, o.max_model_len, chunk).map_err(ModelError::Config)?;
    let snapshots = DflySnapshots::alloc(slots, cfg.hidden).map_err(ModelError::Config)?;
    if let Err(e) = engram.try_load_gpu(&o.model_dir, cfg.engram.table_rows) {
        eprintln!("rexl3 level=warn event=hy4_engram_gpu_failed error={e:?} fallback=cpu_pread");
    }
    let model =
        Hy4Model::with_slots(cfg.clone(), weights, state, scratch, snapshots, engram, slots).map_err(ModelError::Config)?;

    let drafting = o.drafting;
    // The host prefix cache is a boot budget like the Engram plane: sized from MemAvailable after the load, above the boot floor the
    // admission keeps (`o.floor_bytes`, never under the 2.50 GiB weight-load floor), the Engram plane still to fill and the chunk's
    // build planes. Every capture keeps the same floor (`Hy4Model::can_snapshot_prefix`).
    let chunk_planes = crate::families::hy_v4_flash::memory::chunk_build_bytes(&cfg, chunk, slots, o.max_model_len);
    let host_floor = prefix::host_floor(o.floor_bytes, engram_plane, chunk_planes);
    let avail = hostmem::MemInfo::read().map(|m| m.available);
    let budget_bytes = prefix::cache_budget_bytes(o.prefix_cache, None, avail, host_floor);
    let budget = prefix::cache_budget(&cfg, budget_bytes);
    let cache_on = budget.enabled();
    eprintln!(
        "rexl3 event=hy4_prefix_cache enabled={cache_on} budget_mib={} snapshot_slots={} page_blocks={} floor_mib={} host_available_mib={}",
        budget_bytes >> 20,
        budget.snapshot_slots,
        budget.page_blocks,
        host_floor >> 20,
        avail.map_or(0, |a| a >> 20)
    );
    let backend = Hy4Backend::new(model, drafting).with_prefix_cache(prefix::namespace(&fingerprint, chunk), budget, host_floor);

    let make: Box<dyn Fn() -> Box<dyn gb_engine::Drafter>> = if drafting {
        let max_drafts = cfg.dfly.max_draft_tokens();
        Box::new(move || Box::new(Hy4DflyDrafter::new(max_drafts)) as Box<dyn gb_engine::Drafter>)
    } else {
        Box::new(|| Box::new(gb_engine::NoDrafts) as Box<dyn gb_engine::Drafter>)
    };
    let pools = gb_sched::Pools::hand_derived(
        "hy4_flash own admission plan, no MemoryPlan yet",
        gb_sched::KvPoolSpec::unsized_(),
        admission,
    );
    let mut engine = gb_engine::EngineBuilder::new(
        backend,
        pools,
        EngineConfig {
            max_rows: crate::families::hy_v4_flash::alloc::MAX_ROWS,
            max_drafts: if drafting { cfg.dfly.max_draft_tokens() } else { 0 },
            cost: gb_sched::CostModel::from_table(vec![(1, 1.0), (crate::families::hy_v4_flash::alloc::MAX_ROWS, 1.0)]),
            drafting,
        },
        make,
    )
    .build();
    if cache_on {
        engine = engine.with_prefix_cache(prefix::prefix_config(cfg.sliding_window)?);
    }
    let _ = (host, gib);
    Ok(engine)
}

#[cfg(target_os = "linux")]
fn evict_safetensors_page_cache(model_dir: &std::path::Path) {
    use std::fs::File;
    use std::os::unix::io::AsRawFd;
    if let Ok(rd) = std::fs::read_dir(model_dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            let s = entry.file_name().to_string_lossy().to_string();
            if s.ends_with(".safetensors") {
                if let Ok(f) = File::open(&path) {
                    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
                    unsafe {
                        if len > 0 {
                            let ptr = libc::mmap(
                                std::ptr::null_mut(),
                                len as usize,
                                libc::PROT_READ,
                                libc::MAP_PRIVATE,
                                f.as_raw_fd(),
                                0,
                            );
                            if ptr != libc::MAP_FAILED {
                                libc::madvise(ptr, len as usize, libc::MADV_DONTNEED);
                                libc::munmap(ptr, len as usize);
                            }
                        }
                        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                    }
                }
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn evict_safetensors_page_cache(_model_dir: &std::path::Path) {}

pub struct Hy4HostEngine {
    store: Arc<EngramStore>,
}

impl Hy4HostEngine {
    pub fn new(store: Arc<EngramStore>) -> Self {
        Self { store }
    }

    pub fn admit_l01(
        &self,
        rows: Vec<Vec<usize>>,
        embed: impl FnOnce(),
        l00: impl FnOnce(),
        l01: impl FnOnce(Vec<u16>),
    ) -> Result<Vec<StepEvent>, String> {
        run_admission_through_l01(&self.store, rows, embed, l00, l01)
    }
}
